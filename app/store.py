"""In-memory DNS-SD record store.

The store keeps every announced record separately (PTR / SRV / TXT / A),
namespaced by the network segment on which the announcement datagram was
received.  A record chain is only considered *complete* inside one segment:
records from segment A can never complete a chain belonging to segment B,
so two printers advertising the same instance name can coexist.

Two consistency rules matter for printers that change address:

* Every record carried by one announcement datagram is committed in a
  single critical section (:meth:`RecordStore.apply_batch`).  Readers can
  therefore never observe half of a packet - e.g. a refreshed A record for
  the old host next to an old SRV record - and answer with a stale address.
  Records arriving in separate datagrams are still committed one datagram
  at a time.
* A reader that needs more than one lookup (a DNS answer can enumerate two
  segments and several record types) takes an immutable :class:`StoreView`
  first (:meth:`RecordStore.view`).  The view is a point-in-time copy with
  a single ``now`` timestamp, so every RR in one answer is derived from the
  same state and the same clock.  The store lock is released before the
  caller encodes or sends anything, so slow DNS work never blocks new
  announcements from being stored.

All timing uses ``time.monotonic`` so wall-clock changes never affect
expiry.  Records are pruned lazily on read and by a background sweeper.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

SERVICE_NAME = "_ipp._tcp.local"

# Record type constants (plain strings used as dictionary keys).
PTR = "PTR"
SRV = "SRV"
TXT = "TXT"
A = "A"

_RECORD_TYPES = frozenset({PTR, SRV, TXT, A})


def norm(name: str) -> str:
    """Lower-case a DNS name and strip the trailing root label."""
    name = name.strip().lower()
    if name.endswith("."):
        name = name[:-1]
    return name


@dataclass(frozen=True)
class Record:
    """One announced resource record with its absolute expiry instant."""

    rtype: str
    name: str          # normalised lower-case owner name
    rdata: object      # type-specific payload, see _decode_* in announcer.py
    ttl: int           # configured TTL in seconds
    expires_at: float  # monotonic clock deadline

    def remaining_ttl(self, now: float) -> int:
        """Remaining lifetime as an integer second count, never negative."""
        return max(0, int(self.expires_at - now))


class StoreView:
    """Immutable, point-in-time copy of every segment's live records.

    The dictionaries are copied when the view is created; :class:`Record`
    objects are frozen and only ever replaced (never mutated) by writes, so
    a view stays valid no matter what happens to the live store afterwards.
    All reads use :attr:`now`, which makes TTLs consistent across one query.
    """

    __slots__ = ("now", "_segments")

    def __init__(self, now: float, segments: dict[str, dict]) -> None:
        self.now = now
        self._segments = segments

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"StoreView(now={self.now!r}, segments={sorted(self._segments)})"

    def segments(self) -> tuple[str, ...]:
        return tuple(self._segments)

    # ------------------------------------------------------------------ #
    # Reads (no locking: the view is immutable)
    # ------------------------------------------------------------------ #
    def get(self, segment: str, rtype: str, key: str) -> Record | None:
        key = norm(key)
        seg = self._segments.get(segment)
        if seg is None:
            return None
        if rtype == PTR:
            return seg["ptr"].get(SERVICE_NAME, {}).get(key)
        return seg[rtype].get(key)

    def ptr_instances(self, segment: str, service: str = SERVICE_NAME) -> list[Record]:
        """Live PTR records pointing at service instances on one segment."""
        service = norm(service)
        seg = self._segments.get(segment)
        if seg is None:
            return []
        return list(seg["ptr"].get(service, {}).values())

    def instance_chain(self, segment: str, instance: str) -> dict | None:
        """Full record chain for one instance, or ``None`` if incomplete.

        The instance is only returned when PTR, SRV, TXT and the SRV
        target's A record all exist and are unexpired *within the same
        segment*.
        """
        instance = norm(instance)
        seg = self._segments.get(segment)
        if seg is None:
            return None
        ptr = seg["ptr"].get(SERVICE_NAME, {}).get(instance)
        srv = seg["srv"].get(instance)
        txt = seg["txt"].get(instance)
        if ptr is None or srv is None or txt is None:
            return None
        target = norm(srv.rdata["target"])
        a = seg["a"].get(target)
        if a is None:
            return None
        return {"ptr": ptr, "srv": srv, "txt": txt, "a": a}

    def ready_instances(self, segment: str) -> list[str]:
        """Instance names whose whole chain is present on one segment."""
        seg = self._segments.get(segment)
        if seg is None:
            return []
        names = set(seg["ptr"].get(SERVICE_NAME, {}))
        names.update(seg["srv"], seg["txt"])
        return sorted(
            name for name in names
            if self.instance_chain(segment, name) is not None
        )

    def ready_chains_for_host(self, segment: str, host: str) -> list[dict]:
        """Complete chains whose SRV target is ``host`` on one segment."""
        host = norm(host)
        chains = []
        for instance in self.ready_instances(segment):
            chain = self.instance_chain(segment, instance)
            if chain is not None and norm(chain["srv"].rdata["target"]) == host:
                chains.append(chain)
        return chains

    def name_known(self, name: str) -> bool:
        """Whether any live record on any segment owns ``name``.

        Used to pick NXDOMAIN (completely unknown name) vs. NOERROR with
        an empty answer section (known name, chain not yet complete).
        """
        name = norm(name)
        for seg in self._segments.values():
            if name in seg["srv"] or name in seg["txt"] or name in seg["a"]:
                return True
            if name in seg["ptr"]:
                return True
            for instances in seg["ptr"].values():
                if name in instances:
                    return True
        return False

    def min_ttl(self, chain: dict) -> int:
        """Shortest remaining lifetime across the four chain records."""
        return min(rec.remaining_ttl(self.now) for rec in chain.values())

    # ------------------------------------------------------------------ #
    # Web UI snapshot
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        out: dict = {"now": self.now, "segments": {}}
        for seg_id, seg in self._segments.items():
            ptrs = []
            for service, instances in seg["ptr"].items():
                for instance, rec in instances.items():
                    ptrs.append({
                        "service": service,
                        "instance": instance,
                        "ttl": rec.remaining_ttl(self.now),
                    })

            def dump(rec: Record | None) -> dict | None:
                if rec is None:
                    return None
                return {
                    "name": rec.name,
                    "rtype": rec.rtype,
                    "rdata": rec.rdata,
                    "ttl": rec.remaining_ttl(self.now),
                    "ttl_configured": rec.ttl,
                }

            chains = {}
            for instance in sorted(
                set(seg["srv"]) | set(seg["txt"])
                | set(seg["ptr"].get(SERVICE_NAME, {}))
            ):
                chain = self.instance_chain(seg_id, instance)
                chains[instance] = {
                    "complete": chain is not None,
                    "min_ttl": (
                        self.min_ttl(chain) if chain is not None else None
                    ),
                    "records": {
                        "ptr": dump(
                            seg["ptr"].get(SERVICE_NAME, {}).get(instance)
                        ),
                        "srv": dump(seg["srv"].get(instance)),
                        "txt": dump(seg["txt"].get(instance)),
                    },
                }
            hosts = {
                host: dump(rec)
                for host, rec in sorted(seg["a"].items())
            }
            out["segments"][seg_id] = {
                "ptr": sorted(ptrs, key=lambda p: p["instance"]),
                "instances": chains,
                "hosts": hosts,
                "ready_instances": self.ready_instances(seg_id),
            }
        return out


class RecordStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        # segment -> {"ptr": {service: {instance: Record}},
        #             "srv": {instance: Record},
        #             "txt": {instance: Record},
        #             "a":   {host: Record}}
        self._segments: dict[str, dict] = {}
        self._stop_sweeper = threading.Event()
        self._sweeper = threading.Thread(
            target=self._sweep_loop, name="record-sweeper", daemon=True
        )
        self._sweeper.start()

    # ------------------------------------------------------------------ #
    # Writes
    # ------------------------------------------------------------------ #
    def _segment(self, segment: str) -> dict:
        seg = self._segments.get(segment)
        if seg is None:
            seg = {"ptr": {}, "srv": {}, "txt": {}, "a": {}}
            self._segments[segment] = seg
        return seg

    def _upsert_locked(
        self,
        segment: str,
        rtype: str,
        name: str,
        rdata: object,
        ttl: int,
        now: float,
    ) -> None:
        """Insert or replace one record.  Caller must hold ``_lock``."""
        if rtype not in _RECORD_TYPES:
            raise ValueError(f"unsupported record type {rtype}")
        name = norm(name)
        # Freeze mutable payloads so a view handed to a reader cannot be
        # changed afterwards by whoever supplied ``rdata``.
        if isinstance(rdata, (list, tuple)):
            rdata = tuple(rdata)
        elif isinstance(rdata, dict):
            rdata = dict(rdata)
        rec = Record(rtype, name, rdata, ttl, now + max(0, ttl))
        seg = self._segment(segment)
        if rtype == PTR:
            # Several instances may share the service owner name.
            seg["ptr"].setdefault(name, {})[norm(rdata)] = rec
        elif rtype == SRV:
            seg["srv"][name] = rec
        elif rtype == TXT:
            seg["txt"][name] = rec
        else:  # A
            seg["a"][name] = rec

    def upsert(
        self,
        segment: str,
        rtype: str,
        name: str,
        rdata: object,
        ttl: int,
        now: float | None = None,
    ) -> None:
        """Insert or replace a record; replacing refreshes its expiry."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._upsert_locked(segment, rtype, name, rdata, ttl, now)

    def apply_batch(
        self,
        segment: str,
        records: list[tuple[str, str, object, int]],
        now: float | None = None,
    ) -> int:
        """Commit every record of one announcement datagram atomically.

        ``records`` is a list of ``(rtype, owner-name, rdata, ttl)`` tuples.
        All of them are inserted inside one critical section, so a reader
        sees either the state before the datagram or the state after it,
        never a mixture.  Datagrams are still applied independently, so
        records announced in separate packets continue to take effect
        packet by packet.

        Returns the number of records committed.  An unsupported record
        type raises ``ValueError`` *before* anything is written, leaving
        the store unchanged.
        """
        now = time.monotonic() if now is None else now
        prepared = []
        for rtype, name, rdata, ttl in records:
            if rtype not in _RECORD_TYPES:
                raise ValueError(f"unsupported record type {rtype}")
            prepared.append((rtype, name, rdata, int(ttl)))
        if not prepared:
            return 0
        with self._lock:
            for rtype, name, rdata, ttl in prepared:
                self._upsert_locked(segment, rtype, name, rdata, ttl, now)
        return len(prepared)

    def clear(self) -> None:
        """Drop every record on every segment (web reset button)."""
        with self._lock:
            self._segments.clear()

    def stop(self) -> None:
        self._stop_sweeper.set()

    def _sweep_loop(self) -> None:
        while not self._stop_sweeper.wait(1.0):
            try:
                with self._lock:
                    self._prune_expired(time.monotonic())
            except Exception:  # pragma: no cover - sweeper must never die
                pass

    def _prune_expired(self, now: float) -> None:
        """Discard records whose deadline has passed.  Caller holds ``_lock``."""
        for seg in self._segments.values():
            dead = [k for k, r in seg["srv"].items() if r.expires_at <= now]
            for k in dead:
                del seg["srv"][k]
            dead = [k for k, r in seg["txt"].items() if r.expires_at <= now]
            for k in dead:
                del seg["txt"][k]
            dead = [k for k, r in seg["a"].items() if r.expires_at <= now]
            for k in dead:
                del seg["a"][k]
            for service, instances in list(seg["ptr"].items()):
                dead = [k for k, r in instances.items() if r.expires_at <= now]
                for k in dead:
                    del instances[k]
                if not instances:
                    del seg["ptr"][service]

    # ------------------------------------------------------------------ #
    # Reads.  Every composite read takes one immutable view so that a
    # multi-segment, multi-type answer is built from a single instant.
    # ------------------------------------------------------------------ #
    def view(self) -> StoreView:
        """Return an immutable point-in-time copy of all segments.

        Expired records are pruned and shallow copies of every dictionary
        are taken under the lock; then the lock is released.  Callers are
        free to encode or send a (potentially large) DNS answer for as long
        as they like without blocking announcement ingestion.
        """
        with self._lock:
            now = time.monotonic()
            self._prune_expired(now)
            segments = {
                seg_id: {
                    "ptr": {
                        service: dict(instances)
                        for service, instances in seg["ptr"].items()
                    },
                    "srv": dict(seg["srv"]),
                    "txt": dict(seg["txt"]),
                    "a": dict(seg["a"]),
                }
                for seg_id, seg in self._segments.items()
            }
        return StoreView(now, segments)

    # Compatibility helpers: each is a single independent lookup.  Code
    # that needs several lookups to agree must use one ``view()`` instead.

    def get(self, segment: str, rtype: str, key: str) -> Record | None:
        return self.view().get(segment, rtype, key)

    def ptr_instances(self, segment: str, service: str = SERVICE_NAME) -> list[Record]:
        """Live PTR records pointing at service instances on one segment."""
        return self.view().ptr_instances(segment, service)

    def instance_chain(self, segment: str, instance: str) -> dict | None:
        """Full record chain for one instance, or ``None`` if incomplete."""
        return self.view().instance_chain(segment, instance)

    def ready_instances(self, segment: str) -> list[str]:
        """Instance names whose whole chain is present on one segment."""
        return self.view().ready_instances(segment)

    def ready_chains_for_host(self, segment: str, host: str) -> list[dict]:
        """Complete chains whose SRV target is ``host`` on one segment."""
        return self.view().ready_chains_for_host(segment, host)

    def name_known(self, name: str) -> bool:
        """Whether any live record on any segment owns ``name``."""
        return self.view().name_known(name)

    @staticmethod
    def min_ttl(chain: dict, now: float) -> int:
        """Shortest remaining lifetime across the four chain records."""
        return min(rec.remaining_ttl(now) for rec in chain.values())

    # ------------------------------------------------------------------ #
    # Web UI snapshot: also built from exactly one view.
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        return self.view().to_dict()
