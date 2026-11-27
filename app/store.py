"""In-memory DNS-SD record store.

The store keeps every announced record separately (PTR / SRV / TXT / A),
namespaced by the network segment on which the announcement datagram was
received.  A record chain is only considered *complete* inside one segment:
records from segment A can never complete a chain belonging to segment B,
so two printers advertising the same instance name can coexist.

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


def norm(name: str) -> str:
    """Lower-case a DNS name and strip the trailing root label."""
    name = name.strip().lower()
    if name.endswith("."):
        name = name[:-1]
    return name


@dataclass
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
        name = norm(name)
        rec = Record(rtype, name, rdata, ttl, now + max(0, ttl))
        with self._lock:
            seg = self._segment(segment)
            if rtype == PTR:
                # Several instances may share the service owner name.
                seg["ptr"].setdefault(name, {})[norm(rdata)] = rec
            elif rtype == SRV:
                seg["srv"][name] = rec
            elif rtype == TXT:
                seg["txt"][name] = rec
            elif rtype == A:
                seg["a"][name] = rec
            else:  # pragma: no cover - guarded by the announcer parser
                raise ValueError(f"unsupported record type {rtype}")

    def clear(self) -> None:
        """Drop every record on every segment (web reset button)."""
        with self._lock:
            self._segments.clear()

    def stop(self) -> None:
        self._stop_sweeper.set()

    def _sweep_loop(self) -> None:
        while not self._stop_sweeper.wait(1.0):
            try:
                self._prune_expired()
            except Exception:  # pragma: no cover - sweeper must never die
                pass

    def _prune_expired(self) -> None:
        now = time.monotonic()
        with self._lock:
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
    # Reads.  Every read first discards expired records so callers only
    # ever see live data.
    # ------------------------------------------------------------------ #
    def _live(self, segment: str) -> dict | None:
        self._prune_expired()
        return self._segments.get(segment)

    def get(self, segment: str, rtype: str, key: str) -> Record | None:
        key = norm(key)
        with self._lock:
            seg = self._live(segment)
            if seg is None:
                return None
            if rtype == PTR:
                return seg["ptr"].get(SERVICE_NAME, {}).get(key)
            return seg[rtype].get(key)

    def ptr_instances(self, segment: str, service: str = SERVICE_NAME) -> list[Record]:
        """Live PTR records pointing at service instances on one segment."""
        service = norm(service)
        with self._lock:
            seg = self._live(segment)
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
        with self._lock:
            seg = self._live(segment)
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
        with self._lock:
            seg = self._live(segment)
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
        with self._lock:
            seg = self._live(segment)
            if seg is None:
                return []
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
        with self._lock:
            for seg_id in list(self._segments):
                seg = self._live(seg_id)
                if seg is None:
                    continue
                if name in seg["srv"] or name in seg["txt"] or name in seg["a"]:
                    return True
                if name in seg["ptr"]:
                    return True
                for instances in seg["ptr"].values():
                    if name in instances:
                        return True
            return False

    @staticmethod
    def min_ttl(chain: dict, now: float) -> int:
        """Shortest remaining lifetime across the four chain records."""
        return min(rec.remaining_ttl(now) for rec in chain.values())

    # ------------------------------------------------------------------ #
    # Web UI snapshot
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            self._prune_expired()
            out: dict = {"now": now, "segments": {}}
            for seg_id, seg in self._segments.items():
                ptrs = []
                for service, instances in seg["ptr"].items():
                    for instance, rec in instances.items():
                        ptrs.append({
                            "service": service,
                            "instance": instance,
                            "ttl": rec.remaining_ttl(now),
                        })
                def dump(rec: Record | None) -> dict | None:
                    if rec is None:
                        return None
                    return {
                        "name": rec.name,
                        "rtype": rec.rtype,
                        "rdata": rec.rdata,
                        "ttl": rec.remaining_ttl(now),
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
                            self.min_ttl(chain, now) if chain is not None else None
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
