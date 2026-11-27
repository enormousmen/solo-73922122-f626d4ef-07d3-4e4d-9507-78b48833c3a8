"""Consistency tests for address migration (SRV target switch).

These tests pin down the guarantees the fix introduces:

* every record carried by one announcement datagram becomes visible at the
  same instant - a reader can never observe a half-applied packet;
* records arriving in separate datagrams still take effect one packet at a
  time;
* one DNS query (and one web state snapshot) is derived from a single
  point-in-time store view spanning both segments, with TTLs measured at
  that instant;
* the store lock is released before an answer is built/encoded/sent, so a
  slow DNS reply never prevents new announcements from being stored.

The central regression test parks the writer *between* the two records of
a migration packet while holding the store lock, then proves a concurrent
query cannot slip in and answer with the old printer address.
"""

from __future__ import annotations

import socket
import threading
import time

import pytest
from dnslib import DNSRecord, QTYPE, RCODE
from dnslib.server import DNSServer

from app.announcer import AnnouncerListener
from app.server import GatewayResolver, build_server
from app.store import (
    A as A_T,
    PTR as PTR_T,
    SRV as SRV_T,
    TXT as TXT_T,
    SERVICE_NAME,
    RecordStore,
    StoreView,
    norm,
)

INST = "Race-IPP._ipp._tcp.local"
INST_B = "Race-IPP-B._ipp._tcp.local"
OLD_HOST = "old-host.local"
NEW_HOST = "new-host.local"
HOST_B = "b-host.local"
OLD_IP = "10.20.0.10"
NEW_IP = "10.20.0.20"
IP_B = "10.20.1.10"
TXT = ["txtvers=1", "ty=race"]


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached before timeout")


def _srv(instance: str, host: str, port: int = 631) -> dict:
    return {
        "priority": 0,
        "weight": 0,
        "port": port,
        "target": host,
    }


def _chain_records(
    instance: str = INST, host: str = OLD_HOST, ip: str = OLD_IP, ttl: int = 120
) -> list[tuple[str, str, object, int]]:
    return [
        (PTR_T, SERVICE_NAME, instance, ttl),
        (SRV_T, instance, _srv(instance, host), ttl),
        (TXT_T, instance, TXT, ttl),
        (A_T, host, ip, ttl),
    ]


def _chain_dicts(
    instance: str = INST_B, host: str = HOST_B, ip: str = IP_B, ttl: int = 120
) -> list[dict]:
    """Same chain as :func:`_chain_records`, in web/announcer packet form."""
    return [
        {"rtype": "PTR", "name": SERVICE_NAME, "ttl": ttl, "target": instance},
        {"rtype": "SRV", "name": instance, "ttl": ttl,
         "srv": {"priority": 0, "weight": 0, "port": 631, "target": host}},
        {"rtype": "TXT", "name": instance, "ttl": ttl, "txt": TXT},
        {"rtype": "A", "name": host, "ttl": ttl, "ip": ip},
    ]


def _setup_without_old_a(store: RecordStore) -> None:
    """PTR/SRV(OLD_HOST)/TXT live, old host's A missing -> chain withdrawn."""
    store.apply_batch(
        "netA",
        [
            (PTR_T, SERVICE_NAME, INST, 120),
            (SRV_T, INST, _srv(INST, OLD_HOST), 120),
            (TXT_T, INST, TXT, 120),
        ],
    )


def _reply_types(reply: DNSRecord) -> dict[str, list]:
    out: dict[str, list] = {}
    for rr in reply.rr:
        out.setdefault(QTYPE[rr.rtype], []).append(rr)
    return out


# --------------------------------------------------------------------- #
# Deterministic writer pause used by the race regression test.
# --------------------------------------------------------------------- #
class PausingStore(RecordStore):
    """Record store that can park the first write of a batch under the lock."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self._gate_lock = threading.Lock()
        self._armed = False
        self._paused = False

    def arm(self) -> None:
        with self._gate_lock:
            self._armed = True
            self._paused = False
        self.entered.clear()
        self.release.clear()

    def _upsert_locked(self, segment, rtype, name, rdata, ttl, now) -> None:
        super()._upsert_locked(segment, rtype, name, rdata, ttl, now)
        with self._gate_lock:
            should_pause = self._armed and not self._paused
            if should_pause:
                self._paused = True
        if should_pause:
            # Still holding ``self._lock`` here, exactly like a real commit
            # halfway through a multi-record datagram.
            self.entered.set()
            self.release.wait(5)


# --------------------------------------------------------------------- #
# Atomicity of one announcement datagram
# --------------------------------------------------------------------- #
def test_query_cannot_observe_half_applied_migration_packet():
    """The exact race: old A + new SRV in one packet, old A was missing.

    Before the packet the old chain is incomplete.  Applied record by
    record, the old host's A would transiently complete the *old* chain
    and a query could answer the old address.  With an atomic packet
    commit the query must block until the packet is fully applied and then
    see the withdrawn (incomplete) state.
    """
    store = PausingStore()
    _setup_without_old_a(store)
    resolver = GatewayResolver(store, ["netA", "netB"])

    # Sanity: old chain is not published.
    assert resolver.resolve(DNSRecord.question(SERVICE_NAME, "PTR")).rr == []

    store.arm()
    migration = [
        (A_T, OLD_HOST, OLD_IP, 120),           # "refresh old host A" first
        (SRV_T, INST, _srv(INST, NEW_HOST), 120),  # then point SRV at new host
    ]
    writer = threading.Thread(
        target=store.apply_batch, args=("netA", migration), daemon=True
    )
    writer.start()
    assert store.entered.wait(2), "writer never reached the mid-packet point"

    replies: list[DNSRecord] = []
    query_done = threading.Event()

    def run_query() -> None:
        replies.append(resolver.resolve(DNSRecord.question(SERVICE_NAME, "PTR")))
        query_done.set()

    reader = threading.Thread(target=run_query, daemon=True)
    reader.start()

    # A correct reader blocks on the store lock instead of answering from
    # the half-applied packet (old A + old SRV -> stale old address).
    assert not query_done.wait(0.3), "query answered while a packet was half applied"

    snapshots: list[dict] = []
    snapshot_done = threading.Event()

    def run_snapshot() -> None:
        snapshots.append(store.snapshot())
        snapshot_done.set()

    snap_writer = threading.Thread(target=run_snapshot, daemon=True)
    snap_writer.start()
    assert not snapshot_done.wait(0.3), "web snapshot saw a half-applied packet"

    store.release.set()
    writer.join(2)
    reader.join(2)
    snap_writer.join(2)
    assert query_done.is_set() and snapshot_done.is_set()

    # After the full packet: SRV points at NEW_HOST whose A is absent, so
    # the instance is withdrawn - the old address must not be answerable.
    reply = replies[0]
    assert reply.rr == []
    assert RCODE[reply.header.rcode] == "NOERROR"
    assert resolver.resolve(DNSRecord.question(OLD_HOST, "A")).rr == []
    assert resolver.resolve(DNSRecord.question(NEW_HOST, "A")).rr == []

    seg = snapshots[0]["segments"]["netA"]
    assert seg["instances"][norm(INST)]["complete"] is False
    assert norm(seg["instances"][norm(INST)]["records"]["srv"]["rdata"]["target"]) == NEW_HOST
    # Old A really was written by the packet, it just never completed a chain.
    assert OLD_HOST in seg["hosts"]


def test_records_in_separate_packets_still_take_effect_one_by_one():
    """A packet is the atomic unit; distinct datagrams remain independent."""
    store = RecordStore()
    # Packet 1: PTR + TXT only.
    store.apply_batch(
        "netA",
        [(PTR_T, SERVICE_NAME, INST, 120), (TXT_T, INST, TXT, 120)],
    )
    view = store.view()
    assert view.name_known(INST)
    assert view.instance_chain("netA", INST) is None  # no SRV/A yet

    # Packet 2: SRV + A -> complete; only now is the chain published.
    store.apply_batch(
        "netA",
        [
            (SRV_T, INST, _srv(INST, OLD_HOST), 120),
            (A_T, OLD_HOST, OLD_IP, 120),
        ],
    )
    chain = store.view().instance_chain("netA", INST)
    assert chain is not None
    assert chain["a"].rdata == OLD_IP


def test_invalid_record_rejects_the_whole_packet():
    """A batch with one unsupported type leaves the store untouched."""
    store = RecordStore()
    with pytest.raises(ValueError):
        store.apply_batch(
            "netA",
            [
                (PTR_T, SERVICE_NAME, INST, 120),
                ("BOGUS", INST, "x", 120),
            ],
        )
    assert not store.view().name_known(SERVICE_NAME)


# --------------------------------------------------------------------- #
# One point in time per query / snapshot
# --------------------------------------------------------------------- #
class CountingStore(RecordStore):
    def __init__(self) -> None:
        super().__init__()
        self.view_calls = 0
        self._count_lock = threading.Lock()

    def view(self) -> StoreView:
        with self._count_lock:
            self.view_calls += 1
        return super().view()


def test_each_dns_query_uses_exactly_one_store_view():
    store = CountingStore()
    store.apply_batch("netA", _chain_records())
    store.apply_batch(
        "netB",
        _chain_records(instance=INST_B, host=HOST_B, ip=IP_B),
    )
    resolver = GatewayResolver(store, ["netA", "netB"])

    for qname, qtype, expected in [
        (SERVICE_NAME, "PTR", 8),
        (INST, "SRV", 3),
        (INST_B, "TXT", 1),
        (OLD_HOST, "A", 1),
        ("nobody.local", "A", 0),
        (SERVICE_NAME, "ANY", 8),
    ]:
        before = store.view_calls
        reply = resolver.resolve(DNSRecord.question(qname, qtype))
        assert store.view_calls - before == 1, (qname, qtype)
        assert len(reply.rr) == expected, (qname, qtype, reply.rr)

    store.view_calls = 0
    store.snapshot()
    assert store.view_calls == 1


def test_query_snapshot_spans_both_segments_at_one_instant(monkeypatch):
    """A mutation after the view is taken cannot leak into the enumeration.

    The enumeration is paused after the first segment lookup; a complete
    netB chain is announced in that window.  The reply must not contain
    netB, because the query's snapshot predates the announcement.
    """
    store = RecordStore()
    store.apply_batch("netA", _chain_records())
    resolver = GatewayResolver(store, ["netA", "netB"])

    entered = threading.Event()
    release = threading.Event()
    orig_ptr_instances = StoreView.ptr_instances
    state = {"paused": False}

    def paused_ptr_instances(self, segment, service=SERVICE_NAME):
        if not state["paused"]:
            state["paused"] = True
            entered.set()
            release.wait(5)
        return orig_ptr_instances(self, segment, service)

    monkeypatch.setattr(StoreView, "ptr_instances", paused_ptr_instances)

    replies: list[DNSRecord] = []

    def run_query() -> None:
        replies.append(resolver.resolve(DNSRecord.question(SERVICE_NAME, "PTR")))

    reader = threading.Thread(target=run_query, daemon=True)
    reader.start()
    assert entered.wait(2)

    # Announced while the query is mid-answer; must not enter this reply.
    store.apply_batch(
        "netB",
        _chain_records(instance=INST_B, host=HOST_B, ip=IP_B),
    )
    release.set()
    reader.join(2)

    assert len(replies[0].rr) == 4  # netA chain only
    assert {str(rr.rdata) for rr in replies[0].rr if QTYPE[rr.rtype] == "A"} == {
        OLD_IP
    }

    # A later query sees both, now that the snapshot is taken after netB.
    monkeypatch.setattr(StoreView, "ptr_instances", orig_ptr_instances)
    later = resolver.resolve(DNSRecord.question(SERVICE_NAME, "PTR"))
    assert len(later.rr) == 8


def test_ttls_are_measured_at_the_view_instant_per_chain():
    store = RecordStore()
    store.apply_batch("netA", _chain_records(ttl=30))
    store.apply_batch(
        "netB",
        _chain_records(instance=INST_B, host=HOST_B, ip=IP_B, ttl=90),
    )
    resolver = GatewayResolver(store, ["netA", "netB"])

    reply = resolver.resolve(DNSRecord.question(SERVICE_NAME, "PTR"))
    groups = _reply_types(reply)
    neta_a = {
        str(rr.rdata)
        for rr in groups["A"]
        if str(rr.rname).rstrip(".").lower() == OLD_HOST
    }
    netb_a = {
        str(rr.rdata)
        for rr in groups["A"]
        if str(rr.rname).rstrip(".").lower() == HOST_B
    }
    assert neta_a == {OLD_IP} and netb_a == {IP_B}

    old_ttls = {
        rr.ttl for rr in reply.rr
        if str(rr.rname).rstrip(".").lower() in (OLD_HOST, INST)
    }
    new_ttls = {
        rr.ttl for rr in reply.rr
        if str(rr.rname).rstrip(".").lower() in (HOST_B, INST_B)
    }
    assert len(old_ttls) == 1 and 29 <= old_ttls.pop() <= 30
    assert len(new_ttls) == 1 and 89 <= new_ttls.pop() <= 90


# --------------------------------------------------------------------- #
# Slow DNS work must not block announcement ingestion
# --------------------------------------------------------------------- #
class SlowResolver(GatewayResolver):
    """Resolver that pauses mid-answer, simulating slow build/encoding."""

    def __init__(self, store: RecordStore, segments: list[str]) -> None:
        super().__init__(store, segments)
        self.entered = threading.Event()
        self.release = threading.Event()

    def _answer_ptr(self, reply, view, qname):  # type: ignore[override]
        self.entered.set()
        self.release.wait(5)
        super()._answer_ptr(reply, view, qname)


def test_announcement_is_stored_while_a_dns_answer_is_in_flight():
    store = RecordStore()
    store.apply_batch("netA", _chain_records())

    listener = AnnouncerListener("netB", "127.0.0.1", 0, store)
    listener.start()
    resolver = SlowResolver(store, ["netA", "netB"])
    dns = DNSServer(resolver, port=0, address="127.0.0.1", tcp=False)
    dns.start_thread()
    dns_port = dns.server.socket.getsockname()[1]

    replies: list[DNSRecord] = []

    def run_query() -> None:
        packet = DNSRecord.question(SERVICE_NAME, "PTR")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(5)
        try:
            sock.sendto(packet.pack(), ("127.0.0.1", dns_port))
            raw, _ = sock.recvfrom(65535)
            replies.append(DNSRecord.parse(raw))
        finally:
            sock.close()

    reader = threading.Thread(target=run_query, daemon=True)
    reader.start()
    assert resolver.entered.wait(2), "resolver never started answering"

    # While the resolver is parked, a real UDP announcement must still be
    # accepted and committed: the store lock is not held during answer
    # building.
    listener.send_packet(_chain_dicts(instance=INST_B, host=HOST_B, ip=IP_B),
                         target_host="127.0.0.1")
    _wait_until(
        lambda: norm(INST_B) in store.view().ready_instances("netB"), timeout=2
    )

    resolver.release.set()
    reader.join(3)
    assert len(replies) == 1
    # The in-flight query kept its own pre-announcement snapshot.
    assert {
        str(rr.rdata) for rr in replies[0].rr if QTYPE[rr.rtype] == "A"
    } == {OLD_IP}

    dns.stop()
    listener.stop()
    store.stop()


def test_announcement_is_stored_while_dns_encoding_is_slow(monkeypatch):
    """Even while an answer is being encoded for the wire, ingest proceeds.

    ``DNSHandler`` calls ``reply.pack()`` after the resolver returns.  The
    store lock is already released by then, so a paused encoder must not
    stop a new announcement datagram from being committed.
    """
    store = RecordStore()
    store.apply_batch("netA", _chain_records())
    listener = AnnouncerListener("netB", "127.0.0.1", 0, store)
    listener.start()
    resolver = GatewayResolver(store, ["netA", "netB"])
    dns = DNSServer(resolver, port=0, address="127.0.0.1", tcp=False)
    dns.start_thread()
    dns_port = dns.server.socket.getsockname()[1]

    entered = threading.Event()
    release = threading.Event()
    orig_pack = DNSRecord.pack

    def slow_pack(self):
        # Only pause replies (qr=1); questions used by the announcer or by
        # the client still pack normally.
        if self.header.qr and not entered.is_set():
            entered.set()
            release.wait(5)
        return orig_pack(self)

    monkeypatch.setattr(DNSRecord, "pack", slow_pack)

    replies: list[DNSRecord] = []

    def run_query() -> None:
        packet = orig_pack(DNSRecord.question(SERVICE_NAME, "PTR"))
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(5)
        try:
            sock.sendto(packet, ("127.0.0.1", dns_port))
            raw, _ = sock.recvfrom(65535)
            replies.append(DNSRecord.parse(raw))
        finally:
            sock.close()

    reader = threading.Thread(target=run_query, daemon=True)
    reader.start()
    assert entered.wait(2), "resolver reply was never encoded"

    listener.send_packet(_chain_dicts(instance=INST_B, host=HOST_B, ip=IP_B),
                         target_host="127.0.0.1")
    _wait_until(
        lambda: norm(INST_B) in store.view().ready_instances("netB"), timeout=2
    )

    release.set()
    reader.join(3)
    assert len(replies) == 1
    assert {
        str(rr.rdata) for rr in replies[0].rr if QTYPE[rr.rtype] == "A"
    } == {OLD_IP}

    dns.stop()
    listener.stop()
    store.stop()


# --------------------------------------------------------------------- #
# Web path: real UDP announce + real UDP query through Flask
# --------------------------------------------------------------------- #
def test_web_announce_and_query_roundtrip_during_migration():
    from app.web import create_app

    store = RecordStore()
    listeners = {
        seg: AnnouncerListener(seg, "127.0.0.1", 0, store)
        for seg in ("netA", "netB")
    }
    for listener in listeners.values():
        listener.start()
    resolver = GatewayResolver(store, ["netA", "netB"])
    dns = DNSServer(resolver, port=0, address="127.0.0.1", tcp=False)
    dns.start_thread()
    dns_port = dns.server.socket.getsockname()[1]
    app = create_app(store, listeners, "127.0.0.1", dns_port)
    client = app.test_client()

    def announce(records: list[dict]) -> dict:
        resp = client.post("/api/announce", json={"segment": "netA", "records": records})
        assert resp.status_code == 200, resp.get_json()
        return resp.get_json()

    def query(qname: str, qtype: str) -> dict:
        resp = client.post("/api/query", json={"qname": qname, "qtype": qtype})
        assert resp.status_code == 200, resp.get_json()
        return resp.get_json()

    def state() -> dict:
        return client.get("/api/state").get_json()

    def records(instance=INST, host=OLD_HOST, ip=OLD_IP, ttl=120) -> list[dict]:
        return _chain_dicts(instance=instance, host=host, ip=ip, ttl=ttl)

    try:
        # Initial announcement: all four records in one UDP datagram.
        announce(records())
        _wait_until(lambda: len(query(SERVICE_NAME, "PTR")["answers"]) == 4)
        answer = query(SERVICE_NAME, "PTR")
        assert answer["rcode"] == "NOERROR"
        assert {a["rtype"] for a in answer["answers"]} == {"PTR", "SRV", "TXT", "A"}
        assert answer["raw_hex"]
        assert state()["store"]["segments"]["netA"]["instances"][norm(INST)]["complete"]

        # Let the old host's A vanish, keeping PTR/SRV/TXT: chain withdrawn.
        announce([{"rtype": "A", "name": OLD_HOST, "ttl": 1, "ip": OLD_IP}])
        _wait_until(lambda: query(OLD_HOST, "A")["answer_count"] == 0, timeout=4)
        assert query(SERVICE_NAME, "PTR")["answer_count"] == 0

        # The race packet: old host's A first, then SRV -> new host whose A
        # is absent.  One web request -> one UDP datagram -> one atomic commit.
        announce([
            {"rtype": "A", "name": OLD_HOST, "ttl": 120, "ip": OLD_IP},
            {"rtype": "SRV", "name": INST, "ttl": 120,
             "srv": {"priority": 0, "weight": 0, "port": 631, "target": NEW_HOST}},
        ])
        _wait_until(lambda: not state()["store"]["segments"]["netA"]
                    ["instances"][norm(INST)]["complete"])
        assert query(SERVICE_NAME, "PTR")["answer_count"] == 0
        assert query(OLD_HOST, "A")["answer_count"] == 0
        assert query(NEW_HOST, "A")["answer_count"] == 0

        # New A arrives in its own packet: the chain returns on the new host.
        announce([{"rtype": "A", "name": NEW_HOST, "ttl": 120, "ip": NEW_IP}])
        _wait_until(lambda: len(query(SERVICE_NAME, "PTR")["answers"]) == 4)
        answer = query(SERVICE_NAME, "PTR")
        a_answers = [a for a in answer["answers"] if a["rtype"] == "A"]
        assert len(a_answers) == 1
        assert a_answers[0]["name"].rstrip(".").lower() == NEW_HOST
        assert a_answers[0]["rdata"] == NEW_IP
        assert query(OLD_HOST, "A")["answer_count"] == 0
        assert query(NEW_HOST, "A")["answer_count"] == 1
    finally:
        dns.stop()
        for listener in listeners.values():
            listener.stop()
        store.stop()
