"""End-to-end self-tests over real UDP sockets (ephemeral ports).

Run with:  python -m pytest -q
The suite never touches well-known ports; every socket binds port 0.
"""

from __future__ import annotations

import socket
import time

import pytest
from dnslib import DNSRecord, QTYPE, RCODE

from app.announcer import AnnouncerListener
from app.server import build_server
from app.store import SERVICE_NAME, RecordStore

SERVICE = SERVICE_NAME
INST_A = "Floor3-IPP._ipp._tcp.local"
INST_B = "Floor3-IPP._ipp._tcp.local"  # deliberately identical name
HOST_A = "printer-neta.local"
HOST_A2 = "printer2-neta.local"
HOST_B = "printer-netb.local"
IP_A = "10.10.1.21"
IP_A2 = "10.10.1.77"
IP_B = "10.10.2.21"
TXT_A = ["txtvers=1", "ty=Floor 3 IPP"]
TXT_B = ["txtvers=1", "ty=Floor 3 IPP mirror"]


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached before timeout")


@pytest.fixture()
def gateway():
    store = RecordStore()
    listeners = {
        seg: AnnouncerListener(seg, "127.0.0.1", 0, store)
        for seg in ("netA", "netB")
    }
    for listener in listeners.values():
        listener.start()
    dns = build_server(store, ["netA", "netB"], "127.0.0.1", 0)
    dns.start_thread()
    _wait_until(lambda: dns.server.socket.fileno() != -1)
    dns_port = dns.server.socket.getsockname()[1]

    def query(qname: str, qtype: str) -> DNSRecord:
        packet = DNSRecord.question(qname, qtype)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(3)
        sock.sendto(packet.pack(), ("127.0.0.1", dns_port))
        raw, _ = sock.recvfrom(65535)
        sock.close()
        return DNSRecord.parse(raw)

    def announce(segment: str, records: list[dict]) -> None:
        listeners[segment].send_packet(records, target_host="127.0.0.1")

    yield {
        "store": store,
        "listeners": listeners,
        "query": query,
        "announce": announce,
        "ports": {seg: listeners[seg].port for seg in listeners},
    }

    dns.stop()
    for listener in listeners.values():
        listener.stop()
    store.stop()


def _ptr(ttl=120, instance=INST_A):
    return {"rtype": "PTR", "name": SERVICE, "ttl": ttl, "target": instance}


def _srv(ttl=120, instance=INST_A, host=HOST_A, port=631):
    return {
        "rtype": "SRV", "name": instance, "ttl": ttl,
        "srv": {"priority": 0, "weight": 0, "port": port, "target": host},
    }


def _txt(ttl=120, instance=INST_A, chunks=TXT_A):
    return {"rtype": "TXT", "name": instance, "ttl": ttl, "txt": chunks}


def _a(ttl=120, host=HOST_A, ip=IP_A):
    return {"rtype": "A", "name": host, "ttl": ttl, "ip": ip}


def _types(reply: DNSRecord) -> dict[str, list]:
    out: dict[str, list] = {}
    for rr in reply.rr:
        out.setdefault(QTYPE[rr.rtype], []).append(rr)
    return out


def _wait_answer(gateway, qname, qtype, min_count=1):
    def check():
        reply = gateway["query"](qname, qtype)
        return reply if len(reply.rr) >= min_count else None
    result = [None]

    def pred():
        result[0] = check()
        return result[0] is not None

    _wait_until(pred)
    return result[0]


# --------------------------------------------------------------------- #
def test_records_arrive_in_separate_packets_any_order(gateway):
    """PTR/SRV/TXT/A in four single-record datagrams; no answer until all."""
    q = gateway["query"]
    # The store starts empty, so a name nobody announced is NXDOMAIN.
    reply = q(SERVICE, "PTR")
    assert RCODE[reply.header.rcode] == "NXDOMAIN"
    assert not reply.rr

    # Each record arrives on its own, in a scrambled order.
    gateway["announce"]("netA", [_a()])
    gateway["announce"]("netA", [_txt()])
    reply = q(SERVICE, "PTR")
    # PTR/SRV still missing -> withheld (empty answer; rcode is not
    # asserted because the service owner name itself is not yet known).
    assert not reply.rr

    gateway["announce"]("netA", [_srv()])
    gateway["announce"]("netA", [_ptr()])

    reply = _wait_answer(gateway, SERVICE, "PTR")
    groups = _types(reply)
    assert set(groups) == {"PTR", "SRV", "TXT", "A"}
    # Names are normalised to lower case inside the gateway.
    assert str(groups["PTR"][0].rdata.label).rstrip(".") == INST_A.lower()
    assert str(groups["SRV"][0].rdata.target).rstrip(".") == HOST_A
    assert groups["SRV"][0].rdata.port == 631
    assert str(groups["A"][0].rdata) == IP_A
    assert [b.decode() for b in groups["TXT"][0].rdata.data] == TXT_A


def test_two_same_named_printers_coexist(gateway):
    """Identical instance names on two segments both show up."""
    gateway["announce"]("netA", [_ptr(), _srv(), _txt(), _a()])
    gateway["announce"]("netB", [
        _ptr(instance=INST_B),
        _srv(instance=INST_B, host=HOST_B),
        _txt(instance=INST_B, chunks=TXT_B),
        _a(host=HOST_B, ip=IP_B),
    ])

    reply = _wait_answer(gateway, SERVICE, "PTR", min_count=8)
    groups = _types(reply)
    # Two identical PTR targets (one per segment), two SRV/TXT/A chains.
    assert len(groups["PTR"]) == 2
    assert all(
        str(rr.rdata.label).rstrip(".") == INST_A.lower()
        for rr in groups["PTR"]
    )
    assert len(groups["SRV"]) == 2
    assert len(groups["TXT"]) == 2
    assert len(groups["A"]) == 2
    ips = {str(rr.rdata) for rr in groups["A"]}
    assert ips == {IP_A, IP_B}

    # Direct SRV query for the shared name returns both chains.
    reply = gateway["query"](INST_A, "SRV")
    groups = _types(reply)
    assert len(groups["SRV"]) == 2
    assert len(groups["A"]) == 2

    # Direct TXT query likewise.
    reply = gateway["query"](INST_A, "TXT")
    assert len(_types(reply)["TXT"]) == 2

    # Direct host query only resolves the host with a complete chain.
    reply = gateway["query"](HOST_A, "A")
    assert len(reply.rr) == 1 and str(reply.rr[0].rdata) == IP_A
    reply = gateway["query"](HOST_B, "A")
    assert len(reply.rr) == 1 and str(reply.rr[0].rdata) == IP_B


def test_segment_isolation_half_chain_is_withheld(gateway):
    """Records from netB must never complete a netA chain."""
    gateway["announce"]("netA", [_ptr(), _srv()])
    gateway["announce"]("netB", [
        _txt(),  # same instance name, but different segment
        _a(),
    ])
    reply = gateway["query"](SERVICE, "PTR")
    assert not reply.rr
    assert RCODE[reply.header.rcode] == "NOERROR"  # names are known

    # Completing netA properly makes it appear; netB stays hidden.
    gateway["announce"]("netA", [_txt(), _a()])
    reply = _wait_answer(gateway, SERVICE, "PTR")
    groups = _types(reply)
    assert len(groups["PTR"]) == 1
    assert str(groups["A"][0].rdata) == IP_A
    # netB still has no SRV/PTR chain -> its host must not resolve.
    reply = gateway["query"](HOST_A, "A")
    assert len(reply.rr) == 1


def test_ttl_caps_at_minimum_remaining_lifetime(gateway):
    """Answer TTL is the floor of every dependency record's remaining TTL."""
    gateway["announce"]("netA", [_ptr(ttl=120)])
    gateway["announce"]("netA", [_srv(ttl=60)])
    gateway["announce"]("netA", [_txt(ttl=90)])
    gateway["announce"]("netA", [_a(ttl=30)])  # shortest

    reply = _wait_answer(gateway, SERVICE, "PTR")
    # All RRs share the floored minimum remaining TTL (a second or two may
    # have elapsed since announcement, so accept 29..30).
    ttl_values = {rr.ttl for rr in reply.rr}
    assert len(ttl_values) == 1
    assert 29 <= ttl_values.pop() <= 30

    reply = gateway["query"](INST_A, "SRV")
    ttl_values = {rr.ttl for rr in reply.rr}
    assert len(ttl_values) == 1 and ttl_values.pop() <= 30

    reply = gateway["query"](HOST_A, "A")
    assert reply.rr[0].ttl <= 30


def test_expiry_withdraws_the_chain(gateway):
    """A short-TTL record expiring removes the whole chain from answers."""
    gateway["announce"]("netA", [_ptr(ttl=120), _srv(ttl=120), _txt(ttl=120)])
    gateway["announce"]("netA", [_a(ttl=2)])
    reply = _wait_answer(gateway, SERVICE, "PTR")
    assert reply.rr

    # After the A record expires the chain is broken; the instance vanishes.
    _wait_until(
        lambda: not gateway["query"](SERVICE, "PTR").rr, timeout=4
    )
    reply = gateway["query"](INST_A, "SRV")
    assert not reply.rr
    assert RCODE[reply.header.rcode] == "NOERROR"  # instance name still known
    reply = gateway["query"](HOST_A, "A")
    assert not reply.rr

    # Re-announcing the A record restores service immediately.
    gateway["announce"]("netA", [_a(ttl=120)])
    reply = _wait_answer(gateway, SERVICE, "PTR")
    assert reply.rr


def test_srv_target_switch_withdraws_then_restores(gateway):
    """New SRV target without its A record: instance pulled, then restored."""
    gateway["announce"]("netA", [_ptr(), _srv(), _txt(), _a()])
    # A stable second segment keeps answering throughout.
    gateway["announce"]("netB", [
        _ptr(instance=INST_B),
        _srv(instance=INST_B, host=HOST_B),
        _txt(instance=INST_B, chunks=TXT_B),
        _a(host=HOST_B, ip=IP_B),
    ])
    reply = _wait_answer(gateway, SERVICE, "PTR", min_count=8)
    assert len(_types(reply)["A"]) == 2

    # Printer migrates: SRV repointed, new host's A not yet announced.
    gateway["announce"]("netA", [_srv(host=HOST_A2)])

    _wait_until(lambda: len(gateway["query"](SERVICE, "PTR").rr) == 4)
    reply = gateway["query"](SERVICE, "PTR")
    groups = _types(reply)
    # netB chain remains fully visible...
    assert len(groups["PTR"]) == 1
    assert str(groups["A"][0].rdata) == IP_B
    # ...netA instance is gone: the shared-name SRV query only returns
    # netB's chain now (netA's is incomplete).
    srv_reply = _types(gateway["query"](INST_A, "SRV"))
    assert len(srv_reply["SRV"]) == 1
    assert str(srv_reply["SRV"][0].rdata.target).rstrip(".") == HOST_B
    assert gateway["query"](HOST_A, "A").rr == []
    assert gateway["query"](HOST_A2, "A").rr == []

    # New address arrives: netA chain comes back pointing at the new host.
    gateway["announce"]("netA", [_a(host=HOST_A2, ip=IP_A2)])
    reply = _wait_answer(gateway, SERVICE, "PTR", min_count=8)
    groups = _types(reply)
    ips = {str(rr.rdata) for rr in groups["A"]}
    assert ips == {IP_A2, IP_B}
    targets = {str(rr.rdata.target).rstrip(".") for rr in groups["SRV"]}
    assert targets == {HOST_A2, HOST_B}
    # Old host is no longer referenced by any complete chain.
    assert gateway["query"](HOST_A, "A").rr == []


def test_unknown_name_nxdomain_and_aaaa(gateway):
    gateway["announce"]("netA", [_ptr(), _srv(), _txt(), _a()])
    _wait_answer(gateway, SERVICE, "PTR")

    reply = gateway["query"]("nobody.local", "A")
    assert RCODE[reply.header.rcode] == "NXDOMAIN"

    # Known name, unsupported type -> empty NOERROR.
    reply = gateway["query"](HOST_A, "AAAA")
    assert RCODE[reply.header.rcode] == "NOERROR"
    assert not reply.rr


def test_any_query_and_txt_direct_query(gateway):
    """ANY on the service enumerates; TXT direct query follows chain rule."""
    gateway["announce"]("netA", [_ptr(), _srv(), _txt(), _a()])
    _wait_answer(gateway, SERVICE, "PTR")

    reply = gateway["query"](SERVICE, "ANY")
    groups = _types(reply)
    assert set(groups) == {"PTR", "SRV", "TXT", "A"}

    reply = gateway["query"](INST_A, "TXT")
    groups = _types(reply)
    assert len(groups["TXT"]) == 1
    assert [b.decode() for b in groups["TXT"][0].rdata.data] == TXT_A

    # Incomplete chain is withheld even for TXT direct queries.
    gateway["announce"]("netA", [_srv(host="missing.local")])
    _wait_until(lambda: not gateway["query"](INST_A, "TXT").rr)
    assert not gateway["query"](INST_A, "TXT").rr
