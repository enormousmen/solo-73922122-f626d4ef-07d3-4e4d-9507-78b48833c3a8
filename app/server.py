"""Authoritative DNS-SD gateway answering discovery queries.

A single UDP port serves both segments.  Every answer is assembled only
from records whose whole chain (PTR + SRV + TXT + A) is present and
unexpired on *one* segment.  Two printers using the same instance name
therefore produce two parallel chains, and a half-finished chain (for
example while an SRV target change is in flight) is simply withheld.

One query is answered from exactly one :class:`~app.store.StoreView`: a
point-in-time snapshot taken before any answer records are built.  Thus an
announcement datagram that is committed while the query is being processed
is either fully visible or not visible at all - the enumerated instances,
the chains and the TTLs in a single reply all come from the same instant,
and an address migration cannot leak a stale address from the old host.

Every answer record gets the same TTL: the shortest remaining lifetime
of the records the answer depends on, at the view's timestamp, rounded
down to whole seconds.

The store lock is not held while RRs are built or encoded, so a slow
DNS encoding step never delays new announcements from being stored.
"""

from __future__ import annotations

from dnslib import A, DNSRecord, QTYPE, RCODE, RR, PTR, SRV, TXT
from dnslib.server import BaseResolver, DNSServer

from .store import SERVICE_NAME, RecordStore, StoreView, norm


def _ptr_rr(owner: str, target: str, ttl: int) -> RR:
    return RR(owner, QTYPE.PTR, ttl=ttl, rdata=PTR(target))


def _srv_rr(name: str, srv: dict, ttl: int) -> RR:
    return RR(
        name,
        QTYPE.SRV,
        ttl=ttl,
        rdata=SRV(srv["priority"], srv["weight"], srv["port"], srv["target"]),
    )


def _txt_rr(name: str, chunks: list[str], ttl: int) -> RR:
    return RR(name, QTYPE.TXT, ttl=ttl, rdata=TXT([str(c) for c in chunks]))


def _a_rr(host: str, ip: str, ttl: int) -> RR:
    return RR(host, QTYPE.A, ttl=ttl, rdata=A(ip))


class GatewayResolver(BaseResolver):
    def __init__(self, store: RecordStore, segments: list[str]) -> None:
        self.store = store
        self.segments = list(segments)

    def resolve(self, request: DNSRecord, handler=None) -> DNSRecord:
        reply = request.reply()
        try:
            question = request.q
        except IndexError:
            reply.header.rcode = RCODE.FORMERR
            return reply
        qname = norm(str(question.qname))
        qtype = QTYPE[question.qtype]

        # Single snapshot for the whole answer.  Everything below reads
        # only from ``view``; the store lock has already been released.
        view = self.store.view()

        if qtype == "PTR":
            self._answer_ptr(reply, view, qname)
        elif qtype == "SRV":
            self._answer_srv(reply, view, qname)
        elif qtype == "TXT":
            self._answer_txt(reply, view, qname)
        elif qtype == "A":
            self._answer_a(reply, view, qname)
        elif qtype == "ANY":
            # ANY returns every record type the name is known for, still
            # restricted to complete chains.
            self._answer_ptr(reply, view, qname)
            self._answer_srv(reply, view, qname)
            self._answer_txt(reply, view, qname)
            self._answer_a(reply, view, qname)
        else:
            # AAAA and everything unsupported: empty NOERROR for known
            # names, NXDOMAIN for names nobody ever announced.
            if not view.name_known(qname):
                reply.header.rcode = RCODE.NXDOMAIN
            return reply

        if not reply.rr:
            if not view.name_known(qname):
                reply.header.rcode = RCODE.NXDOMAIN
            # Known but incomplete -> NOERROR with an empty answer section.
        return reply

    # ------------------------------------------------------------------ #
    def _answer_ptr(self, reply: DNSRecord, view: StoreView, qname: str) -> None:
        if qname != norm(SERVICE_NAME):
            return
        seen: set[str] = set()
        for segment in self.segments:
            for ptr_rec in view.ptr_instances(segment):
                instance = norm(ptr_rec.rdata)
                chain = view.instance_chain(segment, instance)
                if chain is None:
                    continue  # incomplete or expired chain on this segment
                ttl = view.min_ttl(chain)
                key = f"{segment}/{instance}"
                if key in seen:
                    continue
                seen.add(key)
                reply.add_answer(_ptr_rr(SERVICE_NAME, instance, ttl))
                self._add_chain_additionals(reply, chain, ttl)

    def _answer_srv(self, reply: DNSRecord, view: StoreView, qname: str) -> None:
        for segment in self.segments:
            chain = view.instance_chain(segment, qname)
            if chain is None:
                continue
            ttl = view.min_ttl(chain)
            reply.add_answer(_srv_rr(qname, chain["srv"].rdata, ttl))
            # TXT/A accompany SRV so a client can resolve in one round trip.
            reply.add_answer(_txt_rr(qname, chain["txt"].rdata, ttl))
            reply.add_answer(
                _a_rr(chain["srv"].rdata["target"], chain["a"].rdata, ttl)
            )

    def _answer_txt(self, reply: DNSRecord, view: StoreView, qname: str) -> None:
        for segment in self.segments:
            chain = view.instance_chain(segment, qname)
            if chain is None:
                continue
            ttl = view.min_ttl(chain)
            reply.add_answer(_txt_rr(qname, chain["txt"].rdata, ttl))

    def _answer_a(self, reply: DNSRecord, view: StoreView, qname: str) -> None:
        seen_ips: set[str] = set()
        for segment in self.segments:
            for chain in view.ready_chains_for_host(segment, qname):
                ttl = view.min_ttl(chain)
                ip = chain["a"].rdata
                if ip in seen_ips:
                    continue
                seen_ips.add(ip)
                reply.add_answer(_a_rr(qname, ip, ttl))

    def _add_chain_additionals(
        self, reply: DNSRecord, chain: dict, ttl: int
    ) -> None:
        instance = chain["srv"].name
        reply.add_answer(_srv_rr(instance, chain["srv"].rdata, ttl))
        reply.add_answer(_txt_rr(instance, chain["txt"].rdata, ttl))
        reply.add_answer(
            _a_rr(chain["srv"].rdata["target"], chain["a"].rdata, ttl)
        )


def build_server(
    store: RecordStore,
    segments: list[str],
    host: str,
    port: int,
) -> DNSServer:
    resolver = GatewayResolver(store, segments)
    return DNSServer(resolver, port=port, address=host, tcp=False)
