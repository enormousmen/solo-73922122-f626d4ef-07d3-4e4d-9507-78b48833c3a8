"""Two UDP sockets that pretend to be the announcement sources of two LANs.

Each :class:`AnnouncerListener` owns one UDP socket.  A real deployment
would feed it multicast mDNS traffic; here printers are simulated by the
web page, which sends ordinary unicast DNS-style datagrams whose answer
section carries one or more PTR/SRV/TXT/A records.  Every record in a
datagram is stored independently, so the four records of one printer can
arrive in four separate packets, in any order.
"""

from __future__ import annotations

import socket
import threading
import time

from dnslib import A, DNSRecord, QTYPE, RR, PTR, SRV, TXT
from dnslib.buffer import BufferError
from dnslib.dns import DNSError

from .store import A as A_T
from .store import PTR as PTR_T
from .store import SRV as SRV_T
from .store import TXT as TXT_T
from .store import RecordStore, norm


def _decode_rr(rr: RR) -> tuple[str, str, object]:
    """Turn a dnslib RR into ``(rtype, owner-name, rdata-payload)``."""
    rtype = QTYPE[rr.rtype]
    name = str(rr.rname)
    if rtype == PTR_T:
        return rtype, name, str(rr.rdata.label)
    if rtype == SRV_T:
        return rtype, name, {
            "priority": int(rr.rdata.priority),
            "weight": int(rr.rdata.weight),
            "port": int(rr.rdata.port),
            "target": str(rr.rdata.target),
        }
    if rtype == TXT_T:
        # Character-strings are length-prefixed bytes; decode leniently so
        # the web UI can display them, re-encoded when answers are built.
        return rtype, name, [
            chunk.decode("utf-8", "replace") for chunk in rr.rdata.data
        ]
    if rtype == A_T:
        return rtype, name, str(rr.rdata)
    raise ValueError(f"unsupported record type {rtype}")


class AnnouncerListener:
    """UDP socket bound for one network segment, feeding the record store."""

    def __init__(
        self,
        segment: str,
        host: str,
        port: int,
        store: RecordStore,
        *,
        recv_size: int = 65535,
    ) -> None:
        self.segment = segment
        self.host = host
        self.requested_port = port
        self.store = store
        self._recv_size = recv_size
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.settimeout(0.5)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._serve, name=f"announcer-{segment}", daemon=True
        )
        self.stats_lock = threading.Lock()
        self.packets_received = 0
        self.records_received = 0
        self.parse_errors = 0
        self.last_error: str | None = None

    @property
    def port(self) -> int:
        return self._sock.getsockname()[1]

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                data, _addr = self._sock.recvfrom(self._recv_size)
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle(data)

    def _handle(self, data: bytes) -> None:
        with self.stats_lock:
            self.packets_received += 1
        try:
            message = DNSRecord.parse(data)
        except (DNSError, BufferError, ValueError) as exc:
            with self.stats_lock:
                self.parse_errors += 1
                self.last_error = f"unparseable datagram: {exc}"
            return
        if not message.rr:
            with self.stats_lock:
                self.parse_errors += 1
                self.last_error = "datagram without answer records"
            return

        # Decode the whole datagram first, then commit all of its records
        # in one atomic batch.  A query answered between two records of the
        # same packet must not see a half-applied announcement (e.g. the
        # refreshed A of the old host next to an SRV still pointing at it).
        now = time.monotonic()
        batch: list[tuple[str, str, object, int]] = []
        errors: list[str] = []
        for rr in message.rr:
            try:
                rtype, name, rdata = _decode_rr(rr)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            batch.append((rtype, name, rdata, int(rr.ttl)))
        if batch:
            try:
                stored = self.store.apply_batch(self.segment, batch, now=now)
            except ValueError as exc:  # pragma: no cover - decode guards this
                errors.append(str(exc))
                stored = 0
        else:
            stored = 0
        with self.stats_lock:
            self.records_received += stored
            if errors:
                self.parse_errors += len(errors)
                self.last_error = errors[-1]

    # ------------------------------------------------------------------ #
    # Helpers used both by tests and by the web "send announcement" path.
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_packet(records: list[dict]) -> bytes:
        """Serialize web-API record descriptors into one DNS datagram."""
        message = DNSRecord()
        for rec in records:
            rtype = rec["rtype"].upper()
            ttl = int(rec["ttl"])
            name = rec["name"]
            if rtype == PTR_T:
                rr = RR(name, QTYPE.PTR, ttl=ttl, rdata=PTR(rec["target"]))
            elif rtype == SRV_T:
                srv = rec["srv"]
                rr = RR(
                    name,
                    QTYPE.SRV,
                    ttl=ttl,
                    rdata=SRV(
                        int(srv["priority"]),
                        int(srv["weight"]),
                        int(srv["port"]),
                        srv["target"],
                    ),
                )
            elif rtype == TXT_T:
                rr = RR(name, QTYPE.TXT, ttl=ttl, rdata=TXT(list(rec["txt"])))
            elif rtype == A_T:
                rr = RR(name, QTYPE.A, ttl=ttl, rdata=A(rec["ip"]))
            else:
                raise ValueError(f"unsupported record type {rtype}")
            message.add_answer(rr)
        return message.pack()

    def send_packet(self, records: list[dict], target_host: str | None = None) -> int:
        """Send one datagram to this segment's announcement socket."""
        packet = self.build_packet(records)
        host = target_host or self.host
        self._sock.sendto(packet, (host, self.port))
        return len(packet)
