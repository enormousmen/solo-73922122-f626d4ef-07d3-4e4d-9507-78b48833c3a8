"""Flask control panel for the IPP discovery gateway.

The page drives two simulated printers (one per segment).  Every button
sends real UDP datagrams to the segment's announcement socket or real
DNS queries to the gateway, so the displayed answers are genuine
on-the-wire replies, not in-process function calls.
"""

from __future__ import annotations

import socket

from dnslib import DNSRecord, QTYPE, RCODE
from flask import Flask, jsonify, render_template, request

from .announcer import AnnouncerListener
from .store import RecordStore

_ALLOWED_RTYPES = {"PTR", "SRV", "TXT", "A"}
_ALLOWED_QTYPES = {"PTR", "SRV", "TXT", "A", "AAAA", "ANY"}


def create_app(
    store: RecordStore,
    listeners: dict[str, AnnouncerListener],
    dns_host: str,
    dns_port: int,
) -> Flask:
    app = Flask(__name__)
    app.config["STORE"] = store
    app.config["LISTENERS"] = listeners
    app.config["DNS_HOST"] = dns_host
    app.config["DNS_PORT"] = dns_port

    def _listener(segment: str) -> AnnouncerListener:
        if segment not in listeners:
            raise KeyError(f"unknown segment {segment!r}")
        return listeners[segment]

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            segments=list(listeners),
            dns_host=dns_host,
            dns_port=dns_port,
        )

    @app.get("/api/state")
    def get_state():
        stats = {}
        for seg, listener in listeners.items():
            with listener.stats_lock:
                stats[seg] = {
                    "bind": f"{listener.host}:{listener.port}",
                    "packets_received": listener.packets_received,
                    "records_received": listener.records_received,
                    "parse_errors": listener.parse_errors,
                    "last_error": listener.last_error,
                }
        return jsonify({"store": store.snapshot(), "listeners": stats})

    @app.post("/api/announce")
    def announce():
        """Forward one announcement datagram to a segment socket."""
        payload = request.get_json(force=True, silent=False)
        segment = payload.get("segment")
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            return jsonify({"error": "records must be a non-empty list"}), 400
        try:
            listener = _listener(segment)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 400
        for rec in records:
            if rec.get("rtype", "").upper() not in _ALLOWED_RTYPES:
                return jsonify({"error": f"bad rtype in {rec!r}"}), 400
            rec["rtype"] = rec["rtype"].upper()
        try:
            size = listener.send_packet(records)
        except (ValueError, KeyError, TypeError) as exc:
            return jsonify({"error": f"malformed record: {exc}"}), 400
        return jsonify({"ok": True, "segment": segment, "bytes_sent": size})

    @app.post("/api/query")
    def query():
        """Send a real UDP DNS query and return the decoded reply."""
        payload = request.get_json(force=True, silent=False)
        qname = (payload.get("qname") or "").strip()
        qtype = (payload.get("qtype") or "").strip().upper()
        if not qname:
            return jsonify({"error": "qname required"}), 400
        if qtype not in _ALLOWED_QTYPES:
            return jsonify({"error": f"qtype must be one of {sorted(_ALLOWED_QTYPES)}"}), 400
        try:
            question = DNSRecord.question(qname, qtype)
            data = question.pack()
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(3)
            sock.sendto(data, (dns_host, dns_port))
            raw, _ = sock.recvfrom(65535)
            sock.close()
            reply = DNSRecord.parse(raw)
        except socket.timeout:
            return jsonify({"error": "query timed out"}), 504
        except Exception as exc:  # malformed qname etc.
            return jsonify({"error": str(exc)}), 400

        answers = []
        for rr in reply.rr:
            answers.append(_decode_answer(rr))
        return jsonify({
            "qname": qname,
            "qtype": qtype,
            "rcode": RCODE[reply.header.rcode],
            "id": reply.header.id,
            "answer_count": len(reply.rr),
            "answers": answers,
            "raw_hex": raw.hex(),
        })

    @app.post("/api/reset")
    def reset():
        store.clear()
        for listener in listeners.values():
            with listener.stats_lock:
                listener.packets_received = 0
                listener.records_received = 0
                listener.parse_errors = 0
                listener.last_error = None
        return jsonify({"ok": True})

    return app


def _decode_answer(rr) -> dict:
    rtype = QTYPE[rr.rtype]
    base = {
        "name": str(rr.rname),
        "rtype": rtype,
        "ttl": int(rr.ttl),
    }
    if rtype == "PTR":
        base["rdata"] = str(rr.rdata.label)
    elif rtype == "SRV":
        base["rdata"] = {
            "priority": int(rr.rdata.priority),
            "weight": int(rr.rdata.weight),
            "port": int(rr.rdata.port),
            "target": str(rr.rdata.target),
        }
    elif rtype == "TXT":
        base["rdata"] = [
            chunk.decode("utf-8", "replace") for chunk in rr.rdata.data
        ]
    elif rtype == "A":
        base["rdata"] = str(rr.rdata)
    else:
        base["rdata"] = str(rr.rdata)
    return base
