"""Process entry point: wires store, announcement sockets, DNS and web.

Ports are configurable through environment variables so the same image
works under Docker Compose and in the local self-tests (which bind port
0 to obtain ephemeral ports).
"""

from __future__ import annotations

import os
import signal
import threading
import time

from .announcer import AnnouncerListener
from .server import build_server
from .store import RecordStore
from .web import create_app

SEGMENTS = ["netA", "netB"]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_port(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def main() -> None:
    bind_host = _env("BIND_HOST", "0.0.0.0")
    web_port = _env_port("WEB_PORT", 8080)
    dns_port = _env_port("DNS_PORT", 5353)
    # Announcement sockets imitate the two LAN sources.
    ann_ports = {
        "netA": _env_port("ANN_PORT_NETA", 5354),
        "netB": _env_port("ANN_PORT_NETB", 5355),
    }

    store = RecordStore()
    listeners = {
        seg: AnnouncerListener(seg, bind_host, port, store)
        for seg, port in ann_ports.items()
    }
    for listener in listeners.values():
        listener.start()

    dns_server = build_server(store, SEGMENTS, bind_host, dns_port)
    dns_server.start_thread()

    app = create_app(store, listeners, bind_host, dns_port)

    stopping = threading.Event()

    def _shutdown(*_args) -> None:
        stopping.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    # Flask's built-in server is enough for this single-page control panel.
    server_thread = threading.Thread(
        target=app.run,
        kwargs={
            "host": bind_host,
            "port": web_port,
            "threaded": True,
            "use_reloader": False,
        },
        name="flask",
        daemon=True,
    )
    server_thread.start()

    print(
        "gateway ready: "
        f"web=:{web_port} dns=:{dns_port} "
        f"announce=:{listeners['netA'].port}(netA)/:{listeners['netB'].port}(netB)",
        flush=True,
    )

    try:
        while not stopping.is_set():
            time.sleep(0.5)
    finally:
        dns_server.stop()
        for listener in listeners.values():
            listener.stop()
        store.stop()


if __name__ == "__main__":
    main()
