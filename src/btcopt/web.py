"""The live page, on this computer only."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from threading import Thread


def serve(run, port: int) -> ThreadingHTTPServer:
    page = files("btcopt").joinpath("page.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            report = run.folder / "report.html"
            if self.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif self.path == "/data":
                self._send(run.latest.encode(), "application/json")
            elif self.path == "/report" and report.exists():
                self._send(report.read_bytes(), "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def _send(self, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a) -> None:
            pass

    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    Thread(target=s.serve_forever, daemon=True).start()
    return s
