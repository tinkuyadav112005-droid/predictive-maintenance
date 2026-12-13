"""Minimal webhook target that prints every alert, for demos and testing."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BYTES = 64_000


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = min(int(self.headers.get("Content-Length", 0)), MAX_BYTES)
        try:
            print("WEBHOOK RECEIVED:", json.loads(self.rfile.read(length))["text"], flush=True)
            self.send_response(204)
        except (ValueError, KeyError, TypeError):
            self.send_response(400)
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 9000), Handler).serve_forever()
