#!/usr/bin/env python3
"""Zero-dependency stdlib localhost bridge for YardCat-1-Flash on Google Colab (or any remote server).

Exposes your remote Colab HTTPS endpoint (e.g. https://xxxx.trycloudflare.com)
locally at http://127.0.0.1:11437/v1 with full SSE streaming support and zero pip dependencies,
so any AI coding harness that expects a localhost OpenAI-compatible URL works out of the box.

Usage:
    python deploy/localhost_bridge.py --upstream https://xxxx.trycloudflare.com --api-key yc-live-...
"""

from __future__ import annotations

import argparse
import http.client
import ssl
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_PARSED: urllib.parse.ParseResult
DEFAULT_API_KEY = ""
SSL_CTX = ssl.create_default_context()


class BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[Bridge] {self.address_string()} - {fmt % args}", flush=True)

    def _proxy(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else None

        scheme = UPSTREAM_PARSED.scheme or "https"
        host = UPSTREAM_PARSED.hostname
        port = UPSTREAM_PARSED.port or (443 if scheme == "https" else 80)
        base_path = UPSTREAM_PARSED.path.rstrip("/")
        target_path = base_path + self.path

        out_headers: dict[str, str] = {"Host": UPSTREAM_PARSED.netloc, "User-Agent": "YardCat-LocalBridge/1.0"}
        has_auth = False
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "connection", "transfer-encoding", "accept-encoding"):
                continue
            if kl == "authorization":
                has_auth = True
            out_headers[k] = v
        if DEFAULT_API_KEY and not has_auth:
            out_headers["Authorization"] = f"Bearer {DEFAULT_API_KEY}"

        conn = (
            http.client.HTTPSConnection(host, port, timeout=600, context=SSL_CTX)
            if scheme == "https"
            else http.client.HTTPConnection(host, port, timeout=600)
        )
        try:
            conn.request(self.command, target_path, body=body, headers=out_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("transfer-encoding", "connection", "keep-alive"):
                    continue
                if is_sse and kl == "content-length":
                    continue
                self.send_header(k, v)
            if is_sse:
                self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            while True:
                chunk = resp.read(1024 if is_sse else 16384)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except Exception as e:
            msg = f'{{"error": "bridge_error", "detail": "{e}"}}'.encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)
        finally:
            conn.close()

    do_GET = _proxy
    do_POST = _proxy
    do_PUT = _proxy
    do_DELETE = _proxy
    do_OPTIONS = _proxy


def main() -> None:
    global UPSTREAM_PARSED, DEFAULT_API_KEY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True, help="Colab tunnel base URL, e.g. https://xxxx.trycloudflare.com")
    p.add_argument("--api-key", default="", help="Optional default Bearer API key to inject if client omits it")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11437)
    args = p.parse_args()
    UPSTREAM_PARSED = urllib.parse.urlparse(args.upstream.rstrip("/"))
    DEFAULT_API_KEY = args.api_key
    print(f"[YardCat Localhost Bridge] http://{args.host}:{args.port}/v1  --->  {args.upstream.rstrip('/')}/v1", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), BridgeHandler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
