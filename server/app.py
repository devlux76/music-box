"""music-box local server: serves the web app and runs YuE2 jobs.

Standard library only (the model backends bring their own packages).

    GET    /api/info                     backend, model, versions
    GET    /api/jobs                     every job the server still holds
    POST   /api/jobs                     start a song (JSON body, seed required)
    POST   /api/decode?seed=N            re-render audio from a latents .npy body
    GET    /api/jobs/<id>                status, stage, progress, file manifest
    GET    /api/jobs/<id>/files/<name>   one output file
    POST   /api/jobs/<id>/cancel         stop a queued or running job
    DELETE /api/jobs/<id>                remove the server's copy
    GET    /                             the web app
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlsplit, parse_qs

from .backends import load_backend
from .jobs import SEED_MAX, JobQueue, ValidationError, validate_request

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
MAX_UPLOAD = 256 * 1024 * 1024
MAX_JSON = 1024 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}
# The copy of the web app on GitHub Pages may call this server from the browser.
PAGES_ORIGIN = "https://devlux76.github.io"

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/manifest+json", ".webmanifest")


class Handler(BaseHTTPRequestHandler):
    server_version = "music-box/1"
    queue: JobQueue
    backend = None
    allowed_hosts: set = set()
    allowed_origins: set = set()

    # ── plumbing ───────────────────────────────────────────────────────────
    def log_message(self, fmt, *args):  # quieter console
        if os.environ.get("MUSICBOX_VERBOSE"):
            super().log_message(fmt, *args)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
        return name in self.allowed_hosts

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        host = self.headers.get("Host", "")
        if origin in (f"http://{host}", f"https://{host}"):
            return True
        return origin in self.allowed_origins

    def _cors(self):
        origin = self.headers.get("Origin")
        if origin and origin in self.allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _send(self, status: int, body: bytes, ctype: str, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self._cors()
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, data) -> None:
        self._send(status, json.dumps(data).encode(), "application/json", {"Cache-Control": "no-store"})

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _guard(self, write: bool) -> bool:
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
            return False
        if write and not self._origin_ok():
            self._error(HTTPStatus.FORBIDDEN, "requests from this page's origin are not allowed")
            return False
        return True

    def _read_body(self, limit: int) -> Optional[bytes]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return b""
        if length > limit:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body is too large")
            return None
        return self.rfile.read(length)

    # ── verbs ──────────────────────────────────────────────────────────────
    def do_OPTIONS(self):
        if not self._guard(write=True):
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        # Chrome asks before a public https page may reach a server on this machine.
        if self.headers.get("Access-Control-Request-Private-Network") == "true" and \
                self.headers.get("Origin") in self.allowed_origins:
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._guard(write=False):
            return
        path = urlsplit(self.path).path
        parts = [unquote(p) for p in path.split("/") if p]
        if parts[:1] == ["api"]:
            return self._api_get(parts[1:])
        return self._static(path)

    def do_POST(self):
        if not self._guard(write=True):
            return
        url = urlsplit(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        if parts == ["api", "jobs"]:
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
            raw = self._read_body(MAX_JSON)
            if raw is None:
                return
            try:
                request = validate_request(json.loads(raw or b"{}"))
                if request["type"] != "generate":
                    raise ValidationError("use /api/decode for decode jobs")
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))
            job = self.queue.submit(request)
            return self._json(HTTPStatus.ACCEPTED, job.to_dict())
        if parts == ["api", "decode"]:
            if not (self.headers.get("Content-Type") or "").startswith("application/octet-stream"):
                return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send the latents .npy as application/octet-stream")
            raw = self._read_body(MAX_UPLOAD)
            if raw is None:
                return
            if not raw.startswith(b"\x93NUMPY"):
                return self._error(HTTPStatus.BAD_REQUEST, "body is not a .npy file")
            try:
                seed = int(parse_qs(url.query).get("seed", ["0"])[0])
                request = validate_request({"type": "decode", "seed": seed})
            except ValueError as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))
            job = self.queue.submit(request, upload=raw)
            return self._json(HTTPStatus.ACCEPTED, job.to_dict())
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
            job = self.queue.cancel(parts[2])
            if job is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such job")
            return self._json(HTTPStatus.OK, job.to_dict())
        self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_DELETE(self):
        if not self._guard(write=True):
            return
        parts = [unquote(p) for p in urlsplit(self.path).path.split("/") if p]
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            if self.queue.get(parts[2]) is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such job")
            removed = self.queue.delete(parts[2])
            return self._json(HTTPStatus.OK if removed else HTTPStatus.ACCEPTED, {"deleted": removed})
        self._error(HTTPStatus.NOT_FOUND, "not found")

    # ── API reads ──────────────────────────────────────────────────────────
    def _api_get(self, parts):
        if parts == ["info"]:
            return self._json(HTTPStatus.OK, {**self.backend.info(), "seed_max": SEED_MAX, "app": "music-box",
                                              "api": 1})
        if parts == ["jobs"]:
            return self._json(HTTPStatus.OK, {"jobs": self.queue.list()})
        if len(parts) >= 2 and parts[0] == "jobs":
            job = self.queue.get(parts[1])
            if job is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such job")
            if len(parts) == 2:
                return self._json(HTTPStatus.OK, job.to_dict())
            if len(parts) >= 4 and parts[2] == "files":
                name = "/".join(parts[3:])
                known = {f["name"]: f for f in job.files}
                if name not in known:
                    return self._error(HTTPStatus.NOT_FOUND, "no such file")
                path = (job.out_dir / name).resolve()
                if job.out_dir.resolve() not in path.parents:
                    return self._error(HTTPStatus.FORBIDDEN, "bad path")
                return self._send(HTTPStatus.OK, path.read_bytes(), known[name]["mime"],
                                  {"Cache-Control": "no-store", "X-Content-SHA256": known[name]["sha256"]})
        self._error(HTTPStatus.NOT_FOUND, "not found")

    # ── static files ───────────────────────────────────────────────────────
    def _static(self, path: str):
        rel = unquote(path).lstrip("/") or "index.html"
        target = (WEB_DIR / rel).resolve()
        if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
            return self._error(HTTPStatus.FORBIDDEN, "bad path")
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file() or "tests" in target.relative_to(WEB_DIR.resolve()).parts:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), ctype, {"Cache-Control": "no-cache"})


def make_server(backend, data_dir: Path, host: str = "127.0.0.1", port: int = 8787,
                allow_origins=(PAGES_ORIGIN,), allow_hosts=()):
    queue = JobQueue(data_dir, backend)
    handler = type("BoundHandler", (Handler,), {
        "queue": queue,
        "backend": backend,
        "allowed_hosts": LOCAL_HOSTS | {h.lower() for h in allow_hosts} | ({host} if host not in ("0.0.0.0", "::") else set()),
        "allowed_origins": set(allow_origins),
    })
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    httpd.queue = queue
    return httpd


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="music-box", description="music-box local server")
    p.add_argument("--backend", default="mlx", choices=["mlx", "official", "mock"])
    p.add_argument("--model-dir", default=str(ROOT / "models" / "YuE2-3B-MLX"))
    p.add_argument("--variant", default="8bit", choices=["8bit", "4bit", "bf16"])
    p.add_argument("--official-model", default="m-a-p/YuE2-3B")
    p.add_argument("--vae", default=None, help="official backend: decoder repo, e.g. m-a-p/YuE2-Vae-legacy")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--allow-origin", action="append", default=[],
                   help="extra page origin allowed to call this server (the GitHub Pages copy is always allowed)")
    p.add_argument("--no-pages", action="store_true", help="refuse the GitHub Pages copy of the app")
    p.add_argument("--allow-host", action="append", default=[], help="extra Host header name to accept")
    p.add_argument("--open", action="store_true", help="open the app in the default browser")
    p.add_argument("--mock-delay", type=float, default=0.4)
    args = p.parse_args(argv)

    print(f"music-box: loading the {args.backend} backend…", flush=True)
    backend = load_backend(args.backend, model_dir=args.model_dir, variant=args.variant,
                           model_id=args.official_model, vae=args.vae, delay=args.mock_delay)
    origins = list(args.allow_origin) + ([] if args.no_pages else [PAGES_ORIGIN])
    httpd = make_server(backend, Path(args.data_dir), args.host, args.port, origins, args.allow_host)
    url = f"http://localhost:{httpd.server_address[1]}/"
    print(f"music-box is running at {url}  (Ctrl+C to stop)", flush=True)
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nmusic-box stopped.")
    finally:
        httpd.queue.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
