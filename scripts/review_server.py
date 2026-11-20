#!/usr/bin/env python3
"""Local JSON API for the texture review UI (``frontend/``); binds to localhost only.

    GET  /api/textures?category=&status=&search=&page=&size=
    GET  /api/image/<source|generated|candidate>?path=&seed=&max=
    POST /api/regenerate  {"path": ..., "seed": optional integer}   -> {"seed": n}
    POST /api/accept      {"path": ..., "seed": n}
    POST /api/discard     {"path": ..., "seed": n}

The Angular dev server proxies ``/api`` here (``frontend/proxy.conf.json``), so no CORS headers are needed.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from review_service import DEFAULT_PAGE_SIZE, ReviewService, UnknownTexture

MAX_BODY = 64 * 1024


class BadRequest(ValueError):
    """The request is malformed (missing or invalid field)."""


def _integer(value: object, name: str) -> int:
    try:
        number = int(str(value))
    except ValueError as error:
        raise BadRequest(f"{name} must be an integer") from error
    if number < 0:
        raise BadRequest(f"{name} must not be negative")
    return number


def make_handler(service: ReviewService) -> type[BaseHTTPRequestHandler]:
    """Request handler class bound to ``service``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - signature of the base class
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: object) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _handle(self, action) -> None:
            try:
                action()
            except (BrokenPipeError, ConnectionResetError):
                return  # the browser closed the tab or cancelled the request; nobody is left to answer
            except (UnknownTexture, FileNotFoundError) as error:
                self._json(404, {"error": f"Not found: {error}"})
            except ValueError as error:  # includes BadRequest
                self._json(400, {"error": str(error)})
            except Exception as error:  # noqa: BLE001 - a failed render must reach the UI, not kill the thread
                self._json(500, {"error": f"{type(error).__name__}: {error}"})

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            self._handle(self._get)

        def do_POST(self) -> None:  # noqa: N802
            self._handle(self._post)

        def _get(self) -> None:
            url = urlparse(self.path)
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            if url.path == "/api/textures":
                self._json(200, service.list_textures(
                    category=query.get("category") or None,
                    status=query.get("status") or None,
                    search=query.get("search") or None,
                    page=_integer(query.get("page", 1), "page"),
                    size=_integer(query.get("size", DEFAULT_PAGE_SIZE), "size"),
                ))
            elif url.path.startswith("/api/image/"):
                if "path" not in query:
                    raise BadRequest("path is required")
                seed = _integer(query["seed"], "seed") if "seed" in query else None
                max_side = _integer(query["max"], "max") if "max" in query else None
                png = service.image(url.path.rsplit("/", 1)[1], Path(query["path"]), seed, max_side)
                self._send(200, png, "image/png")
            else:
                self._json(404, {"error": "Not found"})

        def _post(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise BadRequest("body too large")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as error:
                raise BadRequest("body is not valid JSON") from error
            if not isinstance(body, dict) or not isinstance(body.get("path"), str):
                raise BadRequest("path is required")
            path = Path(body["path"])
            route = urlparse(self.path).path
            if route == "/api/regenerate":
                seed = _integer(body["seed"], "seed") if body.get("seed") is not None else None
                self._json(200, {"seed": service.regenerate(path, seed)})
            elif route in ("/api/accept", "/api/discard"):
                seed = _integer(body.get("seed"), "seed")
                (service.accept if route == "/api/accept" else service.discard)(path, seed)
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": "Not found"})

    return Handler


def create_server(service: ReviewService, host: str, port: int) -> ThreadingHTTPServer:
    """HTTP server for ``service``; ``port`` 0 picks a free one."""
    return ThreadingHTTPServer((host, port), make_handler(service))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("output/resourcepack_1024x_pbr"))
    parser.add_argument("--candidates-root", type=Path, default=Path("output/review_candidates"))
    parser.add_argument("--workflow", type=Path, default=Path("configs/qwen_image_2_1_edit.json"))
    parser.add_argument("--comfy-root", type=Path, default=Path("tools/ComfyUI"))
    parser.add_argument("--api-url", default="http://127.0.0.1:8189", help="ComfyUI address")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--resolution", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    from qwen21_renderer import Qwen21Renderer
    from qwen_comfy_renderer import LazyRenderer
    from resourcepack_layout import discover_textures

    args = parse_args()
    template = json.loads(args.workflow.read_text(encoding="utf-8"))
    renderer = LazyRenderer(Qwen21Renderer(args.api_url, args.comfy_root.resolve(), template))
    sources = discover_textures(args.source_root.resolve())
    service = ReviewService(
        sources, args.output_root.resolve(), args.candidates_root.resolve(), renderer, args.resolution
    )
    server = create_server(service, args.host, args.port)
    print(f"Review API on http://{args.host}:{args.port} ({len(service.catalog)} textures)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
