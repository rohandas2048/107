"""Minimal stdlib HTTP server for the make24 web interface.

No external dependencies — just the standard library. Serves the static frontend and
a small JSON API that wraps the make24 library (verify, solve, generate, hard mode).

Run from the repo root::

    python3 web/server.py            # serves on http://localhost:8000
    python3 web/server.py --port 9000

Free up port 8000 if it's already in use::

    lsof -ti :8000 | xargs kill -9
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Make the make24 package importable when run from anywhere.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from make24 import generator, hard_mode, solver, verifier, visualize  # noqa: E402

_WEB_DIR = Path(__file__).resolve().parent
_INDEX = _WEB_DIR / "index.html"


class Handler(BaseHTTPRequestHandler):
    """Routes static file requests and JSON API calls."""

    server_version = "make24/0.1"

    # ---- helpers ---------------------------------------------------------

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def log_message(self, fmt: str, *args) -> None:  # quieter logging
        sys.stderr.write(f"[make24] {self.address_string()} - {fmt % args}\n")

    # ---- routing ---------------------------------------------------------

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            if not _INDEX.exists():
                self._send_html(500, b"index.html not found")
                return
            self._send_html(200, _INDEX.read_bytes())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        routes = {
            "/api/verify": self._api_verify,
            "/api/solve": self._api_solve,
            "/api/generate": self._api_generate,
            "/api/hard": self._api_hard,
            "/api/visualize": self._api_visualize,
        }
        handler = routes.get(self.path)
        if handler is None:
            self._send_json(404, {"error": "not found"})
            return
        try:
            data = self._read_json()
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid JSON body"})
            return
        try:
            handler(data)
        except (ValueError, RuntimeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # last-resort guard so the server stays up
            self._send_json(500, {"error": f"server error: {exc}"})

    # ---- API endpoints ---------------------------------------------------

    def _api_verify(self, data: dict) -> None:
        expr = str(data.get("expr", ""))
        numbers = [int(x) for x in data.get("numbers", [])]
        target = int(data.get("target", 24))
        result = verifier.verify(expr, numbers, target)
        self._send_json(
            200,
            {
                "valid": result.valid,
                "value": str(result.value) if result.value is not None else None,
                "error": result.error,
            },
        )

    def _api_solve(self, data: dict) -> None:
        numbers = [int(x) for x in data.get("numbers", [])]
        target = int(data.get("target", 24))
        solutions = solver.solve(numbers, target)
        self._send_json(200, {"numbers": numbers, "target": target, "solutions": solutions})

    def _api_generate(self, data: dict) -> None:
        n = int(data.get("n", 4))
        lo = int(data.get("lo", 1))
        hi = int(data.get("hi", 13))
        target_range = data.get("target_range")
        if target_range:
            t_lo, t_hi = int(target_range[0]), int(target_range[1])
        else:
            t_lo = t_hi = int(data.get("target", 24))
        numbers, target, solutions = generator.generate(
            n=n, target_lo=t_lo, target_hi=t_hi, lo=lo, hi=hi
        )
        self._send_json(200, {"numbers": numbers, "target": target, "solutions": solutions})

    def _api_visualize(self, data: dict) -> None:
        numbers = [int(x) for x in data.get("numbers", [])]
        target = int(data.get("target", 24))
        if not 1 <= len(numbers) <= 8:
            raise ValueError("visualize supports 1–8 numbers (intended for 7–8)")
        panels = data.get("panels")
        trace = visualize.build_trace(
            numbers, target, panels=int(panels) if panels else None
        )
        self._send_json(200, trace)

    def _api_hard(self, data: dict) -> None:
        sets = int(data.get("sets", 50))
        n = int(data.get("n", 6))
        lo = int(data.get("lo", 1))
        hi = int(data.get("hi", 13))
        target_range = data.get("target_range")
        if target_range:
            t_lo, t_hi = int(target_range[0]), int(target_range[1])
            result = hard_mode.find_hardest_multi_target(
                n_instances=sets, n=n, target_lo=t_lo, target_hi=t_hi, lo=lo, hi=hi
            )
        else:
            target = int(data.get("target", 24))
            result = hard_mode.find_hardest(
                n_instances=sets, n=n, target=target, lo=lo, hi=hi
            )
        self._send_json(
            200,
            {
                "numbers": result.numbers,
                "target": result.target,
                "solutions": result.solutions,
                "score": result.score,
                "n_states": result.n_states,
                "n_solvable": result.n_solvable,
            },
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="make24 web server")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"make24 web interface running at {url}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
