"""Serve the app on this computer, with the photo room when a model worker is set up.

    python -m roomlayout.app [--port 8010]
        [--worker "PYTHON workers/mapanything/run.py --model DIR"]

The worker command can also come from ``ROOMLAYOUT_PHOTO_WORKER``. It is run as
``<command> PHOTO_DIR OUT.npz`` (see workers/mapanything). Without one, the page works but
offers no photo room. Photos stay on this computer and are deleted after each run.

API: GET /api/ping; POST /api/photoroom {"width", "depth" (m), "photos": [{"side", "data"}]}
-> {"id"}; GET /api/photoroom/ID -> {"state", ...}; GET /api/photoroom/ID/mesh -> bytes
(``PhotoRoom.pack``; its layout is in the "done" status).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .photoroom import FACING, PhotoRoomError, align

STATIC = Path(__file__).parent / "static"
MAX_BODY = 60 << 20
MAX_PHOTOS = 20
WORKER_TIMEOUT_S = 1200


class Jobs:
    """Runs one reconstruction at a time and keeps only the latest result."""

    def __init__(self, worker: list[str] | None):
        self.worker = worker
        self.lock = threading.Lock()
        self.id: str | None = None
        self.status: dict[str, Any] = {}
        self.mesh = b""

    def start(self, body: dict[str, Any]) -> str:
        if not self.worker:
            raise PhotoRoomError("The photo room isn't set up on this computer.")
        width, depth = float(body["width"]), float(body["depth"])
        if not (0.5 <= width <= 15 and 0.5 <= depth <= 15):
            raise PhotoRoomError("Enter wall sizes between 0.5 and 15 m.")
        photos = body["photos"]
        if not 2 <= len(photos) <= MAX_PHOTOS:
            raise PhotoRoomError(f"Add between 2 and {MAX_PHOTOS} photos.")
        sides = [p.get("side") if p.get("side") in FACING else None for p in photos]
        if not any(sides):
            raise PhotoRoomError("Add a photo of the main wall.")
        images = [base64.b64decode(p["data"], validate=True) for p in photos]
        if not all(i.startswith(b"\xff\xd8") for i in images):
            raise PhotoRoomError("Photos must be JPEG.")
        with self.lock:
            if self.status.get("state") == "working":
                raise PhotoRoomError("Another photo room is still being built.")
            self.id, self.status, self.mesh = uuid.uuid4().hex, {"state": "working"}, b""
        threading.Thread(target=self._run, args=(images, sides, width, depth), daemon=True).start()
        return self.id

    def _run(self, images: list[bytes], sides: list, width: float, depth: float) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="photoroom_") as tmp:
                d = Path(tmp) / "photos"
                d.mkdir()
                for i, data in enumerate(images):
                    (d / f"{i:02d}.jpg").write_bytes(data)
                out = Path(tmp) / "out.npz"
                r = subprocess.run([*self.worker, str(d), str(out)], capture_output=True,
                                   text=True, timeout=WORKER_TIMEOUT_S)  # fmt: skip
                if r.returncode or not out.exists():
                    sys.stderr.write(r.stderr[-2000:] + "\n")
                    raise PhotoRoomError("The 3D model stopped with an error. See the server log.")
                with np.load(out, allow_pickle=False) as z:
                    room = align(z["pts"], z["mask"], z["img"], z["pose"], sides, width, depth)
            layout, self.mesh = room.pack()
            self.status = {"state": "done", "quality": room.quality, "missing": room.missing,
                           "wall": room.color("walls", width, depth),
                           "floor": room.color("floor", width, depth), **layout}  # fmt: skip
        except subprocess.TimeoutExpired:
            self.status = {"state": "failed", "error": "Building the 3D room took too long."}
        except PhotoRoomError as e:
            self.status = {"state": "failed", "error": str(e)}
        except Exception as e:  # a job thread must always end in a state the page can show
            sys.stderr.write(f"photo room failed: {e!r}\n")
            self.status = {"state": "failed", "error": "The 3D room could not be built."}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, jobs: Jobs, **kw: Any):
        self.jobs = jobs
        super().__init__(*args, directory=str(STATIC), **kw)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send(self, data: bytes, kind: str = "application/json", code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, value: Any, code: int = 200) -> None:
        self._send(json.dumps(value).encode(), code=code)

    def _local(self) -> bool:
        """Only this computer's own page may use the API (blocks other sites and DNS rebinding)."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {f"http://{h}" for h in hosts}
        )

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if not self.path.startswith("/api/"):
            return super().do_GET()
        if not self._local():
            return self._json({"error": "forbidden"}, 403)
        parts = self.path.strip("/").split("/")
        if parts == ["api", "ping"]:
            return self._json({"app": "will-it-fit", "photos": bool(self.jobs.worker)})
        if len(parts) >= 3 and parts[1] == "photoroom" and parts[2] == self.jobs.id:
            if len(parts) == 3:
                return self._json(self.jobs.status)
            if parts[3:] == ["mesh"] and self.jobs.mesh:
                return self._send(self.jobs.mesh, "application/octet-stream")
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if not self._local():
            return self._json({"error": "forbidden"}, 403)
        if self.path != "/api/photoroom":
            return self._json({"error": "not found"}, 404)
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            self.close_connection = True
            return self._json({"error": "The photos are too large."}, 413)
        try:
            self._json({"id": self.jobs.start(json.loads(self.rfile.read(size)))})
        except PhotoRoomError as e:
            self._json({"error": str(e)}, 400)
        except (KeyError, TypeError, ValueError, AttributeError, binascii.Error):
            self._json({"error": "bad request"}, 400)


def serve(port: int = 8010, worker: list[str] | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, jobs=Jobs(worker)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m roomlayout.app")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--worker", default=os.environ.get("ROOMLAYOUT_PHOTO_WORKER", ""),
                    help="command that turns PHOTO_DIR into OUT.npz")  # fmt: skip
    a = ap.parse_args(argv)
    httpd = serve(a.port, shlex.split(a.worker) or None)
    print(f"Will it fit: http://localhost:{a.port}/  photo room: {'on' if a.worker else 'off'}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
