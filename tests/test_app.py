"""roomlayout.app: photo-room alignment on a synthetic room, and the local server."""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from roomlayout.app.__main__ import STATIC, serve
from roomlayout.app.photoroom import FACING, PhotoRoomError, align

W, D, H = 3.6, 4.4, 2.5
COLOR = {"left": 0.1, "right": 0.3, "main": 0.5, "opposite": 0.7, "floor": 0.9, "ceil": 0.95}


def shoot(side: str, cam=(W / 2, 1.5, D / 2), stretch=(1.0, 1.0, 1.0)):
    """Ray-cast one 90 degree photo of an empty box room; colour encodes the surface."""
    f = FACING[side]
    down = np.array([0.0, -1.0, 0.0])
    f = f + 0.25 * down  # tilted a little to the floor
    f = f / np.linalg.norm(f)
    x = np.cross(down, f) / np.linalg.norm(np.cross(down, f))
    R = np.stack([x, np.cross(f, x), f], axis=1)
    v, u = np.mgrid[-1:1:90j, -1.1:1.1:120j]
    d = np.stack([u, v, np.ones_like(u)], -1) @ R.T
    cam = np.array(cam)
    size = np.array([W, H, D])
    with np.errstate(divide="ignore"):
        t = np.where(d > 0, (size - cam) / d, np.where(d < 0, -cam / d, np.inf))
    ax = t.argmin(-1)
    p = cam + d * t.min(-1)[..., None]
    pos = np.take_along_axis(d, ax[..., None], -1)[..., 0] > 0
    name = np.array([["left", "floor", "main"], ["right", "ceil", "opposite"]])
    col = np.vectorize(COLOR.get)(name[pos.astype(int), ax])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cam * stretch
    return p * stretch, np.repeat(col[..., None], 3, -1), T


def model_output(sides, stretch=(1.0, 1.0, 1.0), noise=0.004):
    """The photos in an arbitrary world frame and scale, as a model returns them."""
    rng = np.random.default_rng(0)
    pts, col, T = (
        np.stack(c) for c in zip(*(shoot(s, stretch=stretch) for s in sides), strict=True)
    )
    a, b = 0.7, 2.1
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    G, s, t = Rz @ Rx, 1.12, np.array([3.0, -1.0, 2.0])
    pts = (pts + rng.normal(0, noise, pts.shape)) @ G.T * s + t
    pose = T.copy()
    pose[:, :3, :3] = G @ T[:, :3, :3]
    pose[:, :3, 3] = T[:, :3, 3] @ G.T * s + t
    return pts, np.ones(pts.shape[:3], bool), col, pose


def surface(room, name):
    v = np.concatenate([x.vertices for x in room.surfaces])
    c = np.concatenate([x.colors for x in room.surfaces])
    return v[np.abs(c[:, 0] - COLOR[name]) < 0.005]


def test_align_recovers_the_measured_room_and_which_wall_is_which():
    sides = ["main", "right", "opposite", "left"]
    room = align(*model_output(sides), sides, W, D)
    assert room.quality == "good" and room.missing == []
    assert np.median(surface(room, "left")[:, 0]) == pytest.approx(0, abs=0.03)
    assert np.median(surface(room, "right")[:, 0]) == pytest.approx(W, abs=0.03)
    assert np.median(surface(room, "main")[:, 2]) == pytest.approx(0, abs=0.03)
    assert np.median(surface(room, "opposite")[:, 2]) == pytest.approx(D, abs=0.03)
    assert np.median(surface(room, "floor")[:, 1]) == pytest.approx(0, abs=0.04)


def test_tape_measure_wins_over_a_skewed_model():
    sides = ["main", "right", "opposite", "left"]
    room = align(*model_output(sides, stretch=(1.1, 1.0, 1.0)), sides, W, D)
    assert room.quality == "rough"
    assert np.median(surface(room, "right")[:, 0]) == pytest.approx(W, abs=0.03)


def test_one_label_is_enough_to_orient_the_room():
    sides = ["main", "right", "opposite", "left"]
    room = align(*model_output(sides), [None, "right", None, None], W, D)
    assert np.median(surface(room, "main")[:, 2]) == pytest.approx(0, abs=0.03)


def test_missing_wall_is_reported_not_invented():
    sides = ["main", "left", "right"]  # nobody photographed the opposite wall
    room = align(*model_output(sides), sides, W, D)
    assert room.missing == ["opposite"] and room.quality == "partial"


def test_walls_are_flat_and_overlaps_are_not_drawn_twice():
    sides = ["main", "right", "opposite", "left"]
    one = align(*model_output(sides, noise=0.02), sides, W, D)
    wall = surface(one, "main")
    assert np.percentile(np.abs(wall[:, 2]), 90) == 0  # flattened despite 2 cm of noise
    twice = align(*model_output(sides * 2), sides * 2, W, D)

    def area(room):
        t = np.concatenate([x.vertices[x.faces] for x in room.surfaces])
        return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2

    shell = 2 * W * 2.3 + 2 * D * 2.3 + W * D
    assert 0.6 * shell < area(align(*model_output(sides), sides, W, D)) < 1.35 * shell
    assert twice.aspect == pytest.approx(120 / 90)


def test_colours_for_unseen_parts():
    sides = ["main", "right", "opposite", "left"]
    room = align(*model_output(sides), sides, W, D)
    assert room.color("floor", W, D) == "#e6e6e6"
    assert room.color("walls", W, D) is not None


def test_wrong_measurements_are_refused():
    sides = ["main", "right", "opposite", "left"]
    with pytest.raises(PhotoRoomError, match="measurements"):
        align(*model_output(sides), sides, W * 1.8, D)


# -- server ------------------------------------------------------------------------------

JPEG = base64.b64encode(b"\xff\xd8 not really decoded by the server").decode()


@pytest.fixture
def server(tmp_path):
    sides = ["main", "right", "opposite", "left"]
    pts, mask, img, pose = model_output(sides)
    np.savez(tmp_path / "canned.npz", pts=pts, mask=mask, img=img, pose=pose)
    script = tmp_path / "worker.py"
    script.write_text(
        "import shutil, sys, pathlib\n"
        "assert len(list(pathlib.Path(sys.argv[-2]).glob('*.jpg'))) == 4\n"
        f"shutil.copy({str(tmp_path / 'canned.npz')!r}, sys.argv[-1])\n"
    )
    started = []

    def make(worker=True):
        s = serve(0, [sys.executable, str(script)] if worker else None)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        started.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"

    yield make
    for s in started:
        s.shutdown()
        s.server_close()


def call(url, body=None, headers=None):
    req = urllib.request.Request(
        url, None if body is None else json.dumps(body).encode(), headers or {}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_photo_room_job_round_trip(server):
    url = server()
    assert json.loads(call(url + "/api/ping")[1]) == {"app": "will-it-fit", "photos": True}
    photos = [{"side": s, "data": JPEG} for s in ("main", "right", "opposite", "left")]
    code, data = call(url + "/api/photoroom", {"width": W, "depth": D, "photos": photos})
    assert code == 200
    job = f"{url}/api/photoroom/{json.loads(data)['id']}"
    for _ in range(100):
        status = json.loads(call(job)[1])
        if status["state"] != "working":
            break
        time.sleep(0.1)
    assert status["state"] == "done" and status["quality"] == "good"
    raw = call(job + "/mesh")[1]
    nv, nf = np.sum(status["photos"], axis=0)
    assert len(status["photos"]) == 4 and len(raw) == nv * 10 + status["pad"] + nf * 12
    xyz = np.frombuffer(raw, "<i2", nv * 3).reshape(-1, 3) / 1000
    assert xyz[:, 0].max() == pytest.approx(W, abs=0.05)
    first = np.frombuffer(raw, "<u4", nf * 3, nv * 10 + status["pad"])[: status["photos"][0][1] * 3]
    assert first.max() < status["photos"][0][0]
    assert status["floor"] == "#e6e6e6"


def test_server_refuses_bad_input_and_other_sites(server):
    url = server()
    ok = {"width": W, "depth": D, "photos": [{"side": "main", "data": JPEG}] * 2}
    assert call(url + "/api/photoroom", {**ok, "photos": ok["photos"][:1]})[0] == 400
    assert call(url + "/api/photoroom", {**ok, "width": 99})[0] == 400
    assert call(url + "/api/photoroom", {"photos": 3})[0] == 400
    bad = [{"side": "main", "data": base64.b64encode(b"GIF89a").decode()}] * 2
    assert call(url + "/api/photoroom", {**ok, "photos": bad})[0] == 400
    assert call(url + "/api/photoroom", ok, {"Origin": "https://example.com"})[0] == 403
    assert call(url + "/api/ping", headers={"Host": "example.com"})[0] == 403
    assert call(url + "/api/photoroom/nope")[0] == 404


def test_page_is_served_and_photo_room_is_optional(server):
    url = server(worker=False)
    assert json.loads(call(url + "/api/ping")[1])["photos"] is False
    code, page = call(url + "/")
    assert code == 200 and page == (STATIC / "index.html").read_bytes()
