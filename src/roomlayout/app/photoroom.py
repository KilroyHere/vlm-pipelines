"""Room photos -> a point cloud in the app's room frame, sized by tape measurements.

A reconstruction model (run out-of-process, ADR-0004) gives per-pixel 3D points and camera
poses in an arbitrary frame at an unreliable scale. ``align`` turns that into the room:

1. up: the dominant near-horizontal surfaces, starting from the cameras' own up;
2. walls: the dominant direction of vertical surfaces, modulo 90 degrees;
3. which wall is which: each labelled photo faces the wall it is labelled with;
4. size: the outermost wall planes are stretched to the measured width and depth.

**The tape measure always wins.** The model only supplies the look, and never feeds the
fit check. Output frame (three.js): x right along the main wall, y up, z from the main
wall toward the opposite one; meters; origin at the main wall's left floor corner.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# unit vector a photo of each wall looks along, in the output frame
FACING = {
    "main": np.array([0.0, 0.0, -1.0]),
    "right": np.array([1.0, 0.0, 0.0]),
    "opposite": np.array([0.0, 0.0, 1.0]),
    "left": np.array([-1.0, 0.0, 0.0]),
}
MAX_POINTS = 350_000
MAX_MISMATCH = 0.3  # width and depth scales further apart than this: photos did not line up
GOOD_MISMATCH = 0.08


class PhotoRoomError(ValueError):
    """The photos can't be turned into this room; the message is for the user."""


@dataclass
class PhotoRoom:
    points: np.ndarray  # (N, 3) float, meters
    colors: np.ndarray  # (N, 3) uint8
    missing: list[str] = field(default_factory=list)  # walls not seen
    mismatch: float | None = None  # width scale / depth scale - 1; None if one is unknown

    @property
    def quality(self) -> str:
        if self.missing or self.mismatch is None:
            return "partial"
        return "good" if abs(self.mismatch) <= GOOD_MISMATCH else "rough"

    def pack(self) -> bytes:
        """N little-endian int16 xyz triples in millimeters, then N uint8 rgb triples."""
        mm = np.clip(np.round(self.points * 1000), -32768, 32767).astype("<i2")
        return mm.tobytes() + self.colors.astype(np.uint8).tobytes()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _normals(pts: np.ndarray, mask: np.ndarray, cam: np.ndarray, step: int = 3):
    """Camera-facing surface normals of one view on a coarse grid: (points, normals, area)."""
    p, m = pts[::step, ::step], mask[::step, ::step]
    a, b = p[:-1, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, :-1]
    n = np.cross(a, b)
    size = np.linalg.norm(n, axis=-1)
    dist = np.linalg.norm(p[:-1, :-1] - cam, axis=-1)
    ok = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & (size > 1e-10)
    # neighbours across a depth edge are not one surface
    ok &= np.maximum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)) < 0.08 * dist
    q, n = p[:-1, :-1][ok], _unit(n[ok])
    n *= np.sign(((cam - q) * n).sum(1, keepdims=True))
    return q, n, size[ok]


def _find_up(n: np.ndarray, area: np.ndarray, up: np.ndarray) -> np.ndarray:
    for limit in (30, 15, 8, 5):
        d = n @ up
        m = np.abs(d) > np.cos(np.radians(limit))
        if m.sum() < 50:
            break
        up = _unit((n[m] * np.sign(d[m])[:, None] * area[m, None]).sum(0))
    return up


def _wall_angle(ang: np.ndarray, area: np.ndarray) -> float:
    """Dominant direction in [0, 90) degrees of angles taken modulo 90."""
    a = np.degrees(ang) % 90
    h, _ = np.histogram(a, np.arange(0, 91), weights=area)
    h = sum(np.roll(h, k) for k in (-2, -1, 0, 1, 2))
    peak = float(np.argmax(h)) + 0.5
    d = (a - peak + 45) % 90 - 45
    m = np.abs(d) < 5
    return peak + float((d[m] * area[m]).sum() / area[m].sum())


def _outer_plane(x: np.ndarray, along: np.ndarray, area: np.ndarray, total: float) -> float | None:
    """Outermost (smallest ``x``) wall plane: a strong peak that is wide along the wall."""
    if len(x) < 60:
        return None
    bins = np.arange(x.min() - 0.1, x.max() + 0.15, 0.05)
    h, e = np.histogram(x, bins, weights=area)
    h = np.convolve(h, [1, 1, 1], "same")
    for i in np.flatnonzero(h > max(0.15 * h.max(), 0.01 * total)):
        near = np.abs(x - (e[i] + 0.025)) < 0.2
        best = e[:-1][np.abs(e[:-1] - e[i]) < 0.2]
        c = best[np.argmax(h[np.abs(e[:-1] - e[i]) < 0.2])] + 0.025
        on = near & (np.abs(x - c) < 0.08)
        if on.sum() >= 30 and np.subtract(*np.percentile(along[on], [95, 5])) > 0.6:
            return float(np.median(x[on]))
    return None


def align(
    pts: np.ndarray,
    mask: np.ndarray,
    colors: np.ndarray,
    poses: np.ndarray,
    sides: list[str | None],
    width: float,
    depth: float,
    *,
    seed: int = 0,
) -> PhotoRoom:
    """Fit a reconstruction to a ``width`` x ``depth`` room.

    Args:
        pts: (V, H, W, 3) points per photo in one world frame, any scale near metric.
        mask: (V, H, W) valid pixels.
        colors: (V, H, W, 3) in 0..1.
        poses: (V, 4, 4) camera-to-world, OpenCV axes (x right, y down, z forward).
        sides: which wall each photo faces (a key of ``FACING``), or None.
        width, depth: measured main wall length and room depth, meters.
    """
    mask = mask & np.isfinite(pts).all(-1)
    got = [_normals(p, m, T[:3, 3]) for p, m, T in zip(pts, mask, poses, strict=True)]
    q, n, area = (np.concatenate(c) for c in zip(*got, strict=True))
    if len(q) < 500:
        raise PhotoRoomError("The photos don't show enough of the room.")
    up = _find_up(n, area, _unit(-poses[:, :3, 1].mean(0)))

    e1 = _unit(np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(up, e1)
    vert = np.abs(n @ up) < 0.2
    if vert.sum() < 200:
        raise PhotoRoomError("No walls are visible. Step back and include the walls.")
    th = np.radians(_wall_angle(np.arctan2(n[vert] @ e2, n[vert] @ e1), area[vert]))

    look = [(FACING[s], T[:3, 2]) for s, T in zip(sides, poses, strict=True) if s]
    if not look:
        raise PhotoRoomError("Add a photo of the main wall.")

    def frame(k: int) -> np.ndarray:
        a = th + k * np.pi / 2
        z = np.cos(a) * e1 + np.sin(a) * e2
        return np.stack([np.cross(up, z), up, z])  # rows: room axes in the model's world

    R = max((frame(k) for k in range(4)), key=lambda F: sum(f @ (F @ v) for f, v in look))
    q, n = q @ R.T, n @ R.T

    flat = n[:, 1] > 0.9
    if flat.sum() < 50:
        raise PhotoRoomError("The floor isn't visible. Tilt the phone down a little.")
    h, e = np.histogram(q[flat, 1], np.arange(q[flat, 1].min(), q[flat, 1].max() + 0.1, 0.05),
                        weights=area[flat])  # fmt: skip
    floor = float(e[np.flatnonzero(h > 0.2 * h.max())[0]] + 0.025)

    high = q[:, 1] - floor > 0.9  # above most furniture
    wall: dict[str, float | None] = {}
    for side, axis, sign in (("left", 0, 1), ("right", 0, -1), ("main", 2, 1), ("opposite", 2, -1)):
        m = high & (sign * n[:, axis] > 0.92)
        x = _outer_plane(sign * q[m, axis], q[m, 2 - axis], area[m], area[high & vert].sum())
        wall[side] = None if x is None else sign * x

    def scale(lo: str, hi: str, size: float) -> float | None:
        a, b = wall[lo], wall[hi]
        return size / (b - a) if a is not None and b is not None and b - a > 0.5 else None

    sx, sz = scale("left", "right", width), scale("main", "opposite", depth)
    missing = [s for s, x in wall.items() if x is None]
    if sx is None and sz is None:
        raise PhotoRoomError("Two facing walls are needed to set the size. Add more photos.")
    mismatch = sx / sz - 1 if sx and sz else None
    if mismatch is not None and max(sx / sz, sz / sx) - 1 > MAX_MISMATCH:
        raise PhotoRoomError(
            "The photos don't match these measurements. Check the sizes, or retake the photos "
            "with more overlap."
        )
    sx, sz = sx or sz, sz or sx

    def origin(lo: str, hi: str, s: float, size: float, axis: int) -> float:
        if wall[lo] is not None:
            return wall[lo]
        if wall[hi] is not None:
            return wall[hi] - size / s
        raise PhotoRoomError(f"Neither the {lo} nor the {hi} wall is visible. Add a photo of one.")

    o = np.array([origin("left", "right", sx, width, 0), floor,
                  origin("main", "opposite", sz, depth, 2)])  # fmt: skip
    s = np.array([sx, np.sqrt(sx * sz), sz])
    P = (pts[mask] @ R.T - o) * s
    C = colors[mask]
    lo, hi = np.array([-0.15, -0.1, -0.15]), np.array([width + 0.15, 2.3, depth + 0.15])
    m = ((P > lo) & (P < hi)).all(1)
    if m.mean() < 0.3:
        raise PhotoRoomError("The photos don't match these measurements. Check the sizes.")
    P, C = P[m], C[m]
    order = np.random.default_rng(seed).permutation(len(P))
    _, first = np.unique(np.floor(P[order] / 0.012).astype(np.int32), axis=0, return_index=True)
    keep = order[np.sort(first)[:MAX_POINTS]]
    rgb = np.clip(np.round(C[keep] * 255), 0, 255).astype(np.uint8)
    return PhotoRoom(P[keep], rgb, missing, mismatch)
