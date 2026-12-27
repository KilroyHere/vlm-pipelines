"""Walkthrough video along a smoothed path, plus stills from places the camera never went."""

import os

import imageio.v2 as iio
import numpy as np
import torch
from gsplat import rasterization
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

z = np.load("full/splats.npz", allow_pickle=True)
D = "cuda"
t = lambda k: torch.tensor(z[k].astype(np.float32), device=D)  # noqa: E731
m, q, s, o, c = (
    t("means"),
    t("quats"),
    torch.exp(t("scales")),
    torch.sigmoid(t("opacities")),
    torch.cat([t("sh0"), t("shN")], 1),
)
K = z["K"][0].astype(np.float32)
W, H = map(int, z["wh"])
c2w = np.linalg.inv(z["w2c"].astype(np.float64))
ts = np.array([float(str(n)[:-4]) for n in z["names"]])
up = -c2w[:, :3, 1].mean(0)
up /= np.linalg.norm(up)


def draw(M, f=1.0, keep=None, w=W, h=H):
    k = torch.tensor(K, device=D).clone()
    k[0, 0] *= f
    k[1, 1] *= f
    k[0, 2], k[1, 2] = w / 2, h / 2
    j = slice(None) if keep is None else keep
    with torch.no_grad():
        a = rasterization(
            m[j],
            q[j],
            s[j],
            o[j],
            c[j],
            torch.tensor(np.linalg.inv(M), dtype=torch.float32, device=D)[None],
            k[None],
            w,
            h,
            sh_degree=3,
            packed=False,
            rasterize_mode="antialiased",
            backgrounds=torch.ones(1, 3, device=D) * 0.93,
        )[0][0]
    return (a.clamp(0, 1) * 255).byte().cpu().numpy()


os.makedirs("out", exist_ok=True)
gap = np.where(np.diff(ts) > 1.6)[0] + 1
v = iio.get_writer("out/walk.mp4", fps=30, codec="libx264", quality=8, macro_block_size=2)
for g in np.split(np.arange(len(ts)), gap):
    if len(g) < 8:
        continue
    T = np.arange(ts[g[0]], ts[g[-1]], 1 / 15)
    r = R.from_matrix(c2w[g, :3, :3])
    p = gaussian_filter1d(
        np.stack([np.interp(T, ts[g], c2w[g, k, 3]) for k in range(3)], 1), 6, axis=0
    )
    Q = Slerp(ts[g], r)(T).as_quat()
    for k in range(1, len(Q)):
        Q[k] *= np.sign(Q[k] @ Q[k - 1])
    Q = R.from_quat(gaussian_filter1d(Q, 6, axis=0)).as_matrix()
    for a, b in zip(p, Q):  # noqa: B905
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = b, a
        v.append_data(draw(M)[: H // 2 * 2])
v.close()


def look(p, at):
    f = at - p
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(f, x), f, p
    return M


C = c2w[:, :3, 3]
mid = C.mean(0)
hgt = (m @ torch.tensor(up, dtype=torch.float32, device=D)).cpu().numpy()
sol = (o > 0.3).cpu().numpy()
lo, hi = np.percentile(hgt[sol], [2, 98])
print("height range", lo, hi, "camera", mid @ up)
a = np.cross(up, [1, 0, 0])
a /= np.linalg.norm(a)
b = np.cross(up, a)
floor = mid - up * (mid @ up - lo)
for k in range(6):  # centre of the room, eye height, turning round
    an = k * np.pi / 3
    d = a * np.cos(an) + b * np.sin(an)
    iio.imwrite(f"out/turn_{k}.jpg", draw(look(mid, mid + d - 0.25 * up), 0.62), quality=92)
cut = torch.tensor(hgt < lo + 0.72 * (hi - lo), device=D)  # lift the ceiling off
for k in range(4):
    an = k * np.pi / 2 + 0.6
    d = a * np.cos(an) + b * np.sin(an)
    iio.imwrite(
        f"out/above_{k}.jpg",
        draw(look(floor + d * 2.6 + up * 3.4, floor + up * 0.2), 0.9, cut),
        quality=92,
    )
