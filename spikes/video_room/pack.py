"""Undistort the tracked frames and save cameras + points for the GPU."""

import tarfile
from pathlib import Path

import numpy as np
import pycolmap as pc

h = Path(__file__).parent
o = h / "gpu/scene"
pc.undistort_images(o, h / "try_g150f/sparse/0", h / "proj/images")
m = pc.Reconstruction(str(o / "sparse"))
N, W, KK = [], [], []
for im in sorted((i for i in m.images.values() if i.has_pose), key=lambda i: i.name):
    c = m.cameras[im.camera_id]
    cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    w = np.eye(4)
    w[:3] = cw.matrix()
    N.append(im.name)
    W.append(w)
    KK.append(c.calibration_matrix())
P = [p for p in m.points3D.values() if p.track.length() >= 3 and p.error < 3]
np.savez(
    h / "gpu/scene.npz", names=N, w2c=W, K=KK, xyz=[p.xyz for p in P], rgb=[p.color for p in P]
)
with tarfile.open(h / "gpu/scene.tar", "w") as t:
    t.add(h / "gpu/scene.npz", "scene.npz")
    for n in N:
        t.add(o / "images" / n, "images/" + n)
print(
    len(N),
    "frames",
    len(P),
    "points",
    c.width,
    c.height,
    round((h / "gpu/scene.tar").stat().st_size / 1e6),
    "MB",
)
