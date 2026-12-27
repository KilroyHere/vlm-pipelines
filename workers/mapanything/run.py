#!/usr/bin/env python
"""Photo-room worker: PHOTO_DIR of JPEGs -> OUT.npz, with MapAnything.

    python run.py --model facebook/map-anything-apache PHOTO_DIR OUT.npz

Runs in its own environment, never imported by ``roomlayout`` (ADR-0004). Set
``DINOV2_DIR`` to a local clone of facebookresearch/dinov2 when torch.hub can't reach
GitHub. OUT.npz: pts (V,H,W,3), mask (V,H,W), img (V,H,W,3) in 0..1, pose (V,4,4)
camera-to-world with OpenCV axes; photos in file-name order.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

if os.environ.get("DINOV2_DIR"):
    _load = torch.hub.load

    def _local(repo, name, *a, **k):
        if repo != "facebookresearch/dinov2":
            return _load(repo, name, *a, **k)
        k.pop("force_reload", None)
        k["pretrained"] = False  # weights come from the MapAnything checkpoint
        return _load(os.environ["DINOV2_DIR"], name, *a, source="local", **k)

    torch.hub.load = _local


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/map-anything-apache")
    p.add_argument("photos", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MapAnything.from_pretrained(a.model).to(device).eval()
    views = load_images([str(f) for f in sorted(a.photos.glob("*.jpg"))])
    with torch.no_grad():
        res = model.infer(
            views,
            memory_efficient_inference=True,
            minibatch_size=1,
            use_amp=device == "cuda",
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=False,
        )

    def stack(key):
        return np.stack([r[key][0].float().cpu().numpy() for r in res])

    np.savez(a.out, pts=stack("pts3d"), mask=stack("mask")[..., 0] > 0.5,
             img=stack("img_no_norm"), pose=stack("camera_poses"))  # fmt: skip


if __name__ == "__main__":
    main()
