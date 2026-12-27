# MapAnything worker (photo room)

Turns room photos into per-pixel 3D points for `roomlayout.app`. Its own environment; never
imported by `roomlayout` (ADR-0004). Uses the Apache-2.0 weights (4.9 GB download).

```bash
uv venv workers/mapanything/.venv
uv pip install -p workers/mapanything/.venv torch torchvision \
    "git+https://github.com/facebookresearch/map-anything.git"
workers/mapanything/.venv/bin/python workers/mapanything/run.py PHOTO_DIR out.npz
```

On a 4-thread CPU: 60-90 s for 8 photos and 4 minutes for 20, with 7 GB of memory. A
CUDA GPU is used when present (not tested). If torch.hub can't reach GitHub, clone
facebookresearch/dinov2 and set `DINOV2_DIR` to it.
