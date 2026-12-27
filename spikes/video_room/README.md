# Photo-real room from a phone video (trial)

Trial code, run once by hand on one ARKitScenes room (non-commercial data: testing only, no
images in this repo). Own pipeline, no outside scan service.

1. `track.py FRAMES WORK`: camera path (pycolmap 4.2.1, CPU, about 12 min for 231 frames).
   Assembled from the trial's separate steps; not yet run as one script.
2. `pack.py`: undistorts the frames and writes `scene.npz` + images (trial paths inside).
3. `POSE_LR=0 train.py 7000 500000`: Gaussian splats with gsplat on a 24 GB GPU.
4. `walk.py`: walkthrough video and views from new places.

Results on 22 held-out frames (g5.xlarge, brightness matched per frame):

| Steps | Splats | Camera nudging | PSNR | PSNR, camera re-aligned | SSIM | Time |
|---|---|---|---|---|---|---|
| 18,000 | 1.2 M | on | 26.2 | not run | 0.854 | 18 min |
| 7,000 | 1.2 M | on | 29.0 | 31.5 | 0.886 | 10 min |
| 7,000 | 1.2 M | off | 31.1 | 31.8 | 0.906 | 5 min |
| **7,000** | **0.5 M** | **off** | **31.1** | **31.7** | **0.905** | **4 min** |

- Nudging the training cameras shifts the room away from the held-out ones. Leave it off.
- Good near the filmed path; smeared where barely filmed; unusable from above.
- Compiling gsplat takes about 6 min per new machine: ship a ready image.
- Spot machines get reclaimed (it happened once): save progress and be able to resume.
