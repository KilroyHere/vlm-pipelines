"""Camera path from video frames, no depth sensor: python track.py FRAMES_DIR WORK_DIR"""

import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pycolmap as pc
from PIL import Image

STRONG = 150  # inliers; weaker pairs were often wrong and bent the path
FOCAL = 0.8  # x image width, a typical phone main lens

src, work = Path(sys.argv[1]), Path(sys.argv[2])
images = work / "images"
images.mkdir(parents=True, exist_ok=True)
frames = sorted(src.glob("*.jpg"))
for f in frames:
    Image.open(f).resize((1280, 960), Image.LANCZOS).save(images / f.name, quality=95)
db = work / "db"
reader = pc.ImageReaderOptions()
reader.camera_model = "SIMPLE_RADIAL"
ext = pc.FeatureExtractionOptions()
ext.sift.max_num_features = 5000
ext.sift.peak_threshold = 0.002
pc.extract_features(
    db, images, camera_mode=pc.CameraMode.SINGLE, reader_options=reader, extraction_options=ext
)
n = [f.name for f in frames]
pairs = {(i, j) for i in range(len(n)) for j in range(i + 1, min(i + 16, len(n)))}
pairs |= {(i, j) for i in range(0, len(n), 3) for j in range(i + 1, len(n), 3)}
(work / "pairs.txt").write_text("\n".join(f"{n[i]} {n[j]}" for i, j in sorted(pairs)))
match = pc.FeatureMatchingOptions()
match.guided_matching = True
pairing = pc.ImportedPairingOptions()
pairing.match_list_path = str(work / "pairs.txt")
pc.match_image_pairs(db, matching_options=match, pairing_options=pairing)
con = sqlite3.connect(db)
lens = np.array([FOCAL * 1280, 640, 480, 0.0]).tobytes()
con.execute("update cameras set params=?, prior_focal_length=1", (lens,))
con.commit()
con.close()
opt = pc.GlobalPipelineOptions()
opt.min_num_matches = STRONG
shutil.rmtree(work / "sparse", ignore_errors=True)
(work / "sparse").mkdir()
for k, m in pc.global_mapping(db, images, work / "sparse", opt).items():
    print("model", k, m.num_reg_images(), "of", len(n), "frames")
