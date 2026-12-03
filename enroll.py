"""Enrollment: turn the photos in data/enroll/<name>/ into saved face embeddings.

  python enroll.py                 # uses data/enroll/*/
  python enroll.py --dir my_photos # uses my_photos/*/

There is no training here: the SFace CNN is already trained. We just store the
embeddings (128 numbers per photo) in data/known_faces.npz. Only the numbers are
saved, not the photos, so the "known people" file doesn't contain anyone's picture.
To add a new person: add a folder of their photos and run this again.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config
from models import FaceDetector, FaceRecognizer

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default=str(config.DATA_DIR / "enroll"))
args = parser.parse_args()

det, rec = FaceDetector(), FaceRecognizer()
names, embeddings = [], []
for person_dir in sorted(p for p in Path(args.dir).iterdir() if p.is_dir()):
    used = 0
    for img_path in sorted(person_dir.glob("*")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        faces = det.detect(img)
        if not faces:
            print(f"  no face found in {img_path.name}, skipping")
            continue
        biggest = max(faces, key=lambda f: f[2] * f[3])
        embeddings.append(rec.embed(img, biggest))
        names.append(person_dir.name)
        used += 1
    print(f"{person_dir.name}: {used} photos enrolled")

if not names:
    raise SystemExit("No faces enrolled. Put photos in data/enroll/<name>/ first.")

config.DATA_DIR.mkdir(exist_ok=True)
np.savez(config.KNOWN_FACES_FILE, names=np.array(names), embeddings=np.stack(embeddings))
print(f"saved {len(names)} embeddings for {len(set(names))} people -> {config.KNOWN_FACES_FILE}")
