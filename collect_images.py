"""Take photos of one person with the camera (for enrollment or for the test set).

Examples:
  python collect_images.py --label Ojas --out data/enroll        # 10 photos to enroll Ojas
  python collect_images.py --label Ojas --out data/test --n 20    # 20 test photos of Ojas
  python collect_images.py --label unknown --out data/test --n 20 # photos of friends (not enrolled)

It only saves a photo when exactly one face is visible, every --gap seconds.
Move your head a bit between shots (left/right/closer/further) so the photos vary.
"""
import argparse
import time

import cv2

import config
from models import FaceDetector

parser = argparse.ArgumentParser()
parser.add_argument("--label", required=True)
parser.add_argument("--out", default="data/enroll")
parser.add_argument("--n", type=int, default=10)
parser.add_argument("--gap", type=float, default=0.7)
parser.add_argument("--headless", action="store_true", help="no preview window (Pi over SSH)")
args = parser.parse_args()

out_dir = config.ROOT / args.out / args.label
out_dir.mkdir(parents=True, exist_ok=True)
start_index = len(list(out_dir.glob("*.jpg")))

faces = FaceDetector()
cap = cv2.VideoCapture(config.CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

print(f"Saving {args.n} photos of '{args.label}' to {out_dir}. Starting in 3 seconds...")
time.sleep(3)
saved, last = 0, 0.0
while saved < args.n:
    ok, frame = cap.read()
    if not ok:
        break
    found = faces.detect(frame)
    now = time.time()
    if len(found) == 1 and now - last > args.gap:
        path = out_dir / f"{args.label}_{start_index + saved:03d}.jpg"
        cv2.imwrite(str(path), frame)
        saved += 1
        last = now
        print(f"  saved {path.name} ({saved}/{args.n})")
    if not args.headless:
        for f in found:
            x, y, w, h = [int(v) for v in f[:4]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{args.label}: {saved}/{args.n}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("collect - q to stop", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()
print("done")
