"""Speed test: how long does each model take on this device?

  python benchmark.py                    # 100 frames from the camera (stand in front of it)
  python benchmark.py --images data/test # use saved photos instead

Run it on your laptop AND on the Pi - the comparison is a nice result for the poster.
Saves results/benchmark_<device>.csv
"""
import argparse
import platform
import statistics
import time
from pathlib import Path

import cv2

import config
from models import BlinkDetector, FaceDetector, FaceRecognizer, PersonDetector

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=100)
parser.add_argument("--images")
args = parser.parse_args()

if args.images:
    paths = [p for p in Path(args.images).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    frames = [cv2.resize(cv2.imread(str(p)), (config.FRAME_WIDTH, config.FRAME_HEIGHT)) for p in paths]
    frames = (frames * (args.n // max(1, len(frames)) + 1))[:args.n]
else:
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    frames = [cap.read()[1] for _ in range(args.n)]
    cap.release()
if not frames:
    raise SystemExit("no frames")

person, fdet, frec, blink = PersonDetector(), FaceDetector(), FaceRecognizer(), BlinkDetector()
times = {k: [] for k in ["person_det", "face_det", "face_embed", "blink", "total"]}


def timed(key, fn, *a):
    t0 = time.perf_counter()
    out = fn(*a)
    times[key].append((time.perf_counter() - t0) * 1000)
    return out


for i, frame in enumerate(frames):
    t0 = time.perf_counter()
    if person.ok:
        timed("person_det", person.detect, frame)
    faces = timed("face_det", fdet.detect, frame)
    if faces:
        face = max(faces, key=lambda f: f[2] * f[3])
        timed("face_embed", frec.embed, frame, face)
        if blink.ok:
            timed("blink", blink.eye_closed_score, frame, face)
    if i >= 5:                                 # skip warm-up frames
        times["total"].append((time.perf_counter() - t0) * 1000)

device = platform.node() or "device"
print(f"\nDevice: {device} ({platform.machine()}), {len(frames)} frames, "
      f"{config.FRAME_WIDTH}x{config.FRAME_HEIGHT}")
print(f"{'stage':12s} {'mean ms':>8s} {'p95 ms':>8s} {'runs':>5s}")
config.RESULTS_DIR.mkdir(exist_ok=True)
lines = ["stage,mean_ms,p95_ms,runs"]
for k, v in times.items():
    v = v[5:] if k != "total" and len(v) > 10 else v
    if not v:
        continue
    p95 = sorted(v)[int(0.95 * (len(v) - 1))]
    print(f"{k:12s} {statistics.mean(v):8.1f} {p95:8.1f} {len(v):5d}")
    lines.append(f"{k},{statistics.mean(v):.1f},{p95:.1f},{len(v)}")
if times["total"]:
    print(f"\n=> about {1000 / statistics.mean(times['total']):.1f} frames per second when awake")
out = config.RESULTS_DIR / f"benchmark_{device}.csv"
out.write_text("\n".join(lines) + "\n")
print(f"saved {out}")
