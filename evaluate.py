"""Accuracy test for known / unknown recognition.

Put test photos (NOT the same photos used for enrollment) in:
  data/test/Ojas/*.jpg   data/test/Munir/*.jpg   data/test/unknown/*.jpg
Then run:  python evaluate.py

Prints accuracy at the current threshold, tries a range of thresholds, and saves
results/threshold_sweep.png (a graph for the poster).
"""

import cv2
import numpy as np

import config
from models import FaceDetector, FaceRecognizer, KnownFaces

test_dir = config.DATA_DIR / "test"
det, rec, known = FaceDetector(), FaceRecognizer(), KnownFaces()
if not known.names:
    raise SystemExit("Run enroll.py first")

truth, best_name, best_sim = [], [], []
for person_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
    for img_path in sorted(person_dir.glob("*")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        faces = det.detect(img)
        if not faces:
            continue
        face = max(faces, key=lambda f: f[2] * f[3])
        sims = known.embeddings @ rec.embed(img, face)
        i = int(np.argmax(sims))
        truth.append(person_dir.name if person_dir.name in known.names else "unknown")
        best_name.append(known.names[i])
        best_sim.append(float(sims[i]))

truth, best_name, best_sim = np.array(truth), np.array(best_name), np.array(best_sim)
print(f"{len(truth)} test faces ({', '.join(f'{n}: {(truth == n).sum()}' for n in sorted(set(truth)))})")


def accuracy(th):
    pred = np.where(best_sim >= th, best_name, "unknown")
    return np.mean(pred == truth), pred


acc, pred = accuracy(config.MATCH_THRESHOLD)
print(f"\nThreshold {config.MATCH_THRESHOLD}: accuracy {acc * 100:.1f}%")
for label in sorted(set(truth)):
    m = truth == label
    print(f"  {label:10s} {np.mean(pred[m] == label) * 100:5.1f}% correct ({m.sum()} photos)")
false_accept = np.mean(pred[truth == "unknown"] != "unknown") if (truth == "unknown").any() else 0
print(f"  strangers wrongly let in as 'known': {false_accept * 100:.1f}%")

ths = np.round(np.arange(0.20, 0.71, 0.02), 2)
accs = [accuracy(t)[0] for t in ths]
best_acc = max(accs)
# among equally good thresholds pick the one closest to the one we use now
best = min((t for t, a in zip(ths, accs) if a == best_acc), key=lambda t: abs(t - config.MATCH_THRESHOLD))
print(f"\nBest threshold on this test set: {best} ({max(accs) * 100:.1f}%)")

config.RESULTS_DIR.mkdir(exist_ok=True)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 3.5))
    plt.plot(ths, np.array(accs) * 100, marker="o")
    plt.axvline(config.MATCH_THRESHOLD, color="gray", ls="--", label="threshold used")
    plt.xlabel("cosine similarity threshold")
    plt.ylabel("accuracy (%)")
    plt.title("Known / unknown accuracy vs. threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "threshold_sweep.png", dpi=150)
    print(f"saved {config.RESULTS_DIR / 'threshold_sweep.png'}")
except ImportError:
    print("(install matplotlib to get the graph)")
