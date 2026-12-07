# Accuracy test.
# Needs test photos that are DIFFERENT from the enrollment photos:
#   test_photos/Ojas/, test_photos/Munir/, test_photos/unknown/
# (use take_photos.py with "test_photos" as the folder)
#
# Prints how many it got right and tries different thresholds.
# Saves a graph to results/threshold_graph.png for the poster.

import cv2
import os
import pickle

import face_stuff

face_stuff.load_face_models()
with open("data/known_faces.pkl", "rb") as f:
    known_people = pickle.load(f)

# first get the best match score for every test photo
results = []   # (real name, best matching name, score)
for real_name in os.listdir("test_photos"):
    folder = os.path.join("test_photos", real_name)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, file))
        if img is None:
            continue
        faces = face_stuff.find_faces(img)
        if len(faces) == 0:
            continue
        emb = face_stuff.get_embedding(img, face_stuff.biggest_face(faces))
        best_name, best_score = face_stuff.who_is_it(emb, known_people, 0)  # threshold 0 = always give a name
        if real_name not in known_people:
            real_name = "unknown"
        results.append((real_name, best_name, best_score))

print("tested", len(results), "photos")


def accuracy(threshold):
    correct = 0
    for real_name, best_name, score in results:
        if score >= threshold:
            guess = best_name
        else:
            guess = "unknown"
        if guess == real_name:
            correct += 1
    return correct / len(results) * 100


# accuracy for each person at our threshold
threshold = 0.363
print("\nthreshold", threshold, "->", round(accuracy(threshold), 1), "% correct overall")
names = set(r[0] for r in results)
for n in names:
    total = 0
    right = 0
    for real_name, best_name, score in results:
        if real_name != n:
            continue
        total += 1
        guess = best_name if score >= threshold else "unknown"
        if guess == n:
            right += 1
    print("  " + n + ": " + str(right) + "/" + str(total))

# try a bunch of thresholds
thresholds = []
accs = []
t = 0.2
while t <= 0.7:
    thresholds.append(round(t, 2))
    accs.append(accuracy(t))
    t += 0.02

best = thresholds[accs.index(max(accs))]
print("\nbest threshold on these photos:", best, "(" + str(round(max(accs), 1)) + "%)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
plt.plot(thresholds, accs, marker="o")
plt.axvline(threshold, color="gray", linestyle="--", label="threshold we use")
plt.xlabel("similarity threshold")
plt.ylabel("accuracy (%)")
plt.title("Known/unknown accuracy vs threshold")
plt.legend()
plt.savefig("results/threshold_graph.png")
print("saved results/threshold_graph.png")
