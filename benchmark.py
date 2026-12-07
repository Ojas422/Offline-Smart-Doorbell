# Speed test - how long does each model take?
# Stand in front of the camera and run:  python benchmark.py
# Run it on the laptop and on the Pi so we can compare them.

import cv2
import platform
import time

import face_stuff

face_stuff.load_face_models()
face_stuff.load_mediapipe_models()

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

person_times = []
face_times = []
embed_times = []
blink_times = []

print("testing 50 frames, stay in front of the camera...")
for i in range(55):
    ret, frame = cam.read()
    if not ret:
        break

    t = time.time()
    face_stuff.detect_objects(frame)
    t_person = time.time() - t

    t = time.time()
    faces = face_stuff.find_faces(frame)
    t_face = time.time() - t

    if i < 5:
        continue   # skip the first few frames, the first runs are always slower

    person_times.append(t_person)
    face_times.append(t_face)

    if len(faces) > 0:
        t = time.time()
        face_stuff.get_embedding(frame, face_stuff.biggest_face(faces))
        embed_times.append(time.time() - t)

        t = time.time()
        face_stuff.blink_score(frame)
        blink_times.append(time.time() - t)

cam.release()


def avg_ms(times):
    if len(times) == 0:
        return 0
    return round(sum(times) / len(times) * 1000, 1)


total = avg_ms(person_times) + avg_ms(face_times) + avg_ms(embed_times) + avg_ms(blink_times)
report = "device: " + platform.node() + " (" + platform.machine() + ")\n"
report += "person detector: " + str(avg_ms(person_times)) + " ms\n"
report += "face detector:   " + str(avg_ms(face_times)) + " ms\n"
report += "face embedding:  " + str(avg_ms(embed_times)) + " ms\n"
report += "blink check:     " + str(avg_ms(blink_times)) + " ms\n"
report += "total:           " + str(round(total, 1)) + " ms  (about " + str(round(1000 / total, 1)) + " frames/sec)\n"
print(report)

import os
os.makedirs("results", exist_ok=True)
with open("results/speed_" + platform.node() + ".txt", "w") as f:
    f.write(report)
