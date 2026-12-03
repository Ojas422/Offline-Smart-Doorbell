"""Step 1: make sure the camera works.  Press q to quit.

On the Pi over SSH (no screen) run:  python camera_test.py --headless
It will save one picture to camera_test.jpg instead of opening a window.
"""
import argparse

import cv2

import config

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

cap = cv2.VideoCapture(config.CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
if not cap.isOpened():
    raise SystemExit("Could not open the camera. Check it's plugged in / allowed in privacy settings.")

if args.headless:
    for _ in range(10):          # let auto-exposure settle
        ok, frame = cap.read()
    cv2.imwrite("camera_test.jpg", frame)
    print("saved camera_test.jpg", frame.shape)
else:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("camera test - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
cap.release()
