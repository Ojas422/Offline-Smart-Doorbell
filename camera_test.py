# quick test to make sure the camera works
# laptop: python camera_test.py   (q to quit)
# pi over ssh: python camera_test.py --headless   (saves one picture instead)
import cv2
import sys

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Can't open the camera :(")
    sys.exit()

if "--headless" in sys.argv:
    for i in range(10):   # first few frames are dark while the camera adjusts
        ret, frame = cam.read()
    cv2.imwrite("camera_test.jpg", frame)
    print("saved camera_test.jpg, size:", frame.shape)
else:
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        cv2.imshow("camera test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()

cam.release()
