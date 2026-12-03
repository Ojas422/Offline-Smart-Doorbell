"""The smart doorbell.  Everything runs on this device - no cloud.

  python doorbell.py               # window on screen + web page at http://<this-device>:5000
  python doorbell.py --headless    # Pi over SSH: no window, just the web page
  python doorbell.py --video clip.mp4   # run on a recorded video instead of the camera

Pipeline for each frame:
  motion check  ->  person detector (TFLite)  ->  face detector (YuNet)
  ->  face embedding (SFace)  ->  known / unknown  ->  liveness (blink) for known faces
  ->  alert (log file + snapshot + web page [+ MQTT])
The heavy models only run for a few seconds after motion, which saves CPU on the Pi.
"""
import argparse
import json
import threading
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2
import numpy as np

import config
from models import BlinkDetector, FaceDetector, FaceRecognizer, KnownFaces, PersonDetector

GREEN, RED, YELLOW, BLUE, WHITE = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 150, 0), (255, 255, 255)


class Doorbell:
    def __init__(self):
        self.person_det = PersonDetector()
        self.face_det = FaceDetector()
        self.face_rec = FaceRecognizer()
        self.known = KnownFaces()
        self.blink = BlinkDetector()
        print(f"known people: {sorted(set(self.known.names)) or 'none yet - run enroll.py'}")

        self.prev_small = None
        self.awake_until = 0.0
        self.liveness = {}                    # name -> {"start", "seen_open", "blinked", "last_seen"}
        self.unknown_streak = 0
        self.person_no_face_since = None
        self.last_alert = {}
        self.timings = defaultdict(lambda: deque(maxlen=50))   # stage -> recent ms
        self.events = deque(maxlen=50)
        self.mqtt = self._connect_mqtt()
        config.EVENTS_DIR.mkdir(exist_ok=True)

    # ---------- helpers ----------
    def _time(self, stage, fn, *a):
        t0 = time.perf_counter()
        out = fn(*a)
        self.timings[stage].append((time.perf_counter() - t0) * 1000)
        return out

    def _connect_mqtt(self):
        if not config.MQTT_ENABLED:
            return None
        try:
            import paho.mqtt.client as mqtt
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            client.connect(config.MQTT_HOST, 1883)
            client.loop_start()
            print(f"MQTT connected, publishing to {config.MQTT_TOPIC}")
            return client
        except Exception as e:                # keep running even if the broker is down
            print(f"MQTT disabled: {e}")
            return None

    def alert(self, kind, label, frame):
        now = time.time()
        if now - self.last_alert.get(label, 0) < config.ALERT_COOLDOWN_SEC:
            return
        self.last_alert[label] = now
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap = f"{stamp}_{kind}.jpg"
        cv2.imwrite(str(config.EVENTS_DIR / snap), frame)
        event = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
                 "label": label, "snapshot": snap}
        with open(config.EVENTS_DIR / "events.jsonl", "a") as f:
            f.write(json.dumps(event) + "\n")
        self.events.appendleft(event)
        if self.mqtt:
            self.mqtt.publish(config.MQTT_TOPIC, json.dumps(event))
        print(f"[ALERT] {event['time']}  {label}")

    def motion(self, frame):
        small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        moved = False
        if self.prev_small is not None:
            diff = cv2.absdiff(small, self.prev_small)
            moved = np.mean(diff > 25) > config.MOTION_PIXEL_FRACTION
        self.prev_small = small
        return moved

    # ---------- main step ----------
    def process(self, frame):
        now = time.time()
        view = frame.copy()
        t_start = time.perf_counter()

        if self._time("motion", self.motion, frame):
            self.awake_until = now + config.MOTION_STAY_AWAKE_SEC
        if now > self.awake_until:
            cv2.putText(view, "sleeping (no motion)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLUE, 2)
            return view

        # 1) person + delivery objects
        people, objects = self._time("person_det", self.person_det.detect, frame)
        for label, score, (x, y, w, h) in people + objects:
            cv2.rectangle(view, (x, y), (x + w, y + h), BLUE, 1)
            cv2.putText(view, f"{label} {score:.2f}", (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 1)
        if self.person_det.ok and not people:
            self.person_no_face_since = None
            self._show_timing(view, t_start)
            return view
        object_names = {o[0] for o in objects}

        # 2) faces
        faces = self._time("face_det", self.face_det.detect, frame)
        if not faces:
            if people:
                self.person_no_face_since = self.person_no_face_since or now
                if now - self.person_no_face_since > 2.0:
                    self.alert("person", "Person at door (face not visible)", frame)
            self._show_timing(view, t_start)
            return view
        self.person_no_face_since = None

        face = max(faces, key=lambda f: f[2] * f[3])         # closest person
        x, y, w, h = [int(v) for v in face[:4]]
        emb = self._time("face_embed", self.face_rec.embed, frame, face)
        name, sim = self.known.match(emb)

        # 3) known -> liveness check, unknown -> alert
        if name:
            self.unknown_streak = 0
            status, color = self._check_liveness(name, frame, face, now)
            text = f"{name} ({sim:.2f}) {status}"
        else:
            self.unknown_streak += 1
            color, text = RED, f"Unknown ({sim:.2f})"
            if self.unknown_streak >= 3:
                if "pizza" in object_names:
                    self.alert("delivery", "Pizza delivery!", frame)
                elif object_names & {"suitcase", "backpack", "handbag"}:
                    self.alert("delivery", "Possible delivery (person with a package/bag)", frame)
                else:
                    self.alert("unknown", "Unknown visitor", frame)

        cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        cv2.putText(view, text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        self._show_timing(view, t_start)
        return view

    def _check_liveness(self, name, frame, face, now):
        if not self.blink.ok:
            self.alert("known", f"Known: {name}", frame)
            return "", GREEN
        st = self.liveness.get(name)
        if st is None or now - st["last_seen"] > 2.0:       # new visit
            st = {"start": now, "seen_open": False, "blinked": False, "last_seen": now}
            self.liveness[name] = st
        st["last_seen"] = now
        if st["blinked"]:
            self.alert("known", f"Known: {name} (live)", frame)
            return "LIVE", GREEN
        score = self._time("blink", self.blink.eye_closed_score, frame, face)
        if score is not None:
            if score < config.BLINK_OPEN:
                st["seen_open"] = True
            elif st["seen_open"] and score > config.BLINK_CLOSED:
                st["blinked"] = True
                self.alert("known", f"Known: {name} (live)", frame)
                return "LIVE", GREEN
        if now - st["start"] > config.LIVENESS_WINDOW_SEC:
            self.alert("spoof", f"Possible spoof: looks like {name} but never blinked", frame)
            return "NO BLINK - SPOOF?", RED
        return "blink to verify...", YELLOW

    def _show_timing(self, view, t_start):
        self.timings["total"].append((time.perf_counter() - t_start) * 1000)
        parts = [f"{k}:{np.mean(v):.0f}ms" for k, v in self.timings.items() if v]
        cv2.putText(view, " ".join(parts), (10, view.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)


# ---------- local web page (phone/laptop on the same Wi-Fi) ----------
PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>Doorbell</title><style>body{font-family:sans-serif;margin:12px;max-width:700px}
img{width:100%;border-radius:6px}li{margin:6px 0}.spoof{color:#c00}.unknown{color:#c60}
.known{color:#080}.delivery{color:#06c}</style></head><body>
<h2>Offline Smart Doorbell</h2><img src="/stream"><h3>Recent visitors</h3><ul id=ev></ul>
<script>async function r(){const e=await (await fetch('/events')).json();
document.getElementById('ev').innerHTML=e.map(x=>`<li class=${x.kind}><b>${x.time}</b> ${x.label}
 - <a href="/snap/${x.snapshot}">snapshot</a></li>`).join('')||'<li>No visitors yet</li>'}
r();setInterval(r,2000)</script></body></html>"""


def start_web(bell, latest):
    from flask import Flask, Response, jsonify, send_from_directory
    app = Flask(__name__)

    @app.route("/")
    def index():
        return PAGE

    @app.route("/events")
    def events():
        return jsonify(list(bell.events))

    @app.route("/snap/<path:name>")
    def snap(name):
        return send_from_directory(config.EVENTS_DIR, name)

    @app.route("/stream")
    def stream():
        def gen():
            while True:
                frame = latest.get("jpg")
                if frame is not None:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                time.sleep(0.1)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=config.WEB_PORT, threaded=True),
                     daemon=True).start()
    print(f"web page: http://<this-device-ip>:{config.WEB_PORT}  (or http://localhost:{config.WEB_PORT})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no window (Pi over SSH)")
    parser.add_argument("--no-web", action="store_true", help="don't start the web page")
    parser.add_argument("--video", help="run on a video file instead of the camera")
    args = parser.parse_args()

    bell = Doorbell()
    latest = {}
    if not args.no_web:
        start_web(bell, latest)

    cap = cv2.VideoCapture(args.video if args.video else config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        raise SystemExit("Could not open camera/video")

    print("running - press q in the window (or Ctrl+C) to stop")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            view = bell.process(frame)
            latest["jpg"] = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            if not args.headless:
                cv2.imshow("Smart Doorbell - q to quit", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
