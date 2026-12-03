"""All the settings for the doorbell in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
EVENTS_DIR = ROOT / "events"          # snapshots + events.jsonl (not pushed to GitHub)
RESULTS_DIR = ROOT / "results"        # benchmark / evaluation output

KNOWN_FACES_FILE = DATA_DIR / "known_faces.npz"

# ---- model files (downloaded by download_models.py) ----
PERSON_MODEL = MODELS_DIR / "efficientdet_lite0.tflite"          # TFLite, COCO, Google MediaPipe
FACE_DET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"  # OpenCV Zoo
FACE_REC_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"  # OpenCV Zoo
LANDMARK_MODEL = MODELS_DIR / "face_landmarker.task"             # Google MediaPipe (blink detection)

# ---- camera ----
CAMERA_INDEX = 0          # 0 = laptop camera or first USB webcam on the Pi
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---- motion trigger ----
MOTION_PIXEL_FRACTION = 0.01   # fraction of pixels that must change to count as motion
MOTION_STAY_AWAKE_SEC = 5.0    # keep running the models this long after the last motion

# ---- person detector ----
PERSON_SCORE = 0.45
DELIVERY_OBJECTS = {"pizza", "suitcase", "backpack", "handbag"}   # COCO classes that hint "delivery"
OBJECT_SCORE = 0.35

# ---- face recognition ----
# SFace cosine similarity. OpenCV suggests 0.363; tune it with evaluate.py on your own photos.
MATCH_THRESHOLD = 0.363
MIN_FACE_SIZE = 60             # px; ignore faces smaller than this (too far away)

# ---- liveness (our anti-spoofing feature) ----
LIVENESS_ENABLED = True
LIVENESS_WINDOW_SEC = 4.0      # a known face has this long to blink
BLINK_CLOSED = 0.45            # eyeBlink blendshape score that counts as "eyes closed"
BLINK_OPEN = 0.20              # score that counts as "eyes open"

# ---- alerts ----
ALERT_COOLDOWN_SEC = 15.0      # don't repeat the same alert more often than this
WEB_PORT = 5000
MQTT_ENABLED = False           # set True once Mosquitto is running on the Pi
MQTT_HOST = "localhost"
MQTT_TOPIC = "doorbell/events"
