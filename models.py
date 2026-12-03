"""Wrappers around the pretrained models.

PersonDetector   - EfficientDet-Lite0 (TensorFlow Lite, COCO) via MediaPipe
FaceDetector     - YuNet (OpenCV Zoo)
FaceRecognizer   - SFace (OpenCV Zoo): face -> 128 numbers ("embedding")
BlinkDetector    - MediaPipe Face Landmarker blendshapes, used for our liveness check
KnownFaces       - the saved embeddings of household members + matching

MediaPipe is optional: if it isn't installed (or its model is missing) the doorbell
still runs, it just skips person detection / liveness.
"""
import numpy as np
import cv2

import config

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision
    HAVE_MEDIAPIPE = True
except ImportError:
    HAVE_MEDIAPIPE = False


def _mp_image(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class PersonDetector:
    """Finds people (and pizza / bags for the delivery feature) in a frame."""

    def __init__(self):
        self.ok = HAVE_MEDIAPIPE and config.PERSON_MODEL.exists()
        if not self.ok:
            print("[PersonDetector] disabled (mediapipe or model missing)")
            return
        options = mp_vision.ObjectDetectorOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(config.PERSON_MODEL)),
            running_mode=mp_vision.RunningMode.IMAGE,
            max_results=10,
            score_threshold=min(config.PERSON_SCORE, config.OBJECT_SCORE),
        )
        self.detector = mp_vision.ObjectDetector.create_from_options(options)

    def detect(self, frame):
        """Returns (people, objects). Each item is (label, score, (x, y, w, h))."""
        if not self.ok:
            return [], []
        result = self.detector.detect(_mp_image(frame))
        people, objects = [], []
        for d in result.detections:
            c = d.categories[0]
            b = d.bounding_box
            item = (c.category_name, c.score, (b.origin_x, b.origin_y, b.width, b.height))
            if c.category_name == "person" and c.score >= config.PERSON_SCORE:
                people.append(item)
            elif c.category_name in config.DELIVERY_OBJECTS and c.score >= config.OBJECT_SCORE:
                objects.append(item)
        return people, objects


class FaceDetector:
    """YuNet face detector. Returns the raw YuNet rows (box + 5 landmarks + score)."""

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(config.FACE_DET_MODEL), "", (320, 320), score_threshold=0.8)

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        return [f for f in faces if min(f[2], f[3]) >= config.MIN_FACE_SIZE]


class FaceRecognizer:
    """SFace: lines the face up using YuNet's landmarks and turns it into an embedding."""

    def __init__(self):
        self.model = cv2.FaceRecognizerSF.create(str(config.FACE_REC_MODEL), "")

    def embed(self, frame, face_row):
        aligned = self.model.alignCrop(frame, face_row)
        feat = self.model.feature(aligned).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)


class KnownFaces:
    """The household members' embeddings, saved in data/known_faces.npz."""

    def __init__(self, path=config.KNOWN_FACES_FILE):
        self.names, self.embeddings = [], np.zeros((0, 128), np.float32)
        if path.exists():
            data = np.load(path)
            self.names = [str(n) for n in data["names"]]
            self.embeddings = data["embeddings"]

    def match(self, emb, threshold=config.MATCH_THRESHOLD):
        """Returns (name or None, best similarity). Uses the best match over all saved photos."""
        if len(self.names) == 0:
            return None, 0.0
        sims = self.embeddings @ emb            # cosine similarity (everything is normalised)
        i = int(np.argmax(sims))
        best = float(sims[i])
        return (self.names[i] if best >= threshold else None), best


class BlinkDetector:
    """Liveness check: a printed photo or a phone picture can't blink.

    Uses the MediaPipe Face Landmarker's 'eyeBlinkLeft/Right' blendshape scores (0 = open, 1 = shut).
    """

    def __init__(self):
        self.ok = config.LIVENESS_ENABLED and HAVE_MEDIAPIPE and config.LANDMARK_MODEL.exists()
        if not self.ok:
            print("[BlinkDetector] disabled (turned off, or mediapipe/model missing)")
            return
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(config.LANDMARK_MODEL)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def eye_closed_score(self, frame, face_row=None):
        """Returns a 0..1 'eyes closed' score for the face, or None if no face found."""
        if not self.ok:
            return None
        crop = frame
        if face_row is not None:                 # look only at the face (faster, right person)
            x, y, w, h = [int(v) for v in face_row[:4]]
            pad = int(0.4 * max(w, h))
            H, W = frame.shape[:2]
            crop = frame[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]
            if crop.size == 0:
                return None
        result = self.landmarker.detect(_mp_image(np.ascontiguousarray(crop)))
        if not result.face_blendshapes:
            return None
        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        return max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0))
