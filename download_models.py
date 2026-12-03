"""Download the four pretrained models into models/.

Run once:  python download_models.py
"""
import urllib.request

import config

MODELS = {
    config.PERSON_MODEL: "https://storage.googleapis.com/mediapipe-models/object_detector/"
                         "efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
    config.FACE_DET_MODEL: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
                           "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    config.FACE_REC_MODEL: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
                           "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    config.LANDMARK_MODEL: "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                           "face_landmarker/float16/1/face_landmarker.task",
}


def main():
    config.MODELS_DIR.mkdir(exist_ok=True)
    for path, url in MODELS.items():
        if path.exists() and path.stat().st_size > 10_000:
            print(f"already have {path.name}")
            continue
        print(f"downloading {path.name} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  saved {path.stat().st_size / 1e6:.1f} MB")
    print("done")


if __name__ == "__main__":
    main()
