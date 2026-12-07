# Offline Smart Doorbell - code

EC-ENG 535/635 project by Ojas Singhvi and Munir Safwan. Our proposal is in the other repo: [Intelligent-Offline-Smart-Doorbell](https://github.com/Ojas422/Intelligent-Offline-Smart-Doorbell)

A doorbell that runs completely on a Raspberry Pi 4 with a USB webcam (Logitech C270). It detects a person, checks if it's someone we know, and shows alerts on a web page that a phone on the same wifi can open. Nothing is sent to the cloud.

**Our extra feature - blink check (anti-spoofing):** face recognition can be tricked by holding up a photo of someone who lives there. A photo can't blink, so when the doorbell sees a known face it waits up to 4 seconds for a blink. Blink = "Known (live)", no blink = "Possible spoof" alert.

## How it works

```
camera -> motion? -> person detector -> find face -> face embedding -> known or unknown?
                     (EfficientDet-Lite0)  (YuNet)      (SFace)              |
                                                         known -> blink check -> LIVE / SPOOF?
                                                         unknown -> "Unknown visitor" (or "Pizza delivery!")
                                                                          |
                                                       snapshot + events/log.txt -> web page
```

Models (all pretrained, we didn't train anything):
- EfficientDet-Lite0 (TensorFlow Lite, int8) - Google MediaPipe - finds people (and pizza)
- YuNet - OpenCV Zoo - finds faces
- SFace - OpenCV Zoo - turns a face into 128 numbers, we compare these with cosine similarity
- Face Landmarker - Google MediaPipe - gives an "eye closed" score for the blink check

## Files
- `face_stuff.py` - helper functions for the models
- `doorbell.py` - the main program
- `webpage.py` - web page for the phone
- `take_photos.py` - take photos of someone
- `enroll.py` - save the face embeddings of everyone in `photos/`
- `evaluate.py` - accuracy test + threshold graph
- `benchmark.py` - how fast each model is
- `camera_test.py`, `download_models.py`

## Setup (Pi needs the 64-bit OS)
```
git clone https://github.com/Ojas422/Offline-Smart-Doorbell.git
cd Offline-Smart-Doorbell
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

## Running
```
python camera_test.py --headless     # (leave off --headless on a laptop)

python take_photos.py Ojas --headless
python take_photos.py Munir --headless
python enroll.py

python webpage.py &                  # web page in the background
python doorbell.py --headless
```
Then open `http://<pi ip>:5000` on a phone/laptop on the same wifi (`hostname -I` on the Pi shows the ip).

## Testing
```
python take_photos.py Ojas test_photos 20 --headless
python take_photos.py Munir test_photos 20 --headless
python take_photos.py unknown test_photos 20 --headless    # friends who aren't enrolled
python evaluate.py
python benchmark.py
```
Spoof test: hold a photo of Ojas up to the camera 10 times and count the "Possible spoof" alerts, then 10 times in person. Set `LIVENESS_ON = False` in doorbell.py to show that without the blink check the photo gets in.

Photos, embeddings and snapshots stay on the Pi (they're in .gitignore).

We used Claude (AI) to help write and simplify the code.
