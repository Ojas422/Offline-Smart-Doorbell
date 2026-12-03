# Offline Smart Doorbell (code)

Code for our EC-ENG 535/635 project (Ojas Singhvi and Munir Safwan). The proposal is in our other repo, [Intelligent-Offline-Smart-Doorbell](https://github.com/Ojas422/Intelligent-Offline-Smart-Doorbell).

The doorbell runs completely on a Raspberry Pi 4 with a USB webcam. It detects a person at the door, checks if they're someone in the household, and shows alerts on a web page that a phone on the same Wi-Fi can open. Nothing goes to the cloud.

**What makes ours different: a liveness check.** A face recognition doorbell can be fooled by holding up a photo of someone who lives there. A photo can't blink, so when the doorbell recognizes a known face it waits a few seconds for a blink before it says "Known (live)". If there's no blink, it raises a "Possible spoof" alert.

## How it works

```
camera -> motion check -> person detector -> face detector -> face embedding -> known/unknown
                          (EfficientDet-    (YuNet)          (SFace CNN)          |
                           Lite0, TFLite)                                         v
                                                       known -> blink check (MediaPipe) -> LIVE or SPOOF?
                                                       unknown -> "Unknown visitor" (or "Pizza delivery!")
                                                                          |
                                                    log file + snapshot + web page (+ MQTT)
```

- **Motion check:** the models only run for 5 seconds after something moves, so the Pi isn't working hard when nobody is there.
- **Person detector:** EfficientDet-Lite0, a pretrained TensorFlow Lite model (COCO dataset). It also finds "pizza" and bags, which we use for the delivery feature.
- **Face detector + embedding:** YuNet finds the face and SFace turns it into 128 numbers. We compare those numbers to the saved numbers of enrolled people (cosine similarity). No training is needed. Adding a person just means saving their embeddings.
- **Blink check:** MediaPipe Face Landmarker gives an "eye closed" score. Known people have to blink within 4 seconds.

All models are pretrained: EfficientDet-Lite0 and Face Landmarker from Google MediaPipe, YuNet and SFace from OpenCV Zoo.

## Files

| file | what it does |
|---|---|
| `config.py` | all the settings (thresholds, camera, etc.) |
| `download_models.py` | downloads the 4 model files into `models/` |
| `camera_test.py` | step 1, checks the camera works |
| `collect_images.py` | takes photos of a person for enrollment or testing |
| `enroll.py` | turns enrollment photos into saved embeddings |
| `doorbell.py` | the doorbell itself + web page |
| `evaluate.py` | accuracy test + threshold graph |
| `benchmark.py` | speed of each model on this device |
| `models.py` | wrappers around the models |

## Setup (laptop or Pi)

On the Pi use the **64-bit** Raspberry Pi OS.

```bash
git clone https://github.com/Ojas422/Offline-Smart-Doorbell.git
cd Offline-Smart-Doorbell
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

## Running it

```bash
python camera_test.py                    # (Pi over SSH: add --headless, saves camera_test.jpg)

python collect_images.py --label Ojas    # 10 photos of Ojas -> data/enroll/Ojas
python collect_images.py --label Munir
python enroll.py                         # save the embeddings

python doorbell.py                       # (Pi over SSH: python doorbell.py --headless)
```

Then open `http://<pi-ip-address>:5000` on a phone or laptop on the same network to see the live video and the visitor log. On the Pi, `hostname -I` shows the IP address.

## Getting results for the poster

```bash
# test photos must be different from the enrollment photos
python collect_images.py --label Ojas --out data/test --n 20
python collect_images.py --label Munir --out data/test --n 20
python collect_images.py --label unknown --out data/test --n 20   # friends who aren't enrolled

python evaluate.py      # accuracy + results/threshold_sweep.png
python benchmark.py     # speed per model -> results/benchmark_<device>.csv (run on laptop AND Pi)
```

**Spoof test:** run `doorbell.py`, hold up a photo of Ojas on a phone 10 times and count the "Possible spoof" alerts. Then do it 10 times in person, blinking normally, and count the "Known (live)" alerts. Run it once with `LIVENESS_ENABLED = False` in `config.py` to show the photo gets let in without the blink check.

## Privacy

Photos, embeddings and snapshots stay on the device and are in `.gitignore`, so they never get pushed to GitHub.
