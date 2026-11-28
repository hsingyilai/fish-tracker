# Fish tracker

Track a pet fish on camera and, later, flag changes from its normal behavior.

**Status:** recording, labeling, training, scoring and a live view work. The
detector looks only at a square cut around the tank. Trained on nine one-minute
clips from one day and scored on fifteen clips from another day, with the same
camera setup, it found the fish in 135 of 174 images where it was visible and
drew a false box in 12 of 66 images without it. Those fifteen clips were also
looked at when choosing the method, so this is not a final test. Tracking and
behavior alerts are not built yet.

## Setup (PowerShell)

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Training needs an NVIDIA GPU. These versions are for Python 3.14 on Windows:

    .venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    .venv\Scripts\python -m pip install ultralytics==8.4.220

Ultralytics is licensed under AGPL-3.0.

## Collect data

    .venv\Scripts\python record.py --preview
    .venv\Scripts\python record.py --clips 12 --every 3600
    .venv\Scripts\python extract_frames.py --interval 4

Videos from a phone can be copied into `data/videos/` instead.

If the camera fails, `record.py` retries. Footage from before the failure is
kept, so one clip may be split into several files.

Once its images are saved, a video is moved to `data/videos/extracted/`, so it
is not processed again. To extract it again, for example with a new interval,
move it back into `data/videos/`.

## Label new videos

1. Check where the tank is:

       .venv\Scripts\python check_tank.py

   The six corners are placed by matching against videos already checked. Drag
   any that are off and press space.

2. Label the fish:

       .venv\Scripts\python label.py

## Train, score, watch

Train on the videos you name (full names, or how they start):

    .venv\Scripts\python train.py 20261127_09 20261127_1

Every labeled image of those videos is cut around its tank, shrunk to 320 pixels
and used. Nothing is held out for validation, so the scores printed during
training say nothing about new footage.

Score the model on videos it was not trained on:

    .venv\Scripts\python evaluate.py 20261126

It refuses videos used in training. A fish counts as found if the box overlaps
your label by half or more. Add `--save-mistakes` to keep pictures of what the
model got wrong under `data/runs/eval/`.

Show the camera with the newest model's box drawn on it (q quits, t finds the
tank again):

    .venv\Scripts\python live.py

Nothing is saved. Close `record.py` and other camera apps first.

## Files

| Script | What it does |
|---|---|
| `record.py` | Record clips from the webcam |
| `extract_frames.py` | Save images from the clips |
| `check_tank.py` | Place and check the tank corners |
| `label.py` | Draw the box around the fish |
| `train.py` | Train on tank crops |
| `evaluate.py` | Score on other videos |
| `live.py` | Live view with detections |
| `tank.py` | Shared tank matching and cropping; not run directly |

Everything under `data/` stays on your computer and is not in git:

| Folder | Contents |
|---|---|
| `videos/` | New clips; `videos/extracted/` once processed |
| `frames/` | Images taken from the clips |
| `tank_labels/` | Six corners per video; `.auto.txt` means unchecked |
| `labels/` | Fish box for each image (empty file: no fish) |
| `dataset/` | Cropped training images, rebuilt by `train.py` |
| `runs/` | Trained models |
| `models/` | The pretrained starting weights |

## Plan

1. Record clips across several days and lighting conditions.
2. Label the fish in a few hundred frames.
3. Fine-tune a small detector; test it on days it was not trained on.
4. Track position and speed.
5. Alert on changes from normal behavior.
