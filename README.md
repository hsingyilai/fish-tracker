# Fish tracker

Track a pet fish on camera and, later, flag changes from its normal behavior.

**Status:** recording, labeling, training, scoring and a live view work. There
are two fish detectors: a fine-tuned YOLO model, and a small network written from
scratch in PyTorch that gives the fish's position and box. Both look only at a
square cut around the tank. Tracking and behavior alerts are not built yet.

**Aim for the own network:** not to beat YOLO, but to find the smallest network,
easiest to train and lightest on hardware, that comes close to it on this task.

## Results

The first versions of both models were trained on recordings from 26 to 28
November 2026 and tested once on 29 November, a day used neither for training nor
for choosing settings. YOLO trained on all 630 labeled images of those three
days, and the own network on the 429 of them with a fish.

| On 80 test images with a fish | YOLO26 nano | Own network | Fixed guess |
|---|---|---|---|
| Within 20 pixels | 77 (96%) | 66 (83%) | 7 (9%) |
| Median distance, pixels | 1.5 | 4.4 | 49 |
| Starting point | pretrained | random weights | none |
| Parameters | about 2.5 million | 23,649 | none |

"Fixed guess" always answers the average fish position of the training images.
Each model gives one position per image (for YOLO, the center of its surest box),
and distances are measured on the 320-pixel tank crop.

Read these with their limits:

- One fish, one tank, one camera and a single test day.
- Only images with a fish are scored, so false alarms are not compared. The own
  network's "no fish" answer (below) was added after this comparison.
- The own network's learning rate was chosen using 28 November; YOLO ran with its
  default settings. YOLO also trained on images without a fish and varies its
  pictures during training.

Since then, both models were retrained on the same days with a slightly tighter
crop (1.10 times the tank instead of 1.15), the own network was given a box, and
more of 29 November was labeled. With the rule of `evaluate.py` (a fish is found
if the box overlaps the label with IoU at least 0.5):

| 29 November | YOLO26 nano | Own network |
|---|---|---|
| Fish found | 105 of 125 | 72 of 125 |
| Missed | 14 | 24 |
| Off target | 6 | 29 |
| False box on images without a fish | 2 of 40 | 20 of 40 |
| "No fish" below | confidence 0.25 | probability 0.4 |

29 November had already been used to choose settings, so this is a comparison,
not a clean test. 1 December is kept unused for the next one. The own network's
false boxes were counted separately; its test script does not do that yet.

## Setup (PowerShell)

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Training needs an NVIDIA GPU. These versions are for Python 3.14 on Windows:

    .venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    .venv\Scripts\python -m pip install ultralytics==8.4.220

Ultralytics is licensed under AGPL-3.0.

## Collect data

    .venv\Scripts\python record.py --preview
    .venv\Scripts\python record.py --clips 10 --every 3600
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

   Only the square around the tank is shown, enlarged to 960 pixels (`--size`
   changes that), so every video needs its tank checked first.

## Train, score, watch

Train on the videos you name (full names, or how they start):

    .venv\Scripts\python train.py 20261127_09 20261127_1

Every labeled image of those videos is cut around its tank, shrunk to 320 pixels
and used. Nothing is held out for validation, so the scores printed during
training say nothing about new footage.

The square is centered on the tank, with sides 1.1 times the tank's longer side:
`EXTRA_MARGIN_RATIO = 0.05` in `imag_tools.py` adds 5% on each side. Training and
scoring for both kinds of model cut it with `crop_by_tank` there, and the live
views crop camera frames the same way. Each YOLO model stores the crop it was
trained with, so changing the margin means training again.

Score the model on videos it was not trained on:

    .venv\Scripts\python evaluate.py 20261126

It refuses videos used in training, and models trained on another crop. A fish
counts as found if the box overlaps your label by half or more, scored with the
same `overlap` in `imag_tools.py` that scores the own network. Add
`--save-mistakes` to keep pictures of what the model got wrong under
`data/runs/eval/`: the crop the model saw, your label in green, its box in red.

Show the camera with the newest model's box drawn on it (q quits, t finds the
tank again):

    .venv\Scripts\python live.py

Nothing is saved. Close `record.py` and other camera apps first.

`train.py`, `evaluate.py` and `live.py` all use the YOLO model.

## Own network (`my_model/`)

The input is the same 320-pixel tank crop. Three blocks of convolution, ReLU and
max pooling (16, 32 and 64 channels) are followed by a 1x1 convolution that gives
five numbers for each cell of a 40 x 40 grid: a score, then where the fish's
center sits inside the cell (dx and dy, from 0 to 1) and the box's width and
height, counted in cells. The highest-scoring cell is the answer, and its other
four numbers give the box.

Training can use pictures with and without a fish. The scores get cross-entropy
over the 1600 cells: a picture with a fish has probability 1 at the labeled cell,
and one without has 1/1600 everywhere, so the network learns to stay unsure when
there is nothing to find. The four box numbers get squared errors at the labeled
cell only, and only for pictures with a fish. `train_heatmap_box.py` currently
drops the pictures without a fish (the lines under "Remove those without fish");
delete those lines to train with them. SGD, batches of 16, 300 epochs, learning
rate 0.03 and then 0.003 after epoch 70. The pictures and answers come from
`load_fish` in `imag_tools.py`.

Train it, score it, then show the camera with its box (q quits, t finds the tank
again), from the project folder:

    .venv\Scripts\python my_model\train_heatmap_box.py
    .venv\Scripts\python my_model\test_heatmap_box.py
    .venv\Scripts\python my_live_box.py

The days are set near the top of the training and test scripts (`train_videos`,
`test_videos`; a name like `"20261205"` picks every video that starts with it). The
test takes all the pictures from those days, with and without a fish. For a picture
with a fish it counts, by the same rule as `evaluate.py`, found (the box overlaps
your label with IoU at least 0.5), off target (it does not), or missed ("no fish",
below). For a picture without a fish it counts a false box when the network does
not say "no fish".

The weights are saved in `my_model/my_model_data/heatmap_box.pt`, which is not
in git; training again replaces them. The test script also loads
`heatmap_box_fish_only.pt` from the same folder, a network trained on pictures
with a fish only, and draws it as the dashed lines. Training does not write that
file. Runs differ even with a fixed seed, because GPU arithmetic is not exactly
repeatable.

**"No fish":** the answer is "no fish" when the probability of the best cell is
below a cutoff, 0.4 by default: change `CUTOFF` in `my_live_box.py`, or pass
`--cutoff` to the live view. The test script has no single cutoff: it scans from
0.01 to 0.99 and plots the errors at each one.
This needs no extra training. The 0.4 was
picked for an earlier score-only version by looking at 29 November, so it is not
tuned for this network. Nothing is saved. Close `record.py` and other camera apps
first.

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
| `imag_tools.py` | Crop around the tank and turn labels into grid answers |
| `my_live_box.py` | Live view with the own network |
| `my_model/heatmap_box.py` | The own network's design |
| `my_model/train_heatmap_box.py` | Train it and save the weights |
| `my_model/test_heatmap_box.py` | Score it on the test dates |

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

## Data format

- Videos are stored as YYYYMMDD_HHMMSS.mp4, ex: 20261129_092940.mp4
- Frames are stored as video_framenumber.jpg, ex: 20261129_092940_000060.jpg
- Fish labels are stored as video_framenumber.txt, ex: 20261129_092940_000060.txt
- Tank labels automatically assigned are stored as video.auto.txt, ex: 20261129_092940.auto.txt
- Tank labels checked manually are stored as video.txt, ex: 20261129_092940.txt

Each labeled image has a text file of the same name in `data/labels/`. The file
is empty if there is no fish. Otherwise it holds one line of five numbers. From
left to right:

1. class number (0 = fish, the only class)
2. box center x, as a fraction of image width (1280 pixels for the webcam)
3. box center y, as a fraction of image height (720 pixels for the webcam)
4. box width, as a fraction of image width
5. box height, as a fraction of image height

The fractions refer to the full frame, not the tank crop. (0, 0) is the top left
corner, x increases to the right and y increases downward.

## Plan

Done: record and label six days (26 November to 1 December, about 1,200 images),
test both detectors on a day they were not trained on, and give the own network a
box.

Next:

1. Check the "no fish" cutoff on a new day.
2. Give it the frames before and after, and see whether that helps.
3. Track position and speed.
4. Alert on changes from normal behavior.
