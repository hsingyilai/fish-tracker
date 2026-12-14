# Fish tracker

Track a pet fish on camera and, later, flag changes from its normal behavior.

**Status:** recording, labeling, training, scoring and a live view work. There
are two fish detectors: a fine-tuned YOLO model, and a small network written from
scratch in PyTorch that gives the fish's position and box. Both look only at a
square cut around the tank. Tracking and behavior alerts are not built yet.

**Aim for the own network:** not to beat YOLO, but to find the smallest network,
easiest to train and lightest on hardware, that comes close to it on this task.

## Results

Both detectors were trained on the same 1,920 labeled images (26 November to 7
December 2026) and scored on 210 images from 12 and 13 December, 180 with the fish
and 30 without. The figures are means over six training seeds.

| | Own network | YOLO26 nano |
|---|---|---|
| Images handled correctly | 67% | 83% |
| Fish found | 64% | 89% |
| False box on images without a fish | 16% | 55% |
| Median overlap with the label (IoU) | 0.60 | 0.78 |
| Starting point | random weights | pretrained |
| Parameters | 81 thousand | 2.39 million |
| Multiply-adds per image | 185 million | 656 million |
| Weights plus largest array | 1.96 MB | 11.2 MB |
| CPU time per image, 1 thread | 7.0 ms | 24.7 ms |
| CPU time per image, 6 threads | 2.8 ms | 17.6 ms |
| Training time per run, RTX 3060 | 4.5 minutes | 41 minutes |

A fish counts as found if the box overlaps the label with IoU at least 0.5. An
image is handled correctly if the fish is found, or if there is no fish and no
box. Each network's "no fish" cutoff was chosen on 8 and 9 December, and the own
network's design on 10 and 11 December, so none of those four days is scored
here. CPU times are for the network alone, on 320 x 320 pictures, one at a time.

Read these with their limits:

- One fish, one tank, one camera and two test days. With only 30 images without a
  fish, the false box figures are rough.
- The two days differ a lot. Images handled correctly, own network against YOLO:
  62% and 71% on 12 December, 71% and 92% on 13 December.
- 12 December had been scored before the position channels were made part of the
  training script. Only 13 December influenced no choice.
- The camera looked at the tank from a different angle on 12 December than on the
  training days. On 13 December the angle was close to theirs again.
- With each cutoff picked on the test images themselves, which is hindsight, the
  figures are 68% and 84%.
- YOLO starts from pretrained weights and trains on altered copies of the
  pictures (shifted, scaled, flipped, recolored). The own network does neither.

What changed the own network's results:

- Halving the picture in the first layer and adding layers later cut the largest
  array from 6.55 to 1.64 MB and multiply-adds from 281 to 185 million with no
  loss in accuracy on 10 and 11 December, though parameters rose from 24 to 81
  thousand.
- Giving it each cell's x and y position cut wrong images on 12 December by about
  a quarter. On 8 and 9 December it made no difference.

## Setup (PowerShell)

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Training needs an NVIDIA GPU. These versions are for Python 3.14 on Windows:

    .venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    .venv\Scripts\python -m pip install ultralytics==8.4.220

Ultralytics is licensed under AGPL-3.0.

## Collect data

    .venv\Scripts\python record.py --preview
    .venv\Scripts\python record.py --clips 6 --every 3600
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

The input is the same 320-pixel tank crop. The layers are:

1. a 3x3 convolution with stride 2 (8 channels), which halves the picture;
2. two blocks of dilated 3x3 convolution, ReLU and max pooling (16 and 32
   channels), which bring it to 40 x 40;
3. two added channels holding each cell's x and y position;
4. three 3x3 convolutions (64, 64 and 32 channels);
5. a 1x1 convolution that gives five numbers for each cell of the 40 x 40 grid.

The five numbers are a score, then where the fish's center sits inside the cell
(dx and dy, from 0 to 1) and the box's width and height, counted in cells. The
highest-scoring cell is the answer, and its other four numbers give the box.

Training uses pictures with and without a fish. The scores get cross-entropy
over the 1600 cells: a picture with a fish has probability 1 at the labeled cell,
and one without has 1/1600 everywhere, so the network learns to stay unsure when
there is nothing to find. The four box numbers get squared errors at the labeled
cell only, and only for pictures with a fish. SGD, batches of 16, 200 epochs. The
learning rate rises to 0.03 over the first 10 epochs and drops to 0.003 at epoch
71. The pictures and answers come from `load_fish` in `imag_tools.py`.

Train it, score it, then show the camera with its box (q quits, t finds the tank
again), from the project folder:

    .venv\Scripts\python my_model\train_heatmap.py
    .venv\Scripts\python my_model\test_heatmap.py
    .venv\Scripts\python my_live_box.py

The days are set near the top of the training and test scripts (`train_videos`,
`test_videos`; a name like `"20261205"` picks every video that starts with it).
`train_heatmap.py` saves `my_model/my_model_data/heatmap.pt`, which
`my_live_box.py` loads. Weights are not in git, and training again replaces them.
Runs differ even with a fixed seed, because GPU arithmetic is not exactly
repeatable.

`test_heatmap.py` compares two saved networks, named by `TEST_MODEL_FILE` and
`CONTROL_MODEL_FILE` in `heatmap.py`, so both files must exist. It takes all the
pictures from the test days and scans cutoffs from 0.01 to 0.99. For a picture
with a fish it counts, by the same rule as `evaluate.py`, found (the box overlaps
your label with IoU at least 0.5), off target (it does not), or missed ("no fish",
below). For a picture without a fish it counts a false box when the network does
not say "no fish".

**"No fish":** the answer is "no fish" when the probability of the best cell is
below a cutoff, 0.4 by default: change `CUTOFF` in `my_live_box.py`, or pass
`--cutoff` to the live view. The best cutoff differs between training runs (0.15
to 0.52 on 8 and 9 December), so check it for a newly trained network. The live
view saves nothing. Close `record.py` and other camera apps first.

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
| `my_model/heatmap.py` | The own network's design |
| `my_model/train_heatmap.py` | Train it and save the weights |
| `my_model/test_heatmap.py` | Score it on the test dates |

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

Done: record and label 18 days (26 November to 13 December 2026, 2,640 images),
give the own network a box, and compare it with YOLO on days neither was trained
on.

Next:

1. Give it the frames before and after, and see whether that helps.
2. Track position and speed.
3. Alert on changes from normal behavior.
