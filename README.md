# Stereo Robot Navigation

Obstacle distance from a rectified stereo pair of videos (`robotL.avi`, `robotR.avi`)
with an area-based SAD stereo matcher written from scratch. It covers the main task of
the project text (steps 1 - 5) and two of the optional improvements of section 4: the
moving disparity range and the robust main disparity.

## Setup (once)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py --selftest
```

This creates `.venv/` in this folder with the exact versions locked in `requirements.txt`
and runs the self-test. It needs Python 3.9 - 3.12, 3.11 or 3.12 preferred. On Windows
the interpreter is `.venv\Scripts\python` instead of `.venv/bin/python`.

The two input videos are not included: put `robotL.avi` and `robotR.avi` in
`robot-navigation-video/` before running.

| package | version |
|---|---|
| numpy | 1.26.4 |
| opencv-python | 4.10.0.84 |
| matplotlib | 3.8.4 |
| imageio-ffmpeg | 0.6.0 |

`requirements.txt` is the full lock built from these four pins (all transitive packages
pinned) and resolves to binary wheels on macOS (Apple silicon and Intel), Linux and
Windows. The FFmpeg inside this OpenCV wheel decodes the Indeo 5
videos directly, so no codec has to be installed; if a build cannot, the script converts
them once to a lossless copy with the ffmpeg binary from `imageio-ffmpeg`.

## Run

```bash
.venv/bin/python main.py            # full run, writes ./output
.venv/bin/python main.py --show     # same, with a live window (q quits)
```

| option | meaning | default |
|---|---|---|
| `--window N` | SAD window side (odd) | 11 |
| `--area N` | side of the central square area | 100 |
| `--estimator mode\|mean\|median` | how the main disparity is taken | `mode` |
| `--out DIR`, `--left`, `--right` | output folder, input videos | `output`, the two `.avi` |
| `--no-video`, `--max-frames N`, `--selftest` | utilities | |

Outputs in `output/`:

- `annotated.mp4` - left frame with the central area, distance, alarm, chessboard corners
  and estimated size, next to the disparity map of the central area;
- `results.csv` - one row per frame pair (main disparity, distance, alarm, chessboard
  pixel and real size, errors);
- `summary.txt` - alarm intervals and chessboard accuracy per approach;
- `distance.png`, `chessboard.png` - plots.

The two optional improvements are separate scripts that reuse the functions of the main
task and take no options:

```bash
.venv/bin/python improvement1_range.py     # moving disparity range, writes ./output_range
.venv/bin/python improvement3_robust.py    # robust main disparity, writes ./output_robust
```

The comparison of windows, areas and estimators behind the parameter choice is a third
script:

```bash
.venv/bin/python parameter_study.py        # writes ./output_parameters/summary.txt
```

## Method

1. **Disparity map of the central area.** Left image is the reference. For every pixel of
   the central 100 x 100 area and every disparity `d` in `[0, 128]` the cost is the SAD
   between the 11 x 11 window around `(x, y)` in the left image and around `(x - d, y)`
   in the right one; the disparity with minimum SAD wins. The window sums are computed
   with an un-normalised box filter of the absolute-difference image, one pass per
   disparity. `--selftest` checks that this equals the explicit triple loop.
2. **Main disparity.** Most frequent disparity of the map (votes counted over 3 adjacent
   bins, result = their centroid, so it is sub-pixel). The mode is used rather than the
   mean because the area often contains two surfaces (the box with the chessboard and
   the wall behind it); the mean then falls between them, where nothing is.
3. **Distance.** `z = b * f / d_main` with `f = 567.2 px`, `b = 92.226 mm`.
4. **Output and alarm.** One console line per frame pair, the overlay in the video and
   the CSV give the distance in metres; below 0.8 m the frame is flagged `ALARM`.
5. **Chessboard.** `findChessboardCorners` (6 x 8 internal corners), sub-pixel refinement,
   `drawChessboardCorners`; `w`, `h` = extent between the outer internal corners
   (averaged over rows / columns); `W = z * w / f`, `H = z * h / f`.

Parameter choices: windows from 7 to 15 px give practically the same main disparity on
this sequence; 11 is large enough to average the noise of the blurred frames and small
next to the 100 px area. The 100 x 100 area is the largest suggested one and gives the
most votes to the histogram. `parameter_study.py` reruns the matcher on all frames with
windows 5 to 21, areas 60 to 100 and four main-disparity estimators (sub-pixel mode,
integer mode, median, mean) and lists agreement, jitter, chessboard error and alarm
frames for each; it also lists the share of the central area covered by the board.

## Results (389 frame pairs, 640 x 480)

The vehicle starts at 2.71 m, approaches to 0.70 m (frame 140), backs off to 2.05 m,
approaches again to 0.46 m (frame 308) and ends at 2.32 m.
Alarm: frames 131 - 150 and 286 - 325 (60 frames).
The chessboard is found in all 389 frames.

Frame-to-frame jitter of the distance (deviation from a 7-frame running median): 7.9 mm
on average, 186 mm at most. The largest jumps happen when the wall and the board get a
similar number of votes and the mode switches between them.

Chessboard size, known 125 x 178 mm (`summary.txt` has the full table):

| distance | approach 1: W x H, mean error | approach 2: W x H, mean error |
|---|---|---|
| > 1.6 m | 140.5 x 201.9, 12.9% | 142.0 x 206.6, 14.8% |
| 1.3 - 1.6 m | 132.5 x 191.3, 6.7% | 143.0 x 208.5, 15.8% |
| 1.0 - 1.3 m | 129.9 x 187.6, 4.6% | 152.7 x 222.0, 23.5% |
| 0.8 - 1.0 m | 129.2 x 186.3, 4.0% | 126.9 x 185.2, 2.8% |
| 0.6 - 0.8 m | 128.4 x 185.5, 3.5% | 125.1 x 183.1, 1.7% |
| < 0.6 m | - | 123.0 x 180.1, 1.4% |

### Comments

**First approach: accuracy improves as the vehicle gets closer** (12.9% -> 3.5%).
Three reasons:

- depth resolution: one disparity level is worth `z^2 / (b f)`, i.e. 131 mm at 2.6 m but
  9 mm at 0.7 m, so the same matching error costs much less distance error up close;
- the board grows in the image (w from 28 px to 104 px), so its pixel size is measured
  with a smaller relative error;
- far away the central area is mostly wall behind the board, so `z` is not the board's
  distance (5% too long beyond 1.6 m); up close the board fills it.

**A constant offset remains.** If the board's own disparity (corners located in both
views, columns `W*`, `H*` of `summary.txt`) is used instead of the central-area one, the
size comes out at about 132 x 191 mm at every distance, i.e. +5.5% / +7.5% on the nominal
values. `W* = b * w / d` does not involve `f`, and the value does not change with distance,
so this offset comes from the given constants or the nominal size, not from the matching.
The error against 125 x 178 therefore cannot go to zero with these parameters.

**Second approach: accuracy is worse.** The vehicle no longer drives straight at the
board: its centre is 70 - 86 px left of the image centre and it is rotated with respect
to the image plane (5.3 px of disparity difference between its left and right corner
columns at the closest point, against 2.3 px at the closest point of the first approach).
Both assumptions behind the formulas fail:

- the board is not what the central area sees. Between 2.0 m and 1.0 m the area is
  mostly wall and `z` is 8 - 16% too long; from 1.6 m to 1.0 m the size error is
  16 - 23%, against 5 - 7% at the same distances in the first approach;
- the board is not parallel to the image plane. Below 1 m the central area covers the
  nearer side of the rotated board, so `z` is 3.4 - 5.3% shorter than the board's mean
  distance (2.4 - 2.7% in the first approach), `w` is foreshortened, and W and H no longer
  agree with each other (W/H = 0.684, first approach 0.693, nominal 0.702).

One caveat on the numbers: below 1 m the error against 125 x 178 in the second approach
is numerically the smallest of the sequence (1.4 - 2.8%). That is a cancellation, not
better accuracy: the underestimate of `z` offsets part of the constant +5.5% / +7.5%.
Measured against the self-consistent size (132 x 191) the second approach is off by
-7% / -6% at its closest point, the first by -3% / -3%.

## Optional improvements

### 1. Moving disparity range (`improvement1_range.py`)

Instead of `[0, 128]` every frame is searched over `[o, o + 64]`, with the main disparity
of the previous frame at the centre (`o = round(d_main) - 32`, kept between 0 and the
largest shift that leaves the window inside the right image, 265 px here). The first
frame uses `[0, 128]`; so does the next frame whenever the main disparity lands within
1 px of a border of the range. The script also runs the main task on every frame for
comparison. Outputs in `output_range/`: `results.csv`, `summary.txt`, `range.png`.

| | fixed `[0, 128]` | moving `[o, o + 64]` |
|---|---|---|
| disparities tested per pixel | 129 | 65 |
| matching time per frame | 8.4 ms | 3.6 ms |
| alarm frames | 60 | 60, the same frames |
| largest disparity reachable | 128 px (0.41 m) | 265 px (0.20 m) |

- Only frame 0 is searched over `[0, 128]`; the range is never lost afterwards. The main
  disparity stays at least 19 px from the borders, and its largest change between two
  frames is 9.9 px (frame 278) against a half-range of 32 px.
- The main disparity is within 0.5 px of the fixed-range one in 382 frames (mean
  difference 0.05 px). In 7 frames (209, five between 239 and 245, 292) it differs by up to 3.4 px: the
  pixels whose best match was outside the moving range now vote inside it, and where two
  surfaces have a similar number of votes this changes which one wins.
- At the closest point the range is `[81, 145]` (frame 309) and it is above 128 for 16
  frames. This sequence does not need it (largest main disparity 112.9 px).

### 3. Robust main disparity (`improvement3_robust.py`)

A point of the central area votes for the main disparity only if

- its SAD minimum is not on the upper border of the range;
- the minimum is clear: best SAD <= 0.9 x the lowest SAD more than 1 px away from it
  (analysis of the SAD curve);
- it has texture: Moravec interest >= 20, the interest being the minimum over the 8
  one-pixel shifts of the mean squared difference between the 11 x 11 window and the
  shifted window.

If less than 5% of the points pass, only the first test is applied (it never happens
here: 10% to 50% pass, 27% on average). The main disparity is then the same sub-pixel
mode as in the main task. Outputs in `output_robust/`: the same files as `output/` (no
video) plus `comparison.txt`.

| | main task | robust |
|---|---|---|
| points that vote | 100% | 27% |
| distance jitter (mean / max) | 7.9 mm / 186 mm | 1.7 mm / 97 mm |
| alarm frames | 60 | 60, the same frames |
| distance range | 0.46 - 2.71 m | 0.47 - 2.62 m |
| mean distance from the board's own disparity | 2.1 px | 1.2 px |
| chessboard mean error, all frames | 9.2% | 4.7% |
| frames with chessboard error above 10% | 159 | 7 |

Chessboard mean error, main task -> robust (`output_robust/summary.txt` has the full
table; the frames in each row are not exactly the same because the distance changed):

| distance | approach 1 | approach 2 |
|---|---|---|
| > 1.6 m | 12.9% -> 6.5% | 14.8% -> 5.5% |
| 1.3 - 1.6 m | 6.7% -> 5.4% | 15.8% -> 4.7% |
| 1.0 - 1.3 m | 4.6% -> 4.8% | 23.5% -> 4.0% |
| 0.8 - 1.0 m | 4.0% -> 4.1% | 2.8% -> 3.0% |
| 0.6 - 0.8 m | 3.5% -> 3.3% | 1.7% -> 2.0% |
| < 0.6 m | - | 1.4% -> 1.4% |

- The main disparity is on the board from the start instead of moving onto it at
  frames 95 and 278: at frame 277 it is 52.4 px (board's own corners 50.9 px, main task
  43.9 px).
- What is left beyond 1 m (4 - 6.5%) is the constant offset described above: W x H is
  129 - 133 x 187 - 190 mm, close to the 132 x 191 mm of the board's own disparity.
- Limits: the two thresholds were set by hand on this sequence. From frame 373 on
  (beyond 2 m, board small in the image) the wall takes votes again and the main
  disparity falls up to 2 px below the board's own. The distance is now the one of the
  textured object in the area; it differs from the main task by up to 230 mm (frame 267).

Optional improvement 2 (planar view from vertical stripes) is not implemented.

## Files

| file | content |
|---|---|
| `main.py` | reads the videos, loops over the frame pairs, writes the outputs; the flags live here |
| `config.py` | constants: f, b, disparity range, default window and area, alarm distance, chessboard size, paths |
| `stereo.py` | SAD matching, main disparity, distance |
| `chessboard.py` | corner detection, W and H |
| `display.py` | annotated frame and video writer |
| `plots.py` | `summary.txt` and the figures |
| `improvement1_range.py` | optional improvement 1: moving disparity range |
| `improvement3_robust.py` | optional improvement 3: robust main disparity |
| `parameter_study.py` | comparison of windows, areas and estimators; board coverage of the central area |
| `requirements.txt` | pinned dependencies (full lock) |
| `robot-navigation-video/` | input videos (`robotL.avi`, `robotR.avi`) |
| `output/` | results of the run |
| `output_range/`, `output_robust/` | results of the two optional improvements |
| `output_parameters/` | result of `parameter_study.py` |
| `report.pdf` | project report |
| `AI_declaration.md` | declaration on the use of AI tools |
