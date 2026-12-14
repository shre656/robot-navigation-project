"""Parameter study behind the report section "Parameter choice", and the share of the
central area covered by the chessboard.

Run  python parameter_study.py  ; results in output_parameters/summary.txt.
"""
#by AI

import numpy as np

from chessboard import chessboard_pixel_size, find_chessboard
from config import (ALARM_DISTANCE_M, AREA, BASELINE_MM, DEFAULT_VIDEO_DIR, FOCAL_PX, HERE,
                    KNOWN_H_MM, KNOWN_W_MM, WINDOW)
from main import stereo_frames
from plots import find_approaches
from stereo import central_roi, disparity_map, main_disparity

WINDOWS = (5, 7, 9, 11, 15, 21)
AREAS = (60, 80, 100)
ESTIMATORS = ("mode", "integer mode", "median", "mean")
# Distances at which the board coverage is listed [m]
COVERAGE_AT = (2.0, 1.6, 1.4, 1.2, 1.0, 0.8)
OUT = HERE / "output_parameters"


def estimate(disparity, estimator):
    """Main disparity; "integer mode" is the tallest single bin, the others are in stereo.py."""
    if estimator == "integer mode":
        return float(np.bincount(disparity.ravel()).argmax())
    return main_disparity(disparity, estimator)


def board_coverage(grid, roi):
    """Share [%] of the central area inside the board (internal corners plus one square per side)."""
    square_w = (grid[:, -1, 0].mean() - grid[:, 0, 0].mean()) / (grid.shape[1] - 1)
    square_h = (grid[-1, :, 1].mean() - grid[0, :, 1].mean()) / (grid.shape[0] - 1)
    bx0, bx1 = grid[..., 0].min() - square_w, grid[..., 0].max() + square_w
    by0, by1 = grid[..., 1].min() - square_h, grid[..., 1].max() + square_h
    x0, y0, x1, y1 = roi
    overlap = max(0.0, min(bx1, x1) - max(bx0, x0)) * max(0.0, min(by1, y1) - max(by0, y0))
    return 100.0 * overlap / ((x1 - x0) * (y1 - y0))


def jitter_mm(z_mm):
    """Mean and max deviation from a 7-frame running median [mm]."""
    median = np.array([np.median(z_mm[max(0, i - 3):i + 4]) for i in range(len(z_mm))])
    dev = np.abs(z_mm - median)
    return dev.mean(), dev.max()


def run():
    OUT.mkdir(exist_ok=True)
    # One setting = (window, area, estimator); the reference is the one used in the report
    reference = (WINDOW, AREA, "mode")
    settings = ([(w, AREA, "mode") for w in WINDOWS] + [(WINDOW, a, "mode") for a in AREAS]
                + [(WINDOW, AREA, e) for e in ESTIMATORS])
    settings = list(dict.fromkeys(settings))
    d_main = {s: [] for s in settings}
    agreement = {s: [] for s in settings}
    w_px, h_px, coverage = [], [], []

    frames = stereo_frames(DEFAULT_VIDEO_DIR / "robotL.avi", DEFAULT_VIDEO_DIR / "robotR.avi", OUT / "_cache")
    for index, left, right in frames:
        maps = {}
        for s in settings:
            window, area, estimator = s
            if (window, area) not in maps:
                maps[window, area] = disparity_map(left, right, central_roi(left.shape, area), window)
            disparity = maps[window, area]
            d = estimate(disparity, estimator)
            d_main[s].append(d)
            # Share of the map within 1 px of the main disparity
            agreement[s].append(np.mean(np.abs(disparity - d) <= 1.0))

        board = find_chessboard(left)
        if board is None:
            w_px.append(np.nan), h_px.append(np.nan), coverage.append(np.nan)
        else:
            w, h = chessboard_pixel_size(board[1])
            w_px.append(w), h_px.append(h)
            coverage.append(board_coverage(board[1], central_roi(left.shape, AREA)))
        if index % 50 == 0:
            print(f"frame {index:03d}", flush=True)

    w_px, h_px, coverage = np.array(w_px), np.array(h_px), np.array(coverage)
    with np.errstate(divide="ignore"):
        z_mm = {s: BASELINE_MM * FOCAL_PX / np.array(d_main[s]) for s in settings}
    # The two approach manoeuvres, taken from the reference run
    approaches = find_approaches(z_mm[reference] / 1000.0)

    def stats(s):
        z = z_mm[s]
        size_err = 50.0 * (np.abs(z * w_px / FOCAL_PX - KNOWN_W_MM) / KNOWN_W_MM
                           + np.abs(z * h_px / FOCAL_PX - KNOWN_H_MM) / KNOWN_H_MM)
        diff = np.array(d_main[s]) - np.array(d_main[reference])
        return {"agreement": 100.0 * np.mean(agreement[s]), "jitter": jitter_mm(z),
                "alarm": int((z / 1000.0 < ALARM_DISTANCE_M).sum()),
                "abs_diff": np.abs(diff).mean(), "shift": diff.mean(),
                "size_err": [np.nanmean(size_err[a:b + 1]) for a, b in approaches]}

    lines = ["PARAMETER STUDY", "=" * 15,
             f"frame pairs: {len(w_px)}; reference: window {WINDOW}, area {AREA}, sub-pixel mode",
             "agreement : share of the disparity map within 1 px of the main disparity",
             "jitter    : deviation of the distance from its 7-frame running median, mean (max)",
             "approaches: " + ", ".join(f"frames {a}-{b}" for a, b in approaches), ""]

    lines += [f"Window size (area {AREA}, sub-pixel mode)",
              "  window  agreement  jitter [mm]   mean |d_main - reference| [px]  alarm frames"]
    for w in WINDOWS:
        r = stats((w, AREA, "mode"))
        lines.append(f"  {w:6d}  {r['agreement']:8.1f}%  {r['jitter'][0]:5.1f} ({r['jitter'][1]:4.0f})"
                     f"   {r['abs_diff']:29.2f}  {r['alarm']:12d}")

    lines += ["", f"Central area (window {WINDOW}, sub-pixel mode)",
              "  area  agreement  jitter [mm]   chessboard mean error per approach  alarm frames"]
    for a in AREAS:
        r = stats((WINDOW, a, "mode"))
        errors = "  ".join(f"{e:5.1f}%" for e in r["size_err"])
        lines.append(f"  {a:4d}  {r['agreement']:8.1f}%  {r['jitter'][0]:5.1f} ({r['jitter'][1]:4.0f})"
                     f"   {errors:34s}  {r['alarm']:12d}")

    lines += ["", f"Main disparity estimator (window {WINDOW}, area {AREA})",
              "  estimator      jitter [mm]   mean d_main - reference [px]  alarm frames"]
    for e in ESTIMATORS:
        r = stats((WINDOW, AREA, e))
        lines.append(f"  {e:13s}  {r['jitter'][0]:5.1f} ({r['jitter'][1]:4.0f})   {r['shift']:+28.2f}  {r['alarm']:12d}")

    lines += ["", f"Share of the {AREA} x {AREA} central area covered by the chessboard",
              "(internal corners plus one square per side), reference distance"]
    z_ref = z_mm[reference] / 1000.0
    for n, (a, b) in enumerate(approaches, 1):
        picks = [a] + [next((i for i in range(a, b + 1) if z_ref[i] <= z), None) for z in COVERAGE_AT] + [b]
        picks = sorted({i for i in picks if i is not None})
        lines.append(f"  approach {n}: " + ", ".join(f"{coverage[i]:.0f}% at {z_ref[i]:.2f} m (frame {i})" for i in picks))

    summary = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(summary)
    print("\n" + summary)


if __name__ == "__main__":
    run()
