"""Improvement 3: main disparity from reliable points only (clear SAD minimum, enough texture).

Run  python improvement3_robust.py  ; results in output_robust/.
"""

import cv2
import numpy as np

from chessboard import measure_chessboard
from config import ALARM_DISTANCE_M, AREA, DEFAULT_VIDEO_DIR, DISP_MAX, DISP_MIN, HERE, WINDOW
from main import BOARD_COLUMNS, stereo_frames, write_csv
from plots import write_plots, write_summary
from stereo import central_roi, disparity_to_distance_mm, main_disparity, sad_cost_volume

# Best SAD at most this fraction of the second best; minimum Moravec interest
UNIQUENESS = 0.9
TEXTURE = 20.0
# Fewer reliable points than this fraction: the two tests are skipped
MIN_FRACTION = 0.05
OUT = HERE / "output_robust"


def moravec_interest(gray, window):
    """Min over the 8 one-pixel shifts of the mean squared difference with the shifted window."""
    g = gray.astype(np.float32)
    interest = None
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)):
        shifted = np.roll(g, (dy, dx), axis=(0, 1))
        msd = cv2.boxFilter((g - shifted) ** 2, -1, (window, window), normalize=True)
        interest = msd if interest is None else np.minimum(interest, msd)
    return interest


def reliable_points(costs, left, roi, window):
    """Mask of the roi points that may vote for the main disparity."""
    x0, y0, x1, y1 = roi
    best_idx = costs.argmin(axis=0)
    best = np.take_along_axis(costs, best_idx[None], axis=0)[0]

    # Minimum inside the range, not on its upper border
    inside = np.isfinite(best) & (best_idx < np.isfinite(costs).sum(axis=0) - 1)

    # Ambiguity: best cost against the best one more than 1 px away
    idx = np.arange(costs.shape[0], dtype=np.int32)[:, None, None]
    competitors = np.where(np.abs(idx - best_idx[None]) <= 1, np.inf, costs)
    unique = best <= UNIQUENESS * competitors.min(axis=0)

    # Texture: Moravec interest of the left image
    m = window // 2 + 1
    ya, yb = max(0, y0 - m), min(left.shape[0], y1 + m)
    xa, xb = max(0, x0 - m), min(left.shape[1], x1 + m)
    interest = moravec_interest(left[ya:yb, xa:xb], window)[y0 - ya:y1 - ya, x0 - xa:x1 - xa]

    robust = inside & unique & (interest >= TEXTURE)
    return robust if robust.mean() >= MIN_FRACTION else inside


def robust_main_disparity(left, right, roi, window):
    """Returns (robust d_main, fraction of points that voted, main-task d_main)."""
    costs = sad_cost_volume(left, right, roi, DISP_MIN, DISP_MAX, window)
    disparity = costs.argmin(axis=0) + DISP_MIN
    mask = reliable_points(costs, left, roi, window)
    return main_disparity(disparity[mask]), float(mask.mean()), main_disparity(disparity)


def run(max_frames=None):
    OUT.mkdir(exist_ok=True)
    rows = []
    frames = stereo_frames(DEFAULT_VIDEO_DIR / "robotL.avi", DEFAULT_VIDEO_DIR / "robotR.avi", OUT / "_cache")
    for index, left, right in frames:
        if max_frames is not None and index >= max_frames:
            break
        roi = central_roi(left.shape, AREA)
        d_main, fraction, d_basic = robust_main_disparity(left, right, roi, WINDOW)
        z_mm = disparity_to_distance_mm(d_main)
        z_m = z_mm / 1000.0
        alarm = int(z_m < ALARM_DISTANCE_M)
        _, board_info = measure_chessboard(left, right, z_mm)

        row = {"frame": index, "d_main_px": d_main, "distance_m": z_m, "alarm": alarm,
               "valid_fraction": fraction, "d_main_basic_px": d_basic,
               "distance_basic_m": disparity_to_distance_mm(d_basic) / 1000.0}
        for key in BOARD_COLUMNS:
            row[key] = board_info.get(key, float("nan"))
        rows.append(row)
        print(f"frame {index:03d} | d_main {d_main:6.2f} px (main task {d_basic:6.2f}) | "
              f"distance {z_m:5.2f} m | {'ALARM' if alarm else 'ok'} | {100 * fraction:3.0f}% of points",
              flush=True)

    write_csv(rows, OUT / "results.csv")
    write_plots(rows, OUT)
    summary = write_summary(rows, OUT)
    comparison = compare(rows)
    (OUT / "comparison.txt").write_text(comparison)
    print("\n" + summary + "\n" + comparison)


def jitter_mm(z):
    """Mean and max deviation from a 7-frame running median [mm]."""
    median = np.array([np.nanmedian(z[max(0, i - 3):i + 4]) for i in range(len(z))])
    dev = 1000.0 * np.abs(z - median)
    return dev.mean(), dev.max()


def compare(rows):
    col = lambda key: np.array([r[key] for r in rows], float)
    robust, basic = jitter_mm(col("distance_m")), jitter_mm(col("distance_basic_m"))
    return "\n".join([
        "IMPROVEMENT 3 - ROBUST MAIN DISPARITY, AGAINST THE MAIN TASK",
        f"points that vote, on average  : {100 * col('valid_fraction').mean():.0f}%",
        f"distance jitter, robust       : {robust[0]:.1f} mm mean, {robust[1]:.0f} mm max",
        f"distance jitter, main task    : {basic[0]:.1f} mm mean, {basic[1]:.0f} mm max",
        f"largest change of distance    : {1000 * np.abs(col('distance_m') - col('distance_basic_m')).max():.0f} mm",
    ]) + "\n"


if __name__ == "__main__":
    run()
