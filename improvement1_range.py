"""Improvement 1: moving disparity range [o, o + 64] centred on the previous main disparity.

Run  python improvement1_range.py  ; results in output_range/.
"""

import time

import numpy as np

from config import ALARM_DISTANCE_M, AREA, DEFAULT_VIDEO_DIR, DISP_MAX, DISP_MIN, HERE, WINDOW
from main import stereo_frames, write_csv
from stereo import central_roi, disparity_map, disparity_to_distance_mm, main_disparity, sad_cost_volume

SPAN = 64
OUT = HERE / "output_range"


def moving_range(previous, limit):
    """[o, o + 64] with the previous d_main at the centre; [0, 128] when there is none."""
    if not np.isfinite(previous):
        return DISP_MIN, DISP_MAX
    o = int(round(previous)) - SPAN // 2
    o = max(0, min(o, limit - SPAN))
    return o, o + SPAN


def run(max_frames=None):
    OUT.mkdir(exist_ok=True)
    rows = []
    previous = float("nan")
    t_moving = t_fixed = 0.0
    frames = stereo_frames(DEFAULT_VIDEO_DIR / "robotL.avi", DEFAULT_VIDEO_DIR / "robotR.avi", OUT / "_cache")
    for index, left, right in frames:
        if max_frames is not None and index >= max_frames:
            break
        roi = central_roi(left.shape, AREA)
        # Largest shift that keeps the window inside the right image
        limit = roi[0] - WINDOW // 2

        d_min, d_max = moving_range(previous, limit)
        t0 = time.perf_counter()
        costs = sad_cost_volume(left, right, roi, d_min, d_max, WINDOW)
        d_main = main_disparity(costs.argmin(axis=0) + d_min)
        t_moving += time.perf_counter() - t0

        # Main disparity on the border of the range: search [0, 128] in the next frame
        lost = d_main >= d_max - 1 or (d_min > 0 and d_main <= d_min + 1)
        previous = float("nan") if lost else d_main

        # Main task result, for comparison
        t0 = time.perf_counter()
        d_fixed = main_disparity(disparity_map(left, right, roi, WINDOW))
        t_fixed += time.perf_counter() - t0

        z_m = disparity_to_distance_mm(d_main) / 1000.0
        alarm = int(z_m < ALARM_DISTANCE_M)
        rows.append({"frame": index, "d_min": d_min, "d_max": d_max, "d_main_px": d_main,
                     "distance_m": z_m, "alarm": alarm, "d_main_fixed_px": d_fixed,
                     "alarm_fixed": int(disparity_to_distance_mm(d_fixed) / 1000.0 < ALARM_DISTANCE_M)})
        print(f"frame {index:03d} | range [{d_min:3d}, {d_max:3d}] | d_main {d_main:6.2f} px | "
              f"distance {z_m:5.2f} m | {'ALARM' if alarm else 'ok'}", flush=True)

    write_csv(rows, OUT / "results.csv")
    summary = summarise(rows, t_moving, t_fixed)
    (OUT / "summary.txt").write_text(summary)
    plot(rows)
    print("\n" + summary)


def summarise(rows, t_moving, t_fixed):
    col = lambda key: np.array([r[key] for r in rows], float)
    diff = np.abs(col("d_main_px") - col("d_main_fixed_px"))
    moving = col("d_max") - col("d_min") == SPAN
    top = int(np.argmax(np.where(moving, col("d_max"), -1)))
    return "\n".join([
        "IMPROVEMENT 1 - MOVING DISPARITY RANGE",
        f"frame pairs                         : {len(rows)}",
        f"frames searched over [0, 128]       : {int((~moving).sum())}",
        f"highest range reached               : [{rows[top]['d_min']}, {rows[top]['d_max']}] at frame {rows[top]['frame']}",
        f"main disparity vs fixed range       : max difference {diff.max():.2f} px, mean {diff.mean():.3f} px",
        f"frames differing by more than 0.5 px: {int((diff > 0.5).sum())}",
        f"alarm frames, moving / fixed range  : {int(col('alarm').sum())} / {int(col('alarm_fixed').sum())}"
        f" ({int((col('alarm') != col('alarm_fixed')).sum())} frames disagree)",
        f"matching time per frame             : {1000 * t_moving / len(rows):.1f} ms moving, "
        f"{1000 * t_fixed / len(rows):.1f} ms fixed",
    ]) + "\n"


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = lambda key: np.array([r[key] for r in rows], float)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(col("frame"), col("d_min"), col("d_max"), color="tab:blue", alpha=0.15, label="range searched")
    ax.plot(col("frame"), col("d_main_px"), color="tab:blue", lw=1.5, label="main disparity, moving range")
    ax.plot(col("frame"), col("d_main_fixed_px"), color="black", lw=0.8, ls="--", label="main disparity, fixed [0, 128]")
    ax.axhline(DISP_MAX, color="tab:red", lw=1, ls=":", label="limit of the fixed range")
    ax.set(xlabel="frame", ylabel="disparity [px]", title="Moving disparity range")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "range.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    run()
