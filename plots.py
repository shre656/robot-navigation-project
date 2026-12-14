"""summary.txt and the figures for the report."""

import numpy as np

from config import ALARM_DISTANCE_M, BASELINE_MM, FOCAL_PX, KNOWN_H_MM, KNOWN_W_MM

DISTANCE_BINS = [(1.6, 9.9), (1.3, 1.6), (1.0, 1.3), (0.8, 1.0), (0.6, 0.8), (0.0, 0.6)]


def column(rows, key, dtype=float):
    return np.array([r[key] for r in rows], dtype)


def find_approaches(distance, min_drop=0.4):
    """Frame intervals (peak, low) where the distance drops by more than min_drop m."""
    n = len(distance)
    d = np.array([np.nanmedian(distance[max(0, i - 4):i + 5]) for i in range(n)])
    approaches, i = [], 0
    while i < n - 1:
        start = i
        # Climb to the local maximum, then descend to the local minimum
        while i < n - 1 and d[i + 1] >= d[i] - 0.02 and not (d[i + 1] < d[start:i + 1].max() - 0.1):
            i += 1
        peak = start + int(np.argmax(d[start:i + 1]))
        j = peak
        low = peak
        while j < n - 1 and d[j + 1] <= d[low] + 0.1:
            j += 1
            if d[j] < d[low]:
                low = j
        if d[peak] - d[low] >= min_drop:
            approaches.append((peak, low))
        i = max(low, i + 1)
    return approaches


def write_summary(rows, out_dir):
    """Alarm intervals and chessboard accuracy per approach; returns the text."""
    frame = column(rows, "frame", int)
    z = column(rows, "distance_m")
    W, H = column(rows, "W_mm"), column(rows, "H_mm")
    alarm = column(rows, "alarm", bool)
    d_board = column(rows, "d_board")
    skew = column(rows, "d_board_left_minus_right")
    board_cx = column(rows, "board_cx")

    lines = ["STEREO ROBOT NAVIGATION - SUMMARY", "=" * 34,
             f"frame pairs processed      : {len(rows)}",
             f"distance range             : {np.nanmin(z):.2f} m .. {np.nanmax(z):.2f} m",
             f"frames in alarm (< {ALARM_DISTANCE_M} m)  : {int(alarm.sum())}"]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], alarm.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        lines.append(f"  alarm from frame {frame[a]} to {frame[b - 1]} (min {np.nanmin(z[a:b]):.2f} m)")
    lines.append(f"chessboard found in        : {int(np.isfinite(W).sum())} frames")

    # Diagnostics from the board's own corner disparity
    with np.errstate(invalid="ignore", divide="ignore"):
        z_board = BASELINE_MM * FOCAL_PX / d_board / 1000.0
        dz_pct = 100.0 * (z - z_board) / z_board
        W_ref = BASELINE_MM * column(rows, "w_px") / d_board
        H_ref = BASELINE_MM * column(rows, "h_px") / d_board

    approaches = find_approaches(z)
    for k, (a, b) in enumerate(approaches, 1):
        lines += ["", f"Approach {k}: frames {frame[a]}-{frame[b]}, {z[a]:.2f} m -> {z[b]:.2f} m",
                  "  distance [m]    n   W [mm]  H [mm]   err W   err H  mean|err| |  dz [%]  skew [px]  offset [px]   W* [mm]  H* [mm]"]
        sel = np.zeros(len(rows), bool)
        sel[a:b + 1] = True
        for lo, hi in DISTANCE_BINS:
            m = sel & (z >= lo) & (z < hi) & np.isfinite(W)
            if not m.any():
                continue
            ew = 100 * (W[m].mean() - KNOWN_W_MM) / KNOWN_W_MM
            eh = 100 * (H[m].mean() - KNOWN_H_MM) / KNOWN_H_MM
            mean_abs = np.mean((np.abs(W[m] - KNOWN_W_MM) / KNOWN_W_MM + np.abs(H[m] - KNOWN_H_MM) / KNOWN_H_MM) / 2) * 100
            label = f"{lo:.1f} - {hi:.1f}" if hi < 9 else f"> {lo:.1f}"
            lines.append(f"  {label:11s} {int(m.sum()):4d}   {W[m].mean():6.1f}  {H[m].mean():6.1f}  {ew:+5.1f}%  {eh:+5.1f}%   {mean_abs:5.1f}%   |"
                         f"  {np.nanmean(dz_pct[m]):+5.1f}    {np.nanmean(skew[m]):+6.2f}      {np.nanmean(board_cx[m]) - 320:+5.0f}       {np.nanmean(W_ref[m]):6.1f}   {np.nanmean(H_ref[m]):6.1f}")
    if approaches:
        lines += ["",
                  "  W, H    : chessboard size from the distance z of the central area (project formulas)",
                  "  dz      : z of the central area minus the distance of the board itself, measured from",
                  "            the disparity of its corners in the two views (diagnostic)",
                  "  skew    : corner disparity of the left column minus the right column of the board;",
                  "            0 when the board is parallel to the image plane",
                  "  offset  : horizontal position of the board centre with respect to the image centre",
                  "  W*, H*  : size obtained with the board's own corner disparity instead of z (diagnostic)"]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(text)
    return text


def write_plots(rows, out_dir):
    """distance.png and chessboard.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = column(rows, "frame", int)
    z = column(rows, "distance_m")
    W, H = column(rows, "W_mm"), column(rows, "H_mm")
    alarm = column(rows, "alarm", bool)
    approaches = find_approaches(z)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(frame, z, color="tab:blue", lw=1.5, label="distance")
    ax.axhline(ALARM_DISTANCE_M, color="tab:red", ls="--", lw=1, label=f"alarm threshold {ALARM_DISTANCE_M} m")
    ax.fill_between(frame, 0, 1, where=alarm, transform=ax.get_xaxis_transform(), color="tab:red", alpha=0.15,
                    label="alarm")
    ax.set(xlabel="frame", ylabel="distance from the obstacle [m]", title="Distance of the frontal obstacle")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "distance.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(frame, W, ".", ms=3, color="tab:blue", label="W estimated")
    axes[0].plot(frame, H, ".", ms=3, color="tab:orange", label="H estimated")
    axes[0].axhline(KNOWN_W_MM, color="tab:blue", ls="--", lw=1, label="W known 125 mm")
    axes[0].axhline(KNOWN_H_MM, color="tab:orange", ls="--", lw=1, label="H known 178 mm")
    for k, (a, b) in enumerate(approaches, 1):
        axes[0].axvspan(frame[a], frame[b], color="grey", alpha=0.15)
        axes[0].text((frame[a] + frame[b]) / 2, 0.03, f"approach {k}", ha="center",
                     transform=axes[0].get_xaxis_transform(), fontsize=8)
    axes[0].set(xlabel="frame", ylabel="mm", title="Chessboard size per frame")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    colours = ["tab:green", "tab:purple", "tab:brown", "tab:pink"]
    for k, (a, b) in enumerate(approaches, 1):
        err = (np.abs(W[a:b + 1] - KNOWN_W_MM) / KNOWN_W_MM + np.abs(H[a:b + 1] - KNOWN_H_MM) / KNOWN_H_MM) * 50
        axes[1].plot(z[a:b + 1], err, ".", ms=4, color=colours[(k - 1) % 4], label=f"approach {k}")
    axes[1].invert_xaxis()
    axes[1].set(xlabel="distance [m]  (vehicle getting closer ->)", ylabel="mean |error| of W and H [%]",
                title="Chessboard size error vs distance")
    axes[1].grid(alpha=0.3)
    if approaches:
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "chessboard.png", dpi=130)
    plt.close(fig)
