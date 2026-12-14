"""SAD stereo matching, main disparity, distance."""

import cv2
import numpy as np

from config import BASELINE_MM, DISP_MAX, DISP_MIN, FOCAL_PX


def central_roi(shape, area):
    """(x0, y0, x1, y1) of the area x area square at the centre of an image of this shape."""
    height, width = shape[:2]
    x0, y0 = (width - area) // 2, (height - area) // 2
    return x0, y0, x0 + area, y0 + area


def sad_cost_volume(left, right, roi, d_min, d_max, window):
    """SAD of every roi pixel for every disparity: shape (n_disp, h, w), inf outside the image."""
    x0, y0, x1, y1 = roi
    r = window // 2
    height, width = left.shape
    if window % 2 == 0:
        raise ValueError("window must be odd")
    if x0 - r < 0 or y0 - r < 0 or x1 + r > width or y1 + r > height:
        raise ValueError("ROI plus half window must lie inside the image")

    # Pad the right image so every shift is a plain slice
    pad = max(0, d_max + r - x0)
    right_p = cv2.copyMakeBorder(right, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)

    left_patch = left[y0 - r:y1 + r, x0 - r:x1 + r]
    patch_w = left_patch.shape[1]
    costs = np.empty((d_max - d_min + 1, y1 - y0, x1 - x0), np.float32)
    for i, d in enumerate(range(d_min, d_max + 1)):
        xs = x0 - r - d + pad
        right_patch = right_p[y0 - r:y1 + r, xs:xs + patch_w]
        abs_diff = cv2.absdiff(left_patch, right_patch)
        # Un-normalised box filter = sum over the window
        sums = cv2.boxFilter(abs_diff, cv2.CV_32F, (window, window), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
        costs[i] = sums[r:-r, r:-r]
        outside = r + d - x0
        if outside > 0:
            costs[i, :, :outside] = np.inf
    return costs


def sad_naive(left, right, roi, d_min, d_max, window):
    """SAD with explicit loops, used by --selftest."""
    x0, y0, x1, y1 = roi
    r = window // 2
    lf, rf = left.astype(np.int32), right.astype(np.int32)
    costs = np.full((d_max - d_min + 1, y1 - y0, x1 - x0), np.inf, np.float32)
    for y in range(y0, y1):
        for x in range(x0, x1):
            win_l = lf[y - r:y + r + 1, x - r:x + r + 1]
            for i, d in enumerate(range(d_min, d_max + 1)):
                if x - d - r < 0:
                    break
                win_r = rf[y - r:y + r + 1, x - d - r:x - d + r + 1]
                costs[i, y - y0, x - x0] = np.abs(win_l - win_r).sum()
    return costs


def disparity_map(left, right, roi, window):
    """Disparity with minimum SAD for every roi pixel, range [0, 128]."""
    costs = sad_cost_volume(left, right, roi, DISP_MIN, DISP_MAX, window)
    return (costs.argmin(axis=0) + DISP_MIN).astype(np.int32)


def main_disparity(disparity, estimator="mode"):
    """One disparity for the map: mode (sub-pixel), mean or median."""
    values = disparity.ravel()
    if estimator == "mean":
        return float(values.mean())
    if estimator == "median":
        return float(np.median(values))
    
    # Mode: votes over 3 adjacent bins, result = their centroid
    hist = np.bincount(values, minlength=int(values.max()) + 2).astype(np.float64)
    smooth = np.convolve(hist, [1.0, 1.0, 1.0], mode="same")
    peak = int(smooth.argmax())
    lo, hi = max(0, peak - 1), min(len(hist) - 1, peak + 1)
    bins = np.arange(lo, hi + 1)
    weights = hist[lo:hi + 1]
    return float((bins * weights).sum() / weights.sum())


def disparity_to_distance_mm(d_main):
    """z = b * f / d."""
    if not np.isfinite(d_main) or d_main <= 0:
        return float("nan")
    return BASELINE_MM * FOCAL_PX / d_main
