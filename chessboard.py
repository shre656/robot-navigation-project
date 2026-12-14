"""Chessboard corners and real size W, H."""

import cv2
import numpy as np

from config import FOCAL_PX, KNOWN_H_MM, KNOWN_W_MM, PATTERN_SIZE

FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)


def find_chessboard(gray):
    """Returns (corners in OpenCV order, grid[row, col] sorted top-left first) or None."""
    scale, image = 1.0, gray
    found, corners = cv2.findChessboardCorners(image, PATTERN_SIZE, flags=FLAGS)
    if not found:
        # Small board: retry on a 2x enlarged image
        scale = 2.0
        image = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        found, corners = cv2.findChessboardCorners(image, PATTERN_SIZE, flags=FLAGS)
        
        if not found:
            return None
    cols, rows = PATTERN_SIZE
    corners = corners.astype(np.float32)
    
    # Sub-pixel window below half a square
    square = float(np.median(np.linalg.norm(np.diff(corners.reshape(rows, cols, 2), axis=1), axis=2)))
    half = int(np.clip(round(0.4 * square), 2, 5))
    corners = cv2.cornerSubPix(image, corners, (half, half), (-1, -1), SUBPIX_CRITERIA)
    
    if scale != 1.0:
        corners = ((corners + 0.5) / scale - 0.5).astype(np.float32)
    grid = corners.reshape(rows, cols, 2)
    if grid[0, :, 1].mean() > grid[-1, :, 1].mean():
        grid = grid[::-1]
    if grid[:, 0, 0].mean() > grid[:, -1, 0].mean():
        grid = grid[:, ::-1]
    return corners, grid


def chessboard_pixel_size(grid):
    """(w, h) in pixels between the outer corners, averaged over rows / columns."""
    w = np.linalg.norm(grid[:, -1] - grid[:, 0], axis=1).mean()
    h = np.linalg.norm(grid[-1] - grid[0], axis=1).mean()
    return float(w), float(h)


def measure_chessboard(left, right, z_mm):
    """Returns (board, info): W = z * w / f, H = z * h / f and the errors."""
    board = find_chessboard(left)
    info = {}
    if board is None or not np.isfinite(z_mm):
        return board, info
    w_px, h_px = chessboard_pixel_size(board[1])
    info = {
        "w_px": w_px, "h_px": h_px,
        "W_mm": z_mm * w_px / FOCAL_PX, "H_mm": z_mm * h_px / FOCAL_PX,
    }
    info["W_err_pct"] = 100.0 * (info["W_mm"] - KNOWN_W_MM) / KNOWN_W_MM
    info["H_err_pct"] = 100.0 * (info["H_mm"] - KNOWN_H_MM) / KNOWN_H_MM
    info["board_cx"] = float(board[1][..., 0].mean())
    
    # Diagnostic: disparity of the board from its corners in both views
    board_r = find_chessboard(right)
    if board_r is not None:
        diff = board[1][..., 0] - board_r[1][..., 0]
        info["d_board"] = float(diff.mean())
        info["d_board_left_minus_right"] = float(diff[:, 0].mean() - diff[:, -1].mean())
    return board, info
