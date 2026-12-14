"""Annotated frame and video writer."""

import shutil
import subprocess

import cv2
import numpy as np

from config import ALARM_DISTANCE_M, DISP_MAX, PATTERN_SIZE

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, WHITE, GREY = (80, 220, 80), (40, 40, 235), (255, 255, 255), (150, 150, 150)
PANEL_W, MAP_SIZE = 320, 288


def ffmpeg_exe():
    """ffmpeg from imageio-ffmpeg, else from PATH, else None."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def colour_disparity(disparity, size):
    """Blue = far, red = near."""
    scaled = np.clip(disparity * (255.0 / DISP_MAX), 0, 255).astype(np.uint8)
    colour = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    return cv2.resize(colour, (size, size), interpolation=cv2.INTER_NEAREST)


def draw_panel(height, disparity, d_main):
    """Side panel: disparity map of the central area and its colour scale."""
    panel = np.full((height, PANEL_W, 3), 25, np.uint8)
    x = (PANEL_W - MAP_SIZE) // 2
    cv2.putText(panel, "disparity map (central area)", (x, 30), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    panel[44:44 + MAP_SIZE, x:x + MAP_SIZE] = colour_disparity(disparity, MAP_SIZE)

    y = 44 + MAP_SIZE + 24
    ramp = np.linspace(0, 255, MAP_SIZE).astype(np.uint8)[None, :].repeat(12, axis=0)
    panel[y:y + 12, x:x + MAP_SIZE] = cv2.applyColorMap(ramp, cv2.COLORMAP_JET)
    cv2.putText(panel, "0 px (far)", (x, y + 30), FONT, 0.4, GREY, 1, cv2.LINE_AA)
    cv2.putText(panel, f"{DISP_MAX} px (near)", (x + MAP_SIZE - 96, y + 30), FONT, 0.4, GREY, 1, cv2.LINE_AA)
    cv2.putText(panel, f"main disparity {d_main:.1f} px", (x, y + 64), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    return panel


def render_frame(index, left, roi, disparity, d_main, z_m, alarm, board, board_info):
    """Left frame with distance, alarm and chessboard overlays, plus the disparity panel."""
    frame = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = roi
    if board is not None:
        cv2.drawChessboardCorners(frame, PATTERN_SIZE, board[0], True)
    colour = RED if alarm else GREEN
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), colour, 2)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), (0, 0, 0), -1)
    dist_txt = f"distance {z_m:.2f} m" if np.isfinite(z_m) else "distance n/a"
    cv2.putText(frame, dist_txt, (10, 24), FONT, 0.75, colour, 2, cv2.LINE_AA)
    cv2.putText(frame, f"frame {index:03d}   d_main {d_main:5.1f} px", (10, 46), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
    if alarm:
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), RED, 6)
        cv2.putText(frame, f"ALARM  < {ALARM_DISTANCE_M} m", (360, 26), FONT, 0.8, RED, 2, cv2.LINE_AA)
    if board_info:
        cv2.rectangle(frame, (0, frame.shape[0] - 26), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(frame, "chessboard W x H = {W_mm:.1f} x {H_mm:.1f} mm  (known 125 x 178)".format(**board_info),
                    (10, frame.shape[0] - 8), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    return np.hstack([frame, draw_panel(frame.shape[0], disparity, d_main)])


class VideoSink:
    """H.264 through ffmpeg; OpenCV MPEG-4 writer if ffmpeg is missing."""

    def __init__(self, path, fps, size):
        self.proc, self.writer = None, None
        width, height = size
        ffmpeg = ffmpeg_exe()
        if ffmpeg is not None:
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            except OSError:
                self.proc = None
        if self.proc is None:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame):
        if self.proc is not None:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.writer.write(frame)

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.writer.release()
