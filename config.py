"""Project constants."""

from pathlib import Path

# Camera parameters given by the project text: focal length [px], baseline [mm]
FOCAL_PX = 567.2
BASELINE_MM = 92.226

# Disparity range fixed by the project text
DISP_MIN, DISP_MAX = 0, 128

# Matching parameters: SAD window side [px], side of the central square area [px]
WINDOW = 11
AREA = 100

# Alarm distance [m]
ALARM_DISTANCE_M = 0.8

# Chessboard: internal corners (cols, rows), known size [mm]
PATTERN_SIZE = (6, 8)
KNOWN_W_MM = 125.0
KNOWN_H_MM = 178.0

# Paths
HERE = Path(__file__).resolve().parent
DEFAULT_VIDEO_DIR = HERE / "robot-navigation-video"
DEFAULT_OUTPUT_DIR = HERE / "output"
