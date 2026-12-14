#!/usr/bin/env python3
"""Stereo robot navigation: reads the two videos, loops over the frame pairs, writes the outputs.

Run  python main.py --help  for the options.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np

from chessboard import measure_chessboard
from config import ALARM_DISTANCE_M, AREA, DEFAULT_OUTPUT_DIR, DEFAULT_VIDEO_DIR, WINDOW
from display import VideoSink, ffmpeg_exe, render_frame
from plots import write_plots, write_summary
from stereo import central_roi, disparity_map, disparity_to_distance_mm, main_disparity, sad_cost_volume, sad_naive

BOARD_COLUMNS = ("w_px", "h_px", "W_mm", "H_mm", "W_err_pct", "H_err_pct",
                 "board_cx", "d_board", "d_board_left_minus_right")


def open_video(path, cache_dir, force_transcode=False):
    """Open a video; if OpenCV cannot decode it, convert it once to lossless FFV1."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    
    if not force_transcode:
        cap = cv2.VideoCapture(str(path))
        ok, _ = cap.read()
        
        cap.release()
        
        if ok:
            return cv2.VideoCapture(str(path))

    ffmpeg = ffmpeg_exe()
    
    if ffmpeg is None:
        raise RuntimeError(
            f"OpenCV cannot decode {path.name} and no ffmpeg binary was found. "
            "Install the pinned requirements (they include imageio-ffmpeg).")
        
    cache_dir.mkdir(parents=True, exist_ok=True)
    converted = cache_dir / (path.stem + "_ffv1.mkv")
    
    if not converted.is_file():
        print(f"[video] transcoding {path.name} -> {converted.name} (lossless)")
        tmp = converted.with_suffix(".part.mkv")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path),
                        "-c:v", "ffv1", "-pix_fmt", "gray", str(tmp)], check=True)
        tmp.replace(converted)
        
    cap = cv2.VideoCapture(str(converted))
    
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {converted}")
    return cap


def stereo_frames(left_path, right_path, cache_dir, force_transcode=False):
    """Yield (index, left_gray, right_gray) for every frame pair."""
    cap_l = open_video(left_path, cache_dir, force_transcode)
    cap_r = open_video(right_path, cache_dir, force_transcode)
    try:
        index = 0
        while True:
            ok_l, frame_l = cap_l.read()
            ok_r, frame_r = cap_r.read()
            if not (ok_l and ok_r):
                break
            yield (index,
                   cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY),
                   cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY))
            index += 1
    finally:
        cap_l.release()
        cap_r.release()


def process(args):
    """Main loop; returns one result row per frame pair."""
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    sink = None
    roi = None
    started = time.time()

    for index, left, right in stereo_frames(args.left, args.right, args.out / "_cache",
                                            args.force_transcode):
        if args.max_frames is not None and index >= args.max_frames:
            break

        if roi is None:
            roi = central_roi(left.shape, args.area)

        # Steps 1-2: disparity map of the central area, main disparity
        disparity = disparity_map(left, right, roi, args.window)
        d_main = main_disparity(disparity, args.estimator)

        # Steps 3-4: distance and alarm
        z_mm = disparity_to_distance_mm(d_main)
        z_m = z_mm / 1000.0
        alarm = bool(np.isfinite(z_m) and z_m < ALARM_DISTANCE_M)

        # Step 5: chessboard size
        board, board_info = measure_chessboard(left, right, z_mm)

        row = {"frame": index, "d_main_px": d_main, "distance_m": z_m, "alarm": int(alarm)}
        for key in BOARD_COLUMNS:
            row[key] = board_info.get(key, float("nan"))
        rows.append(row)

        msg = f"frame {index:03d} | d_main {d_main:6.2f} px | distance {z_m:5.2f} m"
        msg += " | ALARM: obstacle closer than 0.8 m" if alarm else " | ok"
        if board_info:
            msg += f" | chessboard {board_info['W_mm']:6.1f} x {board_info['H_mm']:6.1f} mm"
        print(msg, flush=True)

        if args.show or not args.no_video:
            canvas = render_frame(index, left, roi, disparity, d_main, z_m, alarm, board, board_info)
            if not args.no_video:
                if sink is None:
                    sink = VideoSink(args.out / "annotated.mp4", 15.0,
                                     (canvas.shape[1], canvas.shape[0]))
                sink.write(canvas)
            if args.show:
                cv2.imshow("Stereo robot navigation (q to quit)", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    if sink is not None:
        sink.close()
    if args.show:
        cv2.destroyAllWindows()
    if not rows:
        raise RuntimeError("no frame pair could be read")
    print(f"\nprocessed {len(rows)} frame pairs in {time.time() - started:.1f} s")
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


def selftest(args):
    """Fast SAD must equal the explicit-loop SAD on a real frame pair."""
    _, left, right = next(stereo_frames(args.left, args.right, args.out / "_cache"))
    for roi, d_max, what in (((300, 230, 316, 242), 128, "interior"),
                             ((20, 230, 30, 236), 64, "image border")):
        fast = sad_cost_volume(left, right, roi, 0, d_max, args.window)
        slow = sad_naive(left, right, roi, 0, d_max, args.window)
        assert np.array_equal(fast, slow), f"fast SAD differs from the loop SAD ({what})"
    print("selftest passed: box-filter SAD == explicit-loop SAD (interior and image border)")

#by AI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Stereo robot navigation: obstacle distance from SAD stereo matching.")
    p.add_argument("--left", type=Path, default=DEFAULT_VIDEO_DIR / "robotL.avi", help="left (reference) video")
    p.add_argument("--right", type=Path, default=DEFAULT_VIDEO_DIR / "robotR.avi", help="right video")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="output folder")
    p.add_argument("--area", type=int, default=AREA, help=f"side of the central square area [px] (default {AREA})")
    p.add_argument("--window", type=int, default=WINDOW, help=f"SAD window side, odd (default {WINDOW})")
    p.add_argument("--estimator", choices=("mode", "mean", "median"), default="mode",
                   help="how the main disparity is taken from the map (default mode)")
    p.add_argument("--show", action="store_true", help="show the annotated frames in a window while processing")
    p.add_argument("--no-video", action="store_true", help="do not write output/annotated.mp4")
    p.add_argument("--max-frames", type=int, default=None, help="process only the first N frame pairs")
    p.add_argument("--selftest", action="store_true", help="verify the SAD implementation and exit")
    p.add_argument("--force-transcode", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.window % 2 == 0 or args.window < 3:
        p.error("--window must be an odd number >= 3")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        selftest(args)
        return 0
    rows = process(args)
    write_csv(rows, args.out / "results.csv")
    write_plots(rows, args.out)
    print()
    print(write_summary(rows, args.out))
    print(f"outputs written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
