#!/usr/bin/env python3
import argparse
import os
import re
import sys
import cv2

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def inspect_video(path: str) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(path)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return frames, fps, width, height


def main():
    parser = argparse.ArgumentParser(description="Count exact frames in a video file or folder of videos.")
    parser.add_argument(
        "target",
        help="Path to a single video file OR a folder containing video files",
    )
    args = parser.parse_args()

    if not os.path.exists(args.target):
        sys.exit(f"Error: Target path does not exist: {args.target}")

    if os.path.isfile(args.target):
        files = [args.target]
    else:
        files = sorted(
            [
                os.path.join(args.target, f)
                for f in os.listdir(args.target)
                if os.path.splitext(f)[1].lower() in VIDEO_EXTS
            ],
            key=lambda p: natural_key(os.path.basename(p)),
        )

    if not files:
        sys.exit(f"No video files found in: {args.target}")

    total_all = 0
    print(f"{'Filename':<42} | {'Frames':>8} | {'FPS':>7} | {'Duration':>8} | {'Resolution'}")
    print("-" * 86)

    for f in files:
        frames, fps, w, h = inspect_video(f)
        dur = (frames / fps) if fps > 0 else 0.0
        total_all += frames
        print(f"{os.path.basename(f):<42} | {frames:>8} | {fps:>7.2f} | {dur:>7.2f}s | {w}x{h}")

    if len(files) > 1:
        print("-" * 86)
        print(f"{'TOTAL (' + str(len(files)) + ' files)':<42} | {total_all:>8} |")


if __name__ == "__main__":
    main()
