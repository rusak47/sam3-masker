#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
import cv2


def main():
    parser = argparse.ArgumentParser(description="Split a video into exact N-frame MP4 segments.")
    parser.add_argument(
        "--video", "-i",
        default="/home/lxc_media/lxc-messangers-mount/sample01-trimmed.mp4",
        help="Path to input video file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="~/Documents/sam3-masker/input/video",
        help="Directory to save split seg_<START>_<END>.mp4 files"
    )
    parser.add_argument(
        "--frames", "-f",
        type=int,
        default=600,
        help="Number of frames per split segment (default: 600)"
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=14,
        help="H.264 CRF quality (lower = higher quality, default: 14)"
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Preview split ranges and output filenames without encoding"
    )
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        sys.exit(f"Error: Input video not found: {args.video}")

    if args.frames <= 0:
        sys.exit("Error: --frames must be a positive integer.")

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if total_frames <= 0:
        sys.exit("Error: Could not read frame count from input video.")

    print(f"Input : {args.video} ({width}x{height} @ {fps:.2f} FPS, {total_frames} total frames)")
    print(f"Split : {args.frames} frames per segment -> {args.output_dir}")

    if not args.dry_run:
        os.makedirs(args.output_dir, exist_ok=True)

    seg_idx = 0
    for start in range(0, total_frames, args.frames):
        end = min(start + args.frames, total_frames)
        count = end - start
        out_path = os.path.join(args.output_dir, f"seg_{start}_{end}.mp4")

        if args.dry_run:
            print(f"[DRY RUN] Part {seg_idx}: frames {start}..{end - 1} ({count} frames) -> {out_path}")
        else:
            print(f"Encoding Part {seg_idx}: frames {start}..{end - 1} ({count} frames) -> {out_path}")
            cmd = [
                "ffmpeg", "-nostdin", "-y", "-i", args.video,
                "-vf", f"select='between(n\\,{start}\\,{end - 1})',setpts=PTS-STARTPTS",
                "-c:v", "libx264", "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-an",
                out_path,
            ]
            subprocess.run(cmd, check=True)

        seg_idx += 1

    print(f"Done! {'Previewed' if args.dry_run else 'Created'} {seg_idx} segment(s).")


if __name__ == "__main__":
    main()
