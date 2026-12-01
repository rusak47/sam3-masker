#!/usr/bin/env python3
import argparse
import glob
import os
import re
import subprocess
import sys
import cv2


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def get_frame_count(path: str) -> int:
    cap = cv2.VideoCapture(path)
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return cnt


def write_chunk(out_file: str, total_frames: int, files: list[str], dry_run: bool):
    if dry_run:
        print("-" * 60)
        print(f"[DRY RUN] Output: {out_file} ({len(files)} parts, {total_frames} frames)")
        for f in files:
            print(f"  -> {f} ({get_frame_count(f)} frames)")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    list_file = out_file + ".concat.txt"
    with open(list_file, "w", encoding="utf-8") as lf:
        for f in files:
            lf.write(f"file '{os.path.abspath(f)}'\n")

    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out_file],
        check=True,
    )
    os.remove(list_file)
    print(f"Concatenated {len(files)} segment(s) ({total_frames} frames) into: {out_file}")


def process_group(files: list[str], out_file: str, target_frames: int | None, dry_run: bool):
    if not files:
        return

    if not target_frames:
        tot = sum(get_frame_count(f) for f in files)
        write_chunk(out_file, tot, files, dry_run)
        return

    stem, ext = os.path.splitext(out_file)
    idx, acc, batch = 0, 0, []
    for f in files:
        fc = get_frame_count(f)
        if acc > 0 and (acc + fc) > target_frames:
            write_chunk(f"{stem}_{target_frames}f_pt{idx}{ext}", acc, batch, dry_run)
            idx += 1
            batch, acc = [], 0
        batch.append(f)
        acc += fc

    if batch:
        write_chunk(f"{stem}_{target_frames}f_pt{idx}{ext}", acc, batch, dry_run)


def main():
    parser = argparse.ArgumentParser(description="Concatenate SAM3 mask segments by exact frame count.")
    parser.add_argument("seg_dir", help="Directory containing SAM3 segment parts")
    parser.add_argument("output", nargs="?", default="mask_output2.mp4", help="Base output MP4 path")
    parser.add_argument(
        "target",
        nargs="?",
        default="combined",
        choices=["combined", "0", "1", "2", "3", "4", "all"],
        help="Which mask track to concatenate (default: combined)",
    )
    parser.add_argument(
        "--frames", "-f",
        type=int,
        default=600,
        help="Target frame count per output chunk (default: 600; set 0 to merge all into one file)",
    )
    parser.add_argument("--dry-run", "-n", action="store_true", help="Preview grouping without writing files")
    args = parser.parse_args()

    if not os.path.isdir(args.seg_dir):
        sys.exit(f"Error: Directory not found: {args.seg_dir}")

    out_abs = os.path.abspath(args.output)
    all_mp4 = sorted(glob.glob(os.path.join(args.seg_dir, "*.mp4")), key=natural_key)

    def match_combined():
        return [f for f in all_mp4 if "_pt" in os.path.basename(f) and "_obj" not in os.path.basename(f)]

    def match_obj(oid: str):
        return [f for f in all_mp4 if f"_obj{oid}_" in os.path.basename(f)]

    tf = args.frames if args.frames > 0 else None
    if args.target in ("combined", "0"):
        process_group(match_combined(), out_abs, tf, args.dry_run)
    elif args.target in ("1", "2", "3", "4"):
        process_group(match_obj(args.target), out_abs, tf, args.dry_run)
    elif args.target == "all":
        stem, ext = os.path.splitext(out_abs)
        process_group(match_combined(), out_abs, tf, args.dry_run)
        for oid in ("1", "2", "3", "4"):
            process_group(match_obj(oid), f"{stem}_obj{oid}{ext}", tf, args.dry_run)


if __name__ == "__main__":
    main()
