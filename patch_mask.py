import os
import sys
import cv2
import torch
import shutil
import argparse
import tempfile
import numpy as np

sys.path.insert(0, os.path.abspath("samurai/sam2"))
from sam2.build_sam import build_sam2_video_predictor

CHECKPOINT = "checkpoints/sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
CONTEXT_PAD = 10
LOGIT_THRESHOLD = -1.5

def parse_ts_to_frame(ts_str, fps, total_frames):
    parts = ts_str.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Timestamp '{ts_str}' must be in mm:sec:ms format (e.g., 00:04:250)")
    minutes, seconds, millis = int(parts[0]), int(parts[1]), int(parts[2])
    total_seconds = minutes * 60.0 + seconds + (millis / 1000.0)
    frame_idx = int(round(total_seconds * fps))
    return max(0, min(total_frames - 1, frame_idx))

parser = argparse.ArgumentParser(description="Patch a timestamp range in an existing SAMURAI mask video.")
parser.add_argument("start", help="Start timestamp in mm:sec:ms (e.g., 00:04:250)")
parser.add_argument("end", help="End timestamp in mm:sec:ms (e.g., 00:06:100)")
parser.add_argument("--video", default="input.mp4", help="Source video path (default: input.mp4)")
parser.add_argument("--mask", default="mask_output.mp4", help="Existing mask to patch (default: mask_output.mp4)")
parser.add_argument("--out", default="mask_patched.mp4", help="Output mask path (default: mask_patched.mp4)")
parser.add_argument("--in-place", action="store_true", help="Overwrite --mask directly after patching")
args = parser.parse_args()

cap = cv2.VideoCapture(args.video)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

start_frame = parse_ts_to_frame(args.start, fps, total_frames)
end_frame = parse_ts_to_frame(args.end, fps, total_frames)
if end_frame < start_frame:
    raise ValueError("End timestamp must be after start timestamp.")

slice_start = max(0, start_frame - CONTEXT_PAD)
slice_end = min(total_frames - 1, end_frame + CONTEXT_PAD)
slice_len = slice_end - slice_start + 1

print(f"Patching frames {start_frame} -> {end_frame} (context {slice_start} -> {slice_end} @ {fps:.2f} fps)")

current_rel_frame = start_frame - slice_start
current_obj_id = 1
all_prompts = {}

obj_meta = {
    1: {"color": (0, 255, 0),   "name": "ID 1 (Person)"},
    2: {"color": (255, 200, 0), "name": "ID 2 (Sword A)"},
    3: {"color": (255, 0, 255), "name": "ID 3 (Sword B)"},
}

def get_frame_prompts(rel_idx):
    if rel_idx not in all_prompts:
        all_prompts[rel_idx] = {
            1: {"points": [], "labels": []},
            2: {"points": [], "labels": []},
            3: {"points": [], "labels": []},
        }
    return all_prompts[rel_idx]

def load_rel_frame(rel_idx):
    abs_idx = slice_start + rel_idx
    cap.set(cv2.CAP_PROP_POS_FRAMES, abs_idx)
    ret, frm = cap.read()
    if not ret:
        raise RuntimeError(f"Could not read frame {abs_idx}")
    return frm

base_frame = load_rel_frame(current_rel_frame)

def redraw():
    display = base_frame.copy()
    f_prompts = get_frame_prompts(current_rel_frame)
    for oid, data in f_prompts.items():
        for (px, py), lbl in zip(data["points"], data["labels"]):
            color = obj_meta[oid]["color"] if lbl == 1 else (0, 0, 255)
            cv2.circle(display, (int(px), int(py)), 6, color, -1)
            cv2.putText(display, str(oid), (int(px) + 8, int(py) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    abs_curr = slice_start + current_rel_frame
    active_name = obj_meta[current_obj_id]["name"]
    cv2.putText(display, f"Global Frame: {abs_curr} (Patch {start_frame}-{end_frame}) | Active: {active_name}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(display, "[1/2/3]:Target | LMB:Keep RMB:Exclude | Q/E:+-1f A/D:+-5f | R:Clear | ENTER:Patch",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)
    cv2.imshow("SAMURAI Segment Patcher", display)

def on_mouse(event, x, y, flags, param):
    f_prompts = get_frame_prompts(current_rel_frame)
    if event == cv2.EVENT_LBUTTONDOWN:
        f_prompts[current_obj_id]["points"].append([float(x), float(y)])
        f_prompts[current_obj_id]["labels"].append(1)
        redraw()
    elif event == cv2.EVENT_RBUTTONDOWN:
        f_prompts[current_obj_id]["points"].append([float(x), float(y)])
        f_prompts[current_obj_id]["labels"].append(0)
        redraw()

cv2.namedWindow("SAMURAI Segment Patcher", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("SAMURAI Segment Patcher", on_mouse)
redraw()

while True:
    key = cv2.waitKey(20) & 0xFF
    has_any_points = any(
        len(d["points"]) > 0 for objs in all_prompts.values() for d in objs.values()
    )

    if key in (13, 32) and has_any_points:
        break
    elif key in (ord('1'), ord('2'), ord('3')):
        current_obj_id = int(chr(key))
        redraw()
    elif key == ord('r'):
        for d in get_frame_prompts(current_rel_frame).values():
            d["points"].clear()
            d["labels"].clear()
        redraw()
    elif key == ord('d'):
        current_rel_frame = min(slice_len - 1, current_rel_frame + 5)
        base_frame = load_rel_frame(current_rel_frame)
        redraw()
    elif key == ord('a'):
        current_rel_frame = max(0, current_rel_frame - 5)
        base_frame = load_rel_frame(current_rel_frame)
        redraw()
    elif key == ord('e'):
        current_rel_frame = min(slice_len - 1, current_rel_frame + 1)
        base_frame = load_rel_frame(current_rel_frame)
        redraw()
    elif key == ord('q'):
        current_rel_frame = max(0, current_rel_frame - 1)
        base_frame = load_rel_frame(current_rel_frame)
        redraw()
    elif key == 27:
        cap.release()
        cv2.destroyAllWindows()
        exit()

cv2.destroyAllWindows()

temp_dir = tempfile.mkdtemp(prefix="samurai_patch_")
print(f"Extracting {slice_len} frames for patch...")
for rel_i in range(slice_len):
    cap.set(cv2.CAP_PROP_POS_FRAMES, slice_start + rel_i)
    ret, frm = cap.read()
    if ret:
        cv2.imwrite(os.path.join(temp_dir, f"{rel_i:05d}.jpg"), frm)
cap.release()

try:
    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device="cuda")

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(
            video_path=temp_dir,
            offload_video_to_cpu=True,
            async_loading_frames=True,
        )

        first_rel_frame = None
        for rel_f in sorted(all_prompts.keys()):
            for oid, data in all_prompts[rel_f].items():
                if len(data["points"]) > 0:
                    if first_rel_frame is None:
                        first_rel_frame = rel_f
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=rel_f,
                        obj_id=oid,
                        points=np.array(data["points"], dtype=np.float32),
                        labels=np.array(data["labels"], dtype=np.int32),
                    )

        patched_segments = {}
        kernel = np.ones((3, 3), np.uint8)

        for out_rel_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
            state, start_frame_idx=first_rel_frame
        ):
            combined = np.zeros((height, width), dtype=bool)
            for i in range(len(out_obj_ids)):
                m = (out_mask_logits[i, 0] > LOGIT_THRESHOLD).cpu().numpy().astype(np.uint8)
                m = cv2.dilate(m, kernel, iterations=1)
                combined |= m.astype(bool)
            patched_segments[slice_start + out_rel_idx] = (combined.astype(np.uint8) * 255)

        if first_rel_frame > 0:
            for out_rel_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                state, start_frame_idx=first_rel_frame, reverse=True
            ):
                combined = np.zeros((height, width), dtype=bool)
                for i in range(len(out_obj_ids)):
                    m = (out_mask_logits[i, 0] > LOGIT_THRESHOLD).cpu().numpy().astype(np.uint8)
                    m = cv2.dilate(m, kernel, iterations=1)
                    combined |= m.astype(bool)
                patched_segments[slice_start + out_rel_idx] = (combined.astype(np.uint8) * 255)

    final_out_path = args.mask if args.in_place else args.out
    temp_out_path = final_out_path + ".tmp.mp4"

    cap_old = cv2.VideoCapture(args.mask)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_out_path, fourcc, fps, (width, height), isColor=False)

    for global_idx in range(total_frames):
        ret, old_frm = cap_old.read()
        if not ret:
            break
        if start_frame <= global_idx <= end_frame and global_idx in patched_segments:
            out.write(patched_segments[global_idx])
        else:
            gray = cv2.cvtColor(old_frm, cv2.COLOR_BGR2GRAY) if old_frm.ndim == 3 else old_frm
            out.write(gray)

    cap_old.release()
    out.release()

    if args.in_place:
        backup_path = f"{args.mask}.{start_frame}-{end_frame}.bak"
        shutil.copy2(args.mask, backup_path)
        print(f"Backup saved to {backup_path}")

    os.replace(temp_out_path, final_out_path)
    print(f"Done! Patched {args.start} -> {args.end} into {final_out_path}")

finally:
    shutil.rmtree(temp_dir, ignore_errors=True)
