import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import gc
import json
import subprocess
import tempfile
import torch
import copy
import numpy as np
import argparse
from sam3.model.sam3_video_predictor import Sam3VideoPredictor

DEFAULT_PROMPT_FILE = "tracking_prompts.json"

parser = argparse.ArgumentParser()
parser.add_argument("--segment-duration", type=float, default=None,
                    help="Process video in chunks of N seconds to limit RAM usage")
parser.add_argument("--segment-start-n", type=int, default=0,
                    help="Start processing from segment index N (default: 0)")
parser.add_argument("--single-segment", type=int, default=None,
                    help="Process only segment index N (sets --segment-start-n to N and stops after)")
# TODO: Future enhancement: support range strings (e.g., "1-4" or "1,2,3,4") instead of single index
# TODO: Clean up --single-segment semantics — when provided, --segment-start-n should be silently ignored
parser.add_argument("--max-objects", type=int, default=None,
                    help="Max number of tracked objects (default: 10000 / no limit)")
parser.add_argument("--trace-by-query", action="store_true",
                    help="Use text query prompts instead of point clicks for tracking")
parser.add_argument("--query-person", type=str, default=None,
                    help="Text query for object 1 (Person)")
parser.add_argument("--query-obj1", type=str, default=None,
                    help="Text query for object 2")
parser.add_argument("--query-obj2", type=str, default=None,
                    help="Text query for object 3")
parser.add_argument("--headless", action="store_true",
                    help="Skip interactive UI - requires --trace-by-query")
parser.add_argument("--prompts-file", type=str, default=DEFAULT_PROMPT_FILE,
                    help=f"JSON file for global per-frame anchor storage (default: {DEFAULT_PROMPT_FILE})")
parser.add_argument("--bidirectional", action="store_true",
                    help="Run forward + backward propagation and merge masks")
parser.add_argument("--export-separate-objects", action="store_true",
                    help="Export a separate mask video file for each tracked object ID")
args = parser.parse_args()

print("Loading SAM 3 model directly...")
predictor = Sam3VideoPredictor(max_num_objects=args.max_objects if args.max_objects else None)
predictor.model = predictor.model.to("cuda").eval()

VIDEO_PATH = "/home/lxc_media/lxc-messangers-mount/sample01-trimmed.mp4"
OUTPUT_MASK = "mask_output2.mp4"

cap_info = cv2.VideoCapture(VIDEO_PATH)
fps = cap_info.get(cv2.CAP_PROP_FPS)
cap_info.release()
width = int(cv2.VideoCapture(VIDEO_PATH).get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cv2.VideoCapture(VIDEO_PATH).get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cv2.VideoCapture(VIDEO_PATH).get(cv2.CAP_PROP_FRAME_COUNT))

BG_EXCLUDE_ID = 4
OBJECTS = [
    {"id": 1, "name": "Person", "color": (0, 255, 0)},
    {"id": 2, "name": "Object_A", "color": (255, 200, 0)},
    {"id": 3, "name": "Object_B", "color": (255, 0, 255)},
    {"id": BG_EXCLUDE_ID, "name": "Exclude_BG", "color": (0, 0, 255)},
]

# ---- global per-frame prompt storage ----

def load_prompts_file(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return {"frames": {}}

def save_prompts_file(filepath, data):
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)

def get_all_anchor_frames(prompts_storage, oid):
    frames = prompts_storage.get("frames", {})
    result = []
    for fidx_str, obj_data in frames.items():
        entry = obj_data.get(str(oid), {})
        pts = entry.get("points", [])
        txt = entry.get("text", "")
        if pts or txt:
            result.append(int(fidx_str))
    return sorted(set(result))

def get_anchor_for_frame(prompts_storage, frame_idx, oid):
    entry = prompts_storage.get("frames", {}).get(str(frame_idx), {}).get(str(oid), {})
    return {
        "points": entry.get("points", []),
        "labels": entry.get("labels", []),
        "text": entry.get("text", ""),
    }

# ---- load stored prompts into working memory ----
prompt_store = load_prompts_file(args.prompts_file)

# Pre-build quick-access structure: prompt_cache[frame_idx][obj_id] = {"points":[], "labels":[], "text":""}
prompt_cache = {}
for fidx_str, obj_dict in prompt_store.get("frames", {}).items():
    fidx = int(fidx_str)
    prompt_cache[fidx] = {}
    for oid_str, entry in obj_dict.items():
        prompt_cache[fidx][int(oid_str)] = {
            "points": entry.get("points", []),
            "labels": entry.get("labels", []),
            "text": entry.get("text", ""),
        }

# =========================================================
# Phase 1: Global Prompt Editor (navigate any frame, edit globally)
# =========================================================
# This UI lets users browse ANY frame and build/edit anchors globally.
# Saved anchors persist to JSON across runs.
# Skipped when --segment-duration is set; use per-segment UI instead.

def run_global_editor():
    current_frame = 0
    current_obj_id = 1
    frame_step = 1  # frames per A/D step, adjustable with +/- keys

    cv2.namedWindow("SAM3 Prompt Editor", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)

    def draw_display(frame, frame_idx, obj_id):
        display = frame.copy()
        for obj in OBJECTS:
            oid = obj["id"]
            data = {"color": obj["color"], "name": obj["name"], "points": [], "labels": []}
            entry = prompt_cache.get(current_frame, {}).get(oid, {})
            data["points"] = entry.get("points", [])
            data["labels"] = entry.get("labels", [])
            for (nx, ny), lbl in zip(data["points"], data["labels"]):
                px, py = int(nx * width), int(ny * height)
                color = data["color"] if lbl == 1 else (0, 0, 255)
                cv2.circle(display, (px, py), 6, color, -1)
                cv2.putText(display, str(oid), (px + 8, py - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        summary_parts = []
        for obj in OBJECTS:
            n_anchors = len(get_all_anchor_frames(prompt_store, obj["id"]))
            marker = "*" if obj["id"] == current_obj_id else " "
            summary_parts.append(f"[{marker}{obj['id']}] {obj['name']}: {n_anchors} anchors")
        summary = " | ".join(summary_parts)
        cv2.putText(display, f"Frame: {frame_idx}/{total_frames-1}",
                    (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, summary, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        hint = f"Keys [1/2/3/4(BG)]:Obj | LMB:include (1) | RMB:exclude (0) | R:clear | A/D:Navigate ±{frame_step} | +/-:ChangeStep | S:Save&Close | ESC:Quit"
        if args.trace_by_query:
            hint = f"Keys [1/2/3/4(BG)]:Obj | Q:speak text | R:clear | A/D:Navigate ±{frame_step} | +/-:ChangeStep | S:Save&Close | ESC:Quit"
        cv2.putText(display, hint, (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.imshow("SAM3 Prompt Editor", display)

    def load_frame(idx):
        cap_nav = cv2.VideoCapture(VIDEO_PATH)
        cap_nav.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frm = cap_nav.read()
        cap_nav.release()
        if not ret:
            raise RuntimeError(f"Could not read frame {idx}")
        return frm

    frame_buf = load_frame(current_frame)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN and event != cv2.EVENT_RBUTTONDOWN:
            return
        lbl = 1 if event == cv2.EVENT_LBUTTONDOWN else 0
        ox, oy = float(x) / width, float(y) / height
        if current_frame not in prompt_cache:
            prompt_cache[current_frame] = {}
        if current_obj_id not in prompt_cache[current_frame]:
            prompt_cache[current_frame][current_obj_id] = {"points": [], "labels": [], "text": ""}
        entry = prompt_cache[current_frame][current_obj_id]
        entry["points"].append([ox, oy])
        entry["labels"].append(lbl)
        redraw_current()

    def redraw_current():
        draw_display(frame_buf, current_frame, current_obj_id)

    cv2.setMouseCallback("SAM3 Prompt Editor", on_mouse)
    redraw_current()

    print("\n=== GLOBAL PROMPT EDITOR ===")
    print(f"Navigate with A/D (±{frame_step} frames), click LMB to include, RMB to exclude.")
    print("Press +/- to change step size (1, 5, 10, 30 frames).")
    print("Press S to save and continue to processing.")
    print("Press ESC to quit without saving.\n")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord('s'):
            break
        elif key == 27:
            cv2.destroyAllWindows()
            exit()
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            current_obj_id = int(chr(key))
            redraw_current()
        elif key == ord('r'):
            # Clear anchor points for ALL objects on the current frame
            for entry in prompt_cache.get(current_frame, {}).values():
                entry["points"] = []
                entry["labels"] = []
            redraw_current()
        elif key == ord('d'):
            new_frame = min(total_frames - 1, current_frame + frame_step)
            if new_frame != current_frame:
                current_frame = new_frame
                frame_buf = load_frame(current_frame)
                redraw_current()
        elif key == ord('a'):
            new_frame = max(0, current_frame - frame_step)
            if new_frame != current_frame:
                current_frame = new_frame
                frame_buf = load_frame(current_frame)
                redraw_current()
        elif key == ord('+'):
            frame_step = min(30, frame_step * 2)
            print(f"  Step size: {frame_step} frames")
            redraw_current()
        elif key == ord('-'):
            frame_step = max(1, frame_step // 2)
            print(f"  Step size: {frame_step} frames")
            redraw_current()
        elif key == ord('q') and args.trace_by_query:
            cur_text = prompt_cache.get(current_frame, {}).get(str(current_obj_id), {}).get("text", "")
            new_text = input(f"Query for Object {current_obj_id} at frame {current_frame} [{cur_text}]: ").strip()
            if current_frame not in prompt_cache:
                prompt_cache[current_frame] = {}
            if str(current_obj_id) not in prompt_cache[current_frame]:
                prompt_cache[current_frame][str(current_obj_id)] = {"points": [], "labels": [], "text": ""}
            prompt_cache[current_frame][str(current_obj_id)]["text"] = new_text
            redraw_current()

    # Save accumulated prompts to JSON
    saved_frames = {}
    for fidx, obj_dict in prompt_cache.items():
        saved_frames[str(fidx)] = {}
        for oid, entry in obj_dict.items():
            saved_frames[str(fidx)][str(oid)] = {
                "points": entry.get("points", []),
                "labels": entry.get("labels", []),
                "text": entry.get("text", ""),
            }
    save_prompts_file(args.prompts_file, {"frames": saved_frames})
    print(f"Saved {len(saved_frames)} frame(s) of anchors to {args.prompts_file}")

    cv2.destroyAllWindows()


# =========================================================
# Phase 1: Run global editor only when NOT using segments
# =========================================================
if not args.segment_duration and not args.headless:
    run_global_editor()

# =========================================================
# Phase 2: Per-Segment Prompt Editor (one UI per segment)
# =========================================================
# Before each segment runs, open a focused UI on that segment's
# first frame so user can verify/set anchors specific to that segment.
# Existing global anchors are pre-loaded; user can add/modify freely.

def collect_segment_prompts(video_path, segment_start_frame, n_frames):
    """Show UI for segment frames 0..n_frames-1, let user verify/add anchors."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame 0 from {video_path}")

    # Initialize seg_prompt_store from global cache for all frames in this segment (deep copy)
    seg_prompt_store = {}
    for f_offset in range(n_frames):
        global_frame = segment_start_frame + f_offset
        seg_prompt_store[f_offset] = {}
        for obj in OBJECTS:
            oid = obj["id"]
            base = prompt_cache.get(global_frame, {}).get(oid, {})
            seg_prompt_store[f_offset][oid] = copy.deepcopy(base)
            seg_prompt_store[f_offset][oid].setdefault("points", [])
            seg_prompt_store[f_offset][oid].setdefault("labels", [])
            seg_prompt_store[f_offset][oid].setdefault("color", obj["color"])
            seg_prompt_store[f_offset][oid].setdefault("name", obj["name"])

    if args.headless:
        return seg_prompt_store

    current_obj_id = 1
    current_frame_offset = 0  # frame offset relative to segment start for navigation

    def redraw():
        # Load frame at current offset within segment
        seg_cap = cv2.VideoCapture(video_path)
        seg_cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_offset)
        ret, display = seg_cap.read()
        seg_cap.release()
        if not ret:
            return
        # Draw anchors for all objects at current frame offset
        frame_data = seg_prompt_store.get(current_frame_offset, {})
        for oid in [1, 2, 3, 4]:
            entry = frame_data.get(oid, {})
            for (nx, ny), lbl in zip(entry.get("points", []), entry.get("labels", [])):
                px, py = int(nx * width), int(ny * height)
                color = entry.get("color", OBJECTS[oid-1]["color"])
                draw_color = color if lbl == 1 else (0, 0, 255)
                cv2.circle(display, (px, py), 6, draw_color, -1)
                cv2.putText(display, str(oid), (px + 8, py - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, draw_color, 2)
        active_name = OBJECTS[current_obj_id-1]["name"]
        cv2.putText(display, f"Seg {segment_start_frame}+{current_frame_offset} | Obj {current_obj_id}: {active_name}",
                    (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        hint = f"[1/2/3/4(BG)]:Switch | LMB:inc | RMB:exc | R:clear | A/D:±1fr | ENTER:Confirm & Save | Esc:Abort"
        if args.trace_by_query:
            hint = f"[1/2/3/4(BG)]:Switch | Q:text | R:clear | A/D:±1fr | ENTER:Confirm & Save | Esc:Abort"
        cv2.putText(display, hint, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)
        cv2.imshow(win_name, display)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN and event != cv2.EVENT_RBUTTONDOWN:
            return
        lbl = 1 if event == cv2.EVENT_LBUTTONDOWN else 0
        ox, oy = float(x) / width, float(y) / height
        frame_data = seg_prompt_store.setdefault(current_frame_offset, {})
        entry = frame_data.setdefault(current_obj_id, {"points": [], "labels": [], "text": ""})
        entry["points"].append([ox, oy])
        entry["labels"].append(lbl)
        print(f"  Added point {lbl} for obj {current_obj_id} at ({ox:.3f}, {oy:.3f}) frame {segment_start_frame+current_frame_offset}")
        redraw()

    win_name = f"SAM3 Segment #{segment_start_frame}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    def save_segment_to_cache():
        """Write current segment to global cache and persist to file (merge-preserving)."""
        for f_off in range(n_frames):
            global_frame = segment_start_frame + f_off
            for oid in [1, 2, 3, 4]:
                entry = seg_prompt_store.get(f_off, {}).get(oid, {})
                pts = entry.get("points", [])
                txt = entry.get("text", "")
                if pts or txt:
                    prompt_cache.setdefault(global_frame, {})[oid] = {
                        "points": list(pts),
                        "labels": list(entry.get("labels", [])),
                        "text": str(txt) if txt else "",
                    }
        # Merge current segment into existing file so other segments are preserved
        existing = load_prompts_file(args.prompts_file)
        merged_frames = dict(existing.get("frames", {}))
        for f_off in range(n_frames):
            global_frame = segment_start_frame + f_off
            for oid in [1, 2, 3, 4]:
                entry = seg_prompt_store.get(f_off, {}).get(oid, {})
                if entry.get("points") or entry.get("text"):
                    merged_frames[str(global_frame)] = merged_frames.get(str(global_frame), {})
                    merged_frames[str(global_frame)][str(oid)] = {
                        "points": list(entry.get("points", [])),
                        "labels": list(entry.get("labels", [])),
                        "text": str(entry.get("text", "")),
                    }
        save_prompts_file(args.prompts_file, {"frames": merged_frames})

    redraw()
    while True:
        key = cv2.waitKey(20) & 0xFF
        has_any = any(
            len(seg_prompt_store.get(f, {}).get(o, {}).get("points", [])) > 0
            for f in range(min(current_frame_offset + 1, n_frames))
            for o in [1, 2, 3]
        )
        # Allow ENTER even without points (confirm empty state)
        if key in (13, 32):
            if not has_any and current_frame_offset == 0:
                # Skip confirmation on empty first frame of new segment
                continue
            # Confirm: persist ALL segment frames (same as auto-save)
            save_segment_to_cache()
            print(f"Confirmed segment anchors for {segment_start_frame}-{segment_start_frame+n_frames-1}")
            break
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            current_obj_id = int(chr(key))
            redraw()
        elif key == ord('r'):
            # Clear anchor points for ALL objects on the current frame
            for entry in seg_prompt_store.get(current_frame_offset, {}).values():
                entry["points"] = []
                entry["labels"] = []
            redraw()
        elif key == 27:
            cv2.destroyAllWindows()
            return seg_prompt_store
        elif key == ord('q') and args.trace_by_query:
            frame_data = seg_prompt_store.setdefault(current_frame_offset, {})
            entry = frame_data.setdefault(current_obj_id, {"points": [], "labels": [], "text": "", "color": OBJECTS[current_obj_id-1]["color"], "name": OBJECTS[current_obj_id-1]["name"]})
            existing = entry.get("text", "")
            new_text = input(f"Query for Object {current_obj_id} [{existing}]: ").strip()
            entry["text"] = new_text
            redraw()
        elif key == ord('d'):
            current_frame_offset = min(n_frames - 1, current_frame_offset + 1)
            # Auto-save on navigation so progress survives crashes
            save_segment_to_cache()
            redraw()
        elif key == ord('a'):
            current_frame_offset = max(0, current_frame_offset - 1)
            save_segment_to_cache()
            redraw()

    cv2.destroyAllWindows()
    return seg_prompt_store


# ---- Processing ----

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
seg_frames = int(args.segment_duration * fps) if args.segment_duration else total_frames

def open_separate_writers(base_path):
    if not args.export_separate_objects:
        return {}
    stem, ext = os.path.splitext(base_path)
    return {
        obj["id"]: cv2.VideoWriter(f"{stem}_obj{obj['id']}_{obj['name']}{ext}", fourcc, fps, (width, height), isColor=False)
        for obj in OBJECTS
    }

def close_separate_writers(writers):
    for w in writers.values():
        w.release()

def run_segment(video_path, n_frames, seg_start_global, seg_prompts, out_file, seg_idx=0, base_out_path=None):
    """Run segment using all segment keyframes, optional bidirectional pass, BG exclusion, and per-object export."""
    all_ids = [obj["id"] for obj in OBJECTS]
    fg_ids = [obj["id"] for obj in OBJECTS if obj["id"] != BG_EXCLUDE_ID]
    merged = [{oid: np.zeros((height, width), dtype=bool) for oid in all_ids} for _ in range(n_frames)]
    directions = ["forward", "backward"] if args.bidirectional else ["forward"]

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for direction in directions:
            res = predictor.handle_request(dict(type="start_session", resource_path=video_path, offload_video_to_cpu=True, offload_state_to_cpu=True))
            session_id = res["session_id"]

            prompt_count = 0
            for f_off in sorted(seg_prompts.keys()):
                for obj in OBJECTS:
                    oid = obj["id"]
                    entry = seg_prompts[f_off].get(oid, {})
                    if entry.get("points"):
                        predictor.handle_request(dict(
                            type="add_prompt", session_id=session_id, frame_index=int(f_off),
                            points=entry["points"], point_labels=entry["labels"], obj_id=oid,
                        ))
                        prompt_count += 1
                    elif entry.get("text"):
                        predictor.handle_request(dict(
                            type="add_prompt", session_id=session_id, frame_index=int(f_off),
                            text=entry["text"], obj_id=oid,
                        ))
                        prompt_count += 1

            if prompt_count == 0:
                predictor.handle_request(dict(type="close_session", session_id=session_id))
                break

            start_idx = 0 if direction == "forward" else (n_frames - 1)
            req = dict(
                type="propagate_in_video", session_id=session_id,
                start_frame_index=start_idx, max_frame_num_to_track=n_frames,
                propagation_direction=direction,
            )
            for fd in predictor.handle_stream_request(req):
                f_idx = int(fd["frame_index"])
                if 0 <= f_idx < n_frames:
                    out = fd["outputs"]
                    bin_masks = out["out_binary_masks"]
                    out_ids = out.get("out_obj_ids", [])
                    for idx_m, oid in enumerate(out_ids):
                        oid_int = int(oid)
                        if oid_int in merged[f_idx] and idx_m < len(bin_masks):
                            merged[f_idx][oid_int] |= np.asarray(bin_masks[idx_m], dtype=bool)
                del fd
                gc.collect()
                torch.cuda.empty_cache()

            predictor.handle_request(dict(type="close_session", session_id=session_id))

    sep_writers = open_separate_writers(base_out_path) if base_out_path else {}
    for f_idx in range(n_frames):
        bg_mask = merged[f_idx][BG_EXCLUDE_ID]
        combined_fg = np.zeros((height, width), dtype=bool)
        for oid in fg_ids:
            clean_mask = merged[f_idx][oid] & (~bg_mask)
            combined_fg |= clean_mask
            if oid in sep_writers:
                sep_writers[oid].write((clean_mask.astype(np.uint8)) * 255)
        if BG_EXCLUDE_ID in sep_writers:
            sep_writers[BG_EXCLUDE_ID].write((bg_mask.astype(np.uint8)) * 255)
        out_file.write((combined_fg.astype(np.uint8)) * 255)
    close_separate_writers(sep_writers)

if args.segment_duration and seg_frames < total_frames:
    segment_dir = tempfile.mkdtemp(prefix="segments_")
    segment_outputs = []
    seg_idx = 0
    start_seg_idx = args.single_segment if args.single_segment is not None else args.segment_start_n

    for i, start in enumerate(range(0, total_frames, seg_frames)):
        end = min(start + seg_frames, total_frames)
        n_frames = end - start
        if i < start_seg_idx:
            seg_idx += 1
            continue

        seg_path = os.path.join(segment_dir, f"seg_{start}_{end}.mp4")
        seg_cap = cv2.VideoCapture(VIDEO_PATH)
        seg_cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        seg_codec = cv2.VideoWriter_fourcc(*"MJPG")
        seg_out = cv2.VideoWriter(seg_path, seg_codec, fps, (width, height), isColor=True)
        fc = 0
        while fc < n_frames:
            ret, frm = seg_cap.read()
            if not ret:
                break
            seg_out.write(frm)
            fc += 1
        seg_cap.release()
        seg_out.release()

        print(f"\n--- Segment {seg_idx}: frames {start}-{end-1} ---")

        # Per-segment UI: collect/verify anchors for this segment
        seg_prompts = collect_segment_prompts(seg_path, start, n_frames)

        part_path = os.path.join(segment_dir, f"{OUTPUT_MASK}_{int(args.segment_duration)}s_pt{seg_idx}.mp4")
        out_file = cv2.VideoWriter(part_path, fourcc, fps, (width, height), isColor=False)
        run_segment(seg_path, n_frames, start, seg_prompts, out_file, seg_idx, base_out_path=part_path)
        out_file.release()
        segment_outputs.append(part_path)
        os.remove(seg_path)
        seg_idx += 1
        print(f"  Segment {seg_idx-1} complete")
        if args.single_segment is not None:
            break

    if not args.segment_start_n and not args.single_segment:
        concat_dir = tempfile.mkdtemp(prefix="concat_")
        concat_file = os.path.join(concat_dir, "concat.txt")
        with open(concat_file, "w") as f:
            for p in segment_outputs:
                f.write(f"file '{p}'\n")
        result = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", OUTPUT_MASK],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"\nDone! Concatenated {len(segment_outputs)} segment(s) to {OUTPUT_MASK}")
        else:
            print(f"ffmpeg failed: {result.stderr}")
            print(f"Individual parts saved to: {segment_dir}")
    elif args.single_segment is not None:
        print(f"\nSingle segment mode — skipping auto-concat.")
        print(f"Part saved to: {segment_outputs[0] if segment_outputs else '(none)'}")
        script = os.path.join(os.path.dirname(__file__), "output", "concat.sh")
        print(f"If you have multiple segments to merge later:")
        print(f"  bash {script} {segment_dir} mask_output.mp4")
    else:
        print(f"\nSegment start index {args.segment_start_n} provided — skipping auto-concat.")
        print(f"Parts in {segment_dir}; glue them with:")
        script = os.path.join(os.path.dirname(__file__), "output", "concat.sh")
        print(f"  bash {script} {segment_dir} {OUTPUT_MASK}")
else:
    # Single-pass mode over entire video
    print(f"\n--- Full video ({total_frames} frames) ---")
    seg_prompts = collect_segment_prompts(VIDEO_PATH, 0, total_frames)
    out_file = cv2.VideoWriter(OUTPUT_MASK, fourcc, fps, (width, height), isColor=False)
    run_segment(VIDEO_PATH, total_frames, 0, seg_prompts, out_file, base_out_path=OUTPUT_MASK)
    out_file.release()
    print(f"Done! Saved combined mask to {OUTPUT_MASK}")
