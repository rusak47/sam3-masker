import os
import sys
import cv2
import torch
import shutil
import tempfile
import numpy as np

# Point to SAMURAI's bundled sam2 package
sys.path.insert(0, os.path.abspath("samurai/sam2"))
from sam2.build_sam import build_sam2_video_predictor

VIDEO_PATH = "/home/lxc_media/lxc-messangers-mount/sample01-trimmed.mp4"          # Your trimmed clip from Kdenlive
OUTPUT_MASK = "mask_output.mp4"
CHECKPOINT = "checkpoints/sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

prompt_frame = 0
current_obj_id = 1

prompts = {
    1: {"points": [], "labels": [], "color": (0, 255, 0),   "name": "ID 1 (Person)"},
    2: {"points": [], "labels": [], "color": (255, 200, 0), "name": "ID 2 (Object A)"},
    3: {"points": [], "labels": [], "color": (255, 0, 255), "name": "ID 3 (Object B)"},
}

def load_frame(idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frm = cap.read()
    if not ret:
        raise RuntimeError(f"Could not read frame {idx}")
    return frm

base_frame = load_frame(prompt_frame)

def redraw():
    display = base_frame.copy()
    for oid, data in prompts.items():
        for (px, py), lbl in zip(data["points"], data["labels"]):
            color = data["color"] if lbl == 1 else (0, 0, 255)
            cv2.circle(display, (int(px), int(py)), 6, color, -1)
            cv2.putText(display, str(oid), (int(px) + 8, int(py) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    active_name = prompts[current_obj_id]["name"]
    cv2.putText(display, f"Frame: {prompt_frame}/{total_frames-1} | Active: {active_name}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display, "Keys [1/2/3]: Switch Target | LMB:Keep | RMB:Exclude | R:Reset | A/D:Seek | ENTER:Run",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)
    cv2.imshow("SAMURAI Multi-Object Prompt", display)

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        prompts[current_obj_id]["points"].append([float(x), float(y)])  # SAM2/SAMURAI uses pixel coords
        prompts[current_obj_id]["labels"].append(1)
        redraw()
    elif event == cv2.EVENT_RBUTTONDOWN:
        prompts[current_obj_id]["points"].append([float(x), float(y)])
        prompts[current_obj_id]["labels"].append(0)
        redraw()

cv2.namedWindow("SAMURAI Multi-Object Prompt", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("SAMURAI Multi-Object Prompt", on_mouse)
redraw()

while True:
    key = cv2.waitKey(20) & 0xFF
    has_any_points = any(len(d["points"]) > 0 for d in prompts.values())

    if key in (13, 32) and has_any_points:
        break
    elif key in (ord('1'), ord('2'), ord('3')):
        current_obj_id = int(chr(key))
        redraw()
    elif key == ord('r'):
        prompts[current_obj_id]["points"].clear()
        prompts[current_obj_id]["labels"].clear()
        redraw()
    elif key == ord('d'):
        prompt_frame = min(total_frames - 1, prompt_frame + 5)
        for d in prompts.values():
            d["points"].clear()
            d["labels"].clear()
        base_frame = load_frame(prompt_frame)
        redraw()
    elif key == ord('a'):
        prompt_frame = max(0, prompt_frame - 5)
        for d in prompts.values():
            d["points"].clear()
            d["labels"].clear()
        base_frame = load_frame(prompt_frame)
        redraw()
    elif key == 27:
        cap.release()
        cv2.destroyAllWindows()
        exit()

cap.release()
cv2.destroyAllWindows()

# Extract frames to a temporary JPEG folder (fastest & lowest VRAM for SAMURAI)
temp_dir = tempfile.mkdtemp(prefix="samurai_frames_")
print(f"Extracting frames to {temp_dir}...")
cap = cv2.VideoCapture(VIDEO_PATH)
idx = 0
while True:
    ret, frm = cap.read()
    if not ret:
        break
    cv2.imwrite(os.path.join(temp_dir, f"{idx:05d}.jpg"), frm)
    idx += 1
cap.release()

try:
    # Build SAMURAI predictor (enable CPU frame offloading to stay well within 16GB VRAM)
    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device="cuda")

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(
            video_path=temp_dir,
            offload_video_to_cpu=True,
            async_loading_frames=True,
        )

        # Register each object ID independently
        for oid, data in prompts.items():
            if len(data["points"]) > 0:
                predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=prompt_frame,
                    obj_id=oid,
                    points=np.array(data["points"], dtype=np.float32),
                    labels=np.array(data["labels"], dtype=np.int32),
                )

        # Propagate forward (and backward if prompt_frame > 0)
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
            combined = np.zeros((height, width), dtype=bool)
            for i in range(len(out_obj_ids)):
                combined |= (out_mask_logits[i, 0] > 0.0).cpu().numpy()
            video_segments[out_frame_idx] = (combined.astype(np.uint8) * 255)

        if prompt_frame > 0:
            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state, reverse=True):
                combined = np.zeros((height, width), dtype=bool)
                for i in range(len(out_obj_ids)):
                    combined |= (out_mask_logits[i, 0] > 0.0).cpu().numpy()
                video_segments[out_frame_idx] = (combined.astype(np.uint8) * 255)

    # Write final combined mask video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_MASK, fourcc, fps, (width, height), isColor=False)
    for f_idx in range(idx):
        out.write(video_segments.get(f_idx, np.zeros((height, width), dtype=np.uint8)))
    out.release()
    print(f"Done! Saved combined mask to {OUTPUT_MASK}")

finally:
    shutil.rmtree(temp_dir, ignore_errors=True)
