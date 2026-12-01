import os
import cv2
import shutil
import argparse
import numpy as np

parser = argparse.ArgumentParser(description="Manually paint/erase a single frame in a mask video with soft opacity.")
parser.add_argument("timestamp", help="Timestamp in mm:sec:ms (e.g., 00:04:250)")
parser.add_argument("--video", default="input.mp4", help="Source video path")
parser.add_argument("--mask", default="mask_output.mp4", help="Mask video to edit in-place")
parser.add_argument("--brush", type=int, default=14, help="Initial brush radius in pixels")
parser.add_argument("--opacity", type=int, default=60, help="Initial brush opacity 10-100%% (default: 60)")
args = parser.parse_args()

def parse_ts_to_frame(ts_str, fps, total_frames):
    m, s, ms = [int(x) for x in ts_str.strip().split(":")]
    idx = int(round((m * 60.0 + s + ms / 1000.0) * fps))
    return max(0, min(total_frames - 1, idx))

cap_v = cv2.VideoCapture(args.video)
fps = cap_v.get(cv2.CAP_PROP_FPS)
width = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap_v.get(cv2.CAP_PROP_FRAME_COUNT))

target_frame = parse_ts_to_frame(args.timestamp, fps, total_frames)

cap_v.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
ret_v, orig_bgr = cap_v.read()
cap_v.release()

cap_m = cv2.VideoCapture(args.mask)
cap_m.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
ret_m, mask_bgr = cap_m.read()
cap_m.release()

if not ret_v or not ret_m:
    raise RuntimeError(f"Could not read frame {target_frame}")

mask_gray = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY) if mask_bgr.ndim == 3 else mask_bgr.copy()
orig_mask = mask_gray.copy()
undo_stack = []
stroke_layer = np.zeros_like(mask_gray, dtype=np.float32)

brush_size = args.brush
opacity_pct = max(10, min(100, args.opacity))
drawing_mode = None  # "add" or "erase"
last_pt = None

def apply_stroke_preview():
    if np.any(stroke_layer > 0):
        ksize = max(3, (brush_size // 2) * 2 + 1)
        soft_stroke = cv2.GaussianBlur(stroke_layer, (ksize, ksize), 0)
        base = mask_gray.astype(np.float32)
        if drawing_mode == "add":
            target_val = (opacity_pct / 100.0) * 255.0
            blended = np.where(soft_stroke > 0, np.maximum(base, soft_stroke * target_val), base)
        else:
            # Erase always removes 100% of false positives regardless of opacity setting
            blended = base * (1.0 - soft_stroke)
        return np.clip(blended, 0, 255).astype(np.uint8)
    return mask_gray

def redraw():
    current_mask = apply_stroke_preview()
    overlay = orig_bgr.copy()
    green_tint = np.zeros_like(orig_bgr)
    green_tint[:, :, 1] = current_mask
    blended = cv2.addWeighted(overlay, 0.65, green_tint, 0.35, 0)
    cv2.putText(
        blended,
        f"Frame {target_frame} | Brush:{brush_size}px ([/]) | Opacity:{opacity_pct}% (-/=) | LMB:Add Shift+LMB:Erase Z:Undo R:Reset ENTER:Save",
        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2
    )
    cv2.imshow("Mask Frame Painter", blended)

def commit_stroke():
    global mask_gray, stroke_layer
    mask_gray = apply_stroke_preview()
    stroke_layer.fill(0.0)

def on_mouse(event, x, y, flags, param):
    global drawing_mode, last_pt
    if event == cv2.EVENT_LBUTTONDOWN:
        undo_stack.append(mask_gray.copy())
        # Hold Shift while left-clicking to erase at 100% strength
        drawing_mode = "erase" if (flags & cv2.EVENT_FLAG_SHIFTKEY) else "add"
        last_pt = (x, y)
        cv2.circle(stroke_layer, (x, y), brush_size, 1.0, -1)
        redraw()
    elif event == cv2.EVENT_RBUTTONDOWN:
        undo_stack.append(mask_gray.copy())
        drawing_mode = "erase"
        last_pt = (x, y)
        cv2.circle(stroke_layer, (x, y), brush_size, 1.0, -1)
        redraw()
    elif event == cv2.EVENT_MOUSEMOVE and drawing_mode is not None:
        cv2.line(stroke_layer, last_pt, (x, y), 1.0, brush_size * 2)
        last_pt = (x, y)
        redraw()
    elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
        if drawing_mode is not None:
            commit_stroke()
            drawing_mode = None
            last_pt = None
            redraw()

# WINDOW_GUI_NORMAL disables Qt's right-click context menu overlay
cv2.namedWindow("Mask Frame Painter", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
cv2.setMouseCallback("Mask Frame Painter", on_mouse)
redraw()

while True:
    key = cv2.waitKey(20) & 0xFF
    if key in (13, 32):  # ENTER = Save
        break
    elif key == ord('['):
        brush_size = max(1, brush_size - 2)
        redraw()
    elif key == ord(']'):
        brush_size = min(100, brush_size + 2)
        redraw()
    elif key in (ord('-'), ord('_')):
        opacity_pct = max(10, opacity_pct - 10)
        redraw()
    elif key in (ord('='), ord('+')):
        opacity_pct = min(100, opacity_pct + 10)
        redraw()
    elif key == ord('z'):  # Z = Undo last stroke
        if undo_stack:
            stroke_layer.fill(0.0)
            drawing_mode = None
            mask_gray = undo_stack.pop()
            redraw()
    elif key == ord('r'):  # R = Reset entire frame
        undo_stack.append(mask_gray.copy())
        stroke_layer.fill(0.0)
        drawing_mode = None
        mask_gray = orig_mask.copy()
        redraw()
    elif key == 27:  # ESC = Cancel
        cv2.destroyAllWindows()
        exit()

cv2.destroyAllWindows()

# Backup and write updated single frame into mask video
shutil.copy2(args.mask, args.mask + ".bak")
tmp_out = args.mask + ".tmp.mp4"
cap_old = cv2.VideoCapture(args.mask)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(tmp_out, fourcc, fps, (width, height), isColor=False)

for idx in range(total_frames):
    ret, frm = cap_old.read()
    if not ret:
        break
    if idx == target_frame:
        out.write(mask_gray)
    else:
        g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY) if frm.ndim == 3 else frm
        out.write(g)

cap_old.release()
out.release()
os.replace(tmp_out, args.mask)
print(f"Saved! Backup at {args.mask}.bak, updated frame {target_frame} in {args.mask}")
