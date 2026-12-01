# SAM 3 Video Masking & Utility Pipeline

End-to-end video object segmentation and mask management pipeline built on **SAM 3** (`Sam3VideoPredictor`), tailored for 16 GB VRAM GPUs (`1280x720` @ 30 FPS) with multi-keyframe persistence, bi-directional propagation, explicit background exclusion, and frame-exact splitting/concatenation utilities.


Combines **SAM3** (object tracking) with **VideoMaMa**
(mask-guided matting). The scripts in this repo are the glue between three
upstream projects — you must clone them into place first.

**Demo:** [resulting edge-cleaned matting](demo/vidmama_mask_clean_edges.mp4) —
produced by the full pipeline (SAM3 track → VideoMaMa matting → glow removal).
[Applied inverted mask onto video](demo/vidmama-inverted-mask-applied-crf36.mp4) (CRF 36, 7.4 MB)

## Prerequisites

- Python 3.10+ and a virtualenv (`venv/`)
- PyTorch + CUDA (matting step is GPU-only)
- `ffmpeg` on PATH
- Three sibling checkouts (below), kept **out of this repo's git history**
  on purpose — they have their own repositories.

## Sub-projects (not committed here)

| Dir in this repo | Upstream | Why |
| ----------------- | -------- | --- |
| `sam3_repo/`      | [rusak47/sam3](https://github.com/rusak47/sam3) (fork of `facebookresearch/sam3`) | provides the `sam3` package used by `tracker3.py` |
| `samurai/`        | [yangchris11/samurai](https://github.com/yangchris11/samurai) | provides the `sam2` package used by `samurai_tracker.py` / `patch_mask.py` |
| `VideoMaMa/`      | [rusak47/VideoMaMa](https://github.com/rusak47/VideoMaMa) (fork of `cvlab-kaist/VideoMaMa`) | mask-guided video matting |

Clone them next to this repo's root so the layout matches:

```bash
git clone https://github.com/rusak47/sam3       sam3_repo
git clone https://github.com/yangchris11/samurai samurai
git clone https://github.com/rusak47/VideoMaMa   VideoMaMa
```

Each sub-project has its own `README.md` with its own setup (VideoMaMa in
particular needs `bash scripts/setup.sh` and its checkpoint downloads).

---

## Directory Structure

```text
sam3-masker/
├── tracker3.py                 # SAM3 tracking, evolved over original tracker.py with:
                                #• multi-anchor / multi-frame prompt persistence (JSON)
                                #• multi-object (Person, Object_A, Object_B, BG-exclude)
                                #• text-query mode (--trace-by-query)
                                #• RAM-friendly segmentation (--segment-duration)
                                #• bidirectional + per-object export
                                #• headless batch modemulti-object video tracker
├── split_frames.py             # Frame-exact video splitter (seg_<START>_<END>.mp4)
├── concat_masks.py             # Frame-exact mask concatenator (combined or per-object)
├── samurai_tracker.py          # SAM2-based alternative tracker (comparable accuracy)
├── patch_mask.py               # SAM2 mask patching
├── manual_fix.py               # manual corrections
├── check_frames.py             # Frame count, FPS, and duration inspector (file or folder)
├── input/
│   ├── tracking_prompts.json   # Global per-frame normalized anchor coordinates & labels
│   ├── video/                  # Split source video segments (seg_0_600.mp4, ...)
│   └── mask/sam3/              # Frame-aligned SAM 3 binary mask chunks
├── output/
│   └── ...                     # Final VideoMaMa alpha mattes
└── VideoMaMa/                  # VideoMaMa diffusion matting wrapper & batch scripts (see above)
│
├── sam3_repo/                  # cloned fork (see above)
└── samurai/                    # cloned from original (see above)
```

## Model checkpoints

`sam2.1_hiera_large.pt` (~900 MB) lives under `checkpoints/` (also ignored).
Download it into `checkpoints/` as the scripts expect:

```bash
mkdir -p checkpoints
# fetch sam2.1_hiera_large.pt into checkpoints/ (see samurai / sam2 docs)
```

The model config `configs/sam2.1/sam2.1_hiera_l.yaml` is resolved relative to
this repo root, but the actual YAML ships inside the `samurai/` checkout at
`sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml`. A `configs/` symlink or copy
is expected at the root — create it:

```bash
mkdir -p configs/sam2.1
ln -sf ../samurai/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml \
       configs/sam2.1/sam2.1_hiera_l.yaml
```

## Install the sub-packages

```bash
cd sam3_repo   && pip install -e .
cd ..
# sam2 is imported by path (sys.path) — nothing to install, see samurai_tracker.py
```

## Usage

See each script's `--help`. Typical flow:

1. `python tracker3.py` — SAM3 tracking, produces a B/W mask per segment 
(or sam2 or samurai; samurai generates comparable results to sam3 in my tests)
(`python samurai_tracker.py` — SAM2-based alternative tracker)
optional: `python patch_mask.py` — patch/repair mask regions with SAM2
optional: `python manual_fix.py` / `check_frames.py` — manual corrections and QC

Inputs go in `input/`, results land in `output/` (both ignored, local only).

Example: 
```
source venv/bin/activate
python tracker3.py --max-objects 4 --segment-duration 10 --single-segment 9 --bidirectional --export-separate-objects
```
 --max-objects 4: 
 Define how many objects you plan to find to limit memory consumption;

obj 1 - person, obj 2 - left sword, obj 3 - right sword, 4 - mirror on background.

 --export-separate-objects - Each object is exported into dedicated video file for traceability.

2. `python run3.py` - VideoMaMa to fix slight inconsistences in masks

Example:
```
#Test 1: Morphological Closing Only (--close 15) — closes interior clothing holes and bridges small gaps at wrists/props:
cd VideoMaMa & source venv/bin/activate
python run3.py \
  --video sam3-masker/input/video/seg_0_600.mp4 \
  --mask sam3-masker/input/mask/sam3/mask_output2_20s_pt0.mp4 \
  --output sam3-masker/output/sam3_test01_close15_pt0.mp4 \
  --dilate 3 --close 15 --chunk_size 16 --precision fp16

```
Note: video and mask must have the same video characteristics specifically frame count, otherwise there will be problems with synchronisation when applying resulting mask

use `python3 split-frames.py --dry-run` to split input video into lengths that fit your GPU memory (16GB VRAM → ~600 frames per segment).

### Input Videos (`sam3-masker/input/video`)

| Filename | Frames | FPS | Duration | Resolution |
|----------|--------|-----|----------|------------|
| `seg_0_600.mp4` | 600 | 30.00 | 20.00s | 1280×720 |
| `seg_600_1200.mp4` | 600 | 30.00 | 20.00s | 1280×720 |
| `seg_1200_1800.mp4` | 600 | 30.00 | 20.00s | 1280×720 |
| `seg_1800_2400.mp4` | 600 | 30.00 | 20.00s | 1280×720 |
| `seg_2400_2753.mp4` | 353 | 30.00 | 11.77s | 1280×720 |




---

## 1. Interactive & Headless Tracking (`tracker3.py`)

### Key Upgrades & Fixes Applied
* **Full Multi-Keyframe Injection:** Fixed segment runner so **all** annotated keyframes inside a segment (`frame_index = f_off`) are registered via `add_prompt`, rather than only frame `0`.
* **Bi-Directional Propagation (`--bidirectional`):** Runs `propagate_in_video` both **forward** (`start_frame_index=0`) and **backward** (`start_frame_index=n_frames-1`) and merges both passes (`|=`) to recover fast-moving hands and weapons before motion blur corrupts SAM 3's memory bank.
* **Explicit Background Exclusion (Object `4` / `Exclude_BG`):** Because SAM 3 frequently overrides soft negative points (`RMB / label=0`) on visually similar background objects, pressing **`4`** and Left-Clicking (`LMB`) registers stubborn background items as competitive foreground object `4`. During export, `Exclude_BG` is subtracted (`& ~bg_mask`) from Objects `1–3`.
* **Per-Object Video Export (`--export-separate-objects`):** Exports individual grayscale mask `.mp4` files (`*_obj1_Person.mp4`, `*_obj2_Object_A.mp4`, `*_obj3_Object_B.mp4`, `*_obj4_Exclude_BG.mp4`) alongside the combined mask with virtually zero overhead.
* **True Headless Mode (`--headless`):** Skips all OpenCV GUI windows and automatically loads saved anchors from `tracking_prompts.json`.

### Hardware & VRAM Workarounds (16 GB GPU)
* **Keep Model Weights in `float32`:** Casting `predictor.model` to `bfloat16` causes `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16` inside `forward_video_grounding_multigpu`. Keep `.to("cuda").eval()` in `float32` and use `torch.autocast("cuda", dtype=torch.bfloat16)` during inference.
* **CPU Session Offloading:** `start_session` uses `offload_video_to_cpu=True, offload_state_to_cpu=True` to keep decoded frames and temporal memory states in system RAM.
* **10-Second Chunking (`--segment-duration 10`):** Multi-keyframe prompts pre-cache dense backbone features across the prompt span. Using 10-second chunks (300 frames) caps peak VRAM at **~10 GB** (vs. OOM at 20 seconds / 600 frames).
* **16-Point Per-Frame Limit:** SAM 3 silently drops middle points if more than 16 points are placed on a single object in one frame (keeping only the first 8 and last 8). Spread dense prompts across adjacent frames (`±2` frames) instead.

### Usage

```bash
# Interactive per-segment annotation & tracking (10s chunks = ~10 GB VRAM)
PYTORCH_ALLOC_CONF=expandable_segments:True python tracker3.py \
  --max-objects 4 \
  --segment-duration 10 \
  --single-segment 0 \
  --bidirectional \
  --export-separate-objects

# Fully unattended batch run across all segments using saved JSON anchors
PYTORCH_ALLOC_CONF=expandable_segments:True python tracker3.py \
  --max-objects 4 \
  --segment-duration 10 \
  --bidirectional \
  --export-separate-objects \
  --headless
```

### Editor Keyboard Controls
* **`1` / `2` / `3`**: Select foreground objects (`Person`, `Object_A`, `Object_B`).
* **`4`**: Select `Exclude_BG` (Left-Click on stubborn background items to subtract them).
* **`LMB` / `RMB`**: Add positive (`1`) or negative (`0`) anchor point.
* **`A` / `D`**: Step backward / forward (`+` / `-` changes step size in Global Editor).
* **`R`**: Clear points for the active object on the current frame.
* **`Enter` / `Space`** (Segment Editor) or **`S`** (Global Editor): Save anchors to JSON and run.

---

## 2. Frame-Exact Splitting & Concatenation Utilities

### Why Frame-Based Grouping Is Mandatory
Grouping chunks by container seconds (`--duration 20`) causes cumulative frame drift against fixed-frame video splits (e.g., `29.97` FPS vs. `30.00` FPS). Always split and concatenate using **exact frame counts** (`600` frames).

### Split Source Video (`split_frames.py`)
Slices the original video into exact N-frame H.264 segments (`seg_<START>_<END>.mp4`) using frame selection (`select='between(n,start,end-1)'`) rather than keyframe stream-copying:

```bash
# Preview split ranges
python3 split_frames.py --dry-run

# Split into 600-frame segments (default)
python3 split_frames.py --video /path/to/source.mp4 --output-dir input/video --frames 600
```

### Concatenate SAM 3 Mask Parts (`output/concat_masks.py`)
Groups 10-second (`300`-frame) SAM 3 parts from `/tmp/segments_*` into exact `600`-frame chunks aligned 1:1 with `input/video/seg_*.mp4`:

```bash
# Dry-run preview for combined mask and all separate object tracks
python3 output/concat_masks.py /tmp/segments_agkpfojh input/mask/sam3/mask_output2.mp4 all --frames 600 --dry-run

# Execute concatenation (set --frames 0 to merge everything into a single file)
python3 output/concat_masks.py /tmp/segments_agkpfojh input/mask/sam3/mask_output2.mp4 all --frames 600
```

### Inspect Frame Counts (`check_frames.py`)
Verifies exact frame count, FPS, duration, and resolution for a single file or an entire folder:

```bash
python3 check_frames.py input/video/
python3 check_frames.py input/mask/sam3/
python3 check_frames.py output/
```

# Workarounds
- Eliminate the Sword Glow: 
Apply a Soft Alpha Contrast Curve (Levels / Gamma Crush) in Kdenlive or FFmpeg:

	• Crushing the bottom 15–20% of faint gray haze back to pure black (0) while keeping the upper 80% pure white (255) removes the glowing halo around fast blades while preserving soft anti-aliased edges on the body and hands.
  ```
  ffmpeg -y -i vidmama_full_merged.mp4 \
  -vf "lutyuv=y='clip((val-45)*255/(235-45),0,255)'" \
  -c:v libx264 -crf 14 -pix_fmt yuv420p vidmama_clean_edges.mp4

  ```