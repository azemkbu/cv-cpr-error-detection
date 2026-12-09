# CS541 Fall 2026 — CPR Error Detection Challenge

## Overview

- **Task:** Multi-label classification of 13 CPR chest-compression errors from short RGB videos (1,008 single-error/correct training videos; 4,320 multi-error and unseen-camera test videos).
- **Metric:** Macro-F1 across all 13 binary error labels.
- **Data:** Read in place from `/projectnb/cs541/materials/cpr_challenge/` on BU SCC (or via `CPR_DATA` when running locally). No dataset files or model checkpoints are included in this archive.

## Repository Structure

```text
cpr_challenge_code/
├── README.md
├── part1_rgb/                        # Part 1: RGB-only baselines and R(2+1)D-18 video models
│   ├── course_data.py                # Course data/submission path loader
│   ├── baseline_data.py              # Stride-4, 16-frame dataset for ResNet-18 baseline
│   ├── baseline_model.py             # ImageNet ResNet-18 frame-averaged classifier
│   ├── train_baseline.py             # Initial ResNet-18 training script
│   ├── predict_baseline.py           # Initial ResNet-18 Kaggle inference script
│   ├── rgb_model.py                  # R(2+1)D-18 layer4 split, MotionClassifier, mix_error_pairs
│   ├── train_rgb.py                  # Full-frame stride-2 R(2+1)D-18 layer4 fine-tuning
│   └── predict_layer4.py             # Full-frame R(2+1)D-18 verification & test inference
├── part2_optical_flow/               # Part 2: SEA-RAFT optical flow evaluation (100-video subset)
│   ├── part2_flow.py                 # SEA-RAFT inference, EPE, >3px outlier %, photometric MAE
│   ├── summarize_flow.py             # Pixel-weighted metric aggregator across all 100 videos
│   └── render_pairs.py               # Representative flow-pair export for qualitative figures
├── part3_pose/                       # Part 3: YOLO11s-pose evaluation (100-video subset)
│   ├── evaluate_pose.py              # YOLO11s-pose + ByteTrack vs. AlphaPose (COCO-17)
│   └── check_rescuer_track.py        # Qualitative ByteTrack rescuer tracking check
├── part4_multimodal_and_final/       # Part 4: Pose/flow ablations & final Kaggle model
│   ├── prepare_pose.py               # Stride-2 YOLO11s-pose rescuer track extraction
│   ├── train_stride2_fusion.py       # Feature-level RGB + pose fusion ablation
│   ├── test_pose_blend.py            # Late fusion ablation (RGB + pose geometry)
│   ├── test_flow_blend.py            # Late fusion ablation (RGB, +pose, +flow, +pose+flow)
│   ├── train_crop.py                 # Pose-guided stable 224x224 RGB crop model
│   ├── compare_rates.py              # Head LR ablation (3e-4 vs. 1e-4) on held-out ch1
│   ├── train_lower25.py              # 25-epoch schedule selection on held-out ch1 (peak: ep 23)
│   ├── validate_standard.py          # Final model training (head_lr=1e-4, layer4_lr=1e-5, ep 23)
│   ├── crop_inference.py             # Resumable batch test inference & submission check
│   └── predict_epoch23.py            # Final Kaggle submission script (0.58385 public macro-F1)
└── scripts/                          # SCC GPU batch scripts
    ├── candidate_batch.sh            # Runs final epoch-23 training (validate_standard.py)
    └── predict_epoch23.sh            # Runs final Kaggle inference (predict_epoch23.py)
```

## Environment Setup (BU SCC)

```bash
module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface
export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export PYTHONPATH="$PWD/part1_rgb:$PWD/part2_optical_flow:$PWD/part4_multimodal_and_final"
```

External pretrained weights/repos required at runtime (not bundled):
- **Part 1 & 4:** `torchvision` Kinetics-400 `R2Plus1D_18_Weights.KINETICS400_V1` and ImageNet `ResNet18_Weights.DEFAULT`
- **Part 2:** [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) (`MemorySlices/Tartan-C-T-TSKH-spring540x960-M`)
- **Part 3 & 4:** `ultralytics` `yolo11s-pose.pt` with ByteTrack (`bytetrack.yaml`)

## Running Each Part

### Part 1 — RGB Video Models
```bash
# Initial ResNet-18 baseline (stride-4, 16 frames)
python part1_rgb/train_baseline.py
python part1_rgb/predict_baseline.py

# Full-frame stride-2 R(2+1)D-18 + temporal attention head (layer4 fine-tuning)
python part1_rgb/train_rgb.py standard runs/rgb_standard
python part1_rgb/predict_layer4.py test runs/rgb_standard/best.pt
```

### Part 2 — Optical Flow Evaluation (SEA-RAFT vs. TV-L1)
```bash
# Evaluate a single video (0..99) or resume/aggregate across all 100 flow_pose_subset videos
python part2_optical_flow/part2_flow.py --video-index 0 --repo SEA-RAFT
python part2_optical_flow/summarize_flow.py flow_logs/*.json
python part2_optical_flow/render_pairs.py
```

### Part 3 — Pose Estimation Evaluation (YOLO11s-pose vs. AlphaPose)
```bash
# Run per-video SGE array task (1..100) and summarize COCO-17 agreement
SGE_TASK_ID=1 python part3_pose/evaluate_pose.py
python part3_pose/evaluate_pose.py --summary
python part3_pose/check_rescuer_track.py
```

### Part 4 — Multimodal Ablations & Final Kaggle Submission
```bash
# 1. Extract stride-2 rescuer pose tracks
python part4_multimodal_and_final/prepare_pose.py train
python part4_multimodal_and_final/prepare_pose.py test

# 2. Modality fusion ablations (RGB, RGB+pose, RGB+flow, RGB+pose+flow)
python part4_multimodal_and_final/train_stride2_fusion.py
python part4_multimodal_and_final/test_pose_blend.py runs/layer4_exp
python part4_multimodal_and_final/test_flow_blend.py extract --repo SEA-RAFT --output runs/flow_ablation
python part4_multimodal_and_final/test_flow_blend.py score   --repo SEA-RAFT --output runs/flow_ablation

# 3. Pose-framed RGB crop tuning (LR + epoch selection on unseen ch1)
python part4_multimodal_and_final/compare_rates.py
python part4_multimodal_and_final/train_lower25.py

# 4. Final model training (804/204 take-disjoint split, head_lr=1e-4, layer4_lr=1e-5, 23 epochs)
qsub scripts/candidate_batch.sh

# 5. Final Kaggle test prediction (threshold=0.80 -> submission_main224_804_ep23_head0001_t080.csv)
qsub scripts/predict_epoch23.sh
```

## Summary of Key Results

| Part | Method / Experiment | Metric | Result |
|---|---|---|---|
| **Part 1** | ResNet-18 RGB baseline (stride-4, 5 ep) | Val Macro-F1 (204) | `0.8832` |
| **Part 1** | Full-frame R(2+1)D-18 `layer4` + `MotionClassifier` (stride-2) | Val Macro-F1 (204) | `0.9701` |
| **Part 2** | SEA-RAFT vs. TV-L1 on `flow_pose_subset` (100 videos, 33,844 pairs) | EPE / Outlier >3px / Photo MAE | `0.264 px` / `1.46%` / `0.813` (vs. `0.876` TV-L1) |
| **Part 3** | YOLO11s-pose + ByteTrack vs. AlphaPose (100 videos, COCO-17) | Tracked / Matched / Mean Dist | `100.0%` / `85.4%` / `16.34 px` |
| **Part 4** | Unseen `ch2` late fusion: RGB / +Pose / +Flow / +Flow+Pose | Held-out `ch2` Macro-F1 (68) | `0.5597` / `0.5627` / `0.5043` / `0.5522` |
| **Part 4 (Final)** | Pose-cropped R(2+1)D-18 (`head_lr=1e-4`, `layer4_lr=1e-5`, ep 23, `t=0.80`) | Unseen `ch1` / Val (204) / **Kaggle Public** | `0.8820` / `0.9842` / **`0.58385`** |
