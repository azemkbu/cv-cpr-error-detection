"""Compare YOLO11s-pose with the CPR subset's AlphaPose reference (COCO-17)."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path("/projectnb/cs541/materials/cpr_challenge/flow_pose_subset")
PILOT = "CPR_Dataset_S0/C13_S0/r03/ch2"
OUT = Path("part3_pose_results")
NAMES = ("nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder "
         "left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee "
         "right_knee left_ankle right_ankle").split()
TORSO = [5, 6, 11, 12]
REF_MIN, PRED_MIN = 0.30, 0.50


def valid(xy, conf, cutoff):
    return (np.isfinite(xy).all(axis=-1) & (xy != 0).any(axis=-1)
            & np.isfinite(conf) & (conf >= cutoff))


def torso_vote(ref, eligible, detections):
    """Vote for the closest tracked torso, requiring two shared reliable joints."""
    anchors = ref[TORSO]
    usable = eligible[TORSO]
    if usable.sum() < 2:
        return None
    # One visible torso span gives a scale-aware gate against unrelated detections.
    limit = max(20.0, float(np.linalg.norm(np.ptp(anchors[usable], axis=0))))
    candidates = []
    for track, joints in detections.items():
        torso = joints[TORSO]
        shared = usable & valid(torso[:, :2], torso[:, 2], PRED_MIN)
        if shared.sum() < 2:
            continue
        distances = np.linalg.norm(torso[shared, :2] - anchors[shared], axis=1)
        # Charge the gate distance for eligible anchors missing from this detection.
        cost = (distances.sum() + (usable.sum() - shared.sum()) * limit) / usable.sum()
        if cost < limit:
            candidates.append((cost, track))
    return min(candidates)[1] if candidates else None


def compare(ref, scores, history):
    eligible = valid(ref, scores, REF_MIN)
    votes = Counter()
    for xy, mask, detections in zip(ref, eligible, history, strict=True):
        winner = torso_vote(xy, mask, detections)
        if winner is not None:
            votes[winner] += 1
    ranked = votes.most_common()
    track = ranked[0][0] if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]) else None
    pred = np.full((*ref.shape[:2], 3), np.nan)
    present = 0
    for i, detections in enumerate(history):
        if track is not None and track in detections:
            pred[i] = detections[track]
            present += 1
    matched = eligible & valid(pred[:, :, :2], pred[:, :, 2], PRED_MIN)
    distance = np.linalg.norm(pred[:, :, :2] - ref, axis=2)
    return dict(track=track, votes=dict(votes), frames=len(history), present=present,
                eligible=eligible.sum(axis=0).tolist(), matched=matched.sum(axis=0).tolist(),
                sum_px=np.where(matched, distance, 0).sum(axis=0).tolist())


def report(rows):
    eligible, matched, errors = [np.sum([r[key] for r in rows], axis=0)
                                 for key in ("eligible", "matched", "sum_px")]
    print(f"{'joint':16s}  {'matched/eligible':>18s}  {'coverage':>9s}  {'mean px':>9s}")
    def line(label, n, total, error):
        mean = f"{error / n:.2f}" if n else "n/a"
        coverage = f"{100 * n / total:.1f}%" if total else "n/a"
        print(f"{label:16s}  {str(n) + '/' + str(total):>18s}  {coverage:>9s}  {mean:>9s}")
    line("ALL 17", matched.sum(), eligible.sum(), errors.sum())
    for j, name in enumerate(NAMES):
        line(name, matched[j], eligible[j], errors[j])


def evaluate(row):
    import cv2
    import torch
    from ultralytics import YOLO

    name = row["frame_dir"]
    frames = sorted((ROOT / name).glob("*.jpg"), key=lambda p: int(p.stem))
    ref = np.asarray(row["keypoint"][0, :, :17, :], dtype=np.float64) / 4
    scores = np.asarray(row["keypoint_score"][0, :, :17])
    n = len(frames)
    if not n or n != row["total_frames"] or ref.shape != (n, 17, 2) or scores.shape != (n, 17):
        raise ValueError(f"Frame/reference shape mismatch: {name}")
    torch.set_num_threads(2)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"{name}: {n} frames; device={device}", flush=True)
    model = YOLO("yolo11s-pose.pt")
    history = []
    for path in frames:
        frame = cv2.imread(str(path))
        if frame is None or frame.shape[:2] != (540, 960):
            raise ValueError(f"Unexpected image: {path}")
        result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                             conf=0.1, device=device, verbose=False)[0]
        detections = {}
        if result.boxes.id is not None:
            ids = result.boxes.id.int().tolist()
            joints = result.keypoints.data.cpu().numpy()
            if joints.shape != (len(ids), 17, 3):
                raise ValueError(f"Unexpected YOLO pose shape: {joints.shape}")
            detections = dict(zip(ids, joints, strict=True))
        history.append(detections)
        if name == PILOT and path.name == "00000021.jpg":
            boxes = result.boxes.xyxy.tolist()
            anchor_ids = [i for i, (x1,y1,x2,y2) in zip(detections, boxes)
                          if x1 <= 315 <= x2 and y1 <= 220 <= y2]
            print(f"Pilot blue-shirt anchor IDs: {anchor_ids}", flush=True)
    stats = compare(ref, scores, history)
    print(f"Selected ID: {stats['track']}; present {stats['present']}/{n}; torso votes {stats['votes']}")
    stats["video"] = name
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    with (ROOT / "keypoints.pkl").open("rb") as f:
        by_name = {str(r["frame_dir"]): r for r in pickle.load(f)}
    if len(by_name) != 100 or PILOT not in by_name:
        raise ValueError("Expected 100 unique videos including the pilot")
    names = [PILOT] + sorted(set(by_name) - {PILOT})
    files = [OUT / f"video_{i:03}.json" for i in range(1, 101)]
    if args.summary:
        missing = [i for i, p in enumerate(files, 1) if not p.exists()]
        if missing:
            raise SystemExit(f"Missing {len(missing)} task results: {missing}")
        rows = [json.loads(p.read_text()) for p in files]
        if [r["video"] for r in rows] != names:
            raise ValueError("Results do not match the expected video list")
        print(f"100 videos; tracked frames {sum(r['present'] for r in rows)}/{sum(r['frames'] for r in rows)}")
        for i, row in enumerate(rows, 1):
            if row["present"] < row["frames"] or row["track"] is None:
                print(f"Check task {i}: {row['video']} present {row['present']}/{row['frames']}")
        report(rows)
        return
    task = int(os.environ["SGE_TASK_ID"])
    if not 1 <= task <= 100:
        parser.error("Use array task 1 for the pilot or tasks 2-100 for the remainder")
    stats = evaluate(by_name[names[task - 1]])
    report([stats])
    OUT.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=OUT, delete=False) as tmp:
        json.dump(stats, tmp, allow_nan=False)
    Path(tmp.name).replace(files[task - 1])
    print(f"Saved {files[task - 1]}")


if __name__ == "__main__":
    main()
