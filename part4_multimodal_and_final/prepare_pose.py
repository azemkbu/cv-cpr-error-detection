"""Prepare stride-2 YOLO11s-pose rescuer tracks for training and test videos."""

import argparse
import fcntl
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
import torch

from course_data import data_file, video_file


def sampled_frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {path}")
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % 2 == 0:
                yield i, frame
            i += 1
    finally:
        cap.release()


def track_score(track, history):
    total = 0.0
    for people in history:
        if track not in people:
            continue
        box, joints = people[track]
        reach = []
        for shoulder, wrist in ((5, 9), (6, 10)):
            if min(joints[shoulder, 2], joints[wrist, 2]) >= 0.5:
                reach.append(joints[wrist, 1] - joints[shoulder, 1])
        if reach:
            height = max(1.0, box[3] - box[1])
            total += float(np.clip(np.mean(reach) / height, 0, 1))
    return total / len(history)


def make_clips(history, indices, selected, size):
    pose = np.zeros((len(history), 17, 3), dtype=np.float32)
    for t, people in enumerate(history):
        if selected in people:
            joints = people[selected][1]
            valid = np.isfinite(joints).all(axis=1) & (joints[:, 2] >= 0.5)
            pose[t, valid] = joints[valid]
            pose[t, :, :2] /= size
    positions = np.arange(len(history))
    positions = np.pad(positions, (0, -len(history) % 16), mode="edge").reshape(-1, 16)
    return torch.from_numpy(pose[positions]), torch.tensor(indices)[positions]


def extract(model, path, video_id, directory, device):
    for tracker in getattr(model.predictor, "trackers", []):
        tracker.reset()
    history, indices = [], []
    for i, frame in sampled_frames(path):
        h, w = frame.shape[:2]
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.1,
            device=device,
            verbose=False,
        )[0]
        people = {}
        if result.boxes.id is not None:
            for track, box, joints in zip(
                result.boxes.id.int().tolist(),
                result.boxes.xyxy.cpu().numpy(),
                result.keypoints.data.cpu().numpy(),
                strict=True,
            ):
                people[track] = (box, joints)
        indices.append(i)
        history.append(people)
    if not history:
        raise ValueError(f"No frames decoded: {path}")
    scores = {
        track: track_score(track, history) for track in sorted(set().union(*history))
    }
    selected = (
        max(scores, key=scores.get) if scores and max(scores.values()) > 0 else None
    )
    if selected is None:
        print(
            f"Missing pose: {video_id}; recording zero-confidence features", flush=True
        )
    pose, frame_ids = make_clips(history, indices, selected, (w, h))
    output = directory / f"{video_id}.pt"
    value = dict(
        video_id=video_id,
        pose=pose,
        frame_indices=frame_ids,
        track_id=selected,
        frame_stride=2,
        sampled_frames=len(indices),
    )
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(value, tmp_path)
        tmp_path.replace(output)
    finally:
        tmp_path.unlink(missing_ok=True)
    present = sum(selected in people for people in history)
    print(
        f"{video_id}: selected ID {selected}, present {present}/{len(indices)}; saved {output}",
        flush=True,
    )


def reusable(path, video_id):
    if not path.is_file():
        return False
    try:
        value = torch.load(path, weights_only=True, map_location="cpu")
        n = value["sampled_frames"]
        if not isinstance(n, int) or n <= 0:
            return False
        clips = (n + 15) // 16
        expected = 2 * torch.arange(clips * 16).clamp_max(n - 1).reshape(clips, 16)
        return (
            value["video_id"] == video_id
            and value["frame_stride"] == 2
            and value["pose"].shape == (clips, 16, 17, 3)
            and torch.isfinite(value["pose"]).all().item()
            and torch.equal(value["frame_indices"], expected)
        )
    except (
        EOFError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        pickle.UnpicklingError,
    ):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "test"))
    args = parser.parse_args()
    from ultralytics import YOLO

    source = "train.csv" if args.split == "train" else "sample_submission.csv"
    ids = pd.read_csv(data_file(source), usecols=["video_id"], dtype=str).video_id
    directory = Path("cache") / f"pose_{args.split}"
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = None
    device = 0 if torch.cuda.is_available() else "cpu"
    with (directory / ".extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, vid in enumerate(ids, 1):
            if not reusable(directory / (vid + ".pt"), vid):
                if model is None:
                    model = YOLO("yolo11s-pose.pt")
                extract(model, video_file(vid, args.split), vid, directory, device)
            if index % 50 == 0 or index == len(ids):
                print(
                    f"Prepared {index}/{len(ids)} {args.split} pose tracks", flush=True
                )


if __name__ == "__main__":
    main()
