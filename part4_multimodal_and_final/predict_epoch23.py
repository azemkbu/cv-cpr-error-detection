"""Score Kaggle videos with the trained 804-video crop checkpoint, without fitting."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

import cv2
import pandas as pd
import torch

from crop_inference import score
from course_data import data_file
from train_crop import build_model

SUBMISSION_NAME = "submission_main224_804_ep23_head0001_t080.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate the inputs without allocating a GPU.")
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    trained_run = script_dir.parent / "results"
    checkpoint = trained_run / "lower_head" / "final.pt"
    poses = script_dir.parent.parent / "layer4_exp_JNd8qn" / "test_pose_stride2"
    design = json.loads((trained_run / "design.json").read_text())
    assert (design["train_videos"], design["validation_videos"]) == (804, 204)
    assert (design["input_size"], design["frame_stride"]) == (224, 2)
    sample = pd.read_csv(data_file("sample_submission.csv"), dtype={"video_id": str})
    labels = sample.columns[1:].tolist()
    assert len(sample) == 4320 and sample.video_id.is_unique and len(labels) == 13
    missing = [video_id for video_id in sample.video_id if not (poses / (video_id + ".pt")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing test pose tracks in {poses}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = {"epoch": 23, "head_lr": .0001, "layer4_lr": .00001, "threshold": .80, "labels": labels}
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError("Unexpected epoch-23 checkpoint metadata")
    for block in ("layer4", "head"):
        if not state.get(block):
            raise ValueError(f"Checkpoint has no {block} weights")
    print(f"Verified epoch {state['epoch']} checkpoint, 804 training videos, {len(sample)} cached test poses.", flush=True)
    if args.check:
        return

    cv2.setNumThreads(1)
    run = script_dir / "predictions"
    run.mkdir(exist_ok=True)
    with (run / "scoring.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("This checkpoint already has a prediction process.")
        model = build_model(labels)
        model[1].load_state_dict(state["layer4"], strict=True)
        model[3].load_state_dict(state["head"], strict=True)
        score(run, sample, labels, model, poses, SUBMISSION_NAME)


if __name__ == "__main__":
    main()
