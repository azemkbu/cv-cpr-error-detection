"""Restore the fine-tuned encoder and head, then verify or build a Kaggle submission."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from course_data import check_submission, data_file
from rgb_model import MotionClassifier, cache_videos, f1_per_label, partition, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "test"])
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run = args.checkpoint.parent
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    sample = pd.read_csv(data_file("sample_submission.csv"), dtype={"video_id": str})
    labels = sample.columns[1:].tolist()
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    if (state["labels"] != labels or state["frame_stride"] != 2
            or state["pretrained"] != "R2Plus1D_18_Weights.KINETICS400_V1"):
        raise ValueError("Checkpoint does not match stride-2 preprocessing or the label order")
    backbone = r2plus1d_18(weights=weights).cuda()
    prefix, last = partition(backbone)
    last.load_state_dict(state["layer4"], strict=True)
    head = MotionClassifier(len(labels)).cuda()
    head.load_state_dict(state["head"], strict=True)
    transform = weights.transforms()
    if args.mode == "verify":
        if state.get("training_videos") == 804 and state.get("holdout_view") is None:
            source = pd.read_csv(data_file("train.csv"))
            split = pd.read_csv("baseline_split.csv", usecols=["video_id", "split"])
            table = source.merge(split, on="video_id", validate="one_to_one")
            table = table[table.split.eq("validation")]
            if len(table) != 204:
                raise ValueError("Expected 204 validation videos")
        else:
            source = pd.read_csv(data_file("train.csv"))
            split = pd.read_csv("baseline_split.csv", usecols=["video_id", "split"])
            table = source.merge(split, on="video_id", validate="one_to_one")
            holdout = state.get("holdout_view", "ch2")
            table = table[table.split.eq("validation") & table.view.eq(holdout)]
        folder = "train"
    else:
        table = sample.copy()
        folder = "test"
    ids = table.video_id.tolist()
    outputs = []
    for start in range(0, len(ids), 64):
        batch = ids[start:start + 64]
        with TemporaryDirectory(prefix="cpr_l4pred_") as tmp:
            clean = Path(tmp)
            cache_videos(batch, folder, clean, prefix, transform, 2)
            outputs.append(predict(batch, clean, last, backbone.avgpool, head, "cuda"))
        print(f"Scored {min(start+64,len(ids))}/{len(ids)}", flush=True)
    scores = np.concatenate(outputs)
    if scores.shape != (len(ids), 13) or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions")
    cutoff = state["threshold"]
    if args.mode == "verify":
        ref = pd.read_csv(run / "validation.csv").set_index("video_id", verify_integrity=True)
        if set(ref.index) != set(ids):
            raise ValueError("Validation IDs differ")
        ref = ref.loc[ids]
        expected = ref[["score_" + k for k in labels]].to_numpy(np.float32)
        truth = table[labels].to_numpy()
        macro = f1_per_label(truth, scores, cutoff).mean()
        diff = abs(scores - expected).max()
        changes = np.count_nonzero((scores >= cutoff) != (expected >= cutoff))
        print(f"VERIFY | videos {len(ids)} | macro-F1 {macro:.8f} | max score difference {diff:.8g} | changed labels {changes}", flush=True)
        if (not np.array_equal(truth, ref[labels].to_numpy()) or changes
                or diff > 0.001 or abs(macro - state["val_macro_f1"]) > 1e-7):
            raise ValueError("Prediction did not reproduce the reference")
    else:
        if state.get("training_videos") != 804 or state.get("validation_videos") != 204 or state.get("holdout_view") is not None:
            raise ValueError("Expected the all-camera final checkpoint")
        probabilities = table[["video_id"]].copy()
        probabilities[["score_" + k for k in labels]] = scores
        probabilities.to_csv(run / "test_scores.csv", index=False)
        table[labels] = (scores >= cutoff).astype("uint8")
        check_submission(table, sample)
        path = run / "submission_layer4_804.csv"
        tmp = path.with_suffix(".tmp")
        table.to_csv(tmp, index=False)
        os.replace(tmp, path)
        print(f"Saved checked submission {path}, {len(table)} videos, threshold {cutoff}", flush=True)


if __name__ == "__main__":
    main()
