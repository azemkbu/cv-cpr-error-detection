"""Replay the lower head learning rate for 25 epochs on the fixed ch1 holdout."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import recall_score

from course_data import data_file
from rgb_model import f1_per_label, predict, save_atomic
from train_crop import build_model, cache_one
from train_rgb import train_fixed_schedule

EPOCHS = 25
HEAD_LR = .0001
LAYER4_LR = .00001
THRESHOLD = .80
SEED = 42


def write_csv(frame, target):
    temporary = target.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(target)


def main():
    project = Path(__file__).resolve().parent.parent
    cv2.setNumThreads(1)
    truth_data = pd.read_csv(data_file("train.csv"))
    labels = pd.read_csv(data_file("sample_submission.csv"), nrows=0).columns[1:].tolist()
    keys = ["video_id", "view", "take", "class_name"]
    train = pd.read_csv("train_split.csv").merge(truth_data, on=keys, validate="one_to_one")
    val = pd.read_csv("validation_split.csv").merge(truth_data, on=keys, validate="one_to_one")
    assert len(train) == 536 and len(val) == 68 and len(labels) == 13
    assert set(train.view) == {"ch0","ch2"} and set(val.view) == {"ch1"}
    assert set(train["take"]).isdisjoint(val["take"])
    poses = project / "part4_pilot"
    missing = [v for v in [*train.video_id, *val.video_id] if not (poses / (v + ".pt")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} pose-cache files missing from {poses}")

    output = Path("results")
    output.mkdir()
    design = dict(head_lr=HEAD_LR, layer4_lr=LAYER4_LR, seed=SEED, epochs=EPOCHS,
                  threshold=THRESHOLD, holdout="ch1", comparison_job=9165686,
                  train_videos=len(train), validation_videos=len(val))
    (output / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    torch.manual_seed(SEED)
    prefix, layer4, pool, head, mean, std = build_model(labels)
    truth = val[labels].to_numpy(bool)
    history = []
    best_f1 = -1.
    with TemporaryDirectory(prefix="cpr_lower_25_") as temporary:
        clean, augmented = Path(temporary) / "clean", Path(temporary) / "augmented"
        clean.mkdir()
        augmented.mkdir()
        train_ids = set(train.video_id)
        for i, vid in enumerate([*train.video_id, *val.video_id], 1):
            cache_one(vid, clean, augmented if vid in train_ids else None,
                      prefix, mean, std, None, poses=poses)
            if i == 1 or i % 50 == 0 or i == len(train) + len(val):
                print(f"Cached {i}/{len(train)+len(val)} crops", flush=True)
        del prefix, mean, std

        def evaluate(epoch, loss):
            nonlocal best_f1
            scores = predict(val.video_id.tolist(), clean, layer4, pool, head, "cuda")
            if scores.shape != truth.shape or not np.isfinite(scores).all():
                raise ValueError("Invalid validation predictions")
            flags = scores >= THRESHOLD
            record = dict(
                epoch=epoch,
                train_loss=loss,
                macro_f1=float(f1_per_label(truth, scores, THRESHOLD).mean()),
                macro_recall=recall_score(truth, flags, average="macro"),
                exact_match=int((truth == flags).all(1).sum()),
                validation_videos=len(val),
            )
            history.append(record)
            write_csv(pd.DataFrame(history), output / "history.csv")
            print(record, flush=True)
            names = []
            if record["macro_f1"] > best_f1:
                best_f1 = record["macro_f1"]
                names.append("best")
            if epoch in (15, EPOCHS):
                names.append(f"epoch_{epoch}")
            if names:
                table = val[["video_id", "view", "take", *labels]].copy()
                table[["score_" + k for k in labels]] = scores
                for name in names:
                    write_csv(table, output / (name + "_validation.csv"))
                    if name == "best" or epoch == EPOCHS:
                        state = {**design, **record, "layer4": layer4.state_dict(),
                                 "head": head.state_dict(), "labels": labels}
                        save_atomic(state, output / (name + ".pt"))

        train_fixed_schedule(train, labels, clean, augmented, layer4, pool, head, evaluate,
                             head_lr=HEAD_LR, epochs=EPOCHS)
    (output / "complete").write_text(f"{EPOCHS}\n")


if __name__ == "__main__":
    main()
