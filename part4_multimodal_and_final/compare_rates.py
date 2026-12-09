"""Compare the original head LR with 1e-4, holding the crop model and layer4 LR fixed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score

from course_data import data_file
from rgb_model import f1_per_label, predict, save_atomic
from train_crop import build_model, cache_one
from train_rgb import train_fixed_schedule

CAMERA = "ch1"
SEED = 43
THRESHOLD = .80
RATES = {"original": .0003, "lower_head": .0001}


def fresh_split(project):
    labels = pd.read_csv(data_file("sample_submission.csv"), nrows=0).columns[1:].tolist()
    original = pd.read_csv(project / "baseline_split.csv", usecols=["video_id", "split"])
    videos = pd.read_csv(data_file("train.csv")).merge(original, on="video_id", validate="one_to_one")
    assert len(videos) == 1008 and len(labels) == 13
    assert videos.groupby("take").split.nunique().eq(1).all()
    assert videos.groupby("take").class_name.nunique().eq(1).all()

    takes = videos[["take", "class_name", "split"]].drop_duplicates()
    assert len(takes) == 336
    old_validation = takes[takes.split.eq("validation")]
    previous_counts = old_validation.class_name.value_counts()
    rng = np.random.default_rng(SEED)
    validation_takes = set()
    pool = takes[takes.split.eq("train")]
    for label, count in previous_counts.sort_index().items():
        available = sorted(pool.loc[pool.class_name.eq(label), "take"])
        validation_takes.update(rng.choice(available, size=count, replace=False))

    val = videos[videos["take"].isin(validation_takes) & videos.view.eq(CAMERA)].copy()
    train = videos[~videos["take"].isin(validation_takes) & videos.view.ne(CAMERA)].copy()
    assert len(train) == 536 and len(val) == 68
    assert set(train["take"]).isdisjoint(validation_takes)
    assert validation_takes.isdisjoint(old_validation["take"])
    assert set(train.view) == {"ch0", "ch2"} and (val[labels].sum() > 0).all()
    return labels, train, val


def main():
    project = Path(__file__).resolve().parent.parent
    cv2.setNumThreads(1)
    labels, train, val = fresh_split(project)
    poses = project / "part4_pilot"
    missing = [v for v in [*train.video_id, *val.video_id] if not (poses / (v + ".pt")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} pose-cache files missing from {poses}")
    out = Path("results")
    out.mkdir()
    for name, frame in [("train", train), ("validation", val)]:
        frame[["video_id", "view", "take", "class_name"]].to_csv(out / (name + "_split.csv"), index=False)
    design = dict(holdout=CAMERA, split_seed=SEED, initialization_seed=42,
                  epochs=15, layer4_lr=.00001, head_rates=RATES,
                  train_videos=len(train), validation_videos=len(val), threshold=THRESHOLD)
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(design, flush=True)

    torch.manual_seed(42)
    prefix, layer4, pool, head, mean, std = build_model(labels)
    truth = val[labels].to_numpy(bool)
    report, error_reports = [], []
    with TemporaryDirectory(prefix="cpr_head_lr_") as temp:
        clean, augmented = Path(temp) / "clean", Path(temp) / "augmented"
        clean.mkdir()
        augmented.mkdir()
        training_ids = set(train.video_id)
        for index, vid in enumerate([*train.video_id, *val.video_id], 1):
            cache_one(vid, clean, augmented if vid in training_ids else None,
                      prefix, mean, std, None, poses=poses)
            if index == 1 or index % 50 == 0 or index == len(train) + len(val):
                print(f"Cached {index}/{len(train)+len(val)} crops", flush=True)
        del prefix, layer4, pool, head, mean, std

        for name, rate in RATES.items():
            print(f"Training {name}: head lr={rate:g}, layer4 lr=1e-5", flush=True)
            torch.manual_seed(42)
            _, layer4, pool, head, _, _ = build_model(labels)
            run_dir = out / name
            run_dir.mkdir()
            history = []
            train_fixed_schedule(train, labels, clean, augmented, layer4, pool, head,
                                 lambda epoch, loss: history.append(dict(epoch=epoch, train_loss=loss)),
                                 head_lr=rate)
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            scores = predict(val.video_id.tolist(), clean, layer4, pool, head, "cuda")
            assert scores.shape == truth.shape and np.isfinite(scores).all()
            flags = scores >= THRESHOLD
            table = val[["video_id", "view", "take", *labels]].copy()
            table[["score_" + label for label in labels]] = scores
            table.to_csv(run_dir / "validation.csv", index=False)
            save_atomic(dict(layer4=layer4.state_dict(), head=head.state_dict(),
                             labels=labels, epoch=15, threshold=THRESHOLD, head_lr=rate, layer4_lr=.00001),
                        run_dir / "epoch15.pt")
            errors = pd.DataFrame({
                "run": name, "label": labels, "support": truth.sum(0),
                "tp": (flags & truth).sum(0), "fp": (flags & ~truth).sum(0),
                "fn": (~flags & truth).sum(0), "f1": f1_per_label(truth, scores, THRESHOLD),
            })
            error_reports.append(errors)
            report.append(dict(run=name, head_lr=rate, layer4_lr=.00001,
                               macro_f1=f1_score(truth, flags, average="macro"),
                               macro_recall=recall_score(truth, flags, average="macro"),
                               exact_match=int((truth == flags).all(1).sum()),
                               validation_videos=len(val), final_train_loss=history[-1]["train_loss"]))
            print(report[-1], flush=True)
            del layer4, pool, head
    pd.DataFrame(report).to_csv(out / "comparison.csv", index=False)
    pd.concat(error_reports).to_csv(out / "per_label.csv", index=False)


if __name__ == "__main__":
    main()
