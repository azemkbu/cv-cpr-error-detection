"""Evaluate two fixed pose-framed RGB recipes on the existing all-camera 80/20 split."""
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

THRESHOLD = .80
SEED = 42
LAYER4_LR = .00001
RUNS = {
    "lower_head": {"head_lr": .0001, "epochs": 23, "score_epochs": [15, 23]},
}


def load_split(project):
    labels = pd.read_csv(data_file("sample_submission.csv"), nrows=0).columns[1:].tolist()
    labeled = pd.read_csv(data_file("train.csv"))
    split = pd.read_csv(project / "baseline_split.csv", usecols=["video_id", "split"])
    assert set(labeled.video_id) == set(split.video_id) and len(labels) == 13
    rows = labeled.merge(split, on="video_id", validate="one_to_one")
    train, val = (rows[rows.split.eq(name)].copy() for name in ("train", "validation"))
    assert (len(train), len(val)) == (804, 204)
    assert train.view.value_counts().to_dict() == {cam: 268 for cam in ("ch0", "ch1", "ch2")}
    assert val.view.value_counts().to_dict() == {cam: 68 for cam in ("ch0", "ch1", "ch2")}
    assert set(train["take"]).isdisjoint(val["take"])
    previous = pd.read_csv("previous_ch1_validation.csv")
    assert set(val["take"]).isdisjoint(previous["take"])
    assert val[labels].sum().gt(0).all()
    return labels, train, val


def main():
    project = Path(__file__).resolve().parent.parent
    cv2.setNumThreads(1)
    labels, train, val = load_split(project)
    poses = project / "part4_pilot"
    all_ids = [*train.video_id, *val.video_id]
    missing = [vid for vid in all_ids if not (poses / (vid + ".pt")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cached pose tracks missing from {poses}")
    out = Path("results")
    out.mkdir()
    for name, frame in [("train", train), ("validation", val)]:
        frame[["video_id", "view", "take", "class_name"]].to_csv(out / f"{name}_split.csv", index=False)
    design = dict(
        split="original_standard_take_disjoint", seed=SEED, train_videos=len(train),
        validation_videos=len(val), layer4_lr=LAYER4_LR, threshold=THRESHOLD,
        input_size=224, frame_stride=2, architecture="R(2+1)D-18 plus temporal head",
        framing="stable YOLO11s-pose crop", training_recipes=RUNS,
        epoch_selection_job=9166430,
    )
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(design, flush=True)

    torch.manual_seed(SEED)
    prefix, layer4, pool, head, mean, std = build_model(labels)
    truth = val[labels].to_numpy(bool)
    view = val.view.to_numpy()
    groups = {"all": np.ones(len(val), dtype=bool)}
    groups.update({camera: view == camera for camera in ("ch0", "ch1", "ch2")})
    report, errors = [], []
    with TemporaryDirectory(prefix="cpr_standard_lr_") as temporary:
        clean, jitter = Path(temporary) / "clean", Path(temporary) / "jitter"
        clean.mkdir()
        jitter.mkdir()
        training_ids = set(train.video_id)
        for i, vid in enumerate(all_ids, 1):
            cache_one(vid, clean, jitter if vid in training_ids else None,
                      prefix, mean, std, None, poses=poses)
            if i == 1 or i % 50 == 0 or i == len(all_ids):
                print(f"Cached {i}/{len(all_ids)} crops", flush=True)
        del prefix, layer4, pool, head, mean, std

        for name, recipe in RUNS.items():
            print(f"Training {name}: head rate={recipe['head_lr']}, epochs={recipe['epochs']}", flush=True)
            torch.manual_seed(SEED)
            model = build_model(labels)
            layer4, pool, head = model[1:4]
            del model
            run_dir = out / name
            run_dir.mkdir()
            history = []

            def evaluate(epoch, loss):
                history.append(dict(epoch=epoch, train_loss=loss))
                if epoch not in recipe["score_epochs"]:
                    return
                scores = predict(val.video_id.tolist(), clean, layer4, pool, head, "cuda")
                if scores.shape != truth.shape or not np.isfinite(scores).all():
                    raise ValueError("Invalid validation predictions")
                table = val[["video_id", "view", "take", *labels]].copy()
                table[["score_" + label for label in labels]] = scores
                table.to_csv(run_dir / f"epoch_{epoch}_validation.csv", index=False)

                for group, mask in groups.items():
                    target, values = truth[mask], scores[mask]
                    flags = values >= THRESHOLD
                    f1 = f1_per_label(target, values, THRESHOLD)
                    record = dict(
                        run=name, epoch=epoch, group=group, head_lr=recipe["head_lr"],
                        layer4_lr=LAYER4_LR, macro_f1=f1.mean(),
                        macro_recall=recall_score(target, flags, average="macro"),
                        exact_match=int((target == flags).all(axis=1).sum()),
                        validation_videos=int(mask.sum()),
                    )
                    report.append(record)
                    errors.append(pd.DataFrame({
                        "run": name, "epoch": epoch, "group": group, "label": labels,
                        "support": target.sum(0), "tp": (target & flags).sum(0),
                        "fp": (~target & flags).sum(0), "fn": (target & ~flags).sum(0),
                        "f1": f1,
                    }))
                    if group == "all":
                        print(record, flush=True)
                if epoch == recipe["epochs"]:
                    save_atomic(dict(layer4=layer4.state_dict(), head=head.state_dict(),
                                     labels=labels, epoch=epoch, head_lr=recipe["head_lr"],
                                     layer4_lr=LAYER4_LR, threshold=THRESHOLD),
                                run_dir / "final.pt")

            train_fixed_schedule(train, labels, clean, jitter, layer4, pool, head, evaluate,
                                 head_lr=recipe["head_lr"], epochs=recipe["epochs"])
            pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
            del layer4, pool, head
    pd.DataFrame(report).to_csv(out / "comparison.csv", index=False)
    pd.concat(errors, ignore_index=True).to_csv(out / "per_label.csv", index=False)
    (out / "complete").write_text("complete\n")


if __name__ == "__main__":
    main()
