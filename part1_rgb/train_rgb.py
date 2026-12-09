"""Train layer4 using the saved take-disjoint split and camera-transfer folds."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from course_data import data_file
from rgb_model import (
    MotionClassifier,
    cache_videos,
    f1_per_label,
    mix_error_pairs,
    partition,
    predict,
    save_atomic,
    video_features,
)


def train_fixed_schedule(train, labels, clean, cropped, layer4, pool, head, evaluate, *, head_lr=3e-4, epochs=15):
    device = next(head.parameters()).device
    ids = train.video_id.tolist()
    y = torch.tensor(train[labels].to_numpy(), device=device, dtype=torch.float32)
    positives = y.sum(0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=(len(y) - positives) / positives.clamp_min(1)
    )
    classes = np.where(
        train[labels].sum(axis=1) == 1, train[labels].to_numpy().argmax(1), -1
    )
    opt = torch.optim.AdamW(
        [
            {"params": layer4.parameters(), "lr": 1e-5},
            {"params": head.parameters(), "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    crop_rng, mix_rng = random.Random(917), random.Random(42)
    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for batch_index, idx in enumerate(torch.randperm(len(ids)).split(8)):
            opt.zero_grad(set_to_none=True)
            seq = []
            for i in idx.tolist():
                folder = cropped if crop_rng.random() < 0.5 else clean
                seq.append(
                    video_features(folder / (ids[i] + ".pt"), layer4, pool, device)
                )
            target = y[idx.to(device)]
            loss = criterion(head(seq), target)
            mixed, unions = mix_error_pairs(seq, target, classes[idx.numpy()], mix_rng)
            if mixed:
                loss = 0.75 * loss + 0.25 * criterion(head(mixed), torch.stack(unions))
            loss.backward()
            if epoch == 1 and batch_index == 0:
                for module in (layer4, head):
                    grad = next(module.parameters()).grad
                    if grad is None or not torch.isfinite(grad).all() or not grad.any():
                        raise RuntimeError(
                            "Missing, zero or invalid first-batch gradient"
                        )
                print(
                    "First-batch gradient check passed for layer4 and head.", flush=True
                )
            opt.step()
            total_loss += loss.item() * len(idx)
        loss_value = total_loss / len(ids)
        print(f"Epoch {epoch}/{epochs} | training loss {loss_value:.5f}", flush=True)
        evaluate(epoch, loss_value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=("standard", "ch0", "ch1", "ch2"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    run.mkdir(parents=True, exist_ok=False)
    labels = (
        pd.read_csv(data_file("sample_submission.csv"), nrows=0).columns[1:].tolist()
    )
    source = pd.read_csv(data_file("train.csv"))
    split = pd.read_csv("baseline_split.csv", usecols=["video_id", "split"])
    data = source.merge(split, on="video_id", validate="one_to_one")
    if (
        len(data) != 1008
        or len(labels) != 13
        or data["take"].nunique() != 336
        or not data.groupby("take").split.nunique().eq(1).all()
    ):
        raise ValueError("Unexpected training data or split")
    if args.fold == "standard":
        train = data[data.split.eq("train")]
        val = data[data.split.eq("validation")]
        if (
            (len(train), len(val)) != (804, 204)
            or set(train["take"]) & set(val["take"])
            or set(train.view) != {"ch0", "ch1", "ch2"}
            or set(val.view) != set(train.view)
        ):
            raise ValueError(
                "Expected 804 training and 204 validation videos on separate takes"
            )
    else:
        train = data[data.split.eq("train") & data.view.ne(args.fold)]
        val = data[data.split.eq("validation") & data.view.eq(args.fold)]
        if (len(train), len(val)) != (536, 68) or set(train["take"]) & set(val["take"]):
            raise ValueError("Invalid holdout split")
    print(f"Fold {args.fold}, {len(train)} train, {len(val)} validation", flush=True)
    torch.manual_seed(42)
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    backbone = r2plus1d_18(weights=weights).cuda()
    prefix, last = partition(backbone)
    head = MotionClassifier(len(labels)).cuda()
    with TemporaryDirectory(prefix="cpr_l4_train_") as scratch:
        clean, cropped = Path(scratch) / "clean", Path(scratch) / "crop"
        print("Preparing original training features", flush=True)
        cache_videos(
            train.video_id.tolist(), "train", clean, prefix, weights.transforms(), 2
        )
        print("Preparing original validation features (evaluation only)", flush=True)
        cache_videos(
            val.video_id.tolist(), "train", clean, prefix, weights.transforms(), 2
        )
        print("Preparing cropped training features", flush=True)
        cache_videos(
            train.video_id.tolist(),
            "train",
            cropped,
            prefix,
            weights.transforms(),
            2,
            crop=True,
        )
        history = []
        best = -1.0

        def evaluate(epoch, loss):
            nonlocal best
            if args.fold != "standard" and epoch != 15:
                return
            scores = predict(
                val.video_id.tolist(), clean, last, backbone.avgpool, head, "cuda"
            )
            f1 = f1_per_label(val[labels].to_numpy(), scores, 0.8)
            macro = float(f1.mean())
            history.append(
                dict(epoch=epoch, train_loss=loss, val_macro_f1=macro, threshold=0.8)
            )
            pd.DataFrame(history).to_csv(run / "history.csv", index=False)
            print(
                f"Validation epoch {epoch}: macro-F1 {macro:.6f} | threshold 0.80",
                flush=True,
            )
            if macro <= best:
                return
            best = macro
            save_atomic(
                dict(
                    layer4=last.state_dict(),
                    head=head.state_dict(),
                    labels=labels,
                    pretrained="R2Plus1D_18_Weights.KINETICS400_V1",
                    epoch=epoch,
                    val_macro_f1=macro,
                    threshold=0.8,
                    frame_stride=2,
                    crop_aug=True,
                    mix_errors=True,
                    training_videos=len(train),
                    validation_videos=len(val),
                    holdout_view=None if args.fold == "standard" else args.fold,
                ),
                run / "best.pt",
            )
            table = val[["video_id", "take", "view"] + labels].copy()
            table[["score_" + k for k in labels]] = scores
            table.to_csv(run / "validation.csv", index=False)
            pd.DataFrame(
                dict(error=labels, f1=f1, support=val[labels].sum().to_numpy())
            ).to_csv(run / "per_error.csv", index=False)

        train_fixed_schedule(
            train, labels, clean, cropped, last, backbone.avgpool, head, evaluate
        )
    print(f"Saved {run}/best.pt | best macro-F1 {best:.6f}", flush=True)


if __name__ == "__main__":
    main()
