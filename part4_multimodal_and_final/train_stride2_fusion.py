"""Compare stride-2 RGB + predicted pose with a saved, all-camera RGB validation run."""

import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rgb_model import MotionClassifier, mix_error_pairs, save_atomic


DATA = Path("/projectnb/cs541/materials/cpr_challenge")
RGB = Path(".cache/cpr_r2plus1d18_k400_stride2_v1/train")
POSE = Path("part4_pilot")
BASELINE = Path("motion_9134665")
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


class FusionClassifier(MotionClassifier):
    def __init__(self, n_labels):
        super().__init__(n_labels)
        self.pose_encoder = nn.Sequential(nn.Linear(16 * 17 * 3, 64), nn.GELU())
        self.project = nn.Sequential(nn.LayerNorm(512 + 64), nn.Linear(512 + 64, 128), nn.GELU())

    def encode(self, video):
        rgb, pose = video
        pose_features = self.pose_encoder(pose.flatten(1))
        present = (pose[..., 2] > 0).any(dim=(1, 2)).unsqueeze(1)
        return torch.cat((rgb, pose_features * present), dim=1)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_video(video_id, device):
    rgb = torch.load(RGB / f"{video_id}.pt", map_location="cpu", weights_only=True)
    data = torch.load(POSE / f"{video_id}.pt", map_location="cpu", weights_only=True)
    pose = data["pose"]
    n = data["sampled_frames"]
    clips = (n + 15) // 16
    indices = 2 * torch.arange(clips * 16).clamp_max(n - 1).reshape(clips, 16)
    if (n <= 0 or data["video_id"] != video_id or data["frame_stride"] != 2
            or rgb.shape != (clips, 512) or pose.shape != (clips, 16, 17, 3)
            or not torch.equal(data["frame_indices"], indices)
            or not torch.isfinite(pose).all() or not torch.isfinite(rgb).all()):
        raise ValueError(f"Invalid or misaligned stride-2 features for {video_id}")
    return rgb.to(device, torch.float32), pose.to(device, torch.float32)


def f1_by_error(truth, scores, cutoff):
    pred = scores >= cutoff
    tp = (truth & pred).sum(axis=0)
    denom = truth.sum(axis=0) + pred.sum(axis=0)
    return np.divide(2 * tp, denom, out=np.zeros(len(tp)), where=denom != 0)


def split_rows(metadata, assignments):
    split = {r["video_id"]: r["split"] for r in assignments}
    ids = {r["video_id"] for r in metadata}
    if len(ids) != len(metadata) or len(split) != len(assignments) or ids != set(split):
        raise ValueError("Split must cover each labeled video exactly once")
    train = [r for r in metadata if split[r["video_id"]] == "train"]
    val = [r for r in metadata if split[r["video_id"]] == "validation"]
    if ((len(train), len(val)) != (804, 204) or len(split) != 1008
            or {r["take"] for r in train} & {r["take"] for r in val}):
        raise ValueError("Expected the original take-disjoint 804/204 split")
    return train, val


def targets(rows, labels):
    matrix = np.array([[int(r[k]) for k in labels] for r in rows])
    if not np.isin(matrix, [0, 1]).all():
        raise ValueError("Nonbinary class label")
    return matrix.astype(bool)


def reference_scores(val, truth, labels):
    state = torch.load(BASELINE / "best.pt", weights_only=True, map_location="cpu")
    if (state["frame_stride"] != 2 or state["labels"] != labels or state["holdout_view"]
            or not state["mix_errors"]):
        raise ValueError("Expected the all-camera mixed-error stride-2 RGB checkpoint")
    rows = read_csv(BASELINE / "validation.csv")
    by_id = {r["video_id"]: r for r in rows}
    if len(rows) != len(val) or set(by_id) != {r["video_id"] for r in val}:
        raise ValueError("RGB baseline used different validation videos")
    aligned = [by_id[r["video_id"]] for r in val]
    if not np.array_equal(truth, targets(aligned, labels)):
        raise ValueError("RGB baseline has different validation labels")
    scores = np.array([[float(r["score_" + k]) for k in labels] for r in aligned], dtype=np.float32)
    f1 = f1_by_error(truth, scores, state["threshold"])
    if not np.isclose(f1.mean(), state["val_macro_f1"], atol=1e-6):
        raise ValueError("Saved RGB predictions do not reproduce the checkpoint score")
    return f1


@torch.inference_mode()
def predict(model, videos):
    model.eval()
    batches = []
    for i in range(0, len(videos), 8):
        sequences = [model.encode(v) for v in videos[i:i + 8]]
        batches.append(model(sequences).sigmoid().cpu().numpy())
    return np.concatenate(batches)


def fit(train_videos, val_videos, train_y, truth, labels, val_rows, rgb_f1, run, device, epochs=15):
    torch.manual_seed(42)
    rng = random.Random(42)
    model = FusionClassifier(len(labels)).to(device)
    y = torch.tensor(train_y, device=device, dtype=torch.float32)
    positives = y.sum(0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(y) - positives) / positives.clamp_min(1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    class_ids = np.where(train_y.sum(1) == 1, train_y.argmax(1), -1)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for idx in torch.randperm(len(y)).split(8):
            seq = [model.encode(train_videos[i]) for i in idx.tolist()]
            batch_y = y[idx.to(device)]
            loss = loss_fn(model(seq), batch_y)
            mixed, unions = mix_error_pairs(seq, batch_y, class_ids[idx.numpy()], rng)
            if mixed:
                loss = 0.75 * loss + 0.25 * loss_fn(model(mixed), torch.stack(unions))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        scores = predict(model, val_videos)
        values = [f1_by_error(truth, scores, t) for t in THRESHOLDS]
        selected = int(np.argmax([v.mean() for v in values]))
        fusion_f1, threshold = values[selected], THRESHOLDS[selected]
        macro = float(fusion_f1.mean())
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(y), val_macro_f1=macro, threshold=threshold))
        write_csv(run / "history.csv", history)
        print(f"Epoch {epoch}/{epochs}: validation macro-F1 {macro:.4f}, threshold {threshold:.2f}", flush=True)
        if macro > best:
            best = macro
            save_atomic(dict(model=model.state_dict(), epoch=epoch, threshold=threshold,
                             labels=labels, frame_stride=2, val_macro_f1=best,
                             modalities=["rgb", "pose"], mix_errors=True), run / "best.pt")
            comparison = [dict(error=k, support=int(truth[:, j].sum()), rgb_f1=rgb_f1[j],
                               fusion_f1=fusion_f1[j], change=fusion_f1[j] - rgb_f1[j])
                          for j, k in enumerate(labels)]
            write_csv(run / "comparison.csv", comparison)
            predictions = []
            for row, target, prob in zip(val_rows, truth, scores, strict=True):
                item = {k: row[k] for k in ("video_id", "take", "view")}
                item.update(zip(labels, target.astype(int)))
                item.update({"score_" + k: p for k, p in zip(labels, prob)})
                predictions.append(item)
            write_csv(run / "validation.csv", predictions)
    print(f"RGB {rgb_f1.mean():.4f} | RGB + pose {best:.4f} | change {best-rgb_f1.mean():+.4f}", flush=True)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("Submit this training run on an SCC GPU.")
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    with (DATA / "sample_submission.csv").open(newline="") as f:
        labels = next(csv.reader(f))[1:]
    if len(labels) != 13 or len(set(labels)) != 13:
        raise ValueError("Expected 13 distinct error columns")
    train, val = split_rows(read_csv(DATA / "train.csv"), read_csv(Path("baseline_split.csv")))
    train_y, truth = targets(train, labels), targets(val, labels)
    rgb_f1 = reference_scores(val, truth, labels)
    print(f"Training {len(train)} | validation {len(val)} | stride 2 | RGB baseline {rgb_f1.mean():.4f}", flush=True)
    train_videos = [load_video(r["video_id"], device) for r in train]
    val_videos = [load_video(r["video_id"], device) for r in val]
    run = Path("fusion_s2_" + os.environ.get("JOB_ID", "local"))
    run.mkdir(exist_ok=False)
    print(f"All cached pairs aligned. Saving to {run}", flush=True)
    fit(train_videos, val_videos, train_y, truth, labels, val, rgb_f1, run, device)


if __name__ == "__main__":
    main()
