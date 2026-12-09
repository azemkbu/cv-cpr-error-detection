"""Train layer4 on a stable pose-framed 224px RGB crop with a held-out camera."""

import argparse
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from course_data import data_file, video_file
from prepare_pose import sampled_frames
from rgb_model import (
    MotionClassifier,
    clip_batch,
    f1_per_label,
    partition,
    predict,
    save_atomic,
)
from train_rgb import train_fixed_schedule


def stable_box(pose, width, height):
    # Compute robust bounds per joint so frequently visible joints cannot drown out knees or wrists.
    bounds = []
    for track in pose.transpose(1, 0, 2):
        xy = track[:, :2]
        valid = (
            np.isfinite(track).all(1)
            & (track[:, 2] >= 0.5)
            & ((xy >= 0) & (xy <= 1)).all(1)
        )
        if valid.sum() >= max(3, 0.05 * len(track)):
            bounds.append(
                np.quantile(xy[valid], [0.02, 0.98], axis=0) * [width, height]
            )
    if len(bounds) < 5:
        return (0, 0, width, height), True
    low = np.min([b[0] for b in bounds], axis=0)
    high = np.max([b[1] for b in bounds], axis=0)
    span = max((high - low).max(), height * 0.35)
    low -= span * np.array([0.18, 0.12])
    high += span * np.array([0.18, 0.23])  # Include contact area beneath the rescuer.
    side = int(np.ceil((high - low).max()))
    size = np.minimum([width, height], side)
    xy = np.clip(
        np.rint((high + low - size) / 2).astype(int), 0, [width, height] - size
    )
    return tuple([*xy, *(xy + size)]), False


def square_image(frame, box):
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    scale = 224 / max(h, w)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    image = np.full((224, 224, 3), (115, 108, 99), dtype=np.uint8)
    left, top = (224 - w) // 2, (224 - h) // 2
    image[top : top + h, left : left + w] = cv2.cvtColor(
        cv2.resize(roi, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    return image


@torch.inference_mode()
def cache_one(
    vid,
    clean,
    augment,
    prefix,
    mean,
    std,
    preview,
    *,
    folder_name="train",
    poses=Path("cache/pose_train"),
):
    data = torch.load(poses / (vid + ".pt"), map_location="cpu", weights_only=True)
    n = data["sampled_frames"]
    indices = data["frame_indices"].flatten()[:n].numpy()
    if (
        data["video_id"] != vid
        or data["frame_stride"] != 2
        or not np.array_equal(indices, 2 * np.arange(n))
    ):
        raise ValueError(f"Misaligned pose track for {vid}")
    pose = data["pose"].reshape(-1, 17, 3)[:n].numpy()
    frames = []
    for i, frame in sampled_frames(video_file(vid, folder_name)):
        if i == 0:
            h, w = frame.shape[:2]
            box, fallback = stable_box(pose, w, h)
        frames.append(square_image(frame, box))
    if len(frames) != n or not n:
        raise ValueError(f"Decoded length mismatch for {vid}")
    if preview:
        cv2.imwrite(str(preview), cv2.cvtColor(frames[n // 2], cv2.COLOR_RGB2BGR))
    clips = clip_batch(np.stack(frames))
    rng = random.Random("crop208_v1:" + vid)
    top, left = rng.randint(0, 16), rng.randint(0, 16)
    for folder in (clean, augment):
        if folder is None:
            continue
        features = []
        for batch in clips.split(2):
            x = batch.cuda().permute(0, 2, 1, 3, 4).float().div_(255)
            if folder == augment:
                x = x[..., top : top + 208, left : left + 208]
                x = torch.nn.functional.interpolate(
                    x.flatten(0, 1),
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(len(batch), 3, 16, 224, 224)
            features.append(prefix((x - mean) / std).cpu().half())
        save_atomic(torch.cat(features), folder / (vid + ".pt"))
    return (vid, *box, fallback)


def build_model(labels):
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    backbone = r2plus1d_18(weights=weights).cuda()
    prefix, last = partition(backbone)
    head = MotionClassifier(len(labels)).cuda()
    mean, std = [
        torch.tensor(v, device="cuda").view(1, 3, 1, 1, 1)
        for v in (weights.transforms().mean, weights.transforms().std)
    ]
    return prefix, last, backbone.avgpool, head, mean, std


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", choices=("ch0", "ch2"), default="ch2")
    camera = parser.parse_args().holdout
    experiment = Path("runs")
    labels = (
        pd.read_csv(data_file("sample_submission.csv"), nrows=0).columns[1:].tolist()
    )
    rows = pd.read_csv(data_file("train.csv")).merge(
        pd.read_csv("baseline_split.csv", usecols=["video_id", "split"]),
        on="video_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if len(rows) != 1008 or len(labels) != 13 or not rows._merge.eq("both").all():
        raise ValueError("Unexpected labeled videos or split assignments")
    train = rows[rows.split.eq("train") & rows.view.ne(camera)]
    val = rows[rows.split.eq("validation") & rows.view.eq(camera)]
    if (
        (len(train), len(val)) != (536, 68)
        or set(train["take"]) & set(val["take"])
        or set(train.view) != {"ch0", "ch1", "ch2"} - {camera}
    ):
        raise ValueError(f"Unexpected {camera} holdout")
    ref_dir = experiment / camera
    ref = pd.read_csv(ref_dir / "validation.csv").set_index(
        "video_id", verify_integrity=True
    )
    assert set(ref.index) == set(val.video_id)
    ref = ref.loc[val.video_id]
    truth = val[labels].to_numpy()
    np.testing.assert_array_equal(ref[labels].to_numpy(), truth)
    columns = ["score_" + k for k in labels]
    original = ref[columns].to_numpy(dtype="float32")
    out = experiment / f"main224_{camera}_{os.environ.get('JOB_ID', 'local')}"
    out.mkdir()
    torch.manual_seed(42)
    prefix, last, pool, head, mean, std = build_model(labels)
    examples = set(train.groupby("view").head(2).video_id)
    train_ids = set(train.video_id)
    with TemporaryDirectory(prefix="cpr_main224_") as tmp:
        clean, jitter = Path(tmp) / "clean", Path(tmp) / "jitter"
        clean.mkdir()
        jitter.mkdir()
        boxes = []
        for i, vid in enumerate([*train.video_id, *val.video_id], 1):
            preview = out / (vid + ".jpg") if vid in examples else None
            boxes.append(
                cache_one(
                    vid,
                    clean,
                    jitter if vid in train_ids else None,
                    prefix,
                    mean,
                    std,
                    preview,
                )
            )
            if i == 1 or i % 25 == 0 or i == 604:
                print(f"224px RGB features {i}/604", flush=True)
        pd.DataFrame(
            boxes, columns=["video_id", "left", "top", "right", "bottom", "fallback"]
        ).to_csv(out / "boxes.csv", index=False)
        train_fixed_schedule(
            train, labels, clean, jitter, last, pool, head, lambda *_: None
        )
        scores = predict(val.video_id.tolist(), clean, last, pool, head, "cuda")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite probabilities")
    table = val[["video_id", "view", "take", *labels]].copy()
    table[columns] = scores
    table.to_csv(out / "validation.csv", index=False)
    results = pd.DataFrame({"error": labels, "support": truth.sum(0)})
    for name, values in (("original", original), ("main224", scores)):
        flags = values >= 0.8
        results[name + "_tp"] = (flags & (truth == 1)).sum(0)
        results[name + "_fp"] = (flags & (truth == 0)).sum(0)
        results[name + "_fn"] = (~flags & (truth == 1)).sum(0)
        results[name + "_f1"] = f1_per_label(truth, values, 0.8)
    results.to_csv(out / "comparison.csv", index=False)
    save_atomic(
        dict(
            layer4=last.state_dict(),
            head=head.state_dict(),
            labels=labels,
            epoch=15,
            threshold=0.8,
            input_size=224,
            frame_stride=2,
            holdout_view=camera,
        ),
        out / "final.pt",
    )
    print(results.to_string(index=False), flush=True)
    print(
        f"RESULT original {results.original_f1.mean():.9f} main224 {results.main224_f1.mean():.9f}"
    )


if __name__ == "__main__":
    main()
