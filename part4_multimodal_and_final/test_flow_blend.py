"""Evaluate fixed RGB/flow and RGB/flow/pose blends on the held-out ch2 takes."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from course_data import data_file, video_file


def split():
    rows = pd.read_csv(data_file("train.csv")).merge(
        pd.read_csv("baseline_split.csv")[["video_id", "split"]],
        on="video_id", how="outer", validate="one_to_one", indicator=True)
    if len(rows) != 1008 or not rows._merge.eq("both").all():
        raise ValueError("Unexpected assignments")
    train = rows[rows.split.eq("train") & rows.view.isin(["ch0", "ch1"])]
    val = rows[rows.split.eq("validation") & rows.view.eq("ch2")]
    if (len(train), len(val)) != (536, 68) or set(train["take"]) & set(val["take"]):
        raise ValueError("Unexpected held-out ch2 split")
    return train, val


def frame_windows(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 2:
            raise ValueError(f"Too few frames in {path}")
        length = min(9, count)
        starts = np.unique(np.linspace(0, count - length, 4, dtype=int))
        for start in starts:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(start)):
                raise ValueError(f"Could not seek in {path}")
            frames = []
            for _ in range(length):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Could not read window at {start} in {path}")
                small = cv2.resize(frame, (320, 192), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            yield np.stack(frames)
    finally:
        cap.release()


def flow_features(path, model, iters):
    import torch
    import torch.nn.functional as F

    windows = []
    with torch.inference_mode():
        for frames in frame_windows(path):
            x = torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float()
            moments = []
            for start in range(0, len(x) - 1, 4):
                end = min(start + 4, len(x) - 1)
                flow = model(x[start:end], x[start+1:end+1], iters=iters, test_mode=True)["flow"][-1]
                # Preserve opposite directions in each cell through compression and recoil.
                channels = torch.cat((flow.relu(), (-flow).relu(), flow.norm(dim=1, keepdim=True)), dim=1)
                moments.append(F.adaptive_avg_pool2d(channels, (3, 4)).flatten(1))
            series = torch.cat(moments)
            windows.append(torch.cat((series.mean(0), series.amax(0), series.std(0, unbiased=False))))
        stacked = torch.stack(windows)
        return torch.cat((stacked.mean(0), stacked.amax(0))).cpu().numpy()


def extract(ids, cache, repo):
    from part2_flow import load_model

    cache.mkdir(parents=True, exist_ok=True)
    model = None
    for i, vid in enumerate(ids, 1):
        dest = cache / (vid + ".npy")
        if dest.is_file():
            value = np.load(dest, allow_pickle=False)
        else:
            if model is None:
                model, iters = load_model(repo)
            value = flow_features(video_file(vid, "train"), model, iters)
        if value.shape != (360,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid flow descriptor for {vid}")
        if not dest.is_file():
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                np.save(tmp, value)
            Path(tmp.name).replace(dest)
        if i == 1 or i % 25 == 0 or i == len(ids):
            print(f"Flow features {i}/{len(ids)}", flush=True)


def probabilities(train, val, labels, features):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    x = scaler.fit_transform(np.stack([features(v) for v in train.video_id]))
    v = scaler.transform(np.stack([features(k) for k in val.video_id]))
    columns = []
    for label in labels:
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500,
                                   solver="liblinear", random_state=42).fit(x, train[label])
        columns.append(model.predict_proba(v)[:, 1])
    return np.column_stack(columns)


def score(train, val, cache, out):
    from rgb_model import f1_per_label
    from test_pose_blend import signals

    labels = pd.read_csv(data_file("sample_submission.csv"), nrows=0).columns[1:].tolist()
    ref = pd.read_csv("layer4_ch2_9141691/validation.csv").set_index("video_id", verify_integrity=True)
    if len(labels) != 13 or set(ref.index) != set(val.video_id):
        raise ValueError("Mismatched reference predictions")
    ref = ref.loc[val.video_id]
    truth = val[labels].to_numpy()
    np.testing.assert_array_equal(truth, ref[labels].to_numpy())
    rgb = ref[["score_" + k for k in labels]].to_numpy(dtype=np.float32)
    pose = probabilities(train, val, labels, signals)
    flow = probabilities(train, val, labels, lambda vid: np.load(cache / (vid + ".npy")))
    predictions = {"rgb": rgb, "rgb_pose": .8*rgb + .2*pose, "rgb_flow": .8*rgb + .2*flow,
                   "rgb_flow_pose": .8*rgb + .1*flow + .1*pose}
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, values in predictions.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid probabilities for {name}")
        flags = values >= .8
        f1 = f1_per_label(truth, values, .8)
        if name in ("rgb", "rgb_pose"):
            target = {"rgb": .5596764347, "rgb_pose": .5627406781}[name]
            np.testing.assert_allclose(f1.mean(), target, rtol=0, atol=1e-8)
        pd.DataFrame(values, columns=labels, index=val.video_id).to_csv(out / (name + "_scores.csv"))
        for j, label in enumerate(labels):
            y, p = truth[:, j].astype(bool), flags[:, j]
            results.append((name, label, f1[j], (y & p).sum(), (~y & p).sum(), (y & ~p).sum()))
        print(f"{name} macro-F1 {f1.mean():.9f}", flush=True)
    table = pd.DataFrame(results, columns=["model", "error", "f1", "tp", "fp", "fn"])
    table.to_csv(out / "per_error.csv", index=False)
    print(table.groupby("model").f1.mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract", "score"])
    parser.add_argument("--repo", type=Path, default=Path("SEA-RAFT"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    training, validation = split()
    cache_dir = Path(__file__).resolve().parent / "flow_searaft_320x192_4win9_v1"
    if args.mode == "extract":
        extract([*training.video_id, *validation.video_id], cache_dir, args.repo)
    else:
        score(training, validation, cache_dir, args.output)
