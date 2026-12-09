"""Render two representative pairs from the completed CPR flow experiment."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

project = Path(__file__).resolve().parent.parent
from part2_flow import SUBSET, load_model, measure, read_rgb, video_files

CLIPS = {
    "shallow_ch0": "CPR_Dataset_S1/C10_S1/r09/ch0",
    "random_position_ch1": "CPR_Dataset_S1/C13_S1/r03/ch1",
}


def reference_flow(x_path, y_path):
    channels = []
    for path in (x_path, y_path):
        with Image.open(path) as image:
            channels.append(np.asarray(image.convert("L"), dtype=np.float32))
    return (np.stack(channels) - 127.5) * (20 / 127.5)


def motion_score(flow):
    # Use reference motion only to choose a visible example. Ignore picture edges.
    height, width = flow.shape[1:]
    center = flow[:, height // 10:9 * height // 10, width // 10:9 * width // 10]
    magnitude = np.linalg.norm(center, axis=0)
    return np.minimum(magnitude, 12).mean()


@torch.inference_mode()
def main():
    model, iters = load_model(project / "SEA-RAFT")
    output = Path("pairs")
    output.mkdir()
    records = []
    for key, relative in CLIPS.items():
        rgb_dir = SUBSET / relative
        flow_dir = rgb_dir.with_name("of" + rgb_dir.name)
        frames, xs, ys = video_files(rgb_dir, flow_dir)
        candidates = np.unique(np.linspace(len(xs) // 5, 4 * len(xs) // 5, 25, dtype=int))
        reference, index = max(
            ((reference_flow(xs[i], ys[i]), int(i)) for i in candidates),
            key=lambda pair: motion_score(pair[0]),
        )
        first, second = (read_rgb(frames[i]) for i in (index, index + 1))
        ref = torch.from_numpy(reference).to(first.device).unsqueeze(0)
        pred = model(first, second, iters=iters, test_mode=True)["flow"][-1]
        height, width = first.shape[-2:]
        gy, gx = torch.meshgrid(
            torch.arange(height, device=first.device),
            torch.arange(width, device=first.device),
            indexing="ij",
        )
        stats = measure(first, second, pred, ref, torch.stack((gx, gy)).float().unsqueeze(0))
        epe, outliers, valid, photo_pred, photo_ref = stats.tolist()
        if not np.isfinite(stats.cpu().numpy()).all() or valid <= 0:
            raise ValueError(f"Invalid result for {relative}")
        np.savez_compressed(
            output / (key + ".npz"),
            first=first[0].permute(1, 2, 0).byte().cpu().numpy(),
            second=second[0].permute(1, 2, 0).byte().cpu().numpy(),
            sea_raft=pred[0].cpu().numpy(),
            tv_l1=reference,
        )
        records.append(dict(
            key=key,
            clip=relative,
            earlier_frame=frames[index].name,
            later_frame=frames[index + 1].name,
            frame_pairs=len(xs),
            epe_px=epe / (height * width),
            outlier_pct=100 * outliers / (height * width),
            sea_raft_photo_mae=photo_pred / valid,
            tv_l1_photo_mae=photo_ref / valid,
        ))
    (output / "metrics.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
