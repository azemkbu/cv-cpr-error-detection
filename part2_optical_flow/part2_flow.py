"""Evaluate SEA-RAFT on the adjacent frame pairs of one CPR subset video."""

import argparse
import fcntl
import json
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F


CHECKPOINT = "MemorySlices/Tartan-C-T-TSKH-spring540x960-M"
SUBSET = Path("/projectnb/cs541/materials/cpr_challenge/flow_pose_subset")


def indexed_files(paths):
    files = {}
    for path in paths:
        match = re.search(r"(\d+)$", path.stem)
        if not match or int(match[1]) in files:
            raise ValueError(f"Missing or ambiguous numeric index in {path}")
        files[int(match[1])] = path
    keys = sorted(files)
    if not keys or keys != list(range(keys[0], keys[0] + len(keys))):
        raise ValueError("Expected consecutively numbered JPEGs")
    return [files[k] for k in keys]


def video_files(rgb_dir, flow_dir):
    frames = indexed_files(rgb_dir.glob("*.jpg"))
    xs = indexed_files(flow_dir.glob("flow_x_*.jpg"))
    ys = indexed_files(flow_dir.glob("flow_y_*.jpg"))
    if (len(xs) != len(frames) - 1 or
            [p.name[7:] for p in xs] != [p.name[7:] for p in ys]):
        raise ValueError(f"Frame/flow mismatch in {flow_dir}")
    return frames, xs, ys


def read_image(path, mode):
    from PIL import Image

    with Image.open(path) as img:
        if img.size != (960, 540):
            raise ValueError(f"Unexpected grid {img.size} in {path}")
        return torch.from_numpy(np.array(img.convert(mode))).cuda().float()


def read_rgb(path):
    return read_image(path, "RGB").permute(2, 0, 1).unsqueeze(0)


def load_model(repo):
    sys.path.insert(0, str(repo.resolve() / "core"))
    from raft import RAFT

    config = argparse.Namespace(**json.loads((repo / "config/eval/spring-M.json").read_text()))
    return RAFT.from_pretrained(CHECKPOINT, args=config).cuda().eval(), config.iters


def warp(next_frame, grid, flow):
    h, w = next_frame.shape[-2:]
    x, y = (grid + flow).unbind(dim=1)
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    coords = torch.stack((2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), dim=-1)
    return F.grid_sample(next_frame, coords, align_corners=True), valid


def measure(first, second, pred, ref, grid):
    epe = (pred.clamp(-20, 20) - ref).norm(dim=1)
    pred_warp, pred_ok = warp(second, grid, pred)
    ref_warp, ref_ok = warp(second, grid, ref)
    common = pred_ok & ref_ok
    pred_mae = (pred_warp - first).abs().mean(dim=1)
    ref_mae = (ref_warp - first).abs().mean(dim=1)
    return torch.stack((epe.sum(), (epe > 3).sum(), common.sum(),
                        pred_mae.masked_fill(~common, 0).sum(),
                        ref_mae.masked_fill(~common, 0).sum())).double()


@torch.inference_mode()
def evaluate(root, rgb_dir, flow_dir, model, iters):
    frames, xs, ys = video_files(rgb_dir, flow_dir)
    video = str(rgb_dir.relative_to(root))
    print(f"{video} | {len(frames)} frames | {len(xs)} adjacent pairs", flush=True)
    first = read_rgb(frames[0])
    h, w = first.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=first.device),
                          torch.arange(w, device=first.device), indexing="ij")
    grid = torch.stack((x, y)).float().unsqueeze(0)
    totals = torch.zeros(5, device=first.device, dtype=torch.float64)
    for frame, xf, yf in zip(frames[1:], xs, ys, strict=True):
        second = read_rgb(frame)
        ref = torch.stack((read_image(xf, "L"), read_image(yf, "L"))).unsqueeze(0)
        ref = (ref - 127.5) / 127.5 * 20
        pred = model(first, second, iters=iters, test_mode=True)["flow"][-1]
        totals += measure(first, second, pred, ref, grid)
        first = second
    epe, outliers, valid, photo_pred, photo_ref = totals.tolist()
    if not np.isfinite(totals.cpu().numpy()).all() or valid == 0:
        raise ValueError(f"Invalid metric results for {video}")
    pixels = h * w * len(xs)
    result = dict(video=video, pairs=len(xs), pixels=pixels, common_valid_pixels=int(valid),
                  epe_px=epe / pixels, outlier_pct=100 * outliers / pixels,
                  sea_raft_photo_mae_0_255=photo_pred / valid,
                  tv_l1_photo_mae_0_255=photo_ref / valid)
    return result


def write_result(path, row):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(row, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def continue_array(args, videos, out):
    from summarize_flow import read_result, summarize

    rows, pending = [], []
    for i, (rgb, flow) in enumerate(videos):
        expected = str(rgb.relative_to(args.root))
        saved = out / f"video_{i:03}.json"
        log = args.pilot_log if i == 0 else Path(f"cpr_flow.o{args.resume_array}.{i}")
        for source in (saved, log):
            if not source.is_file():
                continue
            try:
                row = read_result(source)
                metrics = [row[k] for k in ("epe_px", "outlier_pct",
                           "sea_raft_photo_mae_0_255", "tv_l1_photo_mae_0_255")]
                if not np.isfinite(metrics).all():
                    raise ValueError("nonfinite metrics")
            except (KeyError, ValueError, TypeError) as exc:
                print(f"Incomplete or invalid result in {source}: {exc}", flush=True)
                continue
            if row["video"] != expected:
                raise ValueError(f"{source} contains {row['video']}, expected {expected}")
            rows.append(row)
            break
        else:
            pending.append((i, rgb, flow))
    print(f"Valid completed videos: {len(rows)}/100. Remaining: {len(pending)}.", flush=True)
    print("Remaining indices:", [i for i, _, _ in pending], flush=True)
    if args.check_only:
        return
    if pending:
        model, iters = load_model(args.repo)
        for i, rgb, flow in pending:
            row = evaluate(args.root, rgb, flow, model, iters)
            write_result(out / f"video_{i:03}.json", row)
            rows.append(row)
            print(f"Finished video {i}; {len(rows)}/100 complete", flush=True)
    summary = summarize(rows)
    write_result(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=SUBSET)
    ap.add_argument("--repo", type=Path, default=Path("SEA-RAFT"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--video-index", type=int, default=0, help="Zero-based, sorted by relative path")
    mode.add_argument("--resume-array", type=int, help="Resume a cpr_flow array in a single process")
    ap.add_argument("--pilot-log", type=Path)
    ap.add_argument("--check-only", action="store_true", help="List missing array results without inference")
    args = ap.parse_args()
    if args.resume_array is not None and args.pilot_log is None:
        ap.error("--resume-array requires --pilot-log")
    if args.check_only and args.resume_array is None:
        ap.error("--check-only requires --resume-array")
    videos = sorted((p.parent / p.name[2:], p) for p in args.root.rglob("of*")
                    if p.is_dir() and (p.parent / p.name[2:]).is_dir())
    if len(videos) != 100:
        raise ValueError(f"Found {len(videos)} videos in {args.root}, expected 100")
    if args.resume_array is None:
        if not 0 <= args.video_index < len(videos):
            ap.error("--video-index must be between 0 and 99")
        result = evaluate(args.root, *videos[args.video_index], *load_model(args.repo))
        print(json.dumps(result, indent=2))
        return
    out = Path(f"flow_resume_{args.resume_array}")
    if args.check_only:
        continue_array(args, videos, out)
        return
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        continue_array(args, videos, out)


if __name__ == "__main__":
    main()
