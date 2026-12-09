"""Pool the one-video CPR flow evaluations from their SCC job logs."""

import argparse
import json
import math
import re
from pathlib import Path


def read_result(path):
    log = path.read_text(errors="replace")
    blocks = re.findall(r'^\{\s*"video"\s*:.*?^\}', log, re.MULTILINE | re.DOTALL)
    if len(blocks) != 1:
        raise ValueError(f"{path}: expected one finished video result")
    row = json.loads(blocks[0])
    if row["pairs"] <= 0 or row["pixels"] != 960 * 540 * row["pairs"]:
        raise ValueError(f"{path}: inconsistent frame-pair or pixel count")
    if not 0 < row["common_valid_pixels"] <= row["pixels"]:
        raise ValueError(f"{path}: invalid photometric pixel count")
    return row


def summarize(rows):
    if len(rows) != 100 or len({r["video"] for r in rows}) != 100:
        raise ValueError("Expected one completed result for each of 100 distinct videos")
    result = {"videos": len(rows), "frame_pairs": sum(r["pairs"] for r in rows)}
    for metric, weight in [
        ("epe_px", "pixels"), ("outlier_pct", "pixels"),
        ("sea_raft_photo_mae_0_255", "common_valid_pixels"),
        ("tv_l1_photo_mae_0_255", "common_valid_pixels"),
    ]:
        values = [r[metric] for r in rows]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Nonfinite value for {metric}")
        result[metric] = sum(r[metric] * r[weight] for r in rows) / sum(r[weight] for r in rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    paths = parser.parse_args().logs
    print(json.dumps(summarize([read_result(p) for p in paths]), indent=2))
