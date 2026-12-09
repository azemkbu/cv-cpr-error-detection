"""Resumable batch test inference and Kaggle submission writer."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from course_data import check_submission
from rgb_model import predict
from train_crop import cache_one


def score(run, sample, labels, model, poses, submission_name):
    prefix, last, pool, head, mean, std = model
    columns = ["score_" + k for k in labels]
    batches = run / "score_batches"
    batches.mkdir(exist_ok=True)
    results = []
    for start in range(0, len(sample), 32):
        ids = sample.video_id.iloc[start : start + 32].tolist()
        path = batches / f"{start:04}.csv"
        if not path.exists():
            with TemporaryDirectory(prefix="cpr_score224_") as tmp:
                clean = Path(tmp)
                for vid in ids:
                    cache_one(
                        vid,
                        clean,
                        None,
                        prefix,
                        mean,
                        std,
                        None,
                        folder_name="test",
                        poses=poses,
                    )
                scores = predict(ids, clean, last, pool, head, "cuda")
            part = pd.DataFrame(scores, columns=columns)
            part.insert(0, "video_id", ids)
            partial = path.with_suffix(".tmp")
            part.to_csv(partial, index=False)
            partial.replace(path)
        part = pd.read_csv(path, dtype={"video_id": str})
        values = part[columns].to_numpy()
        if part.video_id.tolist() != ids or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"Invalid score batch {path}")
        results.append(part)
        print(f"Test predictions {start + len(ids)}/{len(sample)}", flush=True)
    scores = pd.concat(results, ignore_index=True)
    scores.to_csv(run / "test_scores.csv", index=False)
    submission = sample.copy()
    submission[labels] = (scores[columns].to_numpy(dtype=np.float32) >= 0.80).astype(
        "uint8"
    )
    check_submission(submission, sample)
    output = run / submission_name
    partial = output.with_suffix(".tmp")
    submission.to_csv(partial, index=False)
    partial.replace(output)
    print(f"Saved {output} | {len(submission)} videos | 0.80 for all 13 errors")
