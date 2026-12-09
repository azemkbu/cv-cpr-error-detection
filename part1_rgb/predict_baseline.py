"""Generate Kaggle predictions from the trained ResNet-18 baseline."""

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from baseline_data import load_clip
from baseline_model import CPRResNet18
from course_data import check_submission, data_file


class TestVideos(Dataset):
    def __init__(self, video_ids):
        self.video_ids = video_ids

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, index):
        return load_clip(self.video_ids[index], "test")


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("Run prediction inside an SCC GPU job.")

    checkpoint = torch.load("baseline_best.pt", map_location="cpu", weights_only=True)
    model = CPRResNet18()
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to("cuda").eval()
    threshold = checkpoint["threshold"]

    sample = pd.read_csv(data_file("sample_submission.csv"))
    labels = sample.columns[1:].tolist()
    if labels != checkpoint["labels"]:
        raise ValueError("The checkpoint label order differs from the Kaggle template.")

    test_data = TestVideos(sample["video_id"].tolist())
    loader = DataLoader(test_data, batch_size=4, shuffle=False, num_workers=2)

    print(f"Using checkpoint from epoch {checkpoint['epoch']}, threshold {threshold}")
    predictions = []
    processed = 0
    for clips in loader:
        scores = model(clips.to("cuda"))
        batch_predictions = (scores.sigmoid() >= threshold).to(torch.uint8).cpu()
        predictions.append(batch_predictions)
        processed += len(clips)
        if processed % 400 == 0 or processed == len(test_data):
            print(f"Predicted {processed}/{len(test_data)} videos", flush=True)

    submission = sample.copy()
    submission[labels] = torch.cat(predictions).numpy()
    check_submission(submission, sample)
    submission.to_csv("submission.csv", index=False)
    print(f"Saved submission.csv with {len(submission)} videos and {len(labels)} labels.")


if __name__ == "__main__":
    main()
