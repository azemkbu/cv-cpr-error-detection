"""Dataset and clip loader for the ResNet-18 RGB baseline."""

import pandas as pd
import torch
from torch.utils.data import Dataset

from course_data import data_file, video_file
from cpr_data import load_video

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_clip(video_id, folder):
    frames = load_video(
        video_file(video_id, folder), stride=4, max_frames=16, size=(224, 224)
    )
    clip = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    if len(clip) < 16:
        padding = clip[-1:].expand(16 - len(clip), -1, -1, -1)
        clip = torch.cat([clip, padding], dim=0)
    return (clip - MEAN) / STD


class CPRDataset(Dataset):
    def __init__(self, split_name):
        self.labels = pd.read_csv(
            data_file("sample_submission.csv"), nrows=0
        ).columns[1:].tolist()
        assignments = pd.read_csv("baseline_split.csv")
        ids = assignments.loc[assignments["split"] == split_name, "video_id"]
        metadata = pd.read_csv(data_file("train.csv")).set_index("video_id")
        rows = metadata.loc[ids]
        self.video_ids = rows.index.tolist()
        self.targets = torch.from_numpy(rows[self.labels].to_numpy(dtype="float32"))

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, index):
        return load_clip(self.video_ids[index], "train"), self.targets[index]
