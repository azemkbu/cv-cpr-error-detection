"""RGB video encoder, temporal classifier, augmentation and evaluation."""

import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from course_data import video_file

CLIP_LENGTH = 16
FEATURE_SIZE = 512


def frame_batches(path, batch_size):
    """Read consecutive frames through EOF, keeping only one batch in memory."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    count = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {path}")
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
            count += 1
            if len(frames) == batch_size:
                yield np.stack(frames)
                frames.clear()
        if not count:
            raise OSError(f"{path}: no readable frames")
        if expected > 0 and count != expected:
            print(
                f"{path}: using {count} decoded frames (container reports {expected})",
                flush=True,
            )
        if frames:
            yield np.stack(frames)
    finally:
        capture.release()


def clip_batch(frames):
    """Make consecutive 16-frame clips. Pad only the final, incomplete clip."""
    images = torch.as_tensor(frames)
    remainder = len(images) % CLIP_LENGTH
    if remainder:
        images = torch.cat(
            [images, images[-1:].expand(CLIP_LENGTH - remainder, -1, -1, -1)]
        )
    return images.reshape(-1, CLIP_LENGTH, *images.shape[1:]).permute(0, 1, 4, 2, 3)


class MotionClassifier(nn.Module):
    """Learn from neighboring clips, then pool evidence separately for each error."""

    def __init__(self, n_labels):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(FEATURE_SIZE), nn.Linear(FEATURE_SIZE, 128), nn.GELU()
        )
        self.temporal = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.2)
        self.attention = nn.Linear(128, n_labels)
        self.score = nn.Linear(128, n_labels)

    def forward(self, sequences):
        predictions = []
        for seq in sequences:
            x = self.project(seq)
            neighbors = self.temporal(x.T.unsqueeze(0)).squeeze(0).T
            x = self.dropout(x + torch.nn.functional.gelu(neighbors))
            weights = self.attention(x).softmax(dim=0)
            predictions.append((weights * self.score(x)).sum(dim=0))
        return torch.stack(predictions)


def save_atomic(value, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@torch.inference_mode()
def cache_videos(ids, folder, cache, encoder, transform, frame_stride, crop=False):
    cache.mkdir(parents=True, exist_ok=True)
    for index, video_id in enumerate(ids, 1):
        path = cache / f"{video_id}.pt"
        if not path.exists():
            features = []
            if crop:
                crop_rng = random.Random("crop208_v1:" + video_id)
                top, left = crop_rng.randint(0, 16), crop_rng.randint(0, 16)
            for frames in frame_batches(video_file(video_id, folder), 64):
                if crop:
                    if frames.shape[1:3] != (224, 224):
                        raise ValueError("crop208_v1 expects 224 x 224 decoded frames")
                    frames = frames[:, top : top + 208, left : left + 208]
                clips = clip_batch(frames[::frame_stride]).cuda()
                features.append(encoder(transform(clips)).cpu().half())
            save_atomic(torch.cat(features), path)
        if index == 1 or index % 25 == 0 or index == len(ids):
            print(f"Features ready: {index}/{len(ids)} {folder} videos", flush=True)


def mix_error_pairs(sequences, targets, class_ids, rng):
    """Create two-error training features from distinct single-error examples."""
    available = [i for i, label in enumerate(class_ids) if label >= 0]
    rng.shuffle(available)
    mixed, unions = [], []
    while available:
        i = available.pop()
        partner = next(
            (k for k, j in enumerate(available) if class_ids[j] != class_ids[i]), None
        )
        if partner is None:
            break  # All remaining examples have the same label.
        j = available.pop(partner)
        a, b = sequences[i], sequences[j]
        length = min(len(a), len(b))
        ai = rng.randint(0, len(a) - length)
        bi = rng.randint(0, len(b) - length)
        mixed.append((a[ai : ai + length] + b[bi : bi + length]) * 0.5)
        unions.append(torch.maximum(targets[i], targets[j]))
    return mixed, unions


def f1_per_label(truth, scores, threshold):
    pred = scores >= threshold
    denom = truth.sum(axis=0) + pred.sum(axis=0)
    return np.divide(
        2 * (truth * pred).sum(axis=0),
        denom,
        out=np.zeros(truth.shape[1]),
        where=denom > 0,
    )


def partition(backbone):
    # eval freezes all batch-norm running statistics; layer4 weights still receive gradients.
    backbone.eval().requires_grad_(False)
    prefix = nn.Sequential(
        backbone.stem, backbone.layer1, backbone.layer2, backbone.layer3
    ).eval()
    layer4 = backbone.layer4.requires_grad_(True)
    return prefix, layer4


def video_features(path, layer4, pool, device):
    inputs = torch.load(path, map_location="cpu", weights_only=True)
    chunks = []
    for clips in inputs.split(4):
        clips = clips.to(device, dtype=torch.float32)
        if torch.is_grad_enabled():
            output = checkpoint(layer4, clips, use_reentrant=False)
        else:
            output = layer4(clips)
        chunks.append(pool(output).flatten(1))
    return torch.cat(chunks)


@torch.no_grad()
def predict(ids, clean, layer4, pool, head, device):
    head.eval()
    rows = []
    for start in range(0, len(ids), 8):
        seq = [
            video_features(clean / (i + ".pt"), layer4, pool, device)
            for i in ids[start : start + 8]
        ]
        rows.append(head(seq).sigmoid().cpu().numpy())
    return np.concatenate(rows)
