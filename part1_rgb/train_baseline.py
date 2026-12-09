"""Train the initial ResNet-18 RGB baseline on the take-disjoint split."""

import csv

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from baseline_data import CPRDataset
from baseline_model import CPRResNet18

EPOCHS = 5
BATCH_SIZE = 4
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0.0

    for clips, targets in loader:
        clips = clips.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        scores = model(clips)
        loss = loss_fn(scores, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * clips.size(0)

    return total_loss / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    probabilities = []
    labels = []

    for clips, targets in loader:
        scores = model(clips.to(device))
        loss = loss_fn(scores, targets.to(device))
        total_loss += loss.item() * clips.size(0)

        probabilities.append(scores.sigmoid().cpu().numpy())
        labels.append(targets.numpy())

    probabilities = np.concatenate(probabilities)
    labels = np.concatenate(labels)
    best_f1 = -1.0
    best_threshold = None

    for threshold in THRESHOLDS:
        predictions = probabilities >= threshold
        macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_threshold = threshold

    return total_loss / len(loader.dataset), best_f1, best_threshold


def main():
    if not torch.cuda.is_available():
        raise SystemExit("Run this training script inside an SCC GPU job.")

    torch.manual_seed(42)
    device = torch.device("cuda")
    print("Training on:", torch.cuda.get_device_name(0), flush=True)

    train_data = CPRDataset("train")
    val_data = CPRDataset("validation")
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

    model = CPRResNet18().to(device)

    positives = train_data.targets.sum(dim=0)
    negatives = len(train_data) - positives
    pos_weight = (negatives / positives.clamp_min(1)).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-4},
        {"params": model.error_head.parameters(), "lr": 1e-3},
    ])

    best_f1 = -1.0
    with open("baseline_history.csv", "w", newline="") as history:
        writer = csv.writer(history)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_macro_f1", "threshold"])

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
            val_loss, val_f1, threshold = validate(model, val_loader, loss_fn, device)

            writer.writerow([epoch, train_loss, val_loss, val_f1, threshold])
            history.flush()
            print(
                f"Epoch {epoch}/{EPOCHS} | train loss {train_loss:.4f} | "
                f"val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f} | "
                f"threshold {threshold:.1f}",
                flush=True,
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "threshold": threshold,
                    "labels": train_data.labels,
                    "val_macro_f1": float(val_f1),
                    "epoch": epoch,
                }, "baseline_best.pt")
                print("Saved baseline_best.pt", flush=True)


if __name__ == "__main__":
    main()
