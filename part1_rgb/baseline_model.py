"""Frame-averaged ImageNet ResNet-18 baseline for 13 CPR errors."""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class CPRResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        feature_count = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.error_head = nn.Linear(feature_count, 13)

    def forward(self, clips):
        batch_size, frame_count, channels, height, width = clips.shape
        frames = clips.reshape(batch_size * frame_count, channels, height, width)
        frame_features = self.backbone(frames)
        video_features = frame_features.reshape(batch_size, frame_count, -1).mean(dim=1)
        return self.error_head(video_features)
