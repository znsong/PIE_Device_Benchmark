"""Classification backends for RGB images, supplied Device states and videos.

Device states are external inputs; this module contains no device simulation.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R3D_18_Weights, r3d_18

MODEL_NAMES = ("static_r18", "device_r18", "r18_lstm", "r3d_18")
DISPLAY_NAMES = {
    "static_r18": "CNN (single)",
    "device_r18": "CNN (ours)",
    "r18_lstm": "CNN-LSTM",
    "r3d_18": "3D CNN",
}


class ChannelNormalize(nn.Module):
    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 1, 3, 1, 1))

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        return (clip - self.mean.to(clip)) / self.std.to(clip)

    def image(self, image: torch.Tensor) -> torch.Tensor:
        mean = self.mean[:, 0].to(image)
        std = self.std[:, 0].to(image)
        return (image - mean) / std


def make_r18_backbone(pretrained: bool) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    return model


class ImageR18(nn.Module):
    """Common ResNet-18, dropout and classifier for both image-based systems."""

    def __init__(self, cfg: dict[str, Any], pretrained: bool):
        super().__init__()
        self.normalize = ChannelNormalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.backbone = make_r18_backbone(pretrained)
        self.dropout = nn.Dropout(float(cfg["model"]["dropout"]))
        self.classifier = nn.Linear(512, int(cfg["model"]["num_classes"]))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Expected an RGB image/state tensor with shape (B, 3, H, W)")
        features = self.backbone(self.normalize.image(image))
        return self.classifier(self.dropout(features))


class StaticR18(ImageR18):
    """Select the final frame of a (B, T, 3, H, W) RGB observation window."""

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        if clip.ndim != 5 or clip.shape[1] < 1 or clip.shape[2] != 3:
            raise ValueError("Expected an RGB observation window with shape (B, T, 3, H, W)")
        return super().forward(clip[:, -1])


class DeviceStateR18(ImageR18):
    """Classify an externally supplied (B, 3, H, W) RGB Device state."""


class R18LSTM(nn.Module):
    """Shared per-frame ResNet-18 features followed by a vector LSTM."""

    def __init__(self, cfg: dict[str, Any], pretrained: bool):
        super().__init__()
        self.normalize = ChannelNormalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.backbone = make_r18_backbone(pretrained)
        hidden = int(cfg["model"]["lstm_hidden"])
        layers = int(cfg["model"]["lstm_layers"])
        self.lstm = nn.LSTM(512, hidden, num_layers=layers, batch_first=True)
        self.dropout = nn.Dropout(float(cfg["model"]["dropout"]))
        self.classifier = nn.Linear(hidden, int(cfg["model"]["num_classes"]))

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        batch, steps, channels, height, width = clip.shape
        normalized = self.normalize(clip)
        features = self.backbone(normalized.reshape(batch * steps, channels, height, width))
        sequence = features.reshape(batch, steps, -1)
        output, _ = self.lstm(sequence)
        return self.classifier(self.dropout(output[:, -1]))


class R3D18(nn.Module):
    """Classify the RGB observation volume with torchvision R3D-18."""

    def __init__(self, cfg: dict[str, Any], pretrained: bool):
        super().__init__()
        weights = R3D_18_Weights.DEFAULT if pretrained else None
        self.normalize = ChannelNormalize([0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989])
        self.network = r3d_18(weights=weights)
        self.network.fc = nn.Linear(self.network.fc.in_features, int(cfg["model"]["num_classes"]))

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        normalized = self.normalize(clip)
        return self.network(normalized.permute(0, 2, 1, 3, 4).contiguous())


def build_model(name: str, cfg: dict[str, Any], pretrained: bool | None = None) -> nn.Module:
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model: {name}")
    if name == "r3d_18":
        use_pretrained = bool(cfg["model"]["pretrained_3d"]) if pretrained is None else pretrained
        return R3D18(cfg, use_pretrained)
    use_pretrained = bool(cfg["model"]["pretrained_2d"]) if pretrained is None else pretrained
    if name == "static_r18":
        return StaticR18(cfg, use_pretrained)
    if name == "device_r18":
        return DeviceStateR18(cfg, use_pretrained)
    return R18LSTM(cfg, use_pretrained)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def total_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
