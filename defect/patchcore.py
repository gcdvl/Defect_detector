"""Simplified PatchCore (ResNet-18 layer2+layer3, 3x3 avg pool, greedy coreset)."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PatchCoreExtractor(nn.Module):
    """Frozen ResNet-18 feature extractor (layer2 + upsampled layer3, 3x3 avg pool)."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        for param in backbone.parameters():
            param.requires_grad = False
        backbone.eval()

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled patch feature map of shape (B, 384, H_p, W_p)."""
        x = (x - self.mean) / self.std
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        feats = torch.cat([f2, f3_up], dim=1)
        return self.pool(feats)


def greedy_coreset(
    features: torch.Tensor,
    ratio: float = 0.1,
    seed: int = 42,
) -> torch.Tensor:
    """Exact greedy k-center coreset selection keeping `ratio` of patch embeddings."""
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"ratio must be in (0.0, 1.0], got {ratio}.")
    n = features.shape[0]
    if n == 0:
        raise ValueError("features must not be empty.")

    k = min(n, max(1, int(round(n * ratio))))
    if k == n:
        return features.clone()

    feats = features.detach().to(torch.float32)
    sq_norms = (feats ** 2).sum(dim=1)

    first_idx = random.Random(seed).randrange(n)
    selected: list[int] = [first_idx]

    min_sq_dists = torch.clamp(
        sq_norms + sq_norms[first_idx] - 2.0 * (feats @ feats[first_idx]),
        min=0.0,
    )
    min_sq_dists[first_idx] = -1.0

    for _ in range(1, k):
        next_idx = int(torch.argmax(min_sq_dists).item())
        selected.append(next_idx)
        d2 = torch.clamp(
            sq_norms + sq_norms[next_idx] - 2.0 * (feats @ feats[next_idx]),
            min=0.0,
        )
        min_sq_dists = torch.minimum(min_sq_dists, d2)
        min_sq_dists[next_idx] = -1.0

    return feats[selected].clone()


def nearest_patch_distances(
    patches: torch.Tensor,
    memory_bank: torch.Tensor,
) -> torch.Tensor:
    """Compute Euclidean distance from each patch (N, C) to its nearest neighbor in memory_bank (M, C)."""
    dists = torch.cdist(patches.unsqueeze(0), memory_bank.unsqueeze(0), p=2).squeeze(0)
    return dists.min(dim=1).values


@torch.no_grad()
def compute_heatmap(
    extractor: PatchCoreExtractor,
    memory_bank: torch.Tensor,
    image: torch.Tensor,
    sigma: float = 4.0,
    image_size: int = 224,
) -> np.ndarray:
    """Compute smoothed anomaly heatmap (224, 224) for a single (3, H, W) or (1, 3, H, W) tensor."""
    if image.ndim == 3:
        x = image.unsqueeze(0)
    elif image.ndim == 4 and image.shape[0] == 1:
        x = image
    else:
        raise ValueError(f"Expected shape (3, H, W) or (1, 3, H, W), got {tuple(image.shape)}.")

    extractor.eval()
    device = next(extractor.parameters()).device
    feat_map = extractor(x.to(device))  # (1, C, H_p, W_p)
    _, c, h_p, w_p = feat_map.shape
    patches = feat_map.squeeze(0).permute(1, 2, 0).reshape(h_p * w_p, c)

    min_dists = nearest_patch_distances(patches, memory_bank.to(device))
    dist_map = min_dists.view(1, 1, h_p, w_p)
    upsampled = (
        F.interpolate(dist_map, size=(image_size, image_size), mode="bilinear", align_corners=False)
        .squeeze()
        .cpu()
        .numpy()
    )
    if sigma > 0:
        upsampled = gaussian_filter(upsampled, sigma=sigma)
    return upsampled.astype(np.float32)


def score_image(heatmap: np.ndarray) -> float:
    """Compute image-level anomaly score as the heatmap maximum."""
    return float(np.max(heatmap))


def predict_anomaly(
    extractor: PatchCoreExtractor,
    memory_bank: torch.Tensor,
    image: torch.Tensor,
    sigma: float = 4.0,
    image_size: int = 224,
) -> tuple[np.ndarray, float]:
    """Return (heatmap, image_score) for a single image tensor."""
    heatmap = compute_heatmap(extractor, memory_bank, image, sigma=sigma, image_size=image_size)
    return heatmap, score_image(heatmap)
