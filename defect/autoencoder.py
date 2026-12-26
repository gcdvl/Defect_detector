"""Convolutional autoencoder, heatmap generation, and image anomaly scoring."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ConvAutoencoder(nn.Module):
    """4-layer downsampling/upsampling convolutional autoencoder for 224x224 RGB images."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 224 -> 112
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 112 -> 56
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 56 -> 28
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1), # 28 -> 14
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1), # 14 -> 28
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 28 -> 56
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 56 -> 112
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # 112 -> 224
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@torch.no_grad()
def compute_heatmap(
    model: nn.Module,
    image: torch.Tensor,
    sigma: float = 4.0,
) -> np.ndarray:
    """Compute smoothed per-pixel MSE (averaged over RGB) for a single (3, H, W) or (1, 3, H, W) tensor."""
    if image.ndim == 3:
        x = image.unsqueeze(0)
    elif image.ndim == 4 and image.shape[0] == 1:
        x = image
    else:
        raise ValueError(f"Expected shape (3, H, W) or (1, 3, H, W), got {tuple(image.shape)}.")

    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    recon = model(x)
    mse_map = ((recon - x) ** 2).mean(dim=1).squeeze(0).cpu().numpy()
    if sigma > 0:
        mse_map = gaussian_filter(mse_map, sigma=sigma)
    return mse_map.astype(np.float32)


def score_image(heatmap: np.ndarray) -> float:
    """Compute image-level anomaly score as the heatmap maximum."""
    return float(np.max(heatmap))


def predict_anomaly(
    model: nn.Module,
    image: torch.Tensor,
    sigma: float = 4.0,
) -> tuple[np.ndarray, float]:
    """Return (heatmap, image_score) for a single image tensor."""
    heatmap = compute_heatmap(model, image, sigma=sigma)
    return heatmap, score_image(heatmap)
