"""Train the convolutional autoencoder on MVTec AD train/good split."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from defect.autoencoder import ConvAutoencoder, predict_anomaly, seed_everything
from defect.data import MVTecDataset, list_train_samples, split_train_val

DATA_ROOT = Path("data/mvtec")
SEED = 42
BATCH_SIZE = 16
LR = 0.001
PATIENCE = 5


def _eval_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            recon = model(x)
            loss = criterion(recon, x)
            n = x.size(0)
            total_loss += float(loss.item()) * n
            total_items += n
    return total_loss / total_items


def train(category: str, epochs: int, out_root: Path) -> Path:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load ONLY train/good and split into train/val; never touch test data here.
    train_all = list_train_samples(DATA_ROOT, category)
    train_samples, val_samples = split_train_val(train_all, val_ratio=0.2, seed=SEED)
    train_ds = MVTecDataset(train_samples)
    val_ds = MVTecDataset(val_samples)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    out_dir = out_root / category
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    history_path = out_dir / "history.csv"
    val_scores_path = out_dir / "val_scores.csv"

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_train = 0
        for batch in train_loader:
            x = batch["image"].to(device)
            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            n_train += x.size(0)

        train_loss = running_loss / n_train
        val_loss = _eval_loss(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[{category}] epoch {epoch:02d}/{epochs:02d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"[{category}] early stopping at epoch {epoch} (best val_loss={best_val_loss:.6f})")
                break

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)

    # Score validation images using the best weights.
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    with val_scores_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "score"])
        for idx in range(len(val_ds)):
            item = val_ds[idx]
            _, score = predict_anomaly(model, item["image"], sigma=4.0)
            writer.writerow([item["path"], f"{score:.8f}"])

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MVTec AD convolutional autoencoder.")
    parser.add_argument("--category", required=True, help="MVTec category (e.g. bottle, carpet, transistor)")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs (default: 50)")
    parser.add_argument("--out", type=Path, default=Path("outputs/ae"), help="Output directory (default: outputs/ae)")
    args = parser.parse_args()
    train(args.category, args.epochs, args.out)


if __name__ == "__main__":
    main()
