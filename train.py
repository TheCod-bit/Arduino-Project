"""Shared training entry point for the hand-signal controller.

Run from the repository root:
    python train.py --model cnn_1d --epochs 50

Each CSV needs a distance_cm column and belongs in a class folder under:
    models/hand_signal_controller/cnn_1d/data/raw/
"""

import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.hand_signal_controller.cnn_1d.model import GestureCNN

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models" / "hand_signal_controller"
LABELS = ("approach", "retreat", "approach_retreat", "idle")
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}
NORMALIZATION_SCALE_CM = 50.0


def parse_args():
    parser = argparse.ArgumentParser(description="Train the hand-signal CNN.")
    parser.add_argument("--model", choices=("cnn_1d",), default="cnn_1d")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=None)
    return parser.parse_args()


def split_recording_files(data_dir, validation_ratio, seed):
    """Split whole files before making windows to avoid recording leakage."""
    rng = random.Random(seed)
    train_files, validation_files = [], []
    for label in LABELS:
        files = sorted((data_dir / label).glob("*.csv"))
        if len(files) < 2:
            raise RuntimeError(
                f"Need at least 2 CSV recordings for '{label}' in "
                f"{data_dir / label}; found {len(files)}."
            )
        rng.shuffle(files)
        count = min(max(1, round(len(files) * validation_ratio)), len(files) - 1)
        validation_files.extend((p, label) for p in files[:count])
        train_files.extend((p, label) for p in files[count:])
    return train_files, validation_files


def read_distances(path):
    values = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "distance_cm" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a distance_cm column.")
        for row in reader:
            try:
                value = float(row["distance_cm"])
            except (TypeError, ValueError):
                continue
            if 0 < value <= 400:
                values.append(value)
    return values


def make_windows(path, sequence_length):
    distances = read_distances(path)
    windows = []
    for start in range(0, len(distances) - sequence_length + 1, sequence_length):
        window = distances[start:start + sequence_length]
        baseline = window[0]
        windows.append([
            max(-1.0, min(1.0, (v - baseline) / NORMALIZATION_SCALE_CM))
            for v in window
        ])
    return windows


def build_dataset(files, sequence_length):
    samples, targets = [], []
    for path, label in files:
        for window in make_windows(path, sequence_length):
            samples.append(window)
            targets.append(LABEL_TO_INDEX[label])
    if not samples:
        raise RuntimeError(
            "No complete windows found. Each CSV needs at least "
            f"{sequence_length} valid readings."
        )
    return (
        torch.tensor(samples, dtype=torch.float32).unsqueeze(1),
        torch.tensor(targets, dtype=torch.long),
    )


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.sequence_length < 2:
        raise ValueError("epochs, batch size, and sequence length must be positive.")
    if not 0 < args.validation_ratio < 1:
        raise ValueError("validation-ratio must be between 0 and 1.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_dir = args.data_dir or MODEL_ROOT / args.model / "data" / "raw"
    checkpoint_dir = MODEL_ROOT / args.model / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_files, val_files = split_recording_files(
        data_dir, args.validation_ratio, args.seed
    )
    x_train, y_train = build_dataset(train_files, args.sequence_length)
    x_val, y_val = build_dataset(val_files, args.sequence_length)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val), batch_size=args.batch_size
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GestureCNN(num_classes=len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_val_loss = float("inf")
    checkpoint_path = checkpoint_dir / "best_model.pt"

    print(f"Device: {device}")
    print(f"Training windows: {len(x_train)} | Validation windows: {len(x_val)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        train_loss = loss_sum / total
        train_accuracy = correct / total
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_accuracy:.3f} | "
            f"val loss {val_loss:.4f} acc {val_accuracy:.3f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_name": args.model,
                "model_state_dict": model.state_dict(),
                "class_names": list(LABELS),
                "sequence_length": args.sequence_length,
                "sampling_rate_hz": 10,
                "normalization": "subtract_first_reading_then_divide_by_50_cm",
                "best_validation_loss": best_val_loss,
            }, checkpoint_path)

    print(f"Best checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
