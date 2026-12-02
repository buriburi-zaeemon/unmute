"""
UNMUTE - Track A Modular Dynamic LSTM Training Pipeline (Contributor 1)
Trains DynamicSignLSTM on ASL (109-dim) and ISL (228-dim) zero-leakage sequence splits
with temporal augmentation, class-weighted CrossEntropyLoss, AdamW, ReduceLROnPlateau,
gradient clipping, early stopping, and best checkpoint export.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.data.dataset import compute_class_weights
from ml.dynamic.dataset import DynamicSequenceDataset, create_dynamic_dataloaders
from ml.dynamic.dynamic_lstm import DynamicSignLSTM, create_dynamic_model
from ml.dynamic.sequence_preparation import (
    get_dynamic_classes,
    load_dynamic_splits_npz,
    normalize_dynamic_language,
)
from ml.training.train_static import evaluate_epoch


def augment_sequence_batch(batch_x: torch.Tensor, noise_std: float = 0.015) -> torch.Tensor:
    """
    Apply lightweight training-only temporal Gaussian jitter and slight scale jitter
    to prevent LSTM overfitting while preserving sequence structure.
    """
    jitter = torch.randn_like(batch_x) * noise_std
    scale = 1.0 + (torch.rand((batch_x.size(0), 1, 1), device=batch_x.device) * 0.08 - 0.04)
    return batch_x * scale + jitter


def train_dynamic_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    augment: bool = True,
) -> Tuple[float, float]:
    """Run one epoch of sequence optimization with gradient clipping."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        if augment:
            batch_x = augment_sequence_batch(batch_x)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == batch_y).sum().item()
        total += batch_x.size(0)

    avg_loss = total_loss / (total if total > 0 else 1)
    acc = correct / (total if total > 0 else 1)
    return avg_loss, acc


def train_dynamic_model(
    language: str = "ASL",
    data_dir: str = "data",
    checkpoint_dir: str = "models",
    epochs: int = 35,
    batch_size: int = 16,
    hidden_dim: int = 128,
    num_layers: int = 2,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    augment: bool = True,
    weighted_loss: bool = True,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    End-to-end training workflow for DynamicSignLSTM saving the lowest-val-loss
    checkpoint to `models/<lang>_dynamic_lstm.pt` and JSON history log.
    """
    torch.manual_seed(seed)
    lang = normalize_dynamic_language(language)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lang_prefix = lang.lower()
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{lang_prefix}_dynamic_lstm.pt")
    history_file = os.path.join(checkpoint_dir, f"{lang_prefix}_dynamic_training_history.json")

    train_seqs, train_lbls, train_vids, train_classes = load_dynamic_splits_npz(
        os.path.join(data_dir, f"{lang_prefix}_dynamic_train.npz")
    )
    val_seqs, val_lbls, val_vids, _ = load_dynamic_splits_npz(
        os.path.join(data_dir, f"{lang_prefix}_dynamic_val.npz")
    )
    test_seqs, test_lbls, test_vids, _ = load_dynamic_splits_npz(
        os.path.join(data_dir, f"{lang_prefix}_dynamic_test.npz")
    )

    train_ds = DynamicSequenceDataset(train_seqs, train_lbls, train_vids)
    val_ds = DynamicSequenceDataset(val_seqs, val_lbls, val_vids)
    test_ds = DynamicSequenceDataset(test_seqs, test_lbls, test_vids)
    loaders = create_dynamic_dataloaders(train_ds, val_ds, test_ds, batch_size=batch_size)

    classes = train_classes or get_dynamic_classes(lang)
    num_classes = len(classes)

    model = create_dynamic_model(
        language=lang,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        bidirectional=True,
        dropout_rate=0.3,
    ).to(device)

    if weighted_loss:
        class_weights = compute_class_weights(train_ds.labels, num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history: Dict[str, Any] = {
        "language": lang,
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "bidirectional": True,
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "best_val_acc": 0.0,
    }

    t_start = time.time()
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t_loss, t_acc = train_dynamic_one_epoch(model, loaders["train"], criterion, optimizer, device, augment=augment)
        v_loss, v_acc = evaluate_epoch(model, loaders["val"], criterion, device)
        scheduler.step(v_loss)

        history["train_loss"].append(round(t_loss, 4))
        history["train_acc"].append(round(t_acc, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_acc"].append(round(v_acc, 4))

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            no_improve = 0
            history["best_epoch"] = epoch
            history["best_val_loss"] = round(v_loss, 4)
            history["best_val_acc"] = round(v_acc, 4)
            model.save_checkpoint(
                checkpoint_file,
                metadata={
                    "epoch": epoch,
                    "val_loss": float(v_loss),
                    "val_acc": float(v_acc),
                    "classes": classes,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    history["training_time_seconds"] = round(time.time() - t_start, 2)
    restored = DynamicSignLSTM.load_checkpoint(checkpoint_file, map_location=device)
    test_loss, test_acc = evaluate_epoch(restored, loaders["test"], criterion, device)
    history["test_loss"] = round(test_loss, 4)
    history["test_acc"] = round(test_acc, 4)
    history["checkpoint_path"] = checkpoint_file

    with open(history_file, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    return history


def main():
    parser = argparse.ArgumentParser(description="UNMUTE Track A DynamicSignLSTM Training")
    parser.add_argument("--language", choices=["ASL", "ISL", "ALL"], default="ALL")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint-dir", default="models")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-weighted-loss", action="store_true")
    args = parser.parse_args()

    langs = ["ASL", "ISL"] if args.language == "ALL" else [args.language]
    for lang in langs:
        hist = train_dynamic_model(
            language=lang,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            patience=args.patience,
            augment=not args.no_augment,
            weighted_loss=not args.no_weighted_loss,
        )
        print(
            f"[{lang} DynamicSignLSTM] params={hist['num_params']:,} | best_epoch={hist['best_epoch']} | "
            f"val_acc={hist['best_val_acc']*100:.2f}% | test_acc={hist['test_acc']*100:.2f}% | "
            f"ckpt={hist['checkpoint_path']}"
        )


if __name__ == "__main__":
    main()
