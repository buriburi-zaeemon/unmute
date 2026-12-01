"""
UNMUTE - Track A PyTorch Dynamic Sequence Dataset & DataLoader Abstractions (Contributor 1)
Yields normalized temporal sequence tensors of shape (B, T=30, D) for ASL (D=109) and ISL (D=228).
"""

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class DynamicSequenceDataset(Dataset):
    """PyTorch Dataset wrapping (N, T, D) dynamic sign landmark sequences."""

    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        video_ids: Optional[Sequence[str]] = None,
    ):
        seq_arr = np.asarray(sequences, dtype=np.float32)
        lbl_arr = np.asarray(labels, dtype=np.int64)

        if seq_arr.ndim != 3:
            raise ValueError(f"Expected 3D sequences tensor (N, T, D), got {seq_arr.shape}.")
        if len(seq_arr) != len(lbl_arr):
            raise ValueError(f"Sequence count {len(seq_arr)} != label count {len(lbl_arr)}.")
        if not np.all(np.isfinite(seq_arr)):
            raise ValueError("Dynamic sequences contain NaN or Inf values.")

        self.sequences = torch.from_numpy(seq_arr)
        self.labels = torch.from_numpy(lbl_arr)
        self.video_ids = list(video_ids) if video_ids is not None else [f"seq_{i}" for i in range(len(lbl_arr))]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


def create_dynamic_dataloaders(
    train_dataset: DynamicSequenceDataset,
    val_dataset: Optional[DynamicSequenceDataset] = None,
    test_dataset: Optional[DynamicSequenceDataset] = None,
    batch_size: int = 16,
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    """
    Create train, val, and test DataLoaders for (B, T, D) temporal sequence batches.
    Guards trailing singleton batches during training when len(train) > batch_size and
    `len(train) % batch_size == 1`.
    """
    drop_trailing_singleton = len(train_dataset) > batch_size and (len(train_dataset) % batch_size == 1)
    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_trailing_singleton,
            num_workers=num_workers,
        )
    }

    if val_dataset is not None:
        loaders["val"] = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
        )

    if test_dataset is not None:
        loaders["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
        )

    return loaders

