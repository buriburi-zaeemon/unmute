"""
UNMUTE - Track A PyTorch Dynamic Sign LSTM Architecture (Contributor 1)
Implements bidirectional multi-layer LSTM sequence classifier supporting:
- Unimanual ASL dynamic sequences: (B, T=30, 109) -> 7 classes
- Bimanual ISL dynamic sequences:  (B, T=30, 228) -> 7 classes
Designed cleanly for student viva walkthroughs and downstream Track B inference loading.
"""

import os
from typing import Any, Dict, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.dynamic.sequence_preparation import (
    get_dynamic_classes,
    get_feature_dim,
    normalize_dynamic_language,
)


class DynamicSignLSTM(nn.Module):
    """
    Bidirectional PyTorch LSTM for temporal sign sequence classification.
    Combines final LSTM hidden state(s) with temporal mean pooling before dense classification.
    """

    def __init__(
        self,
        input_dim: int = 109,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 7,
        bidirectional: bool = True,
        dropout_rate: float = 0.3,
        language: str = "ASL",
    ):
        super().__init__()
        self.language = normalize_dynamic_language(language)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_classes = int(num_classes)
        self.bidirectional = bool(bidirectional)
        self.dropout_rate = float(dropout_rate)

        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
        )

        num_directions = 2 if self.bidirectional else 1
        lstm_out_dim = self.hidden_dim * num_directions
        fused_dim = lstm_out_dim * 2  # [final_hidden, temporal_mean_pool]

        self.norm = nn.LayerNorm(fused_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.classifier = nn.Linear(fused_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass mapping temporal sequences `(B, T, D)` (or single `(T, D)`) to logits `(B, C)`.
        """
        if x.dim() == 2:
            was_training = self.training
            self.eval()
            logits = self.forward(x.unsqueeze(0)).squeeze(0)
            if was_training:
                self.train()
            return logits
        if x.dim() != 3:
            raise ValueError(f"Expected 2D (T, D) or 3D (B, T, D) input, got shape {tuple(x.shape)}.")
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected feature dim {self.input_dim}, got {x.shape[-1]}.")

        seq_out, (h_n, _) = self.lstm(x)
        if self.bidirectional:
            # Concatenate last layer forward (-2) and backward (-1) hidden states
            final_hidden = torch.cat((h_n[-2], h_n[-1]), dim=-1)
        else:
            final_hidden = h_n[-1]

        mean_pool = seq_out.mean(dim=1)
        rep = self.norm(torch.cat((final_hidden, mean_pool), dim=-1))
        return self.classifier(self.dropout(rep))

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute normalized softmax class probabilities."""
        self.eval()
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    @torch.inference_mode()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return argmax predicted class index."""
        return torch.argmax(self.predict_proba(x), dim=-1)

    def save_checkpoint(
        self, checkpoint_path: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Serialize model configuration, weights, and training metadata cleanly."""
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        checkpoint = {
            "model_type": "DynamicSignLSTM",
            "language": self.language,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_classes": self.num_classes,
            "bidirectional": self.bidirectional,
            "dropout_rate": self.dropout_rate,
            "classes": get_dynamic_classes(self.language),
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(checkpoint, checkpoint_path)

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: str,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> "DynamicSignLSTM":
        """Instantiate and restore DynamicSignLSTM in eval mode from checkpoint."""
        target_device = map_location if map_location is not None else "cpu"
        checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
        lang = checkpoint.get("language", "ASL")
        model = cls(
            input_dim=checkpoint.get("input_dim", get_feature_dim(lang)),
            hidden_dim=checkpoint.get("hidden_dim", 128),
            num_layers=checkpoint.get("num_layers", 2),
            num_classes=checkpoint.get("num_classes", len(get_dynamic_classes(lang))),
            bidirectional=checkpoint.get("bidirectional", True),
            dropout_rate=checkpoint.get("dropout_rate", 0.3),
            language=lang,
        )
        model.load_state_dict(checkpoint["state_dict"])
        if isinstance(target_device, (str, torch.device)):
            model = model.to(target_device)
        model.eval()
        return model


def create_dynamic_model(
    language: str = "ASL",
    hidden_dim: int = 128,
    num_layers: int = 2,
    bidirectional: bool = True,
    dropout_rate: float = 0.3,
) -> DynamicSignLSTM:
    """Factory helper instantiating DynamicSignLSTM for ASL (109-dim) or ISL (228-dim)."""
    lang = normalize_dynamic_language(language)
    return DynamicSignLSTM(
        input_dim=get_feature_dim(lang),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=len(get_dynamic_classes(lang)),
        bidirectional=bidirectional,
        dropout_rate=dropout_rate,
        language=lang,
    )
