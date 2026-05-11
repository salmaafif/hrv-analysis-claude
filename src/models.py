"""Deep learning model: single LSTM classifier.

Kept intentionally lightweight (1 layer, hidden=64, unidirectional) so it
trains comfortably on CPU and small GPUs for an undergraduate thesis.
"""

import torch
import torch.nn as nn
from torch import Tensor


class LSTMClassifier(nn.Module):
    """Unidirectional LSTM with dropout and a fully-connected head.

    Input  : (B, 1, L)  or  (B, L)   raw RR sequence
    Output : (B, num_classes)        unnormalised logits
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 1,
        num_classes: int = 3,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        # accept (B, 1, L) -> (B, L, 1)  or  (B, L) -> (B, L, 1)
        if x.dim() == 3 and x.shape[1] == 1:
            x = x.permute(0, 2, 1)
        elif x.dim() == 2:
            x = x.unsqueeze(-1)

        out, _ = self.lstm(x)            # (B, L, H)
        out = self.dropout(out[:, -1])   # last time-step
        return self.fc(out)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(name: str = "lstm", **kwargs) -> nn.Module:
    """Return an LSTM model. Only 'lstm' is supported in this LSTM-only build."""
    if name != "lstm":
        raise ValueError(
            f"Unknown model: {name!r}. This is an LSTM-only build; use 'lstm'."
        )
    return LSTMClassifier(**kwargs)
