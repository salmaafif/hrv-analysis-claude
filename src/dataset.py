"""PyTorch Dataset and Leave-One-Subject-Out (LOSO) data splitting.

LSTM-only build: raw RR sequences only.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Generator


class HRVDataset(Dataset):
    """Dataset of raw RR sequences (or already-windowed numeric arrays).

    Parameters
    ----------
    X : ndarray of shape (N, L) or (N, 1, L)
    y : ndarray of shape (N,) with integer class labels
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# LOSO splitting (raw RR sequences only)
# ---------------------------------------------------------------------------

def get_loso_splits(
    subjects_data: Dict[str, Dict],
    batch_size: int = 32,
    mode: str = "raw",          # kept for backward-compat; only 'raw' supported
    seed: int = 42,
) -> Generator[Tuple[DataLoader, DataLoader, str], None, None]:
    """Generator that yields (train_loader, val_loader, test_subject_id).

    Strategy: strictly subject-level, no segment-level mixing.
        - Test : 1 subject (rotated)
        - Val  : next subject in the sorted list (wraps around)
        - Train: all remaining subjects

    Each sample is a 1-D RR sequence padded/trimmed to the median length
    across all segments and reshaped to (1, L).
    """
    if mode != "raw":
        raise ValueError(
            f"Unsupported mode: {mode!r}. LSTM-only build supports 'raw' only."
        )

    subject_ids = sorted(subjects_data.keys())
    n_subjects = len(subject_ids)

    all_lengths = [
        len(seg)
        for subj in subjects_data.values()
        for seg in subj["rr_segments"]
    ]
    if not all_lengths:
        raise ValueError("No RR segments found across subjects.")
    seq_len = int(np.median(all_lengths))

    def _pad_or_trim(seq):
        seq = np.asarray(seq, dtype=np.float32)
        if len(seq) >= seq_len:
            return seq[:seq_len]
        return np.pad(seq, (0, seq_len - len(seq)), mode="edge")

    subject_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sid, subj in subjects_data.items():
        if not subj["rr_segments"]:
            continue
        X = np.stack([_pad_or_trim(s) for s in subj["rr_segments"]])
        y = np.array(subj["labels"], dtype=np.int64)
        subject_arrays[sid] = (X, y)

    for i, test_sid in enumerate(subject_ids):
        if test_sid not in subject_arrays:
            continue
        val_sid = subject_ids[(i + 1) % n_subjects]
        train_sids = [s for s in subject_ids
                      if s not in (test_sid, val_sid) and s in subject_arrays]

        X_tr = np.concatenate([subject_arrays[s][0] for s in train_sids])
        y_tr = np.concatenate([subject_arrays[s][1] for s in train_sids])
        X_val, y_val = subject_arrays[val_sid]

        # Add channel dim: (N, 1, L)
        train_loader = DataLoader(
            HRVDataset(X_tr[:, np.newaxis, :], y_tr),
            batch_size=batch_size, shuffle=True, drop_last=True,
        )
        val_loader = DataLoader(
            HRVDataset(X_val[:, np.newaxis, :], y_val),
            batch_size=batch_size, shuffle=False,
        )
        yield train_loader, val_loader, test_sid
