"""ECG pre-processing: loading, filtering, R-peak detection, RR segmentation."""

import pickle
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.interpolate import CubicSpline
import neurokit2 as nk
from typing import Tuple, List, Dict


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_wesad_subject(
    path: str,
    keep_labels: set = None,
    remap: dict = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a WESAD subject .pkl file, filter and remap protocol labels.

    Parameters
    ----------
    keep_labels : set of raw WESAD label ints to retain (default: {1,2,3})
    remap       : dict mapping raw label -> model class index
                  (default: {1:0 baseline, 2:2 stress, 3:1 amusement})

    Returns
    -------
    ecg    : 1-D ndarray  (raw ECG at 700 Hz, samples in kept windows only)
    labels : 1-D ndarray of int  (remapped class indices, same length as ecg)
    """
    from config import WESAD_LABEL_KEEP, WESAD_LABEL_REMAP

    if keep_labels is None:
        keep_labels = WESAD_LABEL_KEEP
    if remap is None:
        remap = WESAD_LABEL_REMAP

    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    ecg    = data["signal"]["chest"]["ECG"].flatten().astype(np.float64)
    labels = data["label"].flatten().astype(np.int32)

    mask = np.isin(labels, list(keep_labels))
    ecg    = ecg[mask]
    labels = labels[mask]

    remapped = np.vectorize(remap.__getitem__)(labels).astype(np.int32)
    return ecg, remapped


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def bandpass_filter(signal: np.ndarray, fs: float,
                    low: float = 0.5, high: float = 40.0,
                    order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter."""
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


# ---------------------------------------------------------------------------
# R-peak detection
# ---------------------------------------------------------------------------

def detect_rpeaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins R-peak detection via NeuroKit2."""
    _, info = nk.ecg_peaks(ecg, sampling_rate=int(fs), method="pantompkins1985")
    return info["ECG_R_Peaks"].astype(np.int64)


# ---------------------------------------------------------------------------
# RR interval processing
# ---------------------------------------------------------------------------

def _rr_from_peaks(rpeaks: np.ndarray, fs: float) -> np.ndarray:
    """Convert R-peak sample indices to RR intervals in seconds."""
    return np.diff(rpeaks) / fs


def remove_ectopic(rr_intervals: np.ndarray,
                   low_pct: float = 0.25,
                   high_pct: float = 0.75,
                   k: float = 1.5) -> np.ndarray:
    """Remove ectopic beats using the inter-quartile range method.

    Beats outside [Q1 - k*IQR, Q3 + k*IQR] are masked with NaN.
    """
    rr = rr_intervals.copy().astype(np.float64)
    q1, q3 = np.percentile(rr, [low_pct * 100, high_pct * 100])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    mask = (rr < lo) | (rr > hi)
    rr[mask] = np.nan
    return rr


def interpolate_rr(rr: np.ndarray, fs_out: float = 4.0) -> np.ndarray:
    """Cubic-spline interpolation of RR series onto a uniform 4-Hz grid.

    Each RR value is associated with the cumulative time at which that beat
    ended.  NaN values (ectopic beats) are excluded before fitting the spline.

    FIX: The previous version incorrectly prepended a duplicate of rr[0]
    (artificial beat at t=0), which corrupted nonlinear features. Removed.
    """
    rr = rr.astype(np.float64)
    # t_orig[i] = cumulative time at the end of the i-th RR interval
    t_orig = np.cumsum(rr)

    valid = ~np.isnan(rr)
    if valid.sum() < 4:
        raise ValueError("Too few valid RR intervals for interpolation.")

    cs = CubicSpline(t_orig[valid], rr[valid])
    t_uniform = np.arange(t_orig[valid][0], t_orig[valid][-1], 1.0 / fs_out)
    return cs(t_uniform)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def segment_signal(
    signal: np.ndarray,
    labels: np.ndarray,
    window_samples: int,
    step_samples: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Sliding-window segmentation with majority-vote labelling."""
    segments, seg_labels = [], []
    n = len(signal)
    start = 0
    while start + window_samples <= n:
        end = start + window_samples
        seg = signal[start:end]
        seg_lbl = labels[start:end]
        majority = int(np.bincount(seg_lbl.astype(int)).argmax())
        segments.append(seg)
        seg_labels.append(majority)
        start += step_samples
    return segments, seg_labels


# ---------------------------------------------------------------------------
# High-level pipeline helper
# ---------------------------------------------------------------------------

def process_subject_ecg(
    ecg: np.ndarray,
    labels: np.ndarray,
    fs: float = 700.0,
    fs_rr: float = 4.0,
    window_s: float = 300.0,
    overlap: float = 0.5,
) -> Dict:
    """End-to-end preprocessing for a single subject's ECG.

    Returns a dict with keys:
        'rr_segments'  : list of uniform-RR ndarrays (4 Hz)
        'labels'       : list of int labels
        'rpeaks'       : raw R-peak indices
    """
    ecg_filt = bandpass_filter(ecg, fs)
    rpeaks = detect_rpeaks(ecg_filt, fs)
    rr_raw = _rr_from_peaks(rpeaks, fs)
    rr_clean = remove_ectopic(rr_raw)

    # Map R-peak indices back to sample positions for label alignment
    peak_labels = labels[rpeaks[1:]]   # label at each beat (skip first peak)
    valid_mask = ~np.isnan(rr_clean)
    rr_clean_valid = rr_clean[valid_mask]
    peak_labels_valid = peak_labels[valid_mask]

    rr_interp = interpolate_rr(rr_clean_valid, fs_out=fs_rr)

    # Build uniform label array by stretching peak_labels proportionally
    n_uniform = len(rr_interp)
    n_beats   = len(peak_labels_valid)
    idx = np.round(np.linspace(0, n_beats - 1, n_uniform)).astype(int)
    labels_uniform = peak_labels_valid[idx]

    window_samples = int(window_s * fs_rr)
    step_samples   = int(window_samples * (1 - overlap))

    rr_segs, seg_labels = segment_signal(
        rr_interp, labels_uniform, window_samples, step_samples
    )

    return {
        "rr_segments": rr_segs,
        "labels": seg_labels,
        "rpeaks": rpeaks,
    }
