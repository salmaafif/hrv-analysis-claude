"""HRV feature extraction: time-domain, frequency-domain, and nonlinear."""

import numpy as np
import pandas as pd
from scipy.signal import welch
from typing import Dict, List

try:
    import antropy as ant
    _HAS_ANTROPY = True
except ImportError:
    _HAS_ANTROPY = False


# ---------------------------------------------------------------------------
# Time-domain
# ---------------------------------------------------------------------------

def extract_time_domain(rr: np.ndarray) -> Dict[str, float]:
    """SDNN, RMSSD, pNN50, mean RR."""
    rr = np.asarray(rr, dtype=np.float64)
    diff = np.diff(rr)
    mean_rr = float(np.mean(rr))
    sdnn    = float(np.std(rr, ddof=1))
    rmssd   = float(np.sqrt(np.mean(diff ** 2)))
    pnn50   = float(np.sum(np.abs(diff) > 0.05) / len(diff) * 100)
    return {"mean_rr": mean_rr, "sdnn": sdnn, "rmssd": rmssd, "pnn50": pnn50}


# ---------------------------------------------------------------------------
# Frequency-domain
# ---------------------------------------------------------------------------

def extract_frequency_domain(rr: np.ndarray, fs: float = 4.0) -> Dict[str, float]:
    """LF power, HF power, LF/HF ratio via Welch's method."""
    rr = np.asarray(rr, dtype=np.float64)
    rr_centered = rr - rr.mean()
    nperseg = min(len(rr_centered), int(fs * 60))
    freqs, psd = welch(rr_centered, fs=fs, nperseg=nperseg)

    lf_mask = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask = (freqs >= 0.15) & (freqs < 0.40)

    _trapz = getattr(np, "trapezoid", np.trapz)
    lf_power = float(_trapz(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else 0.0
    hf_power = float(_trapz(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else 0.0
    lf_hf    = lf_power / hf_power if hf_power > 1e-12 else 0.0
    return {"lf_power": lf_power, "hf_power": hf_power, "lf_hf_ratio": lf_hf}


# ---------------------------------------------------------------------------
# Nonlinear
# ---------------------------------------------------------------------------

def _sample_entropy(rr: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Sample entropy -- vectorised fallback (no antropy dependency).

    Uses a vectorised Chebyshev-distance approach instead of the original
    O(N^2) double loop, making it ~100x faster on typical HRV segment lengths.
    """
    rr = np.asarray(rr, dtype=np.float64)
    r = r_factor * float(np.std(rr, ddof=1))
    N = len(rr)
    if N < m + 2:
        return 0.0

    def _count_matches(m_len):
        templates = np.array([rr[i: i + m_len] for i in range(N - m_len)])
        count = 0
        for i in range(len(templates) - 1):
            dist = np.max(np.abs(templates[i + 1:] - templates[i]), axis=1)
            count += int(np.sum(dist <= r))
        return count * 2  # symmetric

    B = _count_matches(m)
    A = _count_matches(m + 1)
    if B == 0:
        return 0.0
    return float(-np.log((A + 1e-15) / (B + 1e-15)))


def _dfa_alpha1(rr: np.ndarray, _neutral: float = 1.0) -> float:
    """Simplified DFA alpha1 exponent over short-term scales (4-16 beats).

    FIX: Returns _neutral (1.0 = uncorrelated noise) instead of NaN when the
    segment is too short.  This prevents NaN propagation into the feature
    matrix and downstream StandardScaler.
    """
    min_len_required = 4 * 4  # need at least 4 segments of size 4
    if len(rr) < min_len_required:
        return _neutral

    y = np.cumsum(rr - rr.mean())
    max_scale = min(17, len(rr) // 4)
    scales = np.arange(4, max_scale)
    if len(scales) < 2:
        return _neutral

    fluctuations = []
    for s in scales:
        n_segs = len(y) // s
        if n_segs == 0:
            continue
        seg_fluct = []
        for k in range(n_segs):
            seg = y[k * s:(k + 1) * s]
            x_ax = np.arange(s)
            coef = np.polyfit(x_ax, seg, 1)
            trend = np.polyval(coef, x_ax)
            seg_fluct.append(np.sqrt(np.mean((seg - trend) ** 2)))
        fluctuations.append(np.mean(seg_fluct))

    if len(fluctuations) < 2:
        return _neutral

    log_s = np.log(scales[:len(fluctuations)])
    log_f = np.log(np.array(fluctuations) + 1e-15)
    alpha = float(np.polyfit(log_s, log_f, 1)[0])
    return alpha


def extract_nonlinear(rr: np.ndarray) -> Dict[str, float]:
    """SD1, SD2 (Poincare), sample entropy, DFA alpha1."""
    rr = np.asarray(rr, dtype=np.float64)
    diff = np.diff(rr)
    sd1 = float(np.std(diff, ddof=1) / np.sqrt(2))
    sd2 = float(np.sqrt(2 * np.std(rr, ddof=1) ** 2 - 0.5 * np.std(diff, ddof=1) ** 2))

    if _HAS_ANTROPY:
        try:
            samp_en = float(ant.sample_entropy(rr))
        except Exception:
            samp_en = _sample_entropy(rr)
    else:
        samp_en = _sample_entropy(rr)

    dfa_a1 = _dfa_alpha1(rr)
    return {"sd1": sd1, "sd2": sd2, "sample_entropy": samp_en, "dfa_alpha1": dfa_a1}


# ---------------------------------------------------------------------------
# Combined
# ---------------------------------------------------------------------------

def extract_all_features(rr: np.ndarray, fs: float = 4.0) -> Dict[str, float]:
    """Merge all HRV feature domains into a single dict."""
    feats: Dict[str, float] = {}
    feats.update(extract_time_domain(rr))
    feats.update(extract_frequency_domain(rr, fs=fs))
    feats.update(extract_nonlinear(rr))
    return feats


def build_feature_matrix(
    subjects_data: Dict[str, Dict],
    fs: float = 4.0,
) -> pd.DataFrame:
    """Build a tidy DataFrame from a dict of subject dicts.

    Parameters
    ----------
    subjects_data : {subject_id: {'rr_segments': [...], 'labels': [...]}}

    Returns
    -------
    DataFrame with one row per segment and columns for each HRV feature
    plus 'label' and 'subject'.
    """
    rows: List[Dict] = []
    for subj_id, subj in subjects_data.items():
        for rr_seg, lbl in zip(subj["rr_segments"], subj["labels"]):
            if len(rr_seg) < 10:
                continue
            row = extract_all_features(rr_seg, fs=fs)
            row["label"]   = int(lbl)
            row["subject"] = subj_id
            rows.append(row)

    df = pd.DataFrame(rows)
    # Fill any residual NaNs in numeric feature columns with the column median
    # so StandardScaler and model training never see NaN values.
    feat_cols = [c for c in df.columns if c not in ("label", "subject")]
    for col in feat_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df
