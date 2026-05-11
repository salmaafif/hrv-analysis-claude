import os
from typing import List, Dict

# Absolute path to the project root (directory that contains this file).
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

RANDOM_SEED = 42

# Signal acquisition
FS_ECG = 700          # Hz, WESAD ECG sampling rate
FS_RR  = 4            # Hz, resampled RR interval series

# Segmentation
WINDOW_SIZE_S  = 300  # seconds
WINDOW_OVERLAP = 0.50 # 50 % overlap

# Training
BATCH_SIZE   = 32
NUM_EPOCHS   = 25
LEARNING_RATE = 1e-3
DROPOUT      = 0.4
EARLY_STOP_PATIENCE = 10

# Architecture defaults (LSTM-only build)
LSTM_HIDDEN  = 64    # unidirectional, ringan untuk CPU/GPU kecil
LSTM_LAYERS  = 1
NUM_CLASSES  = 3

# WESAD raw protocol labels (stored in .pkl files)
# 0 = not defined/transient, 1 = baseline, 2 = stress,
# 3 = amusement, 4 = meditation, 5-7 = transient
WESAD_LABEL_KEEP = {1, 2, 3}
WESAD_LABEL_REMAP: Dict[int, int] = {
    1: 0,  # baseline  -> 0
    2: 2,  # stress    -> 2
    3: 1,  # amusement -> 1
}

# Model-level label map (class index -> name)
LABEL_MAP: Dict[int, str] = {
    0: "baseline",
    1: "amusement",
    2: "stress",
}
LABEL_IDX: Dict[str, int] = {v: k for k, v in LABEL_MAP.items()}

# HRV feature names (used by features.py for descriptive analysis / SHAP)
HRV_FEATURE_NAMES: List[str] = [
    "mean_rr", "sdnn", "rmssd", "pnn50",
    "lf_power", "hf_power", "lf_hf_ratio",
    "sd1", "sd2", "sample_entropy", "dfa_alpha1",
]

# Paths -- all absolute so the pipeline works from any working directory
DATA_DIR        = os.path.join(_PROJECT_ROOT, "data", "WESAD")
RESULTS_DIR     = os.path.join(_PROJECT_ROOT, "results")
METRICS_DIR     = os.path.join(_PROJECT_ROOT, "results", "metrics")
PLOTS_DIR       = os.path.join(_PROJECT_ROOT, "results", "plots")
CHECKPOINTS_DIR = os.path.join(_PROJECT_ROOT, "results", "checkpoints")
