# HRV-Based Job Interview Anxiety Classification

Undergraduate thesis project — *Analyzing Job Interview Candidate Anxiety Levels Based on Heart Rate Variability Using Deep Learning*.

## Overview

This repository implements an end-to-end pipeline for:
1. Loading and preprocessing chest ECG signals from the **WESAD** dataset
2. Extracting time-domain, frequency-domain, and nonlinear HRV features (for descriptive analysis / SHAP)
3. Training a lightweight **LSTM** classifier using **Leave-One-Subject-Out** (LOSO) cross-validation
4. Evaluating the model with accuracy, macro-F1, AUC-ROC, Cohen's kappa, and (optional) SHAP feature importance

> This is the **LSTM-only build** — BiLSTM, CNN+LSTM, and Transformer variants have been removed to keep the project lightweight and faster to train on CPU / modest GPU.

The three classes map to WESAD protocol conditions:

| Label | Condition   |
|-------|-------------|
| 0     | Baseline    |
| 1     | Amusement   |
| 2     | Stress      |

---

## Project Structure

```
hrv-analysis-claude/
├── data/
│   └── WESAD/          # place raw dataset here (see below)
├── src/
│   ├── preprocess.py   # ECG filtering, R-peak detection, RR intervals
│   ├── features.py     # HRV feature extraction (for descriptive analysis / SHAP only)
│   ├── dataset.py      # PyTorch Dataset + LOSO data splitter (raw RR only)
│   ├── models.py       # LSTM classifier
│   ├── train.py        # Training loop with early stopping
│   └── evaluate.py     # Metrics, confusion matrix, SHAP, reports
├── notebooks/
│   └── explore.ipynb   # Exploratory data analysis
├── results/
│   ├── metrics/        # JSON / CSV results per model
│   ├── plots/          # Confusion matrices, SHAP plots
│   └── checkpoints/    # Best model weights (.pt)
├── tests/
│   └── test_pipeline.py
├── main.py             # CLI entry point
├── config.py           # All hyperparameters
└── requirements.txt
```

---

## Setup

### 1. Clone & create environment

```bash
git clone <repo-url>
cd hrv-analysis-claude
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download WESAD

1. Visit [WESAD dataset page](https://uni-siegen.de/labs/moxd/downloads/) and request access.
2. Download and extract the archive so the structure looks like:

```
data/WESAD/
├── S2/
│   └── S2.pkl
├── S3/
│   └── S3.pkl
...
└── S17/
    └── S17.pkl
```

---

## Running the Pipeline

```bash
# Default LSTM (hidden=64, layers=1) on raw RR sequences
python main.py

# Custom hyperparameters
python main.py --epochs 50 --batch 16 --lr 5e-4 --hidden 32

# Larger LSTM (2 layers, hidden 128) -- slower
python main.py --hidden 128 --layers 2
```

All results are saved to `results/`.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Configuration

All hyperparameters live in `config.py`:

| Parameter           | Value  | Description                   |
|---------------------|--------|-------------------------------|
| `FS_ECG`            | 700 Hz | ECG sampling rate             |
| `FS_RR`             | 4 Hz   | Resampled RR grid             |
| `WINDOW_SIZE_S`     | 300 s  | Segmentation window           |
| `WINDOW_OVERLAP`    | 0.5    | 50 % overlap                  |
| `BATCH_SIZE`        | 32     |                               |
| `NUM_EPOCHS`        | 100    | Max training epochs           |
| `LEARNING_RATE`     | 1e-3   | Adam initial LR               |
| `DROPOUT`           | 0.4    |                               |
| `EARLY_STOP_PATIENCE` | 10   | Epochs without improvement    |
| `RANDOM_SEED`       | 42     |                               |
| `LSTM_HIDDEN`       | 64     | LSTM hidden units             |
| `LSTM_LAYERS`       | 1      | Number of stacked LSTM layers |

---

## Citation

If you use this code, please cite the WESAD dataset:

> Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018).
> *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection*.
> ICMI 2018.
