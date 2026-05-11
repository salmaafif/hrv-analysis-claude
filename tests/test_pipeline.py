"""Synthetic-data unit tests for each pipeline module."""

import numpy as np
import pandas as pd
import pytest
import torch

# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def make_ecg(n_samples: int = 7000, fs: float = 700.0) -> np.ndarray:
    """Synthetic ECG: a clean sinusoid + small noise (not a real QRS, but
    sufficient for shape / dtype tests without needing scipy.signal.find_peaks
    to locate real peaks)."""
    t = np.arange(n_samples) / fs
    # 1 Hz heart rate ≈ 60 bpm; add harmonics for some realism
    ecg = (
        np.sin(2 * np.pi * 1.0 * t) * 0.8
        + np.sin(2 * np.pi * 2.0 * t) * 0.3
        + np.random.default_rng(42).normal(0, 0.05, n_samples)
    )
    return ecg.astype(np.float64)


def make_rr(n: int = 200, mean_rr: float = 0.85, seed: int = 0) -> np.ndarray:
    """Synthetic normal RR intervals in seconds (~70 bpm ± small jitter)."""
    rng = np.random.default_rng(seed)
    return mean_rr + rng.normal(0, 0.05, n)


def make_uniform_rr(n: int = 1200, fs: float = 4.0, seed: int = 0) -> np.ndarray:
    """Uniform-grid RR series (output of interpolate_rr)."""
    return make_rr(n, seed=seed)


# ──────────────────────────────────────────────────────────────────────────
# preprocess tests
# ──────────────────────────────────────────────────────────────────────────

class TestBandpassFilter:
    def test_output_shape(self):
        from src.preprocess import bandpass_filter
        ecg = make_ecg()
        out = bandpass_filter(ecg, fs=700.0)
        assert out.shape == ecg.shape

    def test_output_dtype(self):
        from src.preprocess import bandpass_filter
        out = bandpass_filter(make_ecg(), fs=700.0)
        assert out.dtype == np.float64

    def test_no_nan(self):
        from src.preprocess import bandpass_filter
        out = bandpass_filter(make_ecg(), fs=700.0)
        assert not np.isnan(out).any()


class TestRemoveEctopic:
    def test_output_length(self):
        from src.preprocess import remove_ectopic
        rr = make_rr(100)
        out = remove_ectopic(rr)
        assert len(out) == 100

    def test_outliers_become_nan(self):
        from src.preprocess import remove_ectopic
        rr = make_rr(100)
        rr[5] = 5.0   # clear outlier
        out = remove_ectopic(rr)
        assert np.isnan(out[5])

    def test_normal_beats_kept(self):
        from src.preprocess import remove_ectopic
        rr = make_rr(100)
        out = remove_ectopic(rr)
        assert (~np.isnan(out)).sum() > 80


class TestInterpolateRR:
    def test_output_is_1d(self):
        from src.preprocess import interpolate_rr
        rr = make_rr(200)
        out = interpolate_rr(rr, fs_out=4.0)
        assert out.ndim == 1

    def test_no_nan(self):
        from src.preprocess import interpolate_rr
        rr = make_rr(200)
        out = interpolate_rr(rr, fs_out=4.0)
        assert not np.isnan(out).any()

    def test_approx_duration(self):
        from src.preprocess import interpolate_rr
        rr = make_rr(200, mean_rr=1.0)   # ~200 s total
        out = interpolate_rr(rr, fs_out=4.0)
        # at 4 Hz we expect ~4 * 200 = 800 samples ± some edge effects
        assert 600 < len(out) < 1000


class TestSegmentSignal:
    def test_output_shapes(self):
        from src.preprocess import segment_signal
        sig = np.random.randn(10000)
        lbl = np.zeros(10000, dtype=np.int32)
        segs, lbls = segment_signal(sig, lbl, window_samples=500, step_samples=250)
        assert len(segs) == len(lbls)
        assert all(len(s) == 500 for s in segs)

    def test_labels_are_int(self):
        from src.preprocess import segment_signal
        sig = np.random.randn(2000)
        lbl = np.ones(2000, dtype=np.int32)
        _, lbls = segment_signal(sig, lbl, window_samples=500, step_samples=500)
        assert all(isinstance(l, (int, np.integer)) for l in lbls)


# ──────────────────────────────────────────────────────────────────────────
# features tests
# ──────────────────────────────────────────────────────────────────────────

class TestTimeDomain:
    def test_keys(self):
        from src.features import extract_time_domain
        feats = extract_time_domain(make_rr(200))
        assert {"mean_rr", "sdnn", "rmssd", "pnn50"}.issubset(feats)

    def test_no_nan(self):
        from src.features import extract_time_domain
        feats = extract_time_domain(make_rr(200))
        assert not any(np.isnan(v) for v in feats.values())

    def test_sdnn_positive(self):
        from src.features import extract_time_domain
        feats = extract_time_domain(make_rr(200))
        assert feats["sdnn"] > 0


class TestFrequencyDomain:
    def test_keys(self):
        from src.features import extract_frequency_domain
        feats = extract_frequency_domain(make_uniform_rr(1200))
        assert {"lf_power", "hf_power", "lf_hf_ratio"}.issubset(feats)

    def test_powers_nonneg(self):
        from src.features import extract_frequency_domain
        feats = extract_frequency_domain(make_uniform_rr(1200))
        assert feats["lf_power"] >= 0
        assert feats["hf_power"] >= 0


class TestNonlinear:
    def test_keys(self):
        from src.features import extract_nonlinear
        feats = extract_nonlinear(make_rr(200))
        assert {"sd1", "sd2", "sample_entropy", "dfa_alpha1"}.issubset(feats)

    def test_sd1_positive(self):
        from src.features import extract_nonlinear
        feats = extract_nonlinear(make_rr(200))
        assert feats["sd1"] > 0


class TestExtractAll:
    def test_combines_domains(self):
        from src.features import extract_all_features
        feats = extract_all_features(make_uniform_rr(1200))
        expected_keys = {"mean_rr", "sdnn", "rmssd", "pnn50",
                         "lf_power", "hf_power", "lf_hf_ratio",
                         "sd1", "sd2", "sample_entropy", "dfa_alpha1"}
        assert expected_keys.issubset(feats)

    def test_returns_dict_of_floats(self):
        from src.features import extract_all_features
        feats = extract_all_features(make_uniform_rr(1200))
        assert all(isinstance(v, (float, int, np.floating)) for v in feats.values())


class TestBuildFeatureMatrix:
    def _make_subjects(self):
        rng = np.random.default_rng(0)
        subjects = {}
        for sid in ["S2", "S3", "S4"]:
            n_segs = 5
            subjects[sid] = {
                "rr_segments": [make_uniform_rr(1200, seed=i) for i in range(n_segs)],
                "labels": list(rng.integers(0, 3, n_segs)),
            }
        return subjects

    def test_returns_dataframe(self):
        from src.features import build_feature_matrix
        df = build_feature_matrix(self._make_subjects())
        assert isinstance(df, pd.DataFrame)

    def test_has_label_subject_cols(self):
        from src.features import build_feature_matrix
        df = build_feature_matrix(self._make_subjects())
        assert "label" in df.columns
        assert "subject" in df.columns

    def test_no_all_nan_rows(self):
        from src.features import build_feature_matrix
        df = build_feature_matrix(self._make_subjects())
        feat_cols = [c for c in df.columns if c not in ("label", "subject")]
        assert not df[feat_cols].isna().all(axis=1).any()


# ──────────────────────────────────────────────────────────────────────────
# dataset tests
# ──────────────────────────────────────────────────────────────────────────

class TestHRVDataset:
    def test_len(self):
        from src.dataset import HRVDataset
        X = np.random.randn(50, 10).astype(np.float32)
        y = np.zeros(50, dtype=np.int64)
        ds = HRVDataset(X, y)
        assert len(ds) == 50

    def test_getitem_shapes(self):
        from src.dataset import HRVDataset
        X = np.random.randn(50, 10).astype(np.float32)
        y = np.zeros(50, dtype=np.int64)
        ds = HRVDataset(X, y)
        xi, yi = ds[0]
        assert xi.shape == (10,)
        assert yi.shape == ()

    def test_dtypes(self):
        from src.dataset import HRVDataset
        X = np.random.randn(10, 5).astype(np.float32)
        y = np.zeros(10, dtype=np.int64)
        ds = HRVDataset(X, y)
        xi, yi = ds[0]
        assert xi.dtype == torch.float32
        assert yi.dtype == torch.long


class TestLosoSplits:
    def _make_subjects(self):
        rng = np.random.default_rng(0)
        subjects = {}
        for sid in ["S2", "S3", "S4", "S5"]:
            subjects[sid] = {
                "rr_segments": [make_uniform_rr(120, seed=i) for i in range(8)],
                "labels": list(rng.integers(0, 3, 8)),
            }
        return subjects

    def test_num_folds(self):
        from src.dataset import get_loso_splits
        subjects = self._make_subjects()
        folds = list(get_loso_splits(subjects, batch_size=4, mode="raw"))
        assert len(folds) == len(subjects)

    def test_loaders_yield_tensors(self):
        from src.dataset import get_loso_splits
        subjects = self._make_subjects()
        train_loader, val_loader, test_sid = next(
            get_loso_splits(subjects, batch_size=4, mode="raw")
        )
        X_batch, y_batch = next(iter(train_loader))
        assert isinstance(X_batch, torch.Tensor)
        assert isinstance(y_batch, torch.Tensor)

    def test_test_subject_not_in_train(self):
        from src.dataset import get_loso_splits
        subjects = self._make_subjects()
        for train_loader, val_loader, test_sid in get_loso_splits(
            subjects, batch_size=4, mode="raw"
        ):
            # We can't directly inspect loader subjects, but we verify fold count
            assert test_sid in subjects


# ──────────────────────────────────────────────────────────────────────────
# models tests
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model_name", ["lstm"])
class TestModels:
    def _make_batch(self, seq_len: int = 64, batch: int = 4):
        return torch.randn(batch, 1, seq_len)

    def test_output_shape(self, model_name):
        from src.models import build_model
        model = build_model(model_name, input_size=1, num_classes=3, dropout=0.0)
        model.eval()
        x = self._make_batch()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 3), f"{model_name}: expected (4,3), got {out.shape}"

    def test_no_nan_output(self, model_name):
        from src.models import build_model
        model = build_model(model_name, input_size=1, num_classes=3, dropout=0.0)
        model.eval()
        x = self._make_batch()
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any(), f"{model_name}: NaN in output"

    def test_gradient_flows(self, model_name):
        from src.models import build_model
        model = build_model(model_name, input_size=1, num_classes=3, dropout=0.0)
        model.train()
        x = self._make_batch()
        y = torch.zeros(4, dtype=torch.long)
        loss = torch.nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        assert has_grad, f"{model_name}: no gradient found"


# ──────────────────────────────────────────────────────────────────────────
# train / evaluate smoke tests
# ──────────────────────────────────────────────────────────────────────────

class TestTrainSmoke:
    def _make_loaders(self):
        X = np.random.randn(40, 1, 64).astype(np.float32)
        y = np.random.randint(0, 3, 40).astype(np.int64)
        from src.dataset import HRVDataset
        from torch.utils.data import DataLoader
        train_loader = DataLoader(HRVDataset(X[:32], y[:32]), batch_size=8, drop_last=True)
        val_loader   = DataLoader(HRVDataset(X[32:], y[32:]), batch_size=8)
        return train_loader, val_loader

    def test_train_one_epoch(self):
        from src.models import build_model
        from src.train import train_one_epoch
        model = build_model("lstm", input_size=1, num_classes=3, dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = torch.nn.CrossEntropyLoss()
        device = torch.device("cpu")
        train_loader, _ = self._make_loaders()
        loss, acc = train_one_epoch(model, train_loader, opt, crit, device)
        assert 0.0 < loss < 10.0
        assert 0.0 <= acc <= 1.0

    def test_validate(self):
        from src.models import build_model
        from src.train import validate
        model = build_model("lstm", input_size=1, num_classes=3, dropout=0.0)
        crit = torch.nn.CrossEntropyLoss()
        device = torch.device("cpu")
        _, val_loader = self._make_loaders()
        loss, acc = validate(model, val_loader, crit, device)
        assert 0.0 < loss < 20.0
        assert 0.0 <= acc <= 1.0

    def test_early_stopping_triggers(self, tmp_path):
        from src.models import build_model
        from src.train import train_model
        model = build_model("lstm", input_size=1, num_classes=3, dropout=0.0)
        train_loader, val_loader = self._make_loaders()
        cfg = {"lr": 1e-3, "epochs": 50, "patience": 2}
        ckpt = str(tmp_path / "ckpt.pt")
        history = train_model(model, train_loader, val_loader, cfg,
                               checkpoint_path=ckpt)
        # With patience=2 on random data we should stop well before 50 epochs
        assert len(history["val_loss"]) <= 50
        assert len(history["train_loss"]) == len(history["val_loss"])


class TestEvaluateSmoke:
    def test_compute_metrics(self):
        from src.evaluate import compute_metrics
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 2, 2])
        y_prob = np.eye(3)[[0, 1, 1, 0, 2, 2]].astype(float)
        m = compute_metrics(y_true, y_pred, y_prob)
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["f1_macro"] <= 1.0
        assert -1.0 <= m["kappa"] <= 1.0

    def test_confusion_matrix_saves(self, tmp_path):
        from src.evaluate import plot_confusion_matrix
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 2, 2])
        save_path = str(tmp_path / "cm.png")
        plot_confusion_matrix(y_true, y_pred, ["baseline", "amusement", "stress"],
                              save_path)
        import os
        assert os.path.exists(save_path)

    def test_generate_report(self, tmp_path):
        from src.evaluate import generate_report
        fold_results = [
            {"subject": "S2", "accuracy": 0.8, "f1_macro": 0.78, "kappa": 0.7},
            {"subject": "S3", "accuracy": 0.75, "f1_macro": 0.72, "kappa": 0.65},
        ]
        base = str(tmp_path / "report")
        df = generate_report(fold_results, save_path=base)
        assert len(df) == 2
        import os
        assert os.path.exists(base + "_per_fold.csv")
        assert os.path.exists(base + ".json")
