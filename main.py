"""Entry point: LOSO training and evaluation pipeline -- LSTM only.

Usage
-----
  # Default run (LSTM on raw RR sequences)
  python main.py

  # Override common hyperparameters
  python main.py --epochs 50 --batch 16 --lr 5e-4
"""

import argparse
import os
import glob
import numpy as np
import torch
from tqdm import tqdm

import config
from src.preprocess import load_wesad_subject, process_subject_ecg
from src.dataset import get_loso_splits
from src.models import build_model
from src.train import train_model
from src.evaluate import compute_metrics, plot_confusion_matrix, generate_report

MODEL_NAME = "lstm"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HRV-based anxiety classification -- LSTM LOSO pipeline"
    )
    p.add_argument("--data_dir", default=config.DATA_DIR,
                   help="Path to WESAD directory (overrides config.py)")
    p.add_argument("--epochs",   type=int,   default=config.NUM_EPOCHS)
    p.add_argument("--batch",    type=int,   default=config.BATCH_SIZE)
    p.add_argument("--lr",       type=float, default=config.LEARNING_RATE)
    p.add_argument("--seed",     type=int,   default=config.RANDOM_SEED)
    p.add_argument("--hidden",   type=int,   default=config.LSTM_HIDDEN,
                   help="LSTM hidden size (default {})".format(config.LSTM_HIDDEN))
    p.add_argument("--layers",   type=int,   default=config.LSTM_LAYERS,
                   help="Number of LSTM layers (default {})".format(config.LSTM_LAYERS))
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_subjects(data_dir: str) -> dict:
    """Load and preprocess all WESAD subjects found in data_dir."""
    pkl_files = sorted(glob.glob(os.path.join(data_dir, "S*", "*.pkl")))
    if not pkl_files:
        raise FileNotFoundError(
            "No WESAD .pkl files found under '{}'.\n"
            "Please download the WESAD dataset and place it there (see README).".format(data_dir)
        )
    subjects = {}
    for pkl_path in tqdm(pkl_files, desc="Loading subjects"):
        sid = os.path.basename(os.path.dirname(pkl_path))
        try:
            ecg, labels = load_wesad_subject(pkl_path)
            processed = process_subject_ecg(
                ecg, labels,
                fs=config.FS_ECG,
                fs_rr=config.FS_RR,
                window_s=config.WINDOW_SIZE_S,
                overlap=config.WINDOW_OVERLAP,
            )
            if not processed["rr_segments"]:
                print("[WARN] {}: no segments produced, skipping.".format(sid))
                continue
            subjects[sid] = processed
        except Exception as e:
            print("[WARN] Skipping {}: {}".format(sid, e))
    return subjects


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device  : {}".format(device))
    print("Model   : {} (hidden={}, layers={})".format(
        MODEL_NAME, args.hidden, args.layers))

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print("\nLoading WESAD subjects ...")
    subjects = load_all_subjects(args.data_dir)
    print("Loaded {} subjects: {}".format(len(subjects), sorted(subjects.keys())))

    # ------------------------------------------------------------------
    # LOSO loop
    # ------------------------------------------------------------------
    train_cfg = {
        "lr":       args.lr,
        "epochs":   args.epochs,
        "patience": config.EARLY_STOP_PATIENCE,
    }

    subject_ids = sorted(subjects.keys())
    all_fold_results = []

    splits = get_loso_splits(
        subjects,
        batch_size=args.batch,
        mode="raw",
        seed=args.seed,
    )

    for fold_idx, (train_loader, val_loader, test_sid) in enumerate(splits):
        print("\n" + "=" * 60)
        print("Fold {}/{}  |  test subject: {}".format(
            fold_idx + 1, len(subject_ids), test_sid))
        print("=" * 60)

        # Build model
        model = build_model(
            MODEL_NAME,
            input_size=1,
            hidden_size=args.hidden,
            num_layers=args.layers,
            num_classes=config.NUM_CLASSES,
            dropout=config.DROPOUT,
        )

        ckpt_path = os.path.join(
            config.CHECKPOINTS_DIR,
            "{}_{}.pt".format(MODEL_NAME, test_sid),
        )
        history = train_model(
            model, train_loader, val_loader,
            config=train_cfg,
            checkpoint_path=ckpt_path,
            device=device,
        )

        # ---- build test set
        test_subj = subjects[test_sid]
        if not test_subj["rr_segments"]:
            print("[WARN] No test segments for {}, skipping fold.".format(test_sid))
            continue

        # use the same seq_len that get_loso_splits chose internally
        sample_X, _ = next(iter(train_loader))
        seq_len = sample_X.shape[-1]

        def _pad(s):
            s = np.asarray(s, dtype=np.float32)
            if len(s) >= seq_len:
                return s[:seq_len]
            return np.pad(s, (0, seq_len - len(s)), mode="edge")

        X_test = np.stack([_pad(s) for s in test_subj["rr_segments"]])
        X_test = X_test[:, np.newaxis, :]   # (N, 1, L)
        y_test = np.array(test_subj["labels"], dtype=np.int64)

        # ---- inference
        model.eval()
        model.to(device)
        with torch.no_grad():
            X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
            logits = model(X_t)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(dim=1).cpu().numpy()

        metrics = compute_metrics(
            y_test, preds, probs, num_classes=config.NUM_CLASSES
        )
        metrics["subject"] = test_sid
        all_fold_results.append(metrics)

        print("  acc={:.4f}  f1={:.4f}  kappa={:.4f}".format(
            metrics["accuracy"], metrics["f1_macro"], metrics["kappa"]))

        # ---- confusion matrix
        cm_path = os.path.join(
            config.PLOTS_DIR,
            "cm_{}_{}.png".format(MODEL_NAME, test_sid),
        )
        plot_confusion_matrix(
            y_test, preds,
            class_names=list(config.LABEL_MAP.values()),
            save_path=cm_path,
            title="{} -- {}".format(test_sid, MODEL_NAME),
        )

    # ------------------------------------------------------------------
    # Aggregate results
    # ------------------------------------------------------------------
    if not all_fold_results:
        print("\nNo folds completed -- check warnings above.")
        return

    report_base = os.path.join(config.METRICS_DIR, MODEL_NAME)
    df = generate_report(all_fold_results, save_path=report_base)

    print("\n" + "=" * 60)
    print("LOSO Summary")
    print("=" * 60)
    print(df[["subject", "accuracy", "f1_macro", "kappa"]].to_string(index=False))
    print("\nMean accuracy : {:.4f} +/- {:.4f}".format(
        df["accuracy"].mean(), df["accuracy"].std()))
    print("Mean F1-macro : {:.4f} +/- {:.4f}".format(
        df["f1_macro"].mean(), df["f1_macro"].std()))
    print("Mean kappa    : {:.4f} +/- {:.4f}".format(
        df["kappa"].mean(), df["kappa"].std()))
    print("\nResults saved to: {}_per_fold.csv / .json".format(report_base))


if __name__ == "__main__":
    main()
