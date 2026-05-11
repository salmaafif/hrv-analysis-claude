"""Training loop with early stopping and checkpoint saving."""

import os
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Tuple, Optional


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one full training epoch.

    Returns
    -------
    avg_loss : float
    accuracy : float  (0-1)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += len(y)

    return total_loss / total, correct / total


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate the model on a DataLoader.

    Returns
    -------
    avg_loss : float
    accuracy : float  (0-1)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(y)

    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    """Full training loop with early stopping.

    Parameters
    ----------
    config : dict with keys: lr, epochs, patience, (optional) weight_decay
    checkpoint_path : path to save the best model weights (.pt)

    Returns
    -------
    history : dict with lists 'train_loss', 'val_loss', 'train_acc', 'val_acc'
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get("lr", 1e-3),
        weight_decay=config.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    patience = config.get("patience", 10)
    num_epochs = config.get("epochs", 100)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    history: Dict = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
    }

    pbar = tqdm(range(1, num_epochs + 1), desc="Training", unit="epoch")
    for epoch in pbar:
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc = validate(model, val_loader, criterion, device)
        scheduler.step(vl_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        pbar.set_postfix(tr_loss=f"{tr_loss:.4f}", vl_loss=f"{vl_loss:.4f}",
                         tr_acc=f"{tr_acc:.3f}", vl_acc=f"{vl_acc:.3f}")

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            if checkpoint_path:
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(best_weights, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                tqdm.write(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_weights)
    return history
