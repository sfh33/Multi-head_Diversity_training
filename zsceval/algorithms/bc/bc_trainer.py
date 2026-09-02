"""Supervised training loop for PyTorch BC policies."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from zsceval.algorithms.bc.bc_data import BCRolloutBuffer, make_dataloader
from zsceval.algorithms.bc.bc_mlp import BCMLPPolicy


def train_bc_policy(
    policy: BCMLPPolicy,
    obs: np.ndarray,
    acts: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    val_fraction: float = 0.1,
    log_wandb: bool = False,
    log_interval: int = 10,
) -> Dict[str, float]:
    n = obs.shape[0]
    if n < 2:
        raise ValueError(f"Need at least 2 samples for BC training, got {n}")

    perm = np.random.permutation(n)
    n_val = max(1, int(n * val_fraction)) if n > 10 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_obs, train_acts = obs[train_idx], acts[train_idx]
    loader = make_dataloader(train_obs, train_acts, batch_size=batch_size, shuffle=True)

    val_obs = obs[val_idx] if n_val else None
    val_acts = acts[val_idx] if n_val else None

    policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    last_train_acc = 0.0
    last_val_acc = 0.0
    last_train_loss = 0.0
    for epoch in range(epochs):
        policy.train()
        correct = 0
        total = 0
        loss_sum = 0.0
        n_batches = 0
        for batch_obs, batch_acts in loader:
            batch_obs = batch_obs.to(device)
            batch_acts = batch_acts.to(device)
            logits = policy(batch_obs)
            loss = F.cross_entropy(logits, batch_acts)
            opt.zero_grad()
            loss.backward()
            opt.step()
            pred = logits.argmax(dim=-1)
            correct += (pred == batch_acts).sum().item()
            total += batch_acts.shape[0]
            loss_sum += float(loss.item())
            n_batches += 1
        last_train_acc = correct / max(total, 1)
        last_train_loss = loss_sum / max(n_batches, 1)

        if val_obs is not None:
            policy.eval()
            with torch.no_grad():
                logits = policy(torch.from_numpy(val_obs).to(device))
                pred = logits.argmax(dim=-1).cpu().numpy()
            last_val_acc = float((pred == val_acts).mean())

        epoch_idx = epoch + 1
        if log_wandb:
            try:
                import wandb

                metrics = {
                    "epoch": epoch_idx,
                    "train_acc": last_train_acc,
                    "train_loss": last_train_loss,
                }
                if val_obs is not None:
                    metrics["val_acc"] = last_val_acc
                # Log every epoch; x-axis = epoch (see wandb.define_metric in train_bc.py).
                wandb.log(metrics)
            except ImportError:
                pass

        interval = max(1, int(log_interval))
        if epoch_idx % interval == 0 or epoch_idx == epochs:
            msg = f"BC epoch {epoch_idx}/{epochs} train_acc={last_train_acc:.4f}"
            if val_obs is not None:
                msg += f" val_acc={last_val_acc:.4f}"
            logger.info(msg)

    return {
        "train_acc": last_train_acc,
        "val_acc": last_val_acc,
        "train_loss": last_train_loss,
        "num_samples": float(n),
    }


def save_bc_torch_run(
    save_dir: str,
    policy: BCMLPPolicy,
    metadata: dict,
    dataset_path: Optional[str] = None,
    obs: Optional[np.ndarray] = None,
    acts: Optional[np.ndarray] = None,
) -> str:
    root = Path(save_dir)
    root.mkdir(parents=True, exist_ok=True)
    policy_path = root / "bc_policy.pt"
    meta_path = root / "bc_metadata.pkl"

    policy.save_checkpoint(str(policy_path), extra=metadata)
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)

    if dataset_path:
        if obs is not None and acts is not None:
            np.savez_compressed(dataset_path, obs=obs, acts=acts)
    elif obs is not None and acts is not None:
        np.savez_compressed(str(root / "bc_dataset.npz"), obs=obs, acts=acts)

    logger.info(f"Saved PyTorch BC model to {root}")
    return str(root)
