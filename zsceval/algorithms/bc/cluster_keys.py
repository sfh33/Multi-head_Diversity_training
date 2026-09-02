"""Load single-player trajectory keys from cluster_human_trajectories CSV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from zsceval.algorithms.bc.human_data import SingleTrajKey

TRAJ_KEY_COLS = [
    "trial_id",
    "layout_name",
    "player_0_id",
    "player_1_id",
    "player_idx",
]


def row_to_traj_key(row) -> SingleTrajKey:
    return (
        int(row["trial_id"]),
        str(row["layout_name"]),
        int(row["player_0_id"]),
        int(row["player_1_id"]),
        int(row["player_idx"]),
    )


def load_cluster_keys(cluster_csv: str | Path, cluster_id: int) -> set[SingleTrajKey]:
    df = pd.read_csv(cluster_csv)
    if "cluster" not in df.columns:
        raise ValueError(f"Missing 'cluster' column in {cluster_csv}")
    sub = df[df["cluster"] == cluster_id]
    return {row_to_traj_key(row) for _, row in sub.iterrows()}


def load_all_cluster_keys(cluster_csv: str | Path) -> dict[int, set[SingleTrajKey]]:
    df = pd.read_csv(cluster_csv)
    out: dict[int, set[SingleTrajKey]] = {}
    for cluster_id in sorted(df["cluster"].unique()):
        out[int(cluster_id)] = load_cluster_keys(cluster_csv, int(cluster_id))
    return out
