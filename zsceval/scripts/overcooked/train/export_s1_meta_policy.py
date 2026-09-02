#!/usr/bin/env python
"""
Copy a trained S1 multi-head meta-policy (actor + policy_config.pkl) into
zsceval/meta-policy/{layout}/ so S2 can load it without manual dragging.

S1 (use_wandb) writes to:
  ~/ZSC/results/Overcooked/{layout}/mappo/meta-multi-head-S1/wandb/latest-run/files/
    actor_agent0_periodic_{step}.pt
    policy_config.pkl

This script copies the latest actor and policy_config.pkl to:
  zsceval/meta-policy/{layout}/
    actor_agent0_periodic_{step}.pt
    policy_config.pkl

Usage (from repo root or scripts/overcooked):
  python train/export_s1_meta_policy.py random3
  python train/export_s1_meta_policy.py random3 --src ~/ZSC/results/Overcooked/random3/mappo/meta-multi-head-S1/wandb/latest-run/files
  python train/export_s1_meta_policy.py random3 --dry-run
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from zsceval.utils.train_util import get_base_run_dir

ACTOR_RE = re.compile(r"actor_agent0_periodic_(\d+)\.pt$")
DEFAULT_EXP = "meta-multi-head-S1"
DEFAULT_ALGO = "mappo"


def _zsceval_root() -> Path:
    # train/ -> overcooked -> scripts -> zsceval
    return Path(__file__).resolve().parents[3]


def _periodic_step(path: Path) -> int:
    m = ACTOR_RE.search(path.name)
    if not m:
        return -1
    return int(m.group(1))


def _latest_actor(directory: Path) -> Path | None:
    actors = [p for p in directory.glob("actor_agent0_periodic_*.pt") if p.is_file()]
    if not actors:
        return None
    return max(actors, key=_periodic_step)


def _config_near(actor_dir: Path) -> Path | None:
    for cand in (actor_dir / "policy_config.pkl", actor_dir.parent / "policy_config.pkl"):
        if cand.is_file():
            return cand
    return None


def _candidate_source_dirs(layout: str, results_root: Path, algo: str, exp: str) -> list[Path]:
    run_root = results_root / "Overcooked" / layout / algo / exp
    dirs: list[Path] = []
    wandb_dir = run_root / "wandb"
    latest = wandb_dir / "latest-run" / "files"
    if latest.is_dir():
        dirs.append(latest.resolve())
    if wandb_dir.is_dir():
        run_files = sorted(
            (p for p in wandb_dir.glob("run-*/files") if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in run_files:
            resolved = p.resolve()
            if resolved not in dirs:
                dirs.append(resolved)
    if run_root.is_dir():
        for models in sorted(run_root.glob("run*/models"), key=lambda p: p.stat().st_mtime, reverse=True):
            if models.is_dir():
                dirs.append(models.resolve())
    return dirs


def find_s1_artifacts(layout: str, src: Path | None, results_root: Path, algo: str, exp: str) -> tuple[Path, Path]:
    search_dirs = [src.expanduser().resolve()] if src is not None else _candidate_source_dirs(layout, results_root, algo, exp)
    if not search_dirs:
        raise FileNotFoundError(
            f"No S1 run directory found under {results_root / 'Overcooked' / layout / algo / exp}. "
            "Pass --src to the wandb files/ or models/ folder."
        )
    tried = []
    for d in search_dirs:
        tried.append(str(d))
        if not d.is_dir():
            continue
        actor = _latest_actor(d)
        cfg = _config_near(d)
        if actor is not None and cfg is not None:
            return actor, cfg
    raise FileNotFoundError(
        "Could not find actor_agent0_periodic_*.pt and policy_config.pkl. Looked in:\n  "
        + "\n  ".join(tried)
    )


def export_s1(layout: str, src: Path | None, dest_root: Path, results_root: Path, algo: str, exp: str, dry_run: bool) -> Path:
    actor, cfg = find_s1_artifacts(layout, src, results_root, algo, exp)
    dest = dest_root / layout
    dest_actor = dest / actor.name
    dest_cfg = dest / "policy_config.pkl"
    print(f"layout : {layout}")
    print(f"source actor  : {actor}")
    print(f"source config : {cfg}")
    print(f"dest dir      : {dest}")
    print(f"copy -> {dest_actor.name}, policy_config.pkl")
    if dry_run:
        print("dry-run: no files copied")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(actor, dest_actor)
    shutil.copy2(cfg, dest_cfg)
    print("done")
    return dest


def parse_args():
    parser = argparse.ArgumentParser(description="Copy S1 meta-policy actor + policy_config.pkl into zsceval/meta-policy/{layout}")
    parser.add_argument("layout", type=str, help="Overcooked layout, e.g. random3")
    parser.add_argument(
        "--src",
        type=Path,
        default=None,
        help="Optional wandb files/ or models/ directory. Default: auto-detect latest S1 run under ~/ZSC/results",
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=None,
        help="Parent of per-layout folders (default: zsceval/meta-policy)",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Training results root (default: ~/ZSC/results)",
    )
    parser.add_argument("--algo", type=str, default=DEFAULT_ALGO)
    parser.add_argument("--exp", type=str, default=DEFAULT_EXP)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dest_root = args.dest_root.expanduser().resolve() if args.dest_root else (_zsceval_root() / "meta-policy")
    results_root = args.results_root.expanduser().resolve() if args.results_root else Path(get_base_run_dir())
    export_s1(
        layout=args.layout,
        src=args.src,
        dest_root=dest_root,
        results_root=results_root,
        algo=args.algo,
        exp=args.exp,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
