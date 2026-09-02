#!/bin/bash
# Copy S1 meta actor + policy_config.pkl into zsceval/meta-policy/{layout}/
# Usage:
#   bash export_s1_meta_policy.sh <layout>
#   bash export_s1_meta_policy.sh random3
#   bash export_s1_meta_policy.sh random3 /path/to/wandb/latest-run/files
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERCOOKED_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${OVERCOOKED_DIR}"
layout="${1:?layout e.g. random3}"
src="${2:-}"
if [[ -n "${src}" ]]; then
  python train/export_s1_meta_policy.py "${layout}" --src "${src}"
else
  python train/export_s1_meta_policy.py "${layout}"
fi
