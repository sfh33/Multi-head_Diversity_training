#!/bin/bash
# Usage: bash train_adaptive_multi_head_meta.sh <layout> [meta_actor.pt] [meta_config.pkl]
# Example: bash train_adaptive_multi_head_meta.sh random3
#
# Ablation (ZSC): use only head 3 as partner (adaptive vs copy of itself) vs all heads (0,1,2,3).
#   Baseline (head3 only): ADAPTIVE_PARTNER_HEAD3_ONLY=1 bash train_adaptive_multi_head_meta.sh random3
#   Full (all heads): default, or do not set ADAPTIVE_PARTNER_HEAD3_ONLY.

set -e
env="Overcooked"
layout=${1:-random3}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shell is in scripts/overcooked/shell; go to scripts/overcooked so train/ points to scripts/overcooked/train/
OVERCOOKED_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${OVERCOOKED_DIR}"

# Multi-head meta  checkpoint
META_ACTOR=${2:-${HOME}/ZSC/results/Overcooked/${layout}/mappo/meta-multi-head-S1/wandb/latest-run/files/actor_agent0_periodic_100000000.pt}
META_CONFIG="${3:-~/ZSC/results/Overcooked/${layout}/mappo/meta-multi-head-S1/wandb/latest-run/files/policy_config.pkl}"

if [[ ! -f "${META_ACTOR}" ]]; then
    echo "Meta actor not found: ${META_ACTOR}"
    echo "Usage: $0 <layout> [path_to_actor.pt] [path_to_policy_config.pkl]"
    exit 1
fi
if [[ ! -f "${META_CONFIG}" ]]; then
    META_CONFIG="$(dirname "${META_ACTOR}")/policy_config.pkl"
fi


# Old-layout initialization values. Multi-head envs select actual head weights,
# Generalist w1 and observation bounds by layout in utils/meta_head_sampling.py.
if [[ "${layout}" == "random0" || "${layout}" == "random0_medium" || "${layout}" == "random1" || "${layout}" == "random3" || "${layout}" == "small_corridor" || "${layout}" == "unident_s" ]]; then
    version="old"
    w1="0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"
    w0='"0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"'
    w0_max="0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"
    w0_min="0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"
else
    echo "Unsupported layout for old version: ${layout}"
    exit 1
fi


# Training config (same as train_meta_stage_2 / train_hsp_stage_2)
entropy_coefs="0.2 0.05 0.01"
entropy_coef_horizons="0 2.5e7 5e7"
if [[ "${layout}" == "small_corridor" ]]; then
    entropy_coefs="0.2 0.05 0.01"
    entropy_coef_horizons="0 4e7 5e7"
fi
reward_shaping_horizon="1e8"
num_env_steps="1e8"

num_agents=2
algo="rmappo"
exp="adaptive-multi-head-meta-S2"
stage="S2"
seed_begin=${seed_begin:-4}
seed_max=${seed_max:-5}
n_training_threads=100
num_initial_state=20
# Optional: non-uniform head sampling weights for heads [0,1,2,3].
# Leave empty for uniform sampling; example: "0.1,0.2,0.3,0.4"
adaptive_head_weights="0.0,0.0, 0.0, 1.0"
# Default: enable random role swap per episode (agent0/agent1).
# Set ADAPTIVE_RANDOM_INDEX=0 to disable.
if [[ "${ADAPTIVE_RANDOM_INDEX:-1}" == "1" ]]; then
    random_index_arg="--random_index"
else
    random_index_arg=""
fi
# NOTE: ${VAR:+flag} is true whenever VAR is non-empty — ADAPTIVE_OBS_IDENTITY_PLANE=0 would still add the flag.
# Only enable identity plane when explicitly 1 / true / yes.
if [[ "${ADAPTIVE_OBS_IDENTITY_PLANE:-0}" == "1" || "${ADAPTIVE_OBS_IDENTITY_PLANE:-0}" == "true" || "${ADAPTIVE_OBS_IDENTITY_PLANE:-0}" == "yes" ]]; then
    adaptive_identity_arg="--adaptive_obs_identity_plane"
else
    adaptive_identity_arg=""
fi
# Head3 self-play partner: E3T-style ε after policy forward + soft sync toward adaptive each PPO update.
# Override: HEAD3_PARTNER_EPSILON=0.3 HEAD3_SOFT_ALPHA=0.05 bash ...
if [[ "${layout}" == "random0" ]]; then
    head3_default_epsilon=0.2
    head3_default_soft_alpha=0.05
else
    head3_default_epsilon=0.5
    head3_default_soft_alpha=0.1
fi
HEAD3_PARTNER_EPSILON="${HEAD3_PARTNER_EPSILON:-${head3_default_epsilon}}"
HEAD3_SOFT_ALPHA="${HEAD3_SOFT_ALPHA:-${head3_default_soft_alpha}}"
head3_partner_args="--head3_partner_epsilon ${HEAD3_PARTNER_EPSILON} --head3_partner_soft_update_alpha ${HEAD3_SOFT_ALPHA}"
# Optional non-uniform head sampling weights from script config (or env override).
if [[ -n "${adaptive_head_weights}" ]]; then
    # Remove whitespace so "0.1, 0.2, 0.3, 0.4" becomes "0.1,0.2,0.3,0.4"
    adaptive_head_weights="$(echo "${adaptive_head_weights}" | tr -d '[:space:]')"
    adaptive_head_weights_arg="--adaptive_head_weights ${adaptive_head_weights}"
else
    adaptive_head_weights_arg=""
fi

ulimit -n 65536 || true



echo "env is ${env}, layout is ${layout}, algo is ${algo}, exp is ${exp}, meta_actor is ${META_ACTOR}, seed from ${seed_begin} to ${seed_max}, stage is ${stage}"
for seed in $(seq ${seed_begin} ${seed_max}); do
    python  train/train_adaptive_multi_head_meta.py --env_name ${env} --algorithm_name ${algo} --experiment_name "${exp}" --layout_name ${layout} --num_agents ${num_agents} \
    --seed ${seed} --n_training_threads 1 --num_mini_batch 1 --episode_length 400 --num_env_steps ${num_env_steps} --reward_shaping_horizon ${reward_shaping_horizon} \
    --overcooked_version ${version} \
    --n_rollout_threads ${n_training_threads} --dummy_batch_size 1 \
    --ppo_epoch 10 --entropy_coefs ${entropy_coefs} --entropy_coef_horizons ${entropy_coef_horizons} \
    --w0 ${w0} --w1 ${w1} --w0_max ${w0_max} --w0_min ${w0_min} \
    --stage 2 \
    --num_initial_state ${num_initial_state} \
    --use_meta_multi_head_selfplay --use_adaptive_s2_multi_head_meta \
    --meta_policy_path "${META_ACTOR}" --meta_policy_config_path "${META_CONFIG}" \
    --use_hsp_dynamic \
    ${random_index_arg} \
    --cnn_layers_params "32,3,1,1 64,3,1,1 32,3,1,1" \
    --save_interval 500 --log_interval 1 --use_eval --eval_interval 20 --n_eval_rollout_threads 20 --eval_episodes 5 \
    --adaptive_head3_sync_interval 50 \
    ${adaptive_head_weights_arg} \
    ${adaptive_identity_arg} \
    ${head3_partner_args} \
    --use_proper_time_limits \
    --wandb_name "${WANDB_ENTITY:-}" 
done
