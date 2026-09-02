#!/bin/bash
# Multi-head meta-policy self-play training.
# Both agents share one policy with 4 heads (Chopper, Server, Plater, Generalist);
# each episode samples (head_agent0, head_agent1) and per-head w0; lambda=0.
# Usage: bash train_multi_head_meta.sh <layout>
# Example: bash train_multi_head_meta.sh random1

env="Overcooked"
layout=${1:-random1}

entropy_coefs="0.2 0.05 0.001"
entropy_coef_horizons="0 6e6 1e8"
if [[ "${layout}" == "small_corridor" ]]; then
    entropy_coefs="0.2 0.05 0.001"
    entropy_coef_horizons="0 8e6 1e8"
fi

reward_shaping_horizon="1e8"
num_env_steps="1e8"

num_agents=2
algo="mappo"
stage="S1"
exp="meta-multi-head-${stage}"

if [[ "${layout}" == "random0" || "${layout}" == "random0_medium" || "${layout}" == "random1" || "${layout}" == "random3" || "${layout}" == "small_corridor" || "${layout}" == "unident_s" ]]; then
    version="old"
    w1="0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"
    if [[ "${layout}" == "random0" ]]; then
        w0='"0,0,0,0,[0:10],0,[0:10],[-20:0],3,5,3,0,[-0.1:0:0.1],0,0,0,0,[0.1:1]"'
        w0_max="0,0,0,0,10,0,10,10,3,5,3,0,0.1,0,0,0,0,1"
        w0_min="0,0,0,0,-20,0,-20,-20,3,5,3,0,-0.1,0,0,0,0,0.1"
        seed=1
    elif [[ "${layout}" == "random0_medium" ]]; then
        w0='"0,0,0,[-20:0],[-20:0:10],0,[0:10],[-20:0],3,5,3,0,[-0.1:0:0.1],0,0,0,0,[0.1:1]"'
        w0_max="0,0,0,0,10,0,10,0,3,5,3,60,0.1,0,0,0,0,1"
        w0_min="0,0,0,0,-20,0,-20,0,3,5,3,-20,-0.1,0,0,0,0,0.1"
        seed=1
    elif [[ "${layout}" == "small_corridor" ]]; then
        w0='"0,0,0,0,[-20:0:5],0,[-20:0:5],0,3,5,3,[-20:0:60],[-0.1:0:0.1],0,0,0,0,[0.1:1]"'
        w0_max="0,0,0,0,5,0,5,0,3,5,3,60,0.1,0,0,0,0,1"
        w0_min="0,0,0,0,-20,0,-20,0,3,5,3,-20,-0.1,0,0,0,0,0.1"
        seed=1
    else
        w0='"0,0,0,0,[-20:0:10],0,[-20:0:10],0,3,5,3,[-20:0:60],[-0.1:0:0.1],0,0,0,0,[0.1:1]"'
        w0_max="0,0,0,0,10,0,10,0,3,5,3,60,0.1,0,0,0,0,1"
        w0_min="0,0,0,0,-20,0,-20,0,3,5,3,-20,-0.1,0,0,0,0,0.1"
        seed=42
    fi
else
    version="new"
    w1="0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"
    w0='"0,0,0,0,0,0,0,0,0,0,0,3,5,3,0,0,0,0,[-20:0],[-20:0],0,0,[-5:0:20],[-15:0:10],0,[-0.1:0:0.1],0,0,0,1"'
    w0_max=""
    w0_min=""
    seed=1
fi

echo "Multi-head meta-policy self-play: layout=${layout}, version=${version}, exp=${exp}, seed=${seed}"

python -i train/train_bias_dynamic_agent.py --env_name ${env} --algorithm_name ${algo} --experiment_name "${exp}" --layout_name ${layout} --num_agents ${num_agents} \
  --seed ${seed} --n_training_threads 1 --n_rollout_threads 100 --dummy_batch_size 5 --num_mini_batch 4 --num_initial_state 20 --episode_length 400 --num_env_steps ${num_env_steps} --reward_shaping_horizon ${reward_shaping_horizon} \
  --overcooked_version ${version} \
  --ppo_epoch 15 --entropy_coefs ${entropy_coefs} --entropy_coef_horizons ${entropy_coef_horizons} \
  --use_hsp_dynamic --w0 ${w0} --w1 ${w1} --w0_max ${w0_max} --w0_min ${w0_min} \
  --use_meta_multi_head_selfplay --use_meta_policy_multi_head \
  --share_policy \
  --diversity_coef 0.1 --cnn_layers_params "32,3,1,1 64,3,1,1 32,3,1,1" --hidden_size 128 --mlp_hidden_size 256 --layer_N 2 --layer_after_N 2 --use_recurrent_policy \
  --use_proper_time_limits \
  --save_interval 100 --log_interval 10 --use_eval --eval_interval 20 --n_eval_rollout_threads 20 --use_centralized_V --use_linear_lr_decay \
  --wandb_name "shufanwang"
