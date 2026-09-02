#!/usr/bin/env python
"""
S2 自适应策略训练：用 multi-head meta-policy 作为固定伙伴，训练一个 adaptive agent。

与 HSP S2 类似：每局先采样一个 head，再采样该 head 对应的 w；adaptive agent 的
- Actor: RNN，只观测 grid（env 原始观测）
- Critic: RNN，观测 head_id + w + grid（与 meta 的 human 观测一致）
- 奖励：与 Head 3（Generalist）一致：sparse + reward_shaping_factor * dense（BASE_REW_SHAPING_PARAMS）

训练流程摘要（中文）：
1) 环境：Agent0 使用已训好的 4-head meta-policy（固定），观测为 Dict(grid, w, head_id)；
   Agent1 为待训练的 adaptive，观测为 Box(grid)。每局开始前调用 reset_hsp_dynamic_params，
   在 use_adaptive_s2_multi_head_meta 下会先采样 head_id，再按该 head 的 spec 采样 w，得到 (w,w,0,h,h)。
2) 数据收集：Agent0 用 meta_policy.act(obs0) 得到动作；Agent1 用 policy[1].get_actions(share_obs=..., obs=grid)。
   - 当 head_id==3：Agent0 不采用 meta 的 head3，而是用 head3_partner_actor（adaptive actor 的拷贝）每步前向采样；
     再以 head3_partner_epsilon 概率将动作替换为合法随机动作（E3T 式：先策略后 ε 扰动，而非整步丢弃网络）。
     每轮 PPO 更新后对 head3_partner_actor 做软同步：θ←(1-α)θ+α·θ_adaptive（head3_partner_soft_update_alpha，对齐 E3T 的 update_from_source）。
   - 其他 head：Agent0 仍用 meta 对应 head。
   - use_centralized_V=False：agent1 的 share_obs = agent0 的 Dict(grid,w,head_id)，Critic 看对方视角。
   - use_centralized_V=True：agent1 的 share_obs = Dict(concat_grid=agent0+agent1 grid 40ch, w, head_id)，与 HSP S2 一致；Actor 仍为自身 grid。
3) 奖励：环境中对 Agent1 使用与 Head3 相同的奖励（sparse + reward_shaping_factor * dense），
   由 use_adaptive_s2_multi_head_meta 与 use_meta_multi_head_selfplay 下的分支保证。
4) 更新：只对 Agent1 做 PPO 更新（trainer_trainable[0]=False）；Actor 与 Critic 均使用 RNN。
5) 硬拷贝同步：每 adaptive_head3_sync_interval 个 episode 后，将 adaptive actor 的权重拷贝到 meta head3，
   使 meta 的 head3 与 adaptive 保持同步（可调参数，默认 100）。
"""

import os
import copy
import socket
import sys
import re
from pathlib import Path
from pprint import pformat, pprint

import gym
import numpy as np
import setproctitle
import torch
import wandb
import pickle
from loguru import logger

from zsceval.config import get_config
from zsceval.envs.env_wrappers import ShareDummyVecEnv, ShareSubprocDummyBatchVecEnv
from zsceval.envs.overcooked.Overcooked_Env import Overcooked
from zsceval.envs.overcooked_new.Overcooked_Env import Overcooked as Overcooked_new
from zsceval.overcooked_config import get_overcooked_args
from zsceval.utils.train_util import get_base_run_dir, setup_seed
from zsceval.runner.shared.base_runner import make_trainer_policy_cls
from zsceval.algorithms.population.utils import EvalPolicy


def make_train_env(all_args, run_dir):
    """Env: agent0=human_ppo (Dict: grid, w, lambda, head_id), agent1=ppo (Box: grid only)."""
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Overcooked":
                if all_args.overcooked_version == "old":
                    env = Overcooked(all_args, run_dir, featurize_type=("human_ppo", "ppo"))
                else:
                    env = Overcooked_new(all_args, run_dir, featurize_type=("human_ppo", "ppo"))
            else:
                raise NotImplementedError(f"Unsupported env: {all_args.env_name}")
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env

    if all_args.n_rollout_threads == 1:
        return ShareDummyVecEnv([get_env_fn(0)])
    return ShareSubprocDummyBatchVecEnv(
        [get_env_fn(i) for i in range(all_args.n_rollout_threads)],
        all_args.dummy_batch_size,
    )


def make_eval_env(all_args, run_dir):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Overcooked":
                if all_args.overcooked_version == "old":
                    env = Overcooked(all_args, run_dir, featurize_type=("human_ppo", "ppo"), evaluation=True)
                else:
                    env = Overcooked_new(all_args, run_dir, featurize_type=("human_ppo", "ppo"), evaluation=True)
            else:
                raise NotImplementedError(f"Unsupported env: {all_args.env_name}")
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env
        return init_env

    n_eval = getattr(all_args, "n_eval_rollout_threads", 2)
    if n_eval == 1:
        return ShareDummyVecEnv([get_env_fn(0)])
    return ShareSubprocDummyBatchVecEnv(
        [get_env_fn(i) for i in range(n_eval)],
        2,
    )


def parse_args(args, parser):
    parser = get_overcooked_args(parser)
    parser.add_argument("--use_phi", default=False, action="store_true")
    parser.add_argument("--meta_policy_path", type=str, required=True, help="Multi-head meta-policy actor checkpoint (.pt)")
    parser.add_argument("--meta_policy_config_path", type=str, help="Multi-head meta-policy config (.pkl)")
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--adaptive_agent_name", type=str, default="adaptive_multi_head_meta")
    parser.add_argument(
        "--adaptive_head3_sync_interval",
        type=int,
        default=100,
        help="Every N episodes, hard copy adaptive agent actor weights to meta head 3. When head 3 is sampled, partner uses adaptive actor instead of meta head 3.",
    )
    parser.add_argument(
        "--head3_partner_epsilon",
        type=float,
        default=0.5,
        help=(
            "Head3 partner (head3_partner_actor): each step run actor forward, then with this probability replace "
            "the sampled action with a uniform random LEGAL action (E3T-style). 0 disables replacement."
        ),
    )
    parser.add_argument(
        "--head3_partner_soft_update_alpha",
        type=float,
        default=0.1,
        help=(
            "After each train() in train_adaptive_multi_head_meta, soft-update head3_partner_actor toward "
            "adaptive actor: θ_tgt=(1-α)θ_tgt+α·θ_src (same as E3T weights_copy_factor / update_from_source). "
            "0 disables soft update."
        ),
    )
    parser.add_argument(
        "--adaptive_resume_actor_path",
        type=str,
        default=None,
        help="Optional checkpoint path to resume adaptive agent actor (agent1).",
    )
    parser.add_argument(
        "--adaptive_resume_critic_path",
        type=str,
        default=None,
        help="Optional checkpoint path to resume adaptive agent critic (agent1).",
    )
    parser.add_argument(
        "--adaptive_resume_full_state_path",
        type=str,
        default=None,
        help="Optional full training-state checkpoint path for exact stage-2 continuation.",
    )
    parser.add_argument(
        "--adaptive_run_stage",
        type=str,
        choices=["first", "second"],
        default="first",
        help="Run stage for adaptive training: first saves full-state into runX_middle; second resumes and saves into runX.",
    )
    parser.add_argument(
        "--adaptive_run_id",
        type=int,
        default=None,
        help="Optional explicit run id X for runX_middle/runX naming.",
    )
    all_args = parser.parse_args(args)

    from zsceval.overcooked_config import OLD_LAYOUTS
    all_args.old_dynamics = all_args.layout_name in OLD_LAYOUTS

    if not all_args.use_hsp_dynamic:
        logger.warning("Setting use_hsp_dynamic=True for adaptive multi-head meta training")
        all_args.use_hsp_dynamic = True
    if not getattr(all_args, "use_meta_multi_head_selfplay", True):
        all_args.use_meta_multi_head_selfplay = True
    if not getattr(all_args, "use_adaptive_s2_multi_head_meta", True):
        all_args.use_adaptive_s2_multi_head_meta = True

    return all_args


def load_multi_head_meta_policy(all_args, device):
    """Load multi-head meta-policy for agent 0 (eval only)."""
    meta_policy_path = Path(all_args.meta_policy_path)
    if not meta_policy_path.exists():
        raise FileNotFoundError(f"Meta-policy not found: {meta_policy_path}")

    config_path = getattr(all_args, "meta_policy_config_path", None) or str(meta_policy_path.parent / "policy_config.pkl")
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Meta-policy config not found: {config_path}")

    logger.info(f"Loading multi-head meta-policy from {meta_policy_path}, config {config_path}")
    with open(config_path, "rb") as f:
        policy_config = pickle.load(f)
    if isinstance(policy_config, tuple):
        policy_config = list(policy_config)
    policy_args = policy_config[0]
    obs_space = policy_config[1]
    share_obs_space = policy_config[2]
    act_space = policy_config[3]

    _, policy_cls = make_trainer_policy_cls(
        policy_args.algorithm_name,
        use_single_network=policy_args.use_single_network,
    )
    policy = policy_cls(policy_args, obs_space, share_obs_space, act_space, device=torch.device("cpu"))
    policy.to(torch.device("cpu"))

    ckpt = torch.load(str(meta_policy_path), map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        policy.actor.load_state_dict(ckpt["model"])
    elif isinstance(ckpt, dict) and "actor" in ckpt:
        policy.actor.load_state_dict(ckpt["actor"])
    else:
        policy.actor.load_state_dict(ckpt)
    logger.info("Multi-head meta-policy loaded")
    return EvalPolicy(policy_args, policy), policy_args


def _load_state_dict_from_ckpt(ckpt):
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            return ckpt["model"]
        if "actor" in ckpt:
            return ckpt["actor"]
        if "critic" in ckpt:
            return ckpt["critic"]
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
    return ckpt


def _infer_run_id_from_path(path_str):
    if not path_str:
        return None
    m = re.search(r"run(\d+)", str(path_str))
    return int(m.group(1)) if m else None


def _get_next_run_id(root_dir: Path) -> int:
    ids = []
    for entry in root_dir.iterdir():
        if not entry.is_dir():
            continue
        m = re.match(r"run(\d+)(?:_middle)?$", entry.name)
        if m:
            ids.append(int(m.group(1)))
    return max(ids) + 1 if ids else 1


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    if all_args.cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    base_run_dir = Path(get_base_run_dir())
    run_dir = base_run_dir / all_args.env_name / all_args.layout_name / all_args.algorithm_name / all_args.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    all_args.run_dir = run_dir

    run_id = all_args.adaptive_run_id
    if run_id is None and all_args.adaptive_run_stage == "second":
        run_id = _infer_run_id_from_path(all_args.adaptive_resume_full_state_path)
    if run_id is None:
        run_id = _get_next_run_id(run_dir)
    phase_dir_name = f"run{run_id}_middle" if all_args.adaptive_run_stage == "first" else f"run{run_id}"
    run_dir = run_dir / phase_dir_name
    run_dir.mkdir(parents=True, exist_ok=True)
    all_args.adaptive_run_id = run_id
    all_args.run_dir = run_dir

    if all_args.use_wandb:
        project = all_args.env_name + "-new" if getattr(all_args, "overcooked_version", "") == "new" else all_args.env_name
        wandb.init(
            config=all_args,
            project=project,
            entity=getattr(all_args, "wandb_name", None),
            name=f"{all_args.algorithm_name}_{all_args.experiment_name}_seed{all_args.seed}",
            group=all_args.layout_name,
            dir=str(run_dir),
            reinit=True,
        )

    setproctitle.setproctitle(
        f"{all_args.algorithm_name}-{all_args.env_name}_{all_args.layout_name}_{all_args.experiment_name}@{getattr(all_args, 'user_name', '')}"
    )
    setup_seed(all_args.seed)

    envs = make_train_env(all_args, run_dir)
    eval_envs = make_eval_env(all_args, run_dir) if getattr(all_args, "use_eval", False) else None
    num_agents = all_args.num_agents

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir,
    }
    from zsceval.runner.separated.overcooked_runner import OvercookedRunner
    runner = OvercookedRunner(config)

    # Load multi-head meta-policy for agent 0 (store EvalPolicy so runner gets default_hidden_state and .policy)
    meta_eval, meta_args = load_multi_head_meta_policy(all_args, device)
    meta_eval.policy.prep_rollout()
    runner.meta_policy = meta_eval
    runner.meta_policy_args = meta_args
    runner.partner_policy = None

    # Reconfigure agent 1: Actor = own obs (grid only). Critic = share_obs:
    #   - use_centralized_V=False: Dict(agent0's grid, w, head_id) 即 agent0 视角
    #   - use_centralized_V=True:  Dict(concat_grid=agent0+agent1 grid (n_env,8,5,40), w, head_id)，与 HSP S2 adaptive 一致
    agent0_obs_space = runner.envs.observation_space[0]
    agent1_obs_space = runner.envs.observation_space[1]
    if getattr(all_args, "adaptive_obs_identity_plane", False):
        if not isinstance(agent1_obs_space, gym.spaces.Box):
            raise TypeError(
                "adaptive_obs_identity_plane requires agent1 obs space to be gym.spaces.Box, "
                f"got {type(agent1_obs_space)}"
            )
        base_shape = agent1_obs_space.shape
        if base_shape is None or len(base_shape) < 1:
            raise ValueError(f"Invalid agent1 obs shape for identity plane: {base_shape}")
        id_shape = (*base_shape[:-1], base_shape[-1] + 1)
        low = np.full(id_shape, -np.inf, dtype=np.float32)
        high = np.full(id_shape, np.inf, dtype=np.float32)
        agent1_obs_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        logger.info(f"Adaptive obs identity plane enabled: agent1 obs shape {base_shape} -> {id_shape}")
    if getattr(all_args, "use_centralized_V", True):
        # Critic share_obs: concat grid. Agent0-side concat stays 2*C; agent1 uses (grid1+identity|grid0)=2*C+1 when identity plane on.
        grid_space = agent0_obs_space.spaces["grid"]
        c = int(grid_space.shape[-1])
        concat_c_agent1 = c * 2 + (1 if getattr(all_args, "adaptive_obs_identity_plane", False) else 0)
        concat_grid_shape = (*grid_space.shape[:-1], concat_c_agent1)
        high = np.ones(concat_grid_shape, dtype=np.float32) * float("inf")
        low = np.zeros(concat_grid_shape, dtype=np.float32)
        concat_grid_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        agent1_share_obs_space = gym.spaces.Dict({
            "grid": concat_grid_space,
            "w": agent0_obs_space.spaces["w"],
            "head_id": agent0_obs_space.spaces["head_id"],
        })
        runner.use_adaptive_centralized_share_obs = True
    else:
        agent1_share_obs_space = gym.spaces.Dict({
            k: v for k, v in agent0_obs_space.spaces.items()
        })
        runner.use_adaptive_centralized_share_obs = False
    agent1_args = copy.deepcopy(all_args)
    agent1_args.use_recurrent_policy = True
    agent1_args.use_recurrent_critic = True
    # Agent1 uses script config. When head 3: agent0 = agent1 (self-play with copied version), no meta head 3.

    from zsceval.algorithms.r_mappo.r_mappo import R_MAPPOPolicy as Policy
    from zsceval.algorithms.r_mappo.r_mappo import R_MAPPO as TrainAlgo
    from zsceval.utils.separated_buffer import SeparatedReplayBuffer

    runner.policy[1] = Policy(
        agent1_args,
        agent1_obs_space,
        agent1_share_obs_space,
        runner.envs.action_space[1],
        device=device,
    )
    runner.trainer[1] = TrainAlgo(agent1_args, runner.policy[1], device=device)
    runner.buffer[1] = SeparatedReplayBuffer(
        agent1_args,
        agent1_obs_space,
        agent1_share_obs_space,
        runner.envs.action_space[1],
    )
    # Optional resume for adaptive agent (agent1): load after reconfiguring policy/trainer/buffer.
    if all_args.adaptive_resume_actor_path is not None:
        actor_path = Path(all_args.adaptive_resume_actor_path)
        if not actor_path.exists():
            raise FileNotFoundError(f"Adaptive resume actor checkpoint not found: {actor_path}")
        actor_ckpt = torch.load(str(actor_path), map_location=device)
        runner.policy[1].actor.load_state_dict(_load_state_dict_from_ckpt(actor_ckpt))
        logger.info(f"Loaded adaptive actor checkpoint: {actor_path}")
    if all_args.adaptive_resume_critic_path is not None:
        critic_path = Path(all_args.adaptive_resume_critic_path)
        if not critic_path.exists():
            raise FileNotFoundError(f"Adaptive resume critic checkpoint not found: {critic_path}")
        critic_ckpt = torch.load(str(critic_path), map_location=device)
        runner.policy[1].critic.load_state_dict(_load_state_dict_from_ckpt(critic_ckpt))
        logger.info(f"Loaded adaptive critic checkpoint: {critic_path}")
    # Agent0 head3 partner = hard copy of agent1 actor. Redo hard copy every adaptive_head3_sync_interval episodes.
    runner.head3_partner_actor = copy.deepcopy(runner.policy[1].actor)
    runner.head3_partner_actor.to(device)
    runner.head3_partner_actor.eval()
    if all_args.adaptive_resume_full_state_path is not None:
        full_state_path = Path(all_args.adaptive_resume_full_state_path)
        if not full_state_path.exists():
            raise FileNotFoundError(f"Adaptive resume full-state checkpoint not found: {full_state_path}")
        runner.load_adaptive_full_state(str(full_state_path))
        logger.info(f"Loaded adaptive full training state: {full_state_path}")

    if hasattr(runner, "trainer_trainable"):
        runner.trainer_trainable[0] = False
        runner.trainer_trainable[1] = True
    else:
        runner.trainer_trainable = [False, True]

    if getattr(all_args, "use_centralized_V", True):
        _cg = agent1_share_obs_space.spaces["grid"].shape[-1]
        logger.info(
            f"Agent 1: Actor own obs (grid); Critic share_obs = Dict(concat_grid {_cg}ch, w, head_id)"
        )
    else:
        logger.info("Agent 1: Actor RNN + Box(grid), Critic RNN + Dict(agent0 grid, w, head_id); both RNN")
    logger.info("Starting train_adaptive_multi_head_meta")
    runner.train_adaptive_multi_head_meta()

    envs.close()
    if eval_envs is not None and eval_envs is not envs:
        eval_envs.close()
    if getattr(all_args, "use_wandb", False):
        wandb.finish(quiet=True)
    else:
        runner.writter.export_scalars_to_json(str(runner.log_dir + "/summary.json"))
        runner.writter.close()


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    main(sys.argv[1:])
