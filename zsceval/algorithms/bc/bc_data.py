"""Rollout collection and BC datasets using ZSC-Eval Overcooked environments."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from zsceval.algorithms.population.utils import EvalPolicy
from zsceval.envs.env_wrappers import ShareDummyVecEnv, ShareSubprocDummyBatchVecEnv


def unwrap_overcooked_env(vec_env, env_idx: int = 0):
    """Return the underlying Overcooked gym env for featurization."""
    if hasattr(vec_env, "envs"):
        return vec_env.envs[env_idx]
    raise TypeError(f"Unsupported vec env type: {type(vec_env)}")


def bc_features_for_state(env, state) -> Tuple[np.ndarray, np.ndarray]:
    """Player-0 and player-1 BC feature vectors (matches mdp.featurize_state + mlp)."""
    return env.base_mdp.featurize_state(state, env.mlp)


class BCRolloutBuffer:
    def __init__(self):
        self.obs: List[np.ndarray] = []
        self.actions: List[int] = []

    def add(self, obs: np.ndarray, action: int) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(int(action))

    def extend_agent(
        self,
        feat_p0: np.ndarray,
        feat_p1: np.ndarray,
        act0: int,
        act1: int,
        agents: Sequence[int],
    ) -> None:
        if 0 in agents:
            self.add(feat_p0, act0)
        if 1 in agents:
            self.add(feat_p1, act1)

    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.obs:
            raise ValueError("No BC samples collected")
        return np.stack(self.obs, axis=0), np.asarray(self.actions, dtype=np.int64)

    def save_npz(self, path: str) -> None:
        obs, acts = self.to_arrays()
        np.savez_compressed(path, obs=obs, acts=acts)

    @staticmethod
    def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray]:
        data = np.load(path)
        return np.asarray(data["obs"], dtype=np.float32), np.asarray(data["acts"], dtype=np.int64)


def load_expert_eval_policy(
    policy_path: str,
    config_path: str,
    device: torch.device,
    envs=None,
) -> EvalPolicy:
    import os
    import pickle

    from zsceval.runner.separated.base_runner import make_trainer_policy_cls

    with open(config_path, "rb") as f:
        policy_config = pickle.load(f)
    policy_args, obs_space_saved, share_obs_space_saved, act_space = policy_config

    if envs is not None:
        agent_obs_space = envs.observation_space[0]
        share_obs_space = (
            envs.share_observation_space[0]
            if getattr(policy_args, "use_centralized_V", False)
            else agent_obs_space
        )
    else:
        agent_obs_space = obs_space_saved
        share_obs_space = share_obs_space_saved

    _, policy_cls = make_trainer_policy_cls(
        policy_args.algorithm_name,
        use_single_network=policy_args.use_single_network,
    )
    policy = policy_cls(policy_args, agent_obs_space, share_obs_space, act_space, device=device)
    path = os.path.abspath(policy_path)
    policy.load_checkpoint({"actor": path})
    policy.eval()
    return EvalPolicy(policy_args, policy)


def _obs_for_agent(obs, env_idx: int, agent_id: int):
    """obs[env_idx] is (ob_agent0, ob_agent1) from Overcooked."""
    agent_ob = obs[env_idx][agent_id]
    if isinstance(agent_ob, dict):
        return {k: np.asarray(v, dtype=np.float32) for k, v in agent_ob.items()}
    return np.asarray(agent_ob, dtype=np.float32)


def _set_record_bc_features(envs, enabled: bool) -> None:
    if hasattr(envs, "envs"):
        for env in envs.envs:
            env.all_args.record_bc_features = enabled
    elif hasattr(envs, "set_env_attr"):
        envs.set_env_attr("all_args.record_bc_features", enabled)


def collect_bc_rollouts(
    envs: Union[ShareDummyVecEnv, ShareSubprocDummyBatchVecEnv],
    expert0: EvalPolicy,
    expert1: Optional[EvalPolicy],
    *,
    num_episodes: int,
    imitate_agents: Sequence[int] = (0, 1),
    featurize_types: Optional[Tuple[str, str]] = None,
    reset_hsp_each_episode: bool = False,
) -> BCRolloutBuffer:
    """
    Roll out expert policies and record (bc_obs, action) at the state *before* each step.
    """
    n_envs = envs.num_envs
    expert1 = expert1 or expert0
    buffer = BCRolloutBuffer()

    if featurize_types is not None:
        envs.reset_featurize_type([featurize_types] * n_envs)

    _set_record_bc_features(envs, True)

    episodes_done = 0
    while episodes_done < num_episodes:
        if reset_hsp_each_episode and hasattr(envs, "reset_hsp_dynamic_params"):
            envs.reset_hsp_dynamic_params(num_groups=1, training_progress=0.0)

        obs, share_obs, avail = envs.reset()
        expert0.reset(n_envs, 2)
        expert1.reset(n_envs, 2)
        for e in range(n_envs):
            expert0.register_control_agent(e, 0)
            expert1.register_control_agent(e, 1)

        dones = [False] * n_envs

        while not all(dones):
            step_actions = []
            for e in range(n_envs):
                if dones[e]:
                    step_actions.append([[0], [0]])
                    continue

                masks = np.ones((1, 1), dtype=np.float32)
                ob0 = _obs_for_agent(obs, e, 0)
                ob1 = _obs_for_agent(obs, e, 1)
                if isinstance(ob0, dict):
                    ob0 = {k: v.reshape(1, *v.shape) for k, v in ob0.items()}
                    ob1 = {k: v.reshape(1, *v.shape) for k, v in ob1.items()}
                else:
                    ob0 = ob0.reshape(1, *ob0.shape)
                    ob1 = ob1.reshape(1, *ob1.shape)
                a0 = int(expert0.step(ob0, [(e, 0)], masks=masks)[0][0])
                a1 = int(expert1.step(ob1, [(e, 1)], masks=masks)[0][0])
                step_actions.append([[a0], [a1]])

            obs, share_obs, rews, dones, infos, avail = envs.step(step_actions)
            for e in range(n_envs):
                info = infos[e]
                if "bc_features" in info:
                    f0, f1 = info["bc_features"]
                    a0, a1 = info["bc_actions"]
                    buffer.extend_agent(f0, f1, int(a0), int(a1), imitate_agents)

        episodes_done += n_envs

    return buffer


def make_dataloader(
    obs: np.ndarray,
    acts: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(obs),
        torch.from_numpy(acts),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
