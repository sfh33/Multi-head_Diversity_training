import os
import pickle
import warnings
from typing import Dict, List, Optional, Tuple

import gym
import numpy as np
import torch
import yaml

from zsceval.algorithms.population.bc_eval_policy import BCEvalPolicy
from zsceval.algorithms.population.utils import EvalPolicy
from zsceval.runner.shared.base_runner import make_trainer_policy_cls

POLICY_POOL_PATH = os.environ["POLICY_POOL"]
ACTOR_POOL_PATH = os.environ.get("EVOLVE_ACTOR_POOL")


def add_path_prefix(pre, x):
    if isinstance(x, dict):
        return {k: add_path_prefix(pre, v) for k, v in x.items()}
    elif isinstance(x, str):
        return os.path.join(pre, x)
    else:
        raise RuntimeError(f"Add path prefix doesn't support type {type(x)}")


def _first_conv_in_channels_from_actor_state_dict(state_dict) -> Optional[int]:
    if not isinstance(state_dict, dict):
        return None
    for key in ("base.cnn.0.weight", "model.cnn.0.weight"):
        w = state_dict.get(key)
        if isinstance(w, torch.Tensor) and w.dim() == 4:
            return int(w.shape[1])
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.dim() == 4 and "cnn" in k and "weight" in k:
            return int(v.shape[1])
    return None


def _expand_box_obs_last_dim_to_match_ckpt(box_space: gym.spaces.Box, target_c: int) -> gym.spaces.Box:
    """Widen last dim (e.g. +1 identity plane) while copying old bounds; new slice [0,1]."""
    sh = tuple(box_space.shape)
    if len(sh) < 1:
        return box_space
    old_c = int(sh[-1])
    if target_c <= old_c:
        return box_space
    new_sh = list(sh)
    new_sh[-1] = target_c
    low = np.zeros(new_sh, dtype=np.float32)
    high = np.full(new_sh, np.inf, dtype=np.float32)
    low[..., :old_c] = np.asarray(box_space.low, dtype=np.float32)
    high[..., :old_c] = np.asarray(box_space.high, dtype=np.float32)
    low[..., old_c:target_c] = 0.0
    high[..., old_c:target_c] = 1.0
    return gym.spaces.Box(low=low, high=high, dtype=np.float32)


def _align_policy_config_obs_to_actor_ckpt(policy_config: list, actor_path: str) -> bool:
    """
    policy_config: [args, obs_space, share_obs_space, act_space]
    If policy_config.pkl was saved with C grid channels but actor.pt was trained with C+1
    (e.g. runner-side adaptive_obs_identity_plane), expand Box obs (and matching Box share_obs)
    so load_state_dict succeeds.
    Returns True if obs_space was expanded.
    """
    if not actor_path or not os.path.isfile(actor_path):
        return False
    try:
        sd = torch.load(actor_path, map_location="cpu")
        ckpt_c = _first_conv_in_channels_from_actor_state_dict(sd)
        if ckpt_c is None:
            return False
        obs_sp = policy_config[1]
        if not isinstance(obs_sp, gym.spaces.Box):
            return False
        cur_c = int(obs_sp.shape[-1])
        if ckpt_c == cur_c:
            return False
        if ckpt_c != cur_c + 1:
            return False
        policy_config[1] = _expand_box_obs_last_dim_to_match_ckpt(obs_sp, ckpt_c)
        share_sp = policy_config[2]
        if isinstance(share_sp, gym.spaces.Box) and len(share_sp.shape) and int(share_sp.shape[-1]) == cur_c:
            policy_config[2] = _expand_box_obs_last_dim_to_match_ckpt(share_sp, ckpt_c)
        return True
    except Exception:
        return False


class PolicyPool:
    def __init__(self, args, obs_space, share_obs_space, act_space, device=torch.device("cpu")):
        self.args = args
        self.device = device
        self.policy_pool = dict()
        self.policy_config = dict()
        self.policy_train = dict()
        self.policy_info = dict()
        self.map_ea2p = dict()

    @staticmethod
    def normal_init(device=torch.device("cpu")):
        return PolicyPool(None, None, None, None, device=device)

    def register_policy(self, policy_name, policy, policy_config, policy_train, policy_info):
        # MARK: the identifier of a policy is its name
        if policy_name in self.policy_pool.keys():
            raise RuntimeError(f"Policy name {policy_name} already in policy pool.")
        self.policy_pool[policy_name] = policy
        self.policy_config[policy_name] = policy_config  # args, obs_space, share_obs_space, act_space
        self.policy_train[policy_name] = policy_train
        self.policy_info[policy_name] = policy_info

    def update_policy(self, policy_name, policy_train, **policy_config_kwargs):
        if policy_name not in self.policy_pool.keys():
            raise RuntimeError(f"Policy name {policy_name} not in policy pool.")
        self.policy_train[policy_name] = policy_train
        old_config = {}
        for k, v in policy_config_kwargs.items():
            assert k in self.policy_info[policy_name][1], (
                k,
                self.policy_info[policy_name][1],
            )
            old_config[k] = self.policy_info[policy_name][1][k]
            self.policy_info[policy_name][1][k] = v
        if "model_path" in old_config and old_config["model_path"] != self.policy_info[policy_name][1]["model_path"]:
            policy = self.policy_pool[policy_name]
            if isinstance(policy, EvalPolicy):
                policy = policy.policy
            if self.args.algorithm_type == "co-play":
                path_prefix = POLICY_POOL_PATH
            else:
                path_prefix = ACTOR_POOL_PATH
            policy.load_checkpoint(add_path_prefix(path_prefix, self.policy_info[policy_name][1]["model_path"]))

    def all_policies(self) -> List:
        return [
            (
                policy_name,
                self.policy_pool[policy_name],
                self.policy_config[policy_name],
                self.policy_train[policy_name],
            )
            for policy_name in self.policy_pool.keys()
        ]

    def set_map_ea2p(self, map_ea2p: Dict[Tuple[int, int], str], load_unused_to_cpu=False):
        self.map_ea2p = map_ea2p
        active_policies = np.unique(list(map_ea2p.values()))
        for policy_name in self.policy_pool.keys():
            if load_unused_to_cpu:
                if policy_name in active_policies:
                    self.policy_pool[policy_name].to(self.device)
                else:
                    self.policy_pool[policy_name].to(torch.device("cpu"))
            else:
                self.policy_pool[policy_name].to(self.device)

    def trans_to_eval(self):
        for policy_name in self.policy_pool.keys():
            if not isinstance(self.policy_pool[policy_name], EvalPolicy):
                self.policy_pool[policy_name] = EvalPolicy(
                    self.policy_config[policy_name][0], self.policy_pool[policy_name]
                )

    def load_population(self, population_yaml_path, evaluation=False, override_policy_config={}) -> Dict[str, str]:
        # load population
        # warnings.warn(
        #     "Policy pool currently loads all checkpoints into gpu, consider load into cpu latter..."
        # )
        population_config = yaml.load(open(population_yaml_path), yaml.Loader)
        if population_config is None:
            return dict()
        featurize_type = dict()
        num = len(population_config)
        self.num_policies = num
        for i, policy_name in enumerate(population_config):
            try:
                population_config[policy_name]["id"] = (i + 1) / num
                entry = population_config[policy_name]
                if entry.get("policy_type") == "bc":
                    from zsceval.scripts.overcooked.eval.bc_model_loader import load_bc_model

                    bc_dir = os.path.expanduser(entry["bc_model_dir"])
                    if not os.path.isdir(bc_dir):
                        raise FileNotFoundError(f"BC checkpoint dir not found: {bc_dir}")
                    stochastic = bool(entry.get("bc_stochastic", False))
                    if self.args is not None and getattr(self.args, "eval_stochastic", False):
                        stochastic = True
                    no_waits = bool(entry.get("bc_no_waits", getattr(self.args, "bc_no_waits", False)))
                    stuck_time = int(entry.get("bc_stuck_time", getattr(self.args, "bc_stuck_time", 3)))
                    bc_model, _ = load_bc_model(bc_dir, device=self.device)
                    policy = BCEvalPolicy(
                        bc_model,
                        stochastic=stochastic,
                        no_waits=no_waits,
                        stuck_time=stuck_time,
                    )
                    policy.to(torch.device("cpu"))
                    policy_config = [None, None, None, None]
                    policy_train = False
                    policy_info = [policy_name, entry]
                    self.register_policy(policy_name, policy, policy_config, policy_train, policy_info)
                    featurize_type[policy_name] = entry.get("featurize_type", "bc")
                    continue

                policy_config_path = os.path.join(
                    POLICY_POOL_PATH,
                    population_config[policy_name]["policy_config_path"],
                )
                policy_config = list(
                    pickle.load(open(policy_config_path, "rb"))
                )  # args, obs_shape, share_obs_shape, act_shape
                if policy_name in override_policy_config:
                    if override_policy_config[policy_name][0] is not None:
                        for k, v in override_policy_config[policy_name][0]._get_kwargs():
                            # logger.debug(f"override {k} as {v}")
                            setattr(policy_config[0], k, v)
                    for w in range(1, 4):
                        if override_policy_config[policy_name][w] is not None:
                            policy_config[w] = override_policy_config[policy_name][w]
                policy_args = policy_config[0]
                # Eval CLI / runner all_args: mirror identity-plane switch onto loaded policy args (pickle may omit it).
                if self.args is not None:
                    setattr(
                        policy_args,
                        "adaptive_obs_identity_plane",
                        bool(getattr(self.args, "adaptive_obs_identity_plane", False)),
                    )
                model_path = None
                if population_config[policy_name].get("model_path", None):
                    if self.args.algorithm_type == "co-play":
                        path_prefix = POLICY_POOL_PATH
                    else:
                        path_prefix = ACTOR_POOL_PATH
                    model_path = add_path_prefix(path_prefix, population_config[policy_name]["model_path"])
                    actor_only = model_path.get("actor") if isinstance(model_path, dict) else None
                    if _align_policy_config_obs_to_actor_ckpt(policy_config, actor_only or ""):
                        setattr(policy_args, "eval_obs_identity_pad", True)

                _, policy_cls = make_trainer_policy_cls(
                    policy_args.algorithm_name,
                    use_single_network=policy_args.use_single_network,
                )

                policy = policy_cls(*policy_config, device=self.device)
                policy.to(torch.device("cpu"))

                if model_path is not None:
                    policy.load_checkpoint(model_path)
                policy_train = False
                if not evaluation and "train" in population_config[policy_name].keys():
                    policy_train = population_config[policy_name]["train"]
                if policy_train:
                    policy.to_parallel()
                if evaluation:
                    policy = EvalPolicy(policy_args, policy)
                policy_info = [policy_name, population_config[policy_name]]
                self.register_policy(policy_name, policy, policy_config, policy_train, policy_info)
                featurize_type[policy_name] = population_config[policy_name]["featurize_type"]
            except Exception as e:
                warnings.warn(f"Load policy {policy_name} failed due to {e}")
                raise e
        self.featurize_type = featurize_type
        return featurize_type
