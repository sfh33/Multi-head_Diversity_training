"""
Load human Overcooked demonstration data (Human-Aware-RL pickle format) and convert
to BC training arrays using the same featurization as behaviour_cloning.py.

Ported from human_aware_rl.human.data_processing_utils / process_dataframes (no TF/SB).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple

# One single-player trajectory from 2019 HH logs.
SingleTrajKey = Tuple[int, str, int, int, int]  # trial_id, layout_name, p0, p1, player_idx

import numpy as np
import pandas as pd

from zsceval.envs.overcooked.overcooked_ai_py.agents.benchmarking import AgentEvaluator
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
    ObjectState,
    OvercookedState,
    PlayerState,
)
from zsceval.envs.overcooked.overcooked_ai_py.planning.planners import (
    NO_COUNTERS_PARAMS,
    MediumLevelPlanner,
)

# Amazon Turk / web UI layout names <-> ZSC-Eval python layout names
PYTHON_LAYOUT_NAME_TO_JS_NAME = {
    "unident_s": "asymmetric_advantages",
    "simple": "cramped_room",
    "random1": "coordination_ring",
    "random0": "random0",
    "random3": "random3",
}
JS_LAYOUT_NAME_TO_PYTHON_NAME = {v: k for k, v in PYTHON_LAYOUT_NAME_TO_JS_NAME.items()}

# zsceval/bc_data/clean_train_trials.pkl (Human-Aware-RL human-human trials)
_ZSCEVAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HUMAN_PKL_PATH = str(_ZSCEVAL_ROOT / "bc_data" / "clean_train_trials.pkl")

DEFAULT_HUMAN_DATA_PARAMS = {
    "data_path": DEFAULT_HUMAN_PKL_PATH,
    "train_mdps": ["simple"],
    "ordered_trajs": True,
    "human_ai_trajs": False,
}


def detect_human_data_format(df: pd.DataFrame) -> str:
    """``clean_trials`` (Human-Aware-RL) vs ``hh2019`` (2019_hh_trials_*.pickle)."""
    if "workerid_num" in df.columns:
        return "clean_trials"
    if "trial_id" in df.columns and "joint_action" in df.columns and "state" in df.columns:
        return "hh2019"
    raise ValueError(
        "Unrecognized human data columns. Expected clean_train_trials (workerid_num) "
        f"or 2019_hh_trials (trial_id, joint_action). Got: {list(df.columns)}"
    )


def _loads_cell(cell: Any) -> Any:
    if isinstance(cell, (dict, list)):
        return cell
    if not isinstance(cell, str):
        return cell
    try:
        return json.loads(cell)
    except json.JSONDecodeError:
        return eval(cell)


def json_action_to_python_action(action):
    if isinstance(action, list):
        action = tuple(action)
    elif isinstance(action, str) and action == "INTERACT":
        action = "interact"
    assert action in Action.ALL_ACTIONS
    return action


def json_joint_action_to_python_action(json_joint_action):
    json_joint_action = _loads_cell(json_joint_action)
    return tuple(json_action_to_python_action(a) for a in json_joint_action)


def _soup_state_from_2019_object(df_object: dict) -> tuple:
    """Web UI soup encoding in 2019_hh_trials (no ``state`` tuple)."""
    ingredients = df_object.get("_ingredients") or []
    soup_type = "onion"
    if ingredients and isinstance(ingredients[0], dict):
        soup_type = ingredients[0].get("name", "onion")
    num_items = min(len(ingredients), 3) if ingredients else 1
    cook_time = int(df_object.get("cooking_tick", df_object.get("cook_time", 0)) or 0)
    return soup_type, num_items, cook_time


def json_obj_to_python_obj_state(mdp, df_object):
    obj_pos = tuple(df_object["position"])
    raw_state = df_object.get("state")
    if df_object.get("name") == "soup" and (raw_state is None or raw_state == "null"):
        obj_state = _soup_state_from_2019_object(df_object)
        if obj_state[2] > mdp.soup_cooking_time:
            obj_state = (obj_state[0], obj_state[1], mdp.soup_cooking_time)
    elif raw_state is not None and raw_state != "null":
        soup_type, num_items, cook_time = tuple(raw_state)
        if cook_time > mdp.soup_cooking_time:
            cook_time = mdp.soup_cooking_time
        obj_state = (soup_type, num_items, cook_time)
    else:
        obj_state = None
    return ObjectState(df_object["name"], obj_pos, obj_state)


def json_state_to_python_state(mdp, df_state):
    df_state = _loads_cell(df_state)

    player_0 = df_state["players"][0]
    player_1 = df_state["players"][1]

    pos_0, or_0 = tuple(player_0["position"]), tuple(player_0["orientation"])
    pos_1, or_1 = tuple(player_1["position"]), tuple(player_1["orientation"])
    obj_0, obj_1 = None, None

    if player_0.get("held_object"):
        obj_0 = json_obj_to_python_obj_state(mdp, player_0["held_object"])
    if player_1.get("held_object"):
        obj_1 = json_obj_to_python_obj_state(mdp, player_1["held_object"])

    player_state_0 = PlayerState(pos_0, or_0, obj_0)
    player_state_1 = PlayerState(pos_1, or_1, obj_1)

    world_objects = {}
    raw_objects = df_state.get("objects", {})
    if isinstance(raw_objects, dict):
        obj_iter = raw_objects.values()
    elif isinstance(raw_objects, list):
        obj_iter = raw_objects
    else:
        obj_iter = []
    for obj in obj_iter:
        if obj is None:
            continue
        object_state = json_obj_to_python_obj_state(mdp, obj)
        world_objects[object_state.position] = object_state

    assert not df_state.get("pot_explosion", False)
    return OvercookedState(
        players=(player_state_0, player_state_1),
        objects=world_objects,
        order_list=None,
    )


def extract_df_for_worker_on_layout(main_trials, worker_id, layout_name):
    worker_trajs_df = main_trials[main_trials["workerid_num"] == worker_id]
    js_layout = PYTHON_LAYOUT_NAME_TO_JS_NAME.get(layout_name, layout_name)
    return worker_trajs_df[worker_trajs_df["layout_name"] == js_layout]


def df_traj_to_python_joint_traj(traj_df, complete_traj=True):
    if len(traj_df) == 0:
        return None, None

    datapoint = traj_df.iloc[0]
    python_layout_name = JS_LAYOUT_NAME_TO_PYTHON_NAME.get(
        datapoint["layout_name"], datapoint["layout_name"]
    )
    agent_evaluator = AgentEvaluator(
        mdp_params={"layout_name": python_layout_name},
        env_params={"horizon": 1250},
    )
    mdp = agent_evaluator.env.mdp
    env = agent_evaluator.env

    overcooked_states = [json_state_to_python_state(mdp, s) for s in traj_df.state]
    overcooked_actions = [
        json_joint_action_to_python_action(joint_action) for joint_action in traj_df.joint_action
    ]
    overcooked_rewards = list(traj_df.reward_norm)

    assert sum(overcooked_rewards) == datapoint.reward_norm_total, (
        "Rewards did not sum to cumulative reward; trajectory may be incomplete."
    )

    trajectories = {
        "ep_observations": [overcooked_states],
        "ep_actions": [overcooked_actions],
        "ep_rewards": [overcooked_rewards],
        "ep_dones": [[False] * len(overcooked_states)],
        "ep_returns": [sum(overcooked_rewards)],
        "ep_returns_sparse": [sum(overcooked_rewards)],
        "ep_lengths": [len(overcooked_states)],
        "mdp_params": [mdp.mdp_params],
        "env_params": [env.env_params],
    }
    trajectories = {
        k: np.array(v) if k != "ep_actions" else v for k, v in trajectories.items()
    }

    if complete_traj:
        AgentEvaluator.check_trajectories(trajectories)

    traj_metadata = {
        "worker_id": datapoint.get("workerid_num", datapoint.get("player_0_id", -1)),
        "round_num": datapoint.get("round_num", datapoint.get("trial_id", -1)),
        "mdp": mdp,
    }
    return trajectories, traj_metadata


def get_human_player_index_for_df(one_traj_df):
    assert len(one_traj_df["workerid_num"].unique()) == 1
    return (one_traj_df.groupby("workerid_num")["player_index"].sum() > 0).iloc[0]


def joint_state_trajectory_to_single(
    trajectories,
    joint_traj_data,
    traj_metadata,
    player_indices_to_convert=None,
    processed=True,
):
    mdp = traj_metadata["mdp"]
    mlp = MediumLevelPlanner.from_pickle_or_compute(
        mdp=mdp,
        mlp_params=NO_COUNTERS_PARAMS,
        force_compute=False,
    )

    assert len(joint_traj_data["ep_observations"]) == 1
    states = joint_traj_data["ep_observations"][0]
    joint_actions = joint_traj_data["ep_actions"][0]
    rewards = joint_traj_data["ep_rewards"][0]
    length = joint_traj_data["ep_lengths"][0]

    if player_indices_to_convert is None:
        player_indices_to_convert = [0, 1]

    for agent_idx in player_indices_to_convert:
        ep_obs, ep_acts, ep_dones = [], [], []
        for i in range(len(states)):
            state = states[i]
            action = joint_actions[i][agent_idx]
            if processed:
                action = np.array([Action.ACTION_TO_INDEX[action]], dtype=np.int64)
                state = mdp.featurize_state(state, mlp)[agent_idx]
            ep_obs.append(state)
            ep_acts.append(action)
            ep_dones.append(False)

        if len(ep_obs) == 0:
            continue

        ep_dones[-1] = True
        trajectories["ep_observations"].append(ep_obs)
        trajectories["ep_actions"].append(ep_acts)
        trajectories["ep_dones"].append(ep_dones)
        trajectories["ep_rewards"].append(rewards)
        trajectories["ep_returns"].append(sum(rewards))
        trajectories["ep_lengths"].append(length)
        trajectories["ep_agent_idxs"].append(agent_idx)
        trajectories["mdp_params"].append(mdp.mdp_params)
        trajectories["env_params"].append({})


def convert_joint_df_trajs_to_overcooked_single(
    main_trials,
    worker_ids,
    layout_names,
    ordered_pairs=True,
    human_ai_trajs=False,
):
    single_agent_trajectories = {
        "ep_observations": [],
        "ep_actions": [],
        "ep_rewards": [],
        "ep_dones": [],
        "ep_returns": [],
        "ep_lengths": [],
        "ep_agent_idxs": [],
        "mdp_params": [],
        "env_params": [],
    }

    for worker_id, layout_name in itertools.product(worker_ids, layout_names):
        one_traj_df = extract_df_for_worker_on_layout(main_trials, worker_id, layout_name)
        if len(one_traj_df) == 0:
            continue

        joint_traj_data, traj_metadata = df_traj_to_python_joint_traj(
            one_traj_df, complete_traj=ordered_pairs
        )
        if joint_traj_data is None:
            continue

        human_idx = (
            [get_human_player_index_for_df(one_traj_df)] if human_ai_trajs else [0, 1]
        )
        joint_state_trajectory_to_single(
            single_agent_trajectories,
            joint_traj_data,
            traj_metadata,
            human_idx,
            processed=not human_ai_trajs,
        )

    return single_agent_trajectories


def _prepare_hh2019_rewards(df: pd.DataFrame) -> pd.DataFrame:
    """Match Human-Aware-RL HH preprocessing: sparse 5 -> reward_norm 20."""
    out = df.copy()
    out["reward_norm"] = np.where(out["reward"] != 0, out["reward"] * 4.0, 0.0)
    return out


def convert_hh2019_df_trajs_to_overcooked_single(
    main_trials: pd.DataFrame,
    layout_names: Sequence[str],
    ordered_pairs: bool = True,
    human_ai_trajs: bool = False,
    keep_single_traj_keys: Optional[AbstractSet[SingleTrajKey]] = None,
) -> Dict[str, Any]:
    """
    Convert ``2019_hh_trials_train.pickle`` style logs (trial_id, player_0_id, …).
    Each (trial_id, layout, player pair) group is one episode.
    """
    main_trials = _prepare_hh2019_rewards(main_trials)
    single_agent_trajectories = {
        "ep_observations": [],
        "ep_actions": [],
        "ep_rewards": [],
        "ep_dones": [],
        "ep_returns": [],
        "ep_lengths": [],
        "ep_agent_idxs": [],
        "mdp_params": [],
        "env_params": [],
    }

    group_cols = ["trial_id", "layout_name", "player_0_id", "player_1_id"]
    for layout_name in layout_names:
        js_layout = PYTHON_LAYOUT_NAME_TO_JS_NAME.get(layout_name, layout_name)
        layout_df = main_trials[main_trials["layout_name"] == js_layout]
        if layout_df.empty:
            continue

        for _, one_traj_df in layout_df.groupby(group_cols, sort=False):
            one_traj_df = one_traj_df.sort_values("cur_gameloop").copy()
            one_traj_df["reward_norm_total"] = float(one_traj_df["reward_norm"].sum())

            joint_traj_data, traj_metadata = df_traj_to_python_joint_traj(
                one_traj_df, complete_traj=ordered_pairs
            )
            if joint_traj_data is None:
                continue

            if human_ai_trajs:
                p0_h = bool(one_traj_df["player_0_is_human"].iloc[0])
                p1_h = bool(one_traj_df["player_1_is_human"].iloc[0])
                human_idx = [i for i, h in enumerate([p0_h, p1_h]) if h]
                if not human_idx:
                    human_idx = [0, 1]
            else:
                human_idx = [0, 1]

            trial_id = int(one_traj_df["trial_id"].iloc[0])
            p0_id = int(one_traj_df["player_0_id"].iloc[0])
            p1_id = int(one_traj_df["player_1_id"].iloc[0])
            js_layout_name = str(one_traj_df["layout_name"].iloc[0])
            for agent_idx in human_idx:
                if keep_single_traj_keys is not None:
                    # Keys use dataframe layout_name (web/JS name), see cluster_keys.py
                    key: SingleTrajKey = (trial_id, js_layout_name, p0_id, p1_id, agent_idx)
                    if key not in keep_single_traj_keys:
                        continue
                joint_state_trajectory_to_single(
                    single_agent_trajectories,
                    joint_traj_data,
                    traj_metadata,
                    [agent_idx],
                    processed=True,
                )

    return single_agent_trajectories


def get_trajs_from_human_data(
    data_path: str,
    train_mdps: Sequence[str],
    ordered_trajs: bool = True,
    human_ai_trajs: bool = False,
    keep_single_traj_keys: Optional[AbstractSet[SingleTrajKey]] = None,
) -> Dict[str, Any]:
    """Load human demos; supports clean_train_trials.pkl and 2019_hh_trials_*.pickle."""
    main_trials = pd.read_pickle(data_path)
    fmt = detect_human_data_format(main_trials)
    train_mdps = list(train_mdps)

    if fmt == "hh2019":
        # 2019 web logs rarely replay exactly under current overcooked_mdp (see check_trajectories).
        if ordered_trajs:
            import warnings

            warnings.warn(
                "hh2019 human data: disabling ordered_trajs validation (web MDP != zsceval dynamics).",
                stacklevel=2,
            )
            ordered_trajs = False
        return convert_hh2019_df_trajs_to_overcooked_single(
            main_trials,
            train_mdps,
            ordered_pairs=ordered_trajs,
            human_ai_trajs=human_ai_trajs,
            keep_single_traj_keys=keep_single_traj_keys,
        )

    if keep_single_traj_keys is not None:
        raise ValueError(
            "keep_single_traj_keys is only supported for 2019_hh_trials (hh2019) pickle format"
        )

    all_workers = list(main_trials["workerid_num"].unique())
    return convert_joint_df_trajs_to_overcooked_single(
        main_trials,
        all_workers,
        train_mdps,
        ordered_pairs=ordered_trajs,
        human_ai_trajs=human_ai_trajs,
    )


def human_trajs_to_flat_arrays(trajs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten per-episode lists to (N, obs_dim) and (N,) action indices."""
    obs_list: List[np.ndarray] = []
    act_list: List[int] = []
    for ep_obs, ep_acts in zip(trajs["ep_observations"], trajs["ep_actions"]):
        for o, a in zip(ep_obs, ep_acts):
            obs_list.append(np.asarray(o, dtype=np.float32))
            act_list.append(int(np.asarray(a).reshape(-1)[0]))
    if not obs_list:
        raise ValueError("No human BC samples after conversion; check data_path and train_mdps.")
    obs = np.stack(obs_list, axis=0)
    acts = np.asarray(act_list, dtype=np.int64)
    dims = {o.shape[0] for o in obs_list}
    if len(dims) > 1:
        raise ValueError(
            f"Mixed BC observation dimensions {dims}; train one layout at a time or use a single train_mdp."
        )
    return obs, acts


def load_human_bc_arrays(
    data_path: str,
    train_mdps: Sequence[str],
    ordered_trajs: bool = True,
    human_ai_trajs: bool = False,
    keep_single_traj_keys: Optional[AbstractSet[SingleTrajKey]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    trajs = get_trajs_from_human_data(
        data_path=data_path,
        train_mdps=train_mdps,
        ordered_trajs=ordered_trajs,
        human_ai_trajs=human_ai_trajs,
        keep_single_traj_keys=keep_single_traj_keys,
    )
    obs, acts = human_trajs_to_flat_arrays(trajs)
    fmt = detect_human_data_format(pd.read_pickle(data_path))
    meta = {
        "data_format": fmt,
        "data_params": {
            "data_path": data_path,
            "train_mdps": list(train_mdps),
            "ordered_trajs": ordered_trajs,
            "human_ai_trajs": human_ai_trajs,
            "num_filtered_traj_keys": len(keep_single_traj_keys)
            if keep_single_traj_keys is not None
            else None,
        },
        "num_episodes": len(trajs["ep_observations"]),
        "num_transitions": int(obs.shape[0]),
    }
    return obs, acts, meta


def export_human_trajs_to_npz(
    data_path: str,
    train_mdps: Sequence[str],
    output_path: str,
    ordered_trajs: bool = True,
    human_ai_trajs: bool = False,
) -> str:
    """Convert human pickle to cached .npz (obs, acts) for fast re-training."""
    obs, acts, _ = load_human_bc_arrays(
        data_path, train_mdps, ordered_trajs, human_ai_trajs
    )
    np.savez_compressed(output_path, obs=obs, acts=acts)
    return output_path
