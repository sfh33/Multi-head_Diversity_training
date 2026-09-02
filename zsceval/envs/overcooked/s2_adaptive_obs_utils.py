"""
S2 train_adaptive_multi_head_meta: (human_ppo, ppo) + random_index.

Align policy-slot observations with physical players controlled this episode:
  meta_phy = agent_idx  (matches joint_action / reward convention in Overcooked_Env.step)
  adaptive_phy = 1 - agent_idx  (same as adaptive_player_idx in shaped reward)

Always return both_agents_ob = (meta_dict, adaptive_ndarray) so runner mixed-obs
routing is positional. Meta dict may include _adaptive_physical_idx for identity plane
(runner strips keys starting with '_' before buffer insert).
"""
from __future__ import annotations

import numpy as np


def s2_adaptive_slot_routing_enabled(env) -> bool:
    return bool(
        getattr(env, "use_hsp_dynamic", False)
        and getattr(env, "use_adaptive_s2_multi_head_meta", False)
        and len(getattr(env, "featurize_type", ())) == 2
        and env.featurize_type[0] in ("human_ppo", "human_bc")
        and env.featurize_type[1] == "ppo"
    )


def build_s2_adaptive_meta_both_agents_ob(env, state):
    """
    Returns (meta_slot_dict, adaptive_slot_ndarray).
    Physical player indices: 0 = MDP player 0 (blue hat in default viz), 1 = green.
    """
    meta_phy = int(getattr(env, "agent_idx", 0))
    adaptive_phy = 1 - meta_phy
    loss0, loss1 = env.featurize_fn_ppo(state)
    loss_pair = (
        np.asarray(loss0, dtype=np.float32),
        np.asarray(loss1, dtype=np.float32),
    )
    grid_meta = loss_pair[meta_phy]
    grid_ad = loss_pair[adaptive_phy] * np.float32(255.0)

    meta_dict = {
        "grid": grid_meta,
        "_adaptive_physical_idx": np.array([float(adaptive_phy)], dtype=np.float32),
    }
    if getattr(env, "use_meta_multi_head_selfplay", False):
        w0_a1 = getattr(env, "w0_agent1", None)
        if meta_phy == 0:
            w_ob_meta = env.w1 if env.current_head_id_per_agent[0] == 3 else env.w0
        else:
            w_ob_meta = env.w1 if env.current_head_id_per_agent[1] == 3 else (
                w0_a1 if w0_a1 is not None else env.curr_w0
            )
        meta_dict["w"] = w_ob_meta
        meta_dict["head_id"] = np.array([float(env.current_head_id_per_agent[meta_phy])], dtype=np.float32)
    elif getattr(env, "use_meta_multi_head", False):
        meta_dict["w"] = env.curr_w0
        meta_dict["head_id"] = np.array([float(getattr(env, "current_head_id", 0))], dtype=np.float32)
    else:
        meta_dict["w"] = env.curr_w0
    return meta_dict, grid_ad
