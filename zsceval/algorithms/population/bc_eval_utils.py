"""Helpers for BC evaluation (player position for stuck detection)."""

from __future__ import annotations


def get_agent_pos_and_ors(vec_env, env_agent_pairs: list[tuple[int, int]]):
    """Return list of player.pos_and_or for each (env_idx, agent_idx), or None if unavailable."""
    if vec_env is None or not env_agent_pairs:
        return None
    if hasattr(vec_env, "get_agent_pos_and_ors"):
        return vec_env.get_agent_pos_and_ors(env_agent_pairs)
    envs = getattr(vec_env, "envs", None)
    if envs is None:
        return None
    out = []
    for env_idx, agent_idx in env_agent_pairs:
        player = envs[env_idx].base_env.state.players[agent_idx]
        out.append(player.pos_and_or)
    return out
