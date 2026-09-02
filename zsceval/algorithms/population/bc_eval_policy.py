"""Behaviour-cloning (Stable-Baselines GAIL) policy wrapper for population evaluation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action, Direction


class BCEvalPolicy:
    """Evaluates a pretrained BC model on featurize_type='bc' observations.

    ``model`` may be a Stable-Baselines GAIL wrapper or a PyTorch BCMLPPolicy
    (anything exposing ``action_probability(obs)``).

    When ``stuck_time > 0``, mirrors Human-Aware-RL ``ImitationAgentFromPolicy``:
    if the player stays at the same position+orientation for ``stuck_time`` steps,
    remove those repeated actions from the policy distribution and re-sample.
  """

    def __init__(
        self,
        model,
        stochastic: bool = True,
        no_waits: bool = False,
        stuck_time: int = 3,
    ):
        self.model = model
        self.stochastic = stochastic
        self.no_waits = no_waits
        self.stuck_time = int(stuck_time)
        self.history_length = self.stuck_time + 1 if self.stuck_time > 0 else 0
        self._control_agents: list[tuple[int, int]] = []
        self._history: dict[tuple[int, int], list] = defaultdict(
            lambda: [None] * max(self.history_length, 0)
        )
        self.args = None  # optional; kept for API compatibility with EvalPolicy

    @property
    def control_agents(self):
        return self._control_agents

    def reset(self, num_envs, num_agents):
        del num_envs, num_agents
        self._control_agents = []
        self._history = defaultdict(lambda: [None] * max(self.history_length, 0))

    def register_control_agent(self, e, a):
        if (e, a) not in self._control_agents:
            self._control_agents.append((e, a))

    def prep_rollout(self):
        pass

    def to(self, device):
        if hasattr(self.model, "to"):
            self.model.to(device)

    @staticmethod
    def _mask_indices(probs: np.ndarray, indices: list[int]) -> np.ndarray:
        out = np.asarray(probs, dtype=np.float64).copy()
        for idx in indices:
            out[idx] = 0.0
        s = out.sum()
        if s > 0:
            return out / s
        return np.ones_like(out) / len(out)

    @staticmethod
    def _mask_stay(probs):
        stay_idx = Action.ACTION_TO_INDEX[Direction.STAY]
        if np.asarray(probs).ndim == 1:
            return BCEvalPolicy._mask_indices(probs, [stay_idx])
        out = np.asarray(probs, dtype=np.float64).copy()
        for row in range(out.shape[0]):
            out[row] = BCEvalPolicy._mask_indices(out[row], [stay_idx])
        return out

    @staticmethod
    def _normalize_probs(probs):
        """Numerically-stable normalization for sampling."""
        out = np.asarray(probs, dtype=np.float64).copy()
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        out[out < 0.0] = 0.0
        if out.ndim == 1:
            s = out.sum()
            return out / s if s > 0 else np.ones_like(out) / len(out)
        for row in range(out.shape[0]):
            s = out[row].sum()
            if s > 0:
                out[row] /= s
            else:
                out[row] = np.ones(out.shape[1]) / out.shape[1]
        return out

    @staticmethod
    def _pos_and_or_equal(pos_and_ors: list) -> bool:
        first = pos_and_ors[0]
        for cur in pos_and_ors[1:]:
            if cur[0] != first[0] or cur[1] != first[1]:
                return False
        return True

    def _is_stuck(self, key: tuple[int, int], cur_pos_and_or) -> tuple[bool, list[int]]:
        if self.stuck_time <= 0 or cur_pos_and_or is None:
            return False, []
        hist = self._history[key]
        if None in hist:
            return False, []
        last_entries = hist[-self.stuck_time :]
        if len(last_entries) < self.stuck_time:
            return False, []
        pos_list = [entry[0] for entry in last_entries] + [cur_pos_and_or]
        if not self._pos_and_or_equal(pos_list):
            return False, []
        return True, [entry[1] for entry in last_entries if entry[1] is not None]

    def _unblock_if_stuck(self, key: tuple[int, int], cur_pos_and_or, probs: np.ndarray) -> np.ndarray:
        stuck, last_action_idxes = self._is_stuck(key, cur_pos_and_or)
        if not stuck or not last_action_idxes:
            return probs
        return self._mask_indices(probs, last_action_idxes)

    def _add_to_history(self, key: tuple[int, int], pos_and_or, action_idx: int) -> None:
        if self.stuck_time <= 0 or pos_and_or is None:
            return
        hist = self._history[key]
        if len(hist) != self.history_length:
            hist = [None] * self.history_length
        hist.append((pos_and_or, int(action_idx)))
        self._history[key] = hist[-self.history_length :]

    def step(self, obs, agents, deterministic=False, masks=None, available_actions=None, **kwargs):
        del masks, available_actions
        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr.reshape(1, -1)
        probs = self.model.action_probability(obs_arr)
        probs = np.asarray(probs, dtype=np.float64)

        player_pos_and_ors = kwargs.get("player_pos_and_ors")
        overcooked_states = kwargs.get("overcooked_states")
        if player_pos_and_ors is None and overcooked_states is not None:
            player_pos_and_ors = []
            for i, (env_id, agent_id) in enumerate(agents):
                state = overcooked_states[i] if i < len(overcooked_states) else overcooked_states[env_id]
                player_pos_and_ors.append(state.players[agent_id].pos_and_or)

        idxs = []
        for i in range(len(agents)):
            p = probs[i].copy() if probs.ndim > 1 else probs.copy()
            if self.no_waits:
                p = self._mask_stay(p)
            key = tuple(agents[i])
            pos_and_or = None
            if player_pos_and_ors is not None and i < len(player_pos_and_ors):
                pos_and_or = player_pos_and_ors[i]
            if self.stuck_time > 0:
                p = self._unblock_if_stuck(key, pos_and_or, p)
            p = self._normalize_probs(p)
            if (not deterministic) and self.stochastic:
                idx = int(np.random.choice(len(p), p=p))
            else:
                idx = int(np.argmax(p))
            self._add_to_history(key, pos_and_or, idx)
            idxs.append(idx)
        return np.array(idxs, dtype=np.int64).reshape(-1, 1)
