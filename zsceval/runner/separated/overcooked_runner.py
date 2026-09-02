import sys
import time
import random
from collections import defaultdict

import numpy as np
import torch
import wandb
from icecream import ic
from loguru import logger

from zsceval.algorithms.population.bc_eval_policy import BCEvalPolicy
from zsceval.algorithms.population.bc_eval_utils import get_agent_pos_and_ors
from zsceval.runner.separated.base_runner import Runner
from zsceval.utils.log_util import eta


def _t2n(x):
    return x.detach().cpu().numpy()


class OvercookedRunner(Runner):
    def __init__(self, config):
        super().__init__(config)
        self._warmed_up = False  # Track if warmup has been done
        self._total_meta_steps = 0  # Track total steps across all meta-iterations
        self._policy_index_debug_logged = False  # Log policy_index_onehot once for verification
        self._resume_episode = 0
        self._resume_total_num_steps = 0

    def save_adaptive_full_state(self, episode: int, total_num_steps: int, total_episodes: int):
        """Save full adaptive training state for stage-2 continuation."""
        ckpt_path = f"{self.save_dir}/adaptive_full_state_latest.pt"
        payload = {
            "episode": int(episode),
            "total_num_steps": int(total_num_steps),
            "total_episodes": int(total_episodes),
            "adaptive_actor": self.trainer[1].policy.actor.state_dict(),
            "adaptive_critic": self.trainer[1].policy.critic.state_dict(),
            "adaptive_actor_optimizer": self.trainer[1].policy.actor_optimizer.state_dict(),
            "adaptive_critic_optimizer": self.trainer[1].policy.critic_optimizer.state_dict(),
            "head3_partner_actor": self.head3_partner_actor.state_dict() if hasattr(self, "head3_partner_actor") else None,
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(payload, ckpt_path)

    def load_adaptive_full_state(self, ckpt_path: str):
        """Load full adaptive training state and resume counters."""
        # Load on CPU: torch_rng_state / cuda RNG snapshots must stay CPU byte tensors;
        # map_location=self.device incorrectly moves them to GPU and breaks set_rng_state*.
        payload = torch.load(ckpt_path, map_location="cpu")
        self.trainer[1].policy.actor.load_state_dict(payload["adaptive_actor"])
        self.trainer[1].policy.critic.load_state_dict(payload["adaptive_critic"])
        self.trainer[1].policy.actor_optimizer.load_state_dict(payload["adaptive_actor_optimizer"])
        self.trainer[1].policy.critic_optimizer.load_state_dict(payload["adaptive_critic_optimizer"])
        if payload.get("head3_partner_actor") is not None and hasattr(self, "head3_partner_actor"):
            self.head3_partner_actor.load_state_dict(payload["head3_partner_actor"])
        if payload.get("numpy_rng_state") is not None:
            np.random.set_state(payload["numpy_rng_state"])
        if payload.get("python_rng_state") is not None:
            random.setstate(payload["python_rng_state"])
        torch_rng = payload.get("torch_rng_state")
        if torch_rng is not None:
            torch.set_rng_state(torch_rng.cpu() if torch.is_tensor(torch_rng) else torch_rng)
        cuda_rng_all = payload.get("torch_cuda_rng_state_all")
        if torch.cuda.is_available() and cuda_rng_all is not None:
            cuda_states = tuple(s.cpu() if torch.is_tensor(s) else s for s in cuda_rng_all)
            n_dev = torch.cuda.device_count()
            if len(cuda_states) == n_dev:
                torch.cuda.set_rng_state_all(cuda_states)
            elif len(cuda_states) == 1 and n_dev >= 1:
                torch.cuda.set_rng_state(cuda_states[0])
            else:
                logger.warning(
                    f"Skipping CUDA RNG restore: checkpoint has {len(cuda_states)} device state(s), "
                    f"current run has {n_dev} GPU(s)."
                )
        self._resume_episode = int(payload.get("episode", 0))
        self._resume_total_num_steps = int(payload.get("total_num_steps", 0))

    #Shufan: meta-learning runner--
    def run_one_meta_iter(self, meta_iter):
        """
        Run one meta-iteration: collect trajectories with current reward function and update policy.
        This method is called repeatedly in meta-learning to adapt to different reward functions.
        """
        # Warmup only once (before first meta-iteration)
        if not self._warmed_up:
            self.warmup()
            self._warmed_up = True

        start = time.time()
        # Calculate episodes for one meta-iteration
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads // self.num_env_updates
        
        logger.info(f"Meta-iteration {meta_iter + 1}: Collecting {episodes} episodes with new reward function")

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                # Use total episodes across all meta-iterations for LR decay
                total_episodes = episodes * self.num_env_updates
                current_episode = meta_iter * episodes + episode
                for agent_id in range(self.num_agents):
                    self.trainer[agent_id].policy.lr_decay(current_episode, total_episodes)

            # Collect one episode of trajectories
            for step in range(self.episode_length):
                # Sample actions
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                ) = self.collect(step)

                # Observe reward and next obs
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step(actions)
                # Shufan: Keep obs as list of tuples for mixed format, stack only for original format
                if not self.use_hsp_dynamic:
                    obs = np.stack(obs)
                    if not self.use_centralized_V:
                        share_obs = obs
                # For use_hsp_dynamic, keep obs and share_obs as list of tuples, let insert() handle it
                
                self._total_meta_steps += self.n_rollout_threads
                self.envs.anneal_reward_shaping_factor([self._total_meta_steps] * self.n_rollout_threads)
                
                data = (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )

                # Insert data into buffer
                self.insert(data)

            # Compute returns and update policy
            self.compute()
            train_infos = self.train(self._total_meta_steps)

            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            # # save model
            # if episode < 50:
            #     if episode % 2 == 0:
            #         self.save(self._total_meta_steps)
            # elif episode < 100:
            #     if episode % 5 == 0:
            #         self.save(self._total_meta_steps)
            # else:
            #     if episode % self.save_interval == 0 or episode == episodes - 1:
            #         self.save(self._total_meta_steps)
            # if episode % self.save_interval == 0 or episode == episodes - 1:
            #     self.save(self._total_meta_steps)
            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save(self._total_meta_steps)
            # Log information
            if episode % self.log_interval == 0 or episode == episodes - 1:
                end = time.time()
                # logger.info(
                #     f"Meta-iter {meta_iter + 1}, Episode {episode + 1}/{episodes}, "
                #     f"Total steps: {self._total_meta_steps}/{self.num_env_steps}, "
                #     f"FPS: {int(self._total_meta_steps / (end - start))}"
                # )
                eta_t = eta(start, end, self.num_env_steps, self._total_meta_steps)
                logger.info(
                    "Layout {} Algo {} Exp {} Seed {} Meta_iter {}/{}, updates {}/{} episodes, total num timesteps {}/{}, FPS {}, ETA {}.".format(
                        self.all_args.layout_name,
                        self.algorithm_name,
                        self.experiment_name,
                        self.all_args.seed,
                        meta_iter + 1,
                        self.num_env_updates,
                        episode,
                        episodes,
                        self._total_meta_steps,
                        self.num_env_steps,
                        int(self._total_meta_steps / (end - start)),
                        eta_t,
                    )
                )
                for a in range(self.num_agents):
                    # avg_reward = np.mean(self.buffer[a].rewards) * self.episode_length
                    # logger.info(f"Agent {a} average episode rewards: {avg_reward:.3f}")
                    # train_infos[a]["average_episode_rewards"] = avg_reward
                    train_infos[a]["average_episode_rewards"] = np.mean(self.buffer[a].rewards) * self.episode_length 
                    logger.info("agent {} average episode rewards is {}, diversity loss is {}".format(a, train_infos[a]["average_episode_rewards"], train_infos[a]["diversity_loss"]))
                    if self.use_wandb:
                        wandb.log({"train/agent{}_average_episode_rewards".format(a): train_infos[a]["average_episode_rewards"], "train/agent{}_diversity_loss".format(a): train_infos[a]["diversity_loss"]}, step=self._total_meta_steps)

                # Log environment info
                env_infos = defaultdict(list)
                # if self.use_wandb:
                #     wandb.log({"train/ETA": eta_t}, step=self._total_meta_steps)
                if self.env_name == "Overcooked":
                    if self.all_args.overcooked_version == "old":
                        from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                        shaped_info_keys = SHAPED_INFOS
                    else:
                        from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                        shaped_info_keys = SHAPED_INFOS

                    for info in infos:
                        for a in range(self.num_agents):
                            env_infos[f"ep_sparse_r_by_agent{a}"].append(info["episode"]["ep_sparse_r_by_agent"][a])
                            env_infos[f"ep_shaped_r_by_agent{a}"].append(info["episode"]["ep_shaped_r_by_agent"][a])
                            if "ep_hidden_r_by_agent" in info["episode"]:
                                env_infos[f"ep_hidden_r_by_agent{a}"].append(info["episode"]["ep_hidden_r_by_agent"][a])
                            for i, k in enumerate(shaped_info_keys):
                                env_infos[f"ep_{k}_by_agent{a}"].append(info["episode"]["ep_category_r_by_agent"][a][i])
                        env_infos["ep_sparse_r"].append(info["episode"]["ep_sparse_r"])
                        env_infos["ep_shaped_r"].append(info["episode"]["ep_shaped_r"])

                    self.log_train(train_infos, self._total_meta_steps)
                    self.log_env(env_infos, self._total_meta_steps)
                    logger.info(f'Average sparse rewards: {np.mean(env_infos["ep_sparse_r"]):.3f}')

            # Evaluation (optional, can be less frequent in meta-learning)
            if episode % self.eval_interval == 0 and self.use_eval or episode == episodes - 1:
                self.eval(self._total_meta_steps)

    #Shufan: original runner--
    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads #Shufan: add a // self.num_env_updates, specific for hsp_dynamic
        total_num_steps = 0

        for episode in range(episodes):# Shufan: rollout trajectories based on episode, episode is the total episode across the training
            time.time()
            if self._bc_br_side_rotation_enabled():
                self._bc_br_rotate_side(episode)
            if self.use_linear_lr_decay:
                for agent_id in range(self.num_agents):
                    self.trainer[agent_id].policy.lr_decay(episode, episodes)

            for step in range(self.episode_length): 
                # Sample actions
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                ) = self.collect(step)

                # Obser reward and next obs
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step(actions)
                # Shufan: Keep obs as list of tuples for mixed format, stack only for original format
                if getattr(self, "bc_agent_id", None) is not None and isinstance(obs, (list, tuple)) and len(obs) > 0 and isinstance(obs[0], tuple):
                    obs_per_agent = self._process_bc_ppo_mixed_obs(obs)
                    if not self.use_centralized_V:
                        share_obs = obs_per_agent
                    obs = obs_per_agent
                    if self._bc_br_side_rotation_enabled():
                        self._bc_br_obs_per_agent = obs_per_agent
                elif not self.use_hsp_dynamic:
                    obs = np.stack(obs)
                    if not self.use_centralized_V:
                        share_obs = obs
                # For use_hsp_dynamic, keep obs and share_obs as list of tuples, let insert() handle it

                # Optional override only; default matches bias BR (env slot reward: sum(sparse)+dense[BR]).
                if getattr(self.all_args, "br_use_team_reward", False) and rewards.ndim >= 2:
                    team_r = (rewards[:, 0] + rewards[:, 1]) * 0.5
                    br_slot = int(getattr(self, "br_env_slot", 1 - int(getattr(self, "bc_agent_id", 0))))
                    rewards = rewards.copy()
                    rewards[:, br_slot] = team_r

                total_num_steps += self.n_rollout_threads
                self.envs.anneal_reward_shaping_factor([total_num_steps] * self.n_rollout_threads)
                data = (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )

                # insert data into buffer
                self.insert(data)
            # e_time = time.time()
            # logger.trace(f"Rollout time: {e_time - s_time:.3f}s")

            # compute return and update network
            # s_time = time.time()
            self.compute()
            train_infos = self.train(total_num_steps)
            # e_time = time.time()
            # logger.trace(f"Update models time: {e_time - s_time:.3f}s")

            # post process
            # s_time = time.time()
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            # # save model
            # if episode < 50:
            #     if episode % 2 == 0:
            #         self.save(total_num_steps)
            #         # self.save(episode)
            # elif episode < 100:
            #     if episode % 5 == 0:
            #         self.save(total_num_steps)
            #         # self.save(episode)
            # else:
            #     if episode % self.save_interval == 0 or episode == episodes - 1:
            #         self.save(total_num_steps)
            #         # self.save(episode)
            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save(total_num_steps)

            # log information
            if episode % self.log_interval == 0 or episode == episodes - 1:
                end = time.time()
                eta_t = eta(start, end, self.num_env_steps, total_num_steps)
                logger.info(
                    "Layout {} Algo {} Exp {} Seed {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}, ETA {}.".format(
                        self.all_args.layout_name,
                        self.algorithm_name,
                        self.experiment_name,
                        self.all_args.seed,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        int(total_num_steps / (end - start)),
                        eta_t,
                    )
                )

                for a in range(self.num_agents):
                    if getattr(self, "br_train_idx", None) is not None and a != int(self.br_train_idx):
                        continue
                    train_infos[a]["average_episode_rewards"] = np.mean(self.buffer[a].rewards) * self.episode_length
                    logger.info(
                        "agent {} average episode rewards is {}".format(a, train_infos[a]["average_episode_rewards"])
                    )

                env_infos = defaultdict(list)
                if self.use_wandb:
                    wandb.log({"train/ETA": eta_t}, step=total_num_steps)
                if self.env_name == "Overcooked":
                    if self.all_args.overcooked_version == "old":
                        from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
                            SHAPED_INFOS,
                        )

                        shaped_info_keys = SHAPED_INFOS
                    else:
                        from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import (
                            SHAPED_INFOS,
                        )

                        shaped_info_keys = SHAPED_INFOS

                    for info in infos:
                        for a in range(self.num_agents):
                            env_infos[f"ep_sparse_r_by_agent{a}"].append(info["episode"]["ep_sparse_r_by_agent"][a])
                            env_infos[f"ep_shaped_r_by_agent{a}"].append(info["episode"]["ep_shaped_r_by_agent"][a])
                            if "ep_hidden_r_by_agent" in info["episode"]:
                                env_infos[f"ep_hidden_r_by_agent{a}"].append(info["episode"]["ep_hidden_r_by_agent"][a])
                            for i, k in enumerate(shaped_info_keys):
                                env_infos[f"ep_{k}_by_agent{a}"].append(info["episode"]["ep_category_r_by_agent"][a][i])
                        env_infos["ep_sparse_r"].append(info["episode"]["ep_sparse_r"])
                        env_infos["ep_shaped_r"].append(info["episode"]["ep_shaped_r"])

                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)
                logger.info(f'average sparse rewards is {np.mean(env_infos["ep_sparse_r"]):.3f}')

            # eval
            if episode % self.eval_interval == 0 and self.use_eval or episode == episodes - 1:
                self.eval(total_num_steps)
            # e_time = time.time()
            # logger.trace(f"Post update models time: {e_time - s_time:.3f}s")

    @staticmethod
    def _strip_internal_runner_obs_keys(d):
        """Remove keys like _adaptive_physical_idx before buffer insert (meta dict)."""
        if not isinstance(d, dict):
            return d
        return {k: v for k, v in d.items() if not str(k).startswith("_")}

    #Shufan: extract the Dict obs and Box obs for each agent--
    def _process_mixed_obs(self, obs):
        """
        Process observations where each env returns a tuple (Dict, Dict), (Dict, ndarray), or (ndarray, Dict).
        obs: list/tuple of tuples, each element is (ob_p0, ob_p1) where order may be random per env
        Returns: list [agent0_obs, agent1_obs] 
            - If both agents use Dict: [list_of_dicts_agent0, list_of_dicts_agent1]
            - If mixed format: [list_of_dicts_agent0, numpy_array_agent1]
        """
        agent0_obs = []
        agent1_obs = []
        
        # Check if both agents use Dict obs (for shared-weight self-play with human_ppo)
        # Check all environments to be more robust (in case first env has different format)
        both_dict = True
        if len(obs) > 0:
            for env_obs in obs:
                if not (isinstance(env_obs[0], dict) and isinstance(env_obs[1], dict)):
                    both_dict = False
                    break
        else:
            both_dict = False
        
        for env_obs in obs:
            if both_dict:
                # Both agents use Dict obs: (Dict, Dict)
                # Order is determined by agent_idx in environment
                # When agent_idx=0: (agent0_obs, agent1_obs)
                # When agent_idx=1: (agent1_obs, agent0_obs) - swapped
                # We need to determine which is which based on the environment's agent_idx
                # For now, assume order is (agent0_obs, agent1_obs) - this should be consistent
                agent0_obs.append(self._strip_internal_runner_obs_keys(env_obs[0]))
                agent1_obs.append(self._strip_internal_runner_obs_keys(env_obs[1]))
            elif isinstance(env_obs[0], dict):
                # Pattern: (Dict, ndarray) - agent 0 uses Dict, agent 1 uses Box
                agent0_obs.append(self._strip_internal_runner_obs_keys(env_obs[0]))
                agent1_obs.append(env_obs[1])
            else:
                # Pattern: (ndarray, Dict) - agent 0 uses Box, agent 1 uses Dict
                agent0_obs.append(self._strip_internal_runner_obs_keys(env_obs[1]))
                agent1_obs.append(env_obs[0])
        
        # Determine return format based on observation types
        if both_dict:
            # Both agents use Dict obs: return lists of dicts for both
            obs_per_agent = [agent0_obs, agent1_obs]
        else:
            # Mixed format: agent0 uses Dict (list), agent1 uses Box (array)
            # Convert agent1_obs (Box format) to numpy array
            agent1_obs_array = np.stack(agent1_obs)  # Shape: (n_envs, 5, 5, 20)
            obs_per_agent = [agent0_obs, agent1_obs_array]
        
        return obs_per_agent
    #--Shufan: extract the Dict obs and Box obs for each agent

    def _process_bc_ppo_mixed_obs(self, obs):
        """Split vec-env tuples into per-agent arrays when featurize is (bc, ppo) or (ppo, bc)."""
        bc_id = int(getattr(self, "bc_agent_id", 0))
        br_id = 1 - bc_id
        agent_obs = [[], []]
        for env_obs in obs:
            o0, o1 = env_obs
            if o0.ndim < 3 and o1.ndim >= 3:
                bc_o, ppo_o = o0, o1
            elif o1.ndim < 3 and o0.ndim >= 3:
                bc_o, ppo_o = o1, o0
            elif o0.ndim < 3 and o1.ndim < 3:
                raise ValueError("Cannot distinguish BC vs PPO obs: both are flat vectors")
            else:
                bc_o, ppo_o = o0, o1
            agent_obs[bc_id].append(bc_o)
            agent_obs[br_id].append(ppo_o)
        return [np.stack(agent_obs[0]), np.stack(agent_obs[1])]

    def _obs_to_per_agent(self, obs):
        if getattr(self, "bc_agent_id", None) is not None and isinstance(obs, (list, tuple)) and len(obs) > 0:
            if isinstance(obs[0], tuple):
                return self._process_bc_ppo_mixed_obs(obs)
        if self.use_hsp_dynamic:
            return self._process_mixed_obs(obs)
        obs = np.stack(obs)
        if not self.use_centralized_V:
            share_obs = obs
        return [obs[:, agent_id] for agent_id in range(self.num_agents)]

    def _bc_br_side_rotation_enabled(self):
        return (
            getattr(self, "bc_partner_policy", None) is not None
            and getattr(self.all_args, "bc_br_alternate_sides", False)
        )

    @staticmethod
    def _bc_br_featurize_types(bc_agent_id: int):
        return ("bc", "ppo") if int(bc_agent_id) == 0 else ("ppo", "bc")

    def _bc_br_process_obs(self, obs):
        if isinstance(obs, (list, tuple)) and len(obs) > 0 and isinstance(obs[0], tuple):
            return self._process_bc_ppo_mixed_obs(obs)
        if isinstance(obs, np.ndarray) and obs.dtype == object and len(obs) > 0 and isinstance(obs[0], tuple):
            return self._process_bc_ppo_mixed_obs(list(obs))
        obs = np.stack(obs)
        return [obs[:, agent_id] for agent_id in range(self.num_agents)]

    def _bc_br_seed_buffers(self, obs, share_obs, available_actions):
        """After side swap / reset: write BR-slot obs into fixed br_train_idx buffer slot 0."""
        obs_per_agent = self._bc_br_process_obs(obs)
        if not self.use_centralized_V:
            share_obs = obs_per_agent
        br_slot = int(self.br_env_slot)
        bti = int(self.br_train_idx)
        self.buffer[bti].obs[0] = obs_per_agent[br_slot].copy()
        if isinstance(share_obs, (list, tuple)):
            self.buffer[bti].share_obs[0] = share_obs[br_slot].copy()
        else:
            self.buffer[bti].share_obs[0] = share_obs[:, br_slot].copy()
        self.buffer[bti].available_actions[0] = available_actions[:, br_slot].copy()

    def _bc_br_rotate_side(self, episode: int):
        import random

        mode = getattr(self.all_args, "bc_br_side_mode", "alternate")
        if mode == "random":
            self.bc_agent_id = int(random.choice([0, 1]))
        else:
            self.bc_agent_id = int(episode % 2)
        self.br_env_slot = 1 - int(self.bc_agent_id)
        ft = self._bc_br_featurize_types(self.bc_agent_id)
        featurize_types = [ft for _ in range(self.n_rollout_threads)]
        self.envs.reset_featurize_type(featurize_types)
        obs, share_obs, available_actions = self.envs.reset()
        self._bc_br_obs_per_agent = self._bc_br_process_obs(obs)
        if not self.use_centralized_V:
            share_obs = self._bc_br_obs_per_agent
        self._bc_br_seed_buffers(obs, share_obs, available_actions)

    def _bc_br_rotate_eval_side(self, episode: int):
        import random

        mode = getattr(self.all_args, "bc_br_side_mode", "alternate")
        if mode == "random":
            self.bc_agent_id = int(random.choice([0, 1]))
        else:
            self.bc_agent_id = int(episode % 2)
        self.br_env_slot = 1 - int(self.bc_agent_id)
        ft = self._bc_br_featurize_types(self.bc_agent_id)
        featurize_types = [ft for _ in range(self.n_eval_rollout_threads)]
        self.eval_envs.reset_featurize_type(featurize_types)

    def _collect_bc_partner_action(self, step, agent_id):
        bc_slot = int(self.bc_agent_id)
        if self._bc_br_side_rotation_enabled() and getattr(self, "_bc_br_obs_per_agent", None) is not None:
            obs_step = self._bc_br_obs_per_agent[bc_slot]
        else:
            obs_step = self.buffer[agent_id].obs[step]
        n_envs = obs_step.shape[0]
        self.bc_partner_policy.prep_rollout()
        deterministic = not bool(getattr(self.all_args, "bc_stochastic", True))
        actions = []
        agents = [(env_idx, bc_slot) for env_idx in range(n_envs)]
        # Training rollouts use self.envs (n_rollout_threads); eval_envs may be smaller.
        vec_env = self.envs
        player_pos_and_ors = get_agent_pos_and_ors(vec_env, agents)
        for env_idx in range(n_envs):
            act = self.bc_partner_policy.step(
                np.array([obs_step[env_idx]], dtype=np.float32),
                [(env_idx, bc_slot)],
                deterministic=deterministic,
                player_pos_and_ors=[player_pos_and_ors[env_idx]] if player_pos_and_ors else None,
            )
            actions.append(np.asarray(act).reshape(1, -1))
        meta_action = np.concatenate(actions, axis=0).astype(np.int32)
        meta_rnn = np.zeros(
            (meta_action.shape[0], self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        return meta_action, meta_rnn

    def _use_adaptive_identity_plane(self):
        return bool(getattr(self.all_args, "adaptive_obs_identity_plane", False)) and self.num_agents >= 2

    def _extract_adaptive_slot_ids_from_raw_obs(self, raw_obs):
        if not isinstance(raw_obs, (list, tuple)):
            return None
        slot_ids = []
        for env_obs in raw_obs:
            if not isinstance(env_obs, tuple) or len(env_obs) < 2:
                slot_ids.append(1.0)
                continue
            d0 = env_obs[0] if isinstance(env_obs[0], dict) else None
            d1 = env_obs[1] if isinstance(env_obs[1], dict) else None
            meta_dict = d0 if d0 is not None else d1
            if meta_dict is not None and "_adaptive_physical_idx" in meta_dict:
                slot_ids.append(float(np.asarray(meta_dict["_adaptive_physical_idx"]).reshape(-1)[0]))
            else:
                slot_ids.append(1.0 if isinstance(env_obs[0], dict) else 0.0)
        return np.asarray(slot_ids, dtype=np.float32)

    def _append_identity_plane_to_adaptive_obs(self, adaptive_obs, slot_ids=None, expected_channels=None):
        if not self._use_adaptive_identity_plane():
            return adaptive_obs
        if not isinstance(adaptive_obs, np.ndarray) or adaptive_obs.ndim < 3:
            return adaptive_obs
        if expected_channels is not None and adaptive_obs.shape[-1] == expected_channels:
            return adaptive_obs

        n_envs = adaptive_obs.shape[0]
        if slot_ids is None:
            slot_ids = np.ones((n_envs,), dtype=np.float32)
        slot_ids = np.asarray(slot_ids, dtype=np.float32).reshape((n_envs,) + (1,) * (adaptive_obs.ndim - 1))
        id_plane = np.broadcast_to(slot_ids, adaptive_obs.shape[:-1] + (1,))
        out = np.concatenate([adaptive_obs.astype(np.float32), id_plane.astype(np.float32)], axis=-1)
        if expected_channels is not None and out.shape[-1] != expected_channels:
            raise ValueError(
                f"Adaptive identity concat produced {out.shape[-1]} channels, expected {expected_channels}. "
                f"Input channels={adaptive_obs.shape[-1]}"
            )
        return out

    def _build_adaptive_meta_centralized_share_obs(self, obs_per_agent, adaptive_slot_ids):
        """
        train_adaptive_multi_head_meta: build per-env Dict share_obs for centralized critic.
        Agent0: concat (grid0 | grid1_raw) — 2*C (meta slot unchanged).
        Agent1: concat (grid1 with optional identity | grid0) — 2*C+1 when adaptive_obs_identity_plane.
        Returns (share_obs_agent0, share_obs_agent1, grid1_for_actor_box).
        """
        grid0 = (
            np.stack([o["grid"] for o in obs_per_agent[0]])
            if isinstance(obs_per_agent[0], list)
            else obs_per_agent[0]["grid"]
        )
        grid1 = (
            obs_per_agent[1]
            if isinstance(obs_per_agent[1], np.ndarray) and obs_per_agent[1].ndim >= 3
            else np.stack(obs_per_agent[1])
        )
        grid1_raw = np.asarray(grid1, dtype=np.float32)
        n_env = int(grid0.shape[0])
        expected_ch = None
        if (
            self._use_adaptive_identity_plane()
            and len(self.buffer) > 1
            and hasattr(self.buffer[1], "obs")
            and not getattr(self.buffer[1], "obs_is_dict", False)
        ):
            expected_ch = int(self.buffer[1].obs.shape[-1])
        if self._use_adaptive_identity_plane():
            grid1_id = self._append_identity_plane_to_adaptive_obs(
                grid1_raw, slot_ids=adaptive_slot_ids, expected_channels=expected_ch
            )
        else:
            grid1_id = grid1_raw

        concat_grid_agent0 = np.concatenate([grid0, grid1_raw], axis=-1).astype(np.float32)
        concat_grid_agent1 = np.concatenate([grid1_id, grid0], axis=-1).astype(np.float32)

        if isinstance(obs_per_agent[0], list):
            w_list = [o["w"] for o in obs_per_agent[0]]
            head_list = [o["head_id"] for o in obs_per_agent[0]]
        else:
            w_list = [obs_per_agent[0]["w"][i] for i in range(n_env)]
            head_list = [obs_per_agent[0]["head_id"][i] for i in range(n_env)]

        share_obs_agent0 = [
            {
                "grid": concat_grid_agent0[i],
                "w": np.asarray(w_list[i]).reshape(-1),
                "head_id": np.asarray(head_list[i]).reshape(-1),
            }
            for i in range(n_env)
        ]
        share_obs_agent1 = [
            {
                "grid": concat_grid_agent1[i],
                "w": np.asarray(w_list[i]).reshape(-1),
                "head_id": np.asarray(head_list[i]).reshape(-1),
            }
            for i in range(n_env)
        ]
        return share_obs_agent0, share_obs_agent1, grid1_id

    def warmup(self):
        # reset env
        obs, share_obs, available_actions = self.envs.reset()
        
        # Shufan: deal with the Dict obs for human and Box obs for ai--
        # obs is a list of tuples, each tuple contains (Dict, ndarray) or (ndarray, Dict) in random order
        if self.use_hsp_dynamic:
            # Process mixed observation formats
            obs_per_agent = self._process_mixed_obs(obs)
            slot_ids_w = self._extract_adaptive_slot_ids_from_raw_obs(obs)
            use_s2_meta = getattr(self.all_args, "use_adaptive_s2_multi_head_meta", False)
            use_cent_adaptive = getattr(self, "use_adaptive_centralized_share_obs", False)
            if (
                use_s2_meta
                and use_cent_adaptive
                and len(self.buffer) > 1
                and getattr(self.buffer[1], "share_obs_is_dict", False)
                and "grid" in getattr(self.buffer[1], "share_obs", {})
            ):
                so0, so1, grid1_actor = self._build_adaptive_meta_centralized_share_obs(
                    obs_per_agent, slot_ids_w
                )
                obs_per_agent = [obs_per_agent[0], grid1_actor]
                share_obs = [so0, so1]
            else:
                if self._use_adaptive_identity_plane() and len(obs_per_agent) > 1 and isinstance(
                    obs_per_agent[1], np.ndarray
                ):
                    expected_ch = (
                        self.buffer[1].obs.shape[-1]
                        if len(self.buffer) > 1 and hasattr(self.buffer[1], "obs")
                        else None
                    )
                    obs_per_agent[1] = self._append_identity_plane_to_adaptive_obs(
                        obs_per_agent[1], slot_ids=slot_ids_w, expected_channels=expected_ch
                    )
                # Process share_obs similarly
                if not self.use_centralized_V:
                    share_obs = obs_per_agent
        elif getattr(self, "bc_agent_id", None) is not None and isinstance(obs, (list, tuple)) and len(obs) > 0 and isinstance(obs[0], tuple):
            obs_per_agent = self._process_bc_ppo_mixed_obs(obs)
            if not self.use_centralized_V:
                share_obs = obs_per_agent
        elif (
            getattr(self, "bc_agent_id", None) is not None
            and isinstance(obs, list)
            and len(obs) == self.num_agents
            and isinstance(obs[0], np.ndarray)
        ):
            obs_per_agent = obs
            if not self.use_centralized_V:
                share_obs = obs_per_agent
        else:
            # Original format: all agents have same format
            obs = np.stack(obs)
            if not self.use_centralized_V:
                share_obs = obs

            obs_per_agent = [obs[:, agent_id] for agent_id in range(self.num_agents)]

        if getattr(self, "bc_partner_policy", None) is not None:
            self._bc_br_obs_per_agent = obs_per_agent

        #-- Shufan: deal with the Dict obs for human and Box obs for ai
        for agent_id in range(self.num_agents):
            # Handle share_obs indexing based on its type
            # When use_centralized_V=False, share_obs should be the same as obs for each agent
            if isinstance(share_obs, (list, tuple)):
                # share_obs is a list/tuple (when use_centralized_V=False and use_hsp_dynamic=True)
                share_obs_agent = share_obs[agent_id]
                
                # Check if buffer expects dict format for share_obs (same as obs)
                if self.buffer[agent_id].share_obs_is_dict:
                    # share_obs should be stored as dict of arrays (same as obs)
                    if isinstance(share_obs_agent, list) and len(share_obs_agent) > 0 and isinstance(share_obs_agent[0], dict):
                        # List of dicts, convert to dict of arrays (same as obs handling)
                        for key in self.buffer[agent_id].share_obs.keys():
                            if key in share_obs_agent[0]:
                                stacked = np.stack([o[key] for o in share_obs_agent])
                                # Ensure the shape matches buffer's expected shape
                                expected_shape = self.buffer[agent_id].share_obs[key][0].shape[1:]  # Skip first dimension
                                if stacked.shape != (len(share_obs_agent),) + expected_shape:
                                    stacked = stacked.reshape((len(share_obs_agent),) + expected_shape)
                                self.buffer[agent_id].share_obs[key][0] = stacked
                    elif isinstance(share_obs_agent, dict):
                        # Already a dict, store each key
                        for key in share_obs_agent.keys():
                            if key in self.buffer[agent_id].share_obs:
                                self.buffer[agent_id].share_obs[key][0] = share_obs_agent[key]
                    else:
                        # Fallback: try to store as-is (shouldn't happen)
                        logger.warning(f"Agent {agent_id}: share_obs_agent is not dict or list of dicts: {type(share_obs_agent)}")
                else:
                    # share_obs is stored as array (Box format)
                    if isinstance(share_obs_agent, np.ndarray):
                        self.buffer[agent_id].share_obs[0] = share_obs_agent.copy()
                    elif isinstance(share_obs_agent, list) and len(share_obs_agent) > 0:
                        # List of arrays, try to stack
                        if isinstance(share_obs_agent[0], np.ndarray):
                            self.buffer[agent_id].share_obs[0] = np.stack(share_obs_agent)
                        elif isinstance(share_obs_agent[0], dict) and "grid" in share_obs_agent[0]:
                            # e.g. S2 centralized share_obs for agent0 is list[dict] but buffer[0] is still Box (concat grid)
                            self.buffer[agent_id].share_obs[0] = np.stack(
                                [np.asarray(o["grid"], dtype=np.float32) for o in share_obs_agent]
                            )
                        else:
                            # Can't stack, store first element
                            self.buffer[agent_id].share_obs[0] = share_obs_agent[0]
                    else:
                        self.buffer[agent_id].share_obs[0] = share_obs_agent
            elif isinstance(share_obs, np.ndarray):
                # share_obs is a numpy array (when use_centralized_V=True, environment always returns array)
                if self.buffer[agent_id].share_obs_is_dict:
                    # Buffer expects dict but we have array - need to convert to dict format
                    # This happens when use_centralized_V=True but buffer expects Dict (e.g., Agent 1 in meta-adaptive training)
                    share_obs_agent = share_obs[:,agent_id]
                    expected_grid_shape = self.buffer[agent_id].share_obs['grid'][0].shape
                    
                    # Extract grid observation (handle concatenated obs from both agents)
                    if share_obs_agent.shape[-1] == expected_grid_shape[-1] * 2:
                        # Extract first half (agent's own observation)
                        grid_obs = share_obs_agent[..., :expected_grid_shape[-1]].copy()
                    else:
                        # Shape already matches, use as is
                        grid_obs = share_obs_agent.copy()
                    
                    # Get w from environment (Dict format: grid, w, optional head_id)
                    # When use_hsp_dynamic=True, we need to get curr_w0 from each env
                    if 'w' in self.buffer[agent_id].share_obs:
                        n_envs = share_obs.shape[0]
                        w_values = []
                        
                        # Check environment type to access individual environments
                        if hasattr(self.envs, 'envs'):
                            # Direct access (DummyVecEnv, ShareDummyVecEnv, etc.)
                            for env_idx in range(n_envs):
                                env = self.envs.envs[env_idx]
                                if hasattr(env, 'curr_w0'):
                                    w_values.append(env.curr_w0.copy())
                                else:
                                    # Fallback: use zeros if not available
                                    w_shape = self.buffer[agent_id].share_obs['w'][0].shape[1:] if len(self.buffer[agent_id].share_obs['w'][0].shape) > 1 else ()
                                    w_values.append(np.zeros(w_shape, dtype=np.float32))
                        elif hasattr(self.envs, 'get_hsp_dynamic_params'):
                            # Subprocess environment (ShareSubprocDummyBatchVecEnv, etc.)
                            # Use remote call to get parameters
                            env_indices = list(range(n_envs))
                            params = self.envs.get_hsp_dynamic_params(env_indices)
                            for w0, lam0, curr_w0 in params:
                                if curr_w0 is not None:
                                    w_values.append(curr_w0.copy())
                                else:
                                    # Fallback: use zeros if not available
                                    w_shape = self.buffer[agent_id].share_obs['w'][0].shape[1:] if len(self.buffer[agent_id].share_obs['w'][0].shape) > 1 else ()
                                    w_values.append(np.zeros(w_shape, dtype=np.float32))
                        else:
                            # Unknown environment type, use zeros as fallback
                            w_shape = self.buffer[agent_id].share_obs['w'][0].shape[1:] if len(self.buffer[agent_id].share_obs['w'][0].shape) > 1 else ()
                            for _ in range(n_envs):
                                w_values.append(np.zeros(w_shape, dtype=np.float32))
                        
                        w_array = np.stack(w_values, axis=0)  # (n_envs, w_dim)
                        
                        self.buffer[agent_id].share_obs['grid'][0] = grid_obs
                        self.buffer[agent_id].share_obs['w'][0] = w_array
                    else:
                        # Only grid key exists
                        self.buffer[agent_id].share_obs['grid'][0] = grid_obs
                else:
                    self.buffer[agent_id].share_obs[0] = share_obs[:,agent_id].copy()
            else:
                # Fallback: try direct indexing
                self.buffer[agent_id].share_obs[0] = share_obs[agent_id] if hasattr(share_obs, '__getitem__') else share_obs
            
            # Handle obs
            if self.buffer[agent_id].obs_is_dict:
                # Dict format: store each key separately
                obs_agent = obs_per_agent[agent_id]
                if isinstance(obs_agent, list):
                    # List of dicts, convert to dict of arrays
                    for key in self.buffer[agent_id].obs.keys():
                        stacked = np.stack([o[key] for o in obs_agent])
                        # Ensure the shape matches buffer's expected shape
                        expected_shape = self.buffer[agent_id].obs[key][0].shape[1:]  # Skip first dimension (episode_length)
                        if stacked.shape != (len(obs_agent),) + expected_shape:
                            # Reshape if needed (e.g., (5,) -> (5, 1))
                            stacked = stacked.reshape((len(obs_agent),) + expected_shape)
                        self.buffer[agent_id].obs[key][0] = stacked
                else:
                    # Already processed (shouldn't happen for Dict)
                    raise ValueError(f"Expected list of dicts for agent {agent_id} obs, got {type(obs_agent)}")
            else:
                # Box format: store as array
                self.buffer[agent_id].obs[0] = obs_per_agent[agent_id].copy()
        #--Shufan: deal with the Dict obs for human and Box obs for ai
            self.buffer[agent_id].available_actions[0] = available_actions[:, agent_id].copy()

    @torch.no_grad()
    def collect(self, step):
        values = []
        actions = []
        action_log_probs = []
        rnn_states = []
        rnn_states_critic = []

        for agent_id in range(self.num_agents):
            bc_id = getattr(self, "bc_agent_id", None)
            br_train_idx = getattr(self, "br_train_idx", None)
            br_env_slot = getattr(self, "br_env_slot", None)
            if bc_id is not None and agent_id == bc_id and hasattr(self, "bc_partner_policy"):
                bc_action, bc_rnn = self._collect_bc_partner_action(step, agent_id)
                actions.append(bc_action)
                values.append(np.zeros((bc_action.shape[0], 1), dtype=np.float32))
                action_log_probs.append(np.zeros((bc_action.shape[0], 1), dtype=np.float32))
                rnn_states.append(bc_rnn)
                rnn_states_critic.append(bc_rnn)
                continue
            if (
                br_train_idx is not None
                and br_env_slot is not None
                and agent_id == int(br_env_slot)
            ):
                policy_idx = int(br_train_idx)
            else:
                policy_idx = agent_id
            self.trainer[policy_idx].prep_rollout()
            #Shufan: Handle Dict observation format
            # Handle Dict observation format
            if self.buffer[policy_idx].obs_is_dict:
                # Extract Dict observation: {key: array[step, :, ...]}
                obs_dict = {key: self.buffer[policy_idx].obs[key][step] for key in self.buffer[policy_idx].obs.keys()}
            else:
                # Box observation format
                obs_dict = self.buffer[policy_idx].obs[step]
            
            # Handle share_obs format
            # When use_hsp_dynamic=True and use_centralized_V=False, share_obs might be stored as dict or array
            # Check if buffer stores share_obs as dict (similar to obs)
            if hasattr(self.buffer[policy_idx], 'share_obs_is_dict') and self.buffer[policy_idx].share_obs_is_dict:
                # share_obs is stored as dict of arrays: {key: array[step, :, ...]}
                share_obs_agent = {key: self.buffer[policy_idx].share_obs[key][step] for key in self.buffer[policy_idx].share_obs.keys()}
            else:
                # share_obs is stored as array
                share_obs_agent = self.buffer[policy_idx].share_obs[step]
                # Ensure share_obs is in the correct format for the critic
                # If the buffer stores it as a list (shouldn't happen after warmup fix), extract the agent's data
                if isinstance(share_obs_agent, (list, tuple)):
                    # This shouldn't happen, but handle it just in case
                    if len(share_obs_agent) > policy_idx:
                        share_obs_agent = share_obs_agent[policy_idx]
                    else:
                        share_obs_agent = share_obs_agent[0] if len(share_obs_agent) > 0 else share_obs_agent
            
            value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[policy_idx].policy.get_actions(
                share_obs_agent,
                obs_dict,#SHufan
                self.buffer[policy_idx].rnn_states[step],
                self.buffer[policy_idx].rnn_states_critic[step],
                self.buffer[policy_idx].masks[step],
                self.buffer[policy_idx].available_actions[step],
            )
            # [agents, envs, dim]
            values.append(_t2n(value))
            action = _t2n(action)

            actions.append(action)
            action_log_probs.append(_t2n(action_log_prob))
            rnn_states.append(_t2n(rnn_state))
            rnn_states_critic.append(_t2n(rnn_state_critic))

        values = np.array(values).transpose(1, 0, 2)
        actions = np.array(actions).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_probs)
        if action_log_probs.ndim == 2:
            # e.g. multi-head policy returns (n_envs,) per agent -> (2, n_envs); need (n_envs, 2, 1)
            action_log_probs = action_log_probs.transpose(1, 0)[..., np.newaxis]
        else:
            action_log_probs = action_log_probs.transpose(1, 0, 2)
        rnn_states = np.array(rnn_states).transpose(1, 0, 2, 3)
        rnn_states_critic = np.array(rnn_states_critic).transpose(1, 0, 2, 3)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        (
            obs,
            share_obs,
            rewards,
            dones,
            infos,
            available_actions,
            values,
            actions,
            action_log_probs,
            rnn_states,
            rnn_states_critic,
        ) = data

        rnn_states[dones == True] = np.zeros(
            ((dones == True).sum(), self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        rnn_states_critic[dones == True] = np.zeros(
            ((dones == True).sum(), self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        bad_masks = np.array([[[0.0] if info["bad_transition"] else [1.0]] * self.num_agents for info in infos])

        # Shufan: Process mixed observation formats if use_hsp_dynamic
        # Check if obs is already processed (from train_meta_adaptive) or needs processing
        if isinstance(obs, list) and len(obs) == self.num_agents:
            # Check if obs is already in processed format: [agent0_obs, agent1_obs]
            # where agent0_obs is dict (when use_hsp_dynamic) and agent1_obs is array
            if self.use_hsp_dynamic and isinstance(obs[0], dict) and isinstance(obs[1], np.ndarray):
                # Already processed: obs is [agent0_obs_dict, agent1_obs_array]
                obs_per_agent = obs
                if not self.use_centralized_V:
                    share_obs = obs_per_agent
            elif isinstance(obs[0], tuple):
                # Raw format: list of tuples with random order, need to process
                obs_per_agent = self._process_mixed_obs(obs)
                if not self.use_centralized_V:
                    share_obs = obs_per_agent
            else:
                # Already in per-agent format but not dict/array mix, use as is
                obs_per_agent = obs
                if not self.use_centralized_V:
                    share_obs = obs_per_agent
        elif isinstance(obs, np.ndarray):
            # Original format: already stacked arrays
            obs_per_agent = [obs[:, agent_id] for agent_id in range(self.num_agents)]
            if not self.use_centralized_V:
                share_obs = obs
        elif self.use_hsp_dynamic and isinstance(obs, (list, tuple)) and len(obs) > 0 and isinstance(obs[0], tuple):
            # Raw format: list of tuples with random order, need to process
            obs_per_agent = self._process_mixed_obs(obs)
            if not self.use_centralized_V:
                share_obs = obs_per_agent
        else:
            # Fallback: assume it's already in the right format
            obs_per_agent = obs if isinstance(obs, list) and len(obs) == self.num_agents else [obs]
            if not self.use_centralized_V:
                share_obs = obs_per_agent

        if self._use_adaptive_identity_plane() and len(obs_per_agent) > 1 and isinstance(obs_per_agent[1], np.ndarray):
            slot_ids = self._extract_adaptive_slot_ids_from_raw_obs(obs)
            expected_ch = self.buffer[1].obs.shape[-1] if len(self.buffer) > 1 and hasattr(self.buffer[1], "obs") else None
            obs_per_agent[1] = self._append_identity_plane_to_adaptive_obs(
                obs_per_agent[1], slot_ids=slot_ids, expected_channels=expected_ch
            )

        if self._bc_br_side_rotation_enabled():
            br_slot = int(self.br_env_slot)
            bti = int(self.br_train_idx)
            agent_obs_for_buffer = obs_per_agent[br_slot]
            if isinstance(share_obs, (list, tuple)):
                share_obs_for_buffer = share_obs[br_slot]
            else:
                share_obs_for_buffer = share_obs[:, br_slot]
            alp = action_log_probs[:, br_slot]
            if alp.ndim == 1:
                alp = alp[..., np.newaxis]
            self.buffer[bti].insert(
                share_obs_for_buffer,
                agent_obs_for_buffer,
                rnn_states[:, br_slot],
                rnn_states_critic[:, br_slot],
                actions[:, br_slot],
                alp,
                values[:, br_slot],
                rewards[:, br_slot],
                masks[:, br_slot],
                bad_masks=bad_masks[:, br_slot],
                available_actions=available_actions[:, br_slot],
            )
            return

        for agent_id in range(self.num_agents):
            # Prepare observations for buffer insertion
            if self.buffer[agent_id].obs_is_dict:
                # Dict format: convert list of dicts to dict of arrays
                obs_agent = obs_per_agent[agent_id]
                if isinstance(obs_agent, list):
                    obs_dict = {}
                    for key in obs_agent[0].keys():
                        stacked = np.stack([o[key] for o in obs_agent])
                        # Ensure the shape matches buffer's expected shape
                        expected_shape = self.buffer[agent_id].obs[key].shape[2:]  # Skip (episode_length, n_rollout_threads)
                        if stacked.shape != (len(obs_agent),) + expected_shape:
                            # Reshape if needed (e.g., (5,) -> (5, 1))
                            stacked = stacked.reshape((len(obs_agent),) + expected_shape)
                        obs_dict[key] = stacked
                else:
                    obs_dict = obs_agent  # Already processed
                agent_obs_for_buffer = obs_dict
            else:
                # Box format: use array directly
                agent_obs_for_buffer = obs_per_agent[agent_id]
            
            # Prepare share_obs for buffer insertion
            # When use_centralized_V=False, share_obs should be the same as obs for each agent
            if isinstance(share_obs, (list, tuple)):
                # share_obs is a list (when use_centralized_V=False and use_hsp_dynamic=True)
                share_obs_agent = share_obs[agent_id]
                if isinstance(share_obs_agent, list) and len(share_obs_agent) > 0 and isinstance(share_obs_agent[0], dict):
                    # List of dicts, convert to dict of arrays (same as obs)
                    if self.buffer[agent_id].share_obs_is_dict:
                        # Buffer expects dict format - ensure shapes match
                        share_obs_dict = {}
                        for key in self.buffer[agent_id].share_obs.keys():
                            if key in share_obs_agent[0]:
                                stacked = np.stack([o[key] for o in share_obs_agent])
                                # Ensure the shape matches buffer's expected shape
                                expected_shape = self.buffer[agent_id].share_obs[key].shape[2:]  # Skip (episode_length, n_rollout_threads)
                                if stacked.shape != (len(share_obs_agent),) + expected_shape:
                                    # Reshape if needed (e.g., (100,) -> (100, 1) for lambda)
                                    stacked = stacked.reshape((len(share_obs_agent),) + expected_shape)
                                share_obs_dict[key] = stacked
                            elif key == "policy_index_onehot" and agent_id == 1:
                                # Meta-adaptive: Critic gets one-hot for Agent 0 policy type [0,1]=meta, [1,0]=partner
                                source = getattr(self, "_agent0_policy_source", "meta")
                                onehot = (
                                    np.array([0.0, 1.0], dtype=np.float32)
                                    if source == "meta"
                                    else np.array([1.0, 0.0], dtype=np.float32)
                                )
                                if not getattr(self, "_policy_index_debug_logged", True):
                                    logger.info(
                                        "[meta-adaptive] policy_index_onehot: source=%s -> onehot=%s",
                                        source,
                                        onehot.tolist(),
                                    )
                                    self._policy_index_debug_logged = True
                                share_obs_dict[key] = np.tile(
                                    onehot[np.newaxis, :], (self.n_rollout_threads, 1)
                                )
                        share_obs_for_buffer = share_obs_dict
                    else:
                        # Buffer expects array format - extract grid only
                        if 'grid' in share_obs_agent[0]:
                            share_obs_for_buffer = np.stack([o['grid'] for o in share_obs_agent])
                        else:
                            # Fallback: use first key
                            first_key = list(share_obs_agent[0].keys())[0]
                            share_obs_for_buffer = np.stack([o[first_key] for o in share_obs_agent])
                elif isinstance(share_obs_agent, dict) and self.buffer[agent_id].share_obs_is_dict:
                    # Dict of arrays (e.g. adaptive use_centralized_V: concat_grid, w, head_id)
                    share_obs_for_buffer = share_obs_agent
                elif isinstance(share_obs_agent, np.ndarray):
                    # Already a numpy array
                    share_obs_for_buffer = share_obs_agent
                else:
                    # Fallback: try to use as-is
                    share_obs_for_buffer = share_obs_agent
            elif isinstance(share_obs, np.ndarray):
                # share_obs is a numpy array (when use_centralized_V=True, environment always returns array)
                share_obs_agent = share_obs[:, agent_id]
                # Check if buffer expects dict format and handle shape mismatch
                if self.buffer[agent_id].share_obs_is_dict and 'grid' in self.buffer[agent_id].share_obs:
                    # Buffer expects dict with grid key, but we have array
                    # This happens when use_centralized_V=True but buffer expects Dict (e.g., Agent 1 in meta-adaptive training)
                    expected_grid_shape = self.buffer[agent_id].share_obs['grid'].shape[2:]  # Skip (episode_length, n_rollout_threads)
                    
                    # Extract grid observation (handle concatenated obs from both agents)
                    if share_obs_agent.shape[-1] == expected_grid_shape[-1] * 2:
                        # Extract first half (agent's own observation)
                        grid_obs = share_obs_agent[..., :expected_grid_shape[-1]]
                    else:
                        # Shape matches, use as is
                        grid_obs = share_obs_agent
                    
                    # Get w from environment (Dict format: grid, w, optional head_id)
                    if 'w' in self.buffer[agent_id].share_obs:
                        n_envs = share_obs.shape[0]
                        w_values = []
                        
                        # Check environment type to access individual environments
                        if hasattr(self.envs, 'envs'):
                            # Direct access (DummyVecEnv, ShareDummyVecEnv, etc.)
                            for env_idx in range(n_envs):
                                env = self.envs.envs[env_idx]
                                if hasattr(env, 'curr_w0'):
                                    w_values.append(env.curr_w0.copy())
                                else:
                                    # Fallback: use zeros if not available
                                    w_shape = self.buffer[agent_id].share_obs['w'].shape[3:] if len(self.buffer[agent_id].share_obs['w'].shape) > 3 else ()
                                    w_values.append(np.zeros(w_shape, dtype=np.float32))
                        elif hasattr(self.envs, 'get_hsp_dynamic_params'):
                            # Subprocess environment (ShareSubprocDummyBatchVecEnv, etc.)
                            # Use remote call to get parameters
                            env_indices = list(range(n_envs))
                            params = self.envs.get_hsp_dynamic_params(env_indices)
                            for w0, lam0, curr_w0 in params:
                                if curr_w0 is not None:
                                    w_values.append(curr_w0.copy())
                                else:
                                    # Fallback: use zeros if not available
                                    w_shape = self.buffer[agent_id].share_obs['w'].shape[3:] if len(self.buffer[agent_id].share_obs['w'].shape) > 3 else ()
                                    w_values.append(np.zeros(w_shape, dtype=np.float32))
                        else:
                            # Unknown environment type, use zeros as fallback
                            w_shape = self.buffer[agent_id].share_obs['w'].shape[3:] if len(self.buffer[agent_id].share_obs['w'].shape) > 3 else ()
                            for _ in range(n_envs):
                                w_values.append(np.zeros(w_shape, dtype=np.float32))
                        
                        w_array = np.stack(w_values, axis=0)  # (n_envs, w_dim)
                        
                        share_obs_for_buffer = {
                            'grid': grid_obs,
                            'w': w_array,
                        }
                    else:
                        # Only grid key exists
                        share_obs_for_buffer = {'grid': grid_obs}
                    # Meta-adaptive: Agent 1 critic gets policy_index_onehot [0,1]=meta, [1,0]=partner
                    if agent_id == 1 and 'policy_index_onehot' in self.buffer[agent_id].share_obs:
                        source = getattr(self, '_agent0_policy_source', 'meta')
                        onehot = (
                            np.array([0.0, 1.0], dtype=np.float32)
                            if source == 'meta'
                            else np.array([1.0, 0.0], dtype=np.float32)
                        )
                        share_obs_for_buffer['policy_index_onehot'] = np.tile(
                            onehot[np.newaxis, :], (self.n_rollout_threads, 1)
                        )
                else:
                    share_obs_for_buffer = share_obs_agent
            else:
                # Fallback
                share_obs_for_buffer = share_obs[agent_id] if hasattr(share_obs, '__getitem__') else share_obs

            # # DEBUG: print agent 1's critic obs once then exit (meta-adaptive only)
            # if agent_id == 1 and isinstance(share_obs_for_buffer, dict) and "policy_index_onehot" in share_obs_for_buffer:
            #     logger.info("Agent 1 critic obs (share_obs):")
            #     for k, v in share_obs_for_buffer.items():
            #         shape = getattr(v, "shape", None)
            #         n = np.size(v) if hasattr(v, "size") else 0
            #         sample = v[0] if hasattr(v, "__getitem__") and len(v) > 0 and n <= 100 else "(large, shape only)"
            #         logger.info("  {}: shape={}, sample[0]={}", k, shape, sample)
            #     sys.exit(0)

            self.buffer[agent_id].insert(
                share_obs_for_buffer,
                agent_obs_for_buffer,
                rnn_states[:, agent_id],
                rnn_states_critic[:, agent_id],
                actions[:, agent_id],
                action_log_probs[:, agent_id],
                values[:, agent_id],
                rewards[:, agent_id],
                masks[:, agent_id],
                bad_masks=bad_masks[:, agent_id],
                available_actions=available_actions[:, agent_id],
            )

    @torch.no_grad()
    def eval(self, total_num_steps):
        # Fresh eval_env_infos per eval run so reported mean and episode count are for this run only
        eval_env_infos = defaultdict(list)
        if self._bc_br_side_rotation_enabled():
            self._bc_br_rotate_eval_side(total_num_steps // max(self.episode_length, 1))
        if self.env_name == "Overcooked":
            if self.all_args.overcooked_version == "old":
                from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
                    SHAPED_INFOS,
                )

                shaped_info_keys = SHAPED_INFOS
            else:
                from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import (
                    SHAPED_INFOS,
                )

                shaped_info_keys = SHAPED_INFOS
        eval_episode_rewards = []
        eval_obs, _, eval_available_actions = self.eval_envs.reset()
        if self._bc_br_side_rotation_enabled():
            self._bc_br_eval_obs_per_agent = self._bc_br_process_obs(eval_obs)
        
        # Shufan: Process mixed observation formats for eval
        # Check if eval_obs contains Dict elements (for use_hsp_dynamic)
        use_bc_partner = getattr(self, "bc_agent_id", None) is not None and hasattr(self, "bc_partner_policy")
        if self.use_hsp_dynamic or use_bc_partner:
            # Check if eval_obs is a list of tuples (from reset)
            if isinstance(eval_obs, (list, tuple)) and len(eval_obs) > 0:
                if isinstance(eval_obs[0], tuple):
                    # Process mixed format: list of tuples with random order
                    if use_bc_partner:
                        eval_obs_per_agent = self._process_bc_ppo_mixed_obs(eval_obs)
                    else:
                        eval_obs_per_agent = self._process_mixed_obs(eval_obs)
                elif isinstance(eval_obs[0], dict):
                    # List of dicts (shouldn't happen for eval, but handle it)
                    eval_obs_per_agent = [eval_obs, None]  # Only agent 0 has dict
                else:
                    # Regular list, stack it
                    eval_obs = np.stack(eval_obs)
                    eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
            elif isinstance(eval_obs, np.ndarray) and eval_obs.dtype == object:
                # Array containing dicts or tuples, need to convert to list first
                eval_obs_list = list(eval_obs)
                if len(eval_obs_list) > 0 and isinstance(eval_obs_list[0], tuple):
                    if use_bc_partner:
                        eval_obs_per_agent = self._process_bc_ppo_mixed_obs(eval_obs_list)
                    else:
                        eval_obs_per_agent = self._process_mixed_obs(eval_obs_list)
                else:
                    eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
            else:
                # Regular numpy array
                eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
        else:
            # Original format: stack and split by agent
            # if isinstance(eval_obs, list):
            #     eval_obs = np.stack(eval_obs)
            eval_obs = np.stack(eval_obs)
            eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
            #--Shufan: deal with the Dict obs for human and Box obs for ai

        eval_rnn_states = np.zeros(
            (
                self.n_eval_rollout_threads,
                self.num_agents,
                self.recurrent_N,
                self.hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for _ in range(self.episode_length):
            eval_actions = []
            for agent_id in range(self.num_agents):
                if use_bc_partner and agent_id == int(self.bc_agent_id):
                    self.bc_partner_policy.prep_rollout()
                    agent_eval_obs = eval_obs_per_agent[int(self.bc_agent_id)]
                    bc_agents = [(e, int(self.bc_agent_id)) for e in range(self.n_eval_rollout_threads)]
                    bc_pos = get_agent_pos_and_ors(self.eval_envs, bc_agents)
                    actions_bc = self.bc_partner_policy.step(
                        np.asarray(agent_eval_obs, dtype=np.float32),
                        bc_agents,
                        deterministic=not self.all_args.eval_stochastic,
                        player_pos_and_ors=bc_pos,
                    )
                    eval_actions.append(np.asarray(actions_bc, dtype=np.int64).reshape(self.n_eval_rollout_threads, -1))
                    continue
                br_train_idx = getattr(self, "br_train_idx", agent_id)
                br_env_slot = getattr(self, "br_env_slot", agent_id)
                policy_idx = int(br_train_idx) if use_bc_partner and agent_id == int(br_env_slot) else agent_id
                self.trainer[policy_idx].prep_rollout()
                #Shufan: Handle Dict observation--
                # Get observation for this agent
                agent_eval_obs = eval_obs_per_agent[agent_id]
                
                # Handle Dict format: convert list of dicts to dict of arrays
                if isinstance(agent_eval_obs, list) and len(agent_eval_obs) > 0 and isinstance(agent_eval_obs[0], dict):
                    # List of dicts, convert to dict of arrays
                    agent_eval_obs_dict = {key: np.stack([o[key] for o in agent_eval_obs]) for key in agent_eval_obs[0].keys()}
                    agent_eval_obs_for_policy = agent_eval_obs_dict
                elif isinstance(agent_eval_obs, np.ndarray) and agent_eval_obs.dtype == object:
                    # Array containing dicts, extract first element to check format
                    if isinstance(agent_eval_obs[0], dict):
                        # Convert array of dicts to dict of arrays
                        agent_eval_obs_dict = {}
                        for key in agent_eval_obs[0].keys():
                            agent_eval_obs_dict[key] = np.stack([o[key] for o in agent_eval_obs])
                        agent_eval_obs_for_policy = agent_eval_obs_dict
                    else:
                        agent_eval_obs_for_policy = agent_eval_obs
                else:
                    # Box format: use array directly
                    agent_eval_obs_for_policy = agent_eval_obs
                #--Shufan: Handle Dict observation
                eval_action, eval_rnn_state = self.trainer[policy_idx].policy.act(
                    agent_eval_obs_for_policy,# Shufan: handle Dict observation
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id],
                    deterministic=not self.all_args.eval_stochastic,
                )

                eval_action = _t2n(eval_action)
                eval_actions.append(eval_action)
                eval_rnn_states[:, agent_id] = _t2n(eval_rnn_state)

            eval_actions = np.stack(eval_actions).transpose(1, 0, 2)
            # logger.debug(f"eval_actions {eval_actions.shape}")
            # Obser reward and next obs
            (
                eval_obs,
                _,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            
            # Shufan: Process mixed observation formats for eval--
            # Check if eval_obs contains Dict elements (for use_hsp_dynamic)
            if self.use_hsp_dynamic or use_bc_partner:
                # Check if eval_obs is a list of tuples (from step)
                if isinstance(eval_obs, (list, tuple)) and len(eval_obs) > 0:
                    if isinstance(eval_obs[0], tuple):
                        # Process mixed format: list of tuples with random order
                        if use_bc_partner:
                            eval_obs_per_agent = self._process_bc_ppo_mixed_obs(eval_obs)
                        else:
                            eval_obs_per_agent = self._process_mixed_obs(eval_obs)
                    elif isinstance(eval_obs[0], dict):
                        # List of dicts (shouldn't happen for eval, but handle it)
                        eval_obs_per_agent = [eval_obs, None]  # Only agent 0 has dict
                    else:
                        # Regular list, stack it
                        eval_obs = np.stack(eval_obs)
                        eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                elif isinstance(eval_obs, np.ndarray) and eval_obs.dtype == object:
                    # Array containing dicts or tuples, need to convert to list first
                    eval_obs_list = list(eval_obs)
                    if len(eval_obs_list) > 0 and isinstance(eval_obs_list[0], tuple):
                        if use_bc_partner:
                            eval_obs_per_agent = self._process_bc_ppo_mixed_obs(eval_obs_list)
                        else:
                            eval_obs_per_agent = self._process_mixed_obs(eval_obs_list)
                    else:
                        eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                else:
                    # Regular numpy array
                    eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
            else:
                # Original format: stack and split by agent
                # if isinstance(eval_obs, list):
                #     eval_obs = np.stack(eval_obs)
                eval_obs = np.stack(eval_obs)
                eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
            #Shufan: Process mixed observation formats for eval--
            eval_episode_rewards.append(eval_rewards)

            eval_rnn_states[eval_dones == True] = np.zeros(
                ((eval_dones == True).sum(), self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)
        for eval_info in eval_infos:
            for a in range(self.num_agents):
                eval_env_infos[f"eval_ep_sparse_r_by_agent{a}"].append(eval_info["episode"]["ep_sparse_r_by_agent"][a])
                eval_env_infos[f"eval_ep_shaped_r_by_agent{a}"].append(eval_info["episode"]["ep_shaped_r_by_agent"][a])
                for i, k in enumerate(shaped_info_keys):
                    eval_env_infos[f"eval_ep_{k}_by_agent{a}"].append(
                        eval_info["episode"]["ep_category_r_by_agent"][a][i]
                    )
            eval_env_infos["eval_ep_sparse_r"].append(eval_info["episode"]["ep_sparse_r"])
            eval_env_infos["eval_ep_shaped_r"].append(eval_info["episode"]["ep_shaped_r"])

        eval_env_infos["eval_average_episode_rewards"] = np.sum(eval_episode_rewards, axis=0)
        logger.success(
            f'eval average sparse rewards {np.mean(eval_env_infos["eval_ep_sparse_r"]):.3f} {len(eval_env_infos["eval_ep_sparse_r"])} episodes, total num timesteps {total_num_steps}/{self.num_env_steps}'
        )

        self.log_env(eval_env_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        envs = self.envs
        obs, share_obs, available_actions = envs.reset()
        obs = np.stack(obs)

        for episode in range(self.all_args.render_episodes):
            episode_rewards = []

            rnn_states = np.zeros(
                (
                    self.n_rollout_threads,
                    self.num_agents,
                    self.recurrent_N,
                    self.hidden_size,
                ),
                dtype=np.float32,
            )
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

            for step in range(self.episode_length):
                time.time()
                actions = []
                for agent_id in range(self.num_agents):
                    if not self.use_centralized_V:
                        share_obs = np.array(list(np.array(obs)[:, agent_id]))
                    self.trainer[agent_id].prep_rollout()
                    action, rnn_state = self.trainer[agent_id].policy.act(
                        np.array(obs)[:, agent_id],
                        rnn_states[:, agent_id],
                        masks[:, agent_id],
                        deterministic=True,
                    )

                    action = action.detach().cpu().numpy()
                    actions.append(action[0])
                    rnn_states[:, agent_id] = _t2n(rnn_state)

                # Obser reward and next obs
                print("action:", actions)
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step([actions])
                obs = np.stack(obs)
                episode_rewards.append(rewards)

                rnn_states[dones == True] = np.zeros(
                    ((dones == True).sum(), self.recurrent_N, self.hidden_size),
                    dtype=np.float32,
                )
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

            for info in infos:
                for a in range(self.num_agents):
                    ic(info["episode"]["ep_sparse_r_by_agent"][a])
                    ic(info["episode"]["ep_shaped_r_by_agent"][a])
                ic(info["episode"]["ep_sparse_r"])
                ic(info["episode"]["ep_shaped_r"])

            print("average episode rewards is: " + str(np.mean(np.sum(np.array(episode_rewards), axis=0))))
            # print("eval average episode rewards of agent%i: " % agent_id + str(average_episode_rewards))

    def train_meta_adaptive(self):
        """
        Train adaptive policy using meta-policy as the human partner.
        
        Key features:
        - Agent 0 (Human): Uses meta-policy with Dict observation (grid, w, lambda)
        - Agent 1 (Adaptive): Critic uses MLP with human obs space (Dict), Actor uses RNN with env observation (Box)
        - Each episode: Sample (w0, lambda) groups and set in environment
        """
        assert hasattr(self, 'meta_policy'), "meta_policy must be set before calling train_meta_adaptive"
        assert self.use_hsp_dynamic, "use_hsp_dynamic must be True for meta-adaptive training"
        
        # Initialize meta-policy RNN states for each environment
        meta_policy_rnn_states = {}
        for e in range(self.n_rollout_threads):# n_rollout_threads: num of parallel training env: 100. ? bug
            meta_policy_rnn_states[(e, 0)] = self.meta_policy.default_hidden_state.copy()
        
        # Sample w0 and lambda groups each episode
        num_groups = getattr(self.all_args, 'num_initial_state', 30)# 1 update experience num_groups different policy. HSP: num_groups=1 (it need policy_id?)
        # check the num_groups                                      # larger num_groups will let adaptive agent be exposed to more diversity, and we use CTDE, so maybe num_groups can > 1?
        
        # set the self.w0_curr and self.lam0 before warmup
        self.envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=0.0)
        if self.use_eval and self.eval_envs is not None:
            self.eval_envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=0.0)
        self.warmup()
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        total_num_steps = 0
        
        logger.info("Starting meta-adaptive training")
        logger.info(f"Total episodes: {episodes}, Episode length: {self.episode_length}")
        
        for episode in range(episodes):
   
            if self.use_linear_lr_decay:
                # Only agent 1 (adaptive) is trained, agent 0 uses fixed meta-policy
                self.trainer[1].policy.lr_decay(episode, episodes)
            
            # Calculate training progress for stage-based sampling strategy
            training_progress = episode / episodes if episodes > 0 else 0.0
            
            # First sample meta vs partner for agent 0 (if partner_policy is loaded), then sample (w0, λ)
            if getattr(self, 'partner_policy', None) is not None:
                self._agent0_policy_source = np.random.choice(["meta", "partner"]).item()
                logger.debug(f"Episode {episode}: Agent 0 policy source = {self._agent0_policy_source}")
            else:
                self._agent0_policy_source = "meta"
      
            # Then sample new (w0, lambda) parameters for this episode
            logger.debug(f"Episode {episode}: Sampling new (w0, lambda) parameters (progress: {training_progress:.3f})")
            self.envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=training_progress)
            if self.use_eval and self.eval_envs is not None:
                self.eval_envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=training_progress)
            
            # Reset meta/partner policy states for new episode
            for e in range(self.n_rollout_threads):
                meta_policy_rnn_states[(e, 0)] = self.meta_policy.default_hidden_state.copy() # What is elf.meta_policy.default_hidden_state, why should we use it?
            
            # Collect one episode of trajectories
            for step in range(self.episode_length):
                # Get actions from both agents
                values = []
                actions = []
                action_log_probs = []
                rnn_states = []
                rnn_states_critic = []
                
                # Agent 0: Use meta-policy (human)
                # Agent 1: Use adaptive policy
                for agent_id in range(self.num_agents):
                    if agent_id == 0:
                        # Agent 0: Meta-policy - use collect_meta_policy_action helper
                        meta_action, meta_rnn_state = self._collect_meta_policy_action( # how do this function collect meta-policy action with current (w,\lambda)?
                            step, agent_id, meta_policy_rnn_states
                        )# Why do we have meta_rnn_state? our meta-policy is not a RNN network
                        actions.append(meta_action)
                        values.append(np.zeros((meta_action.shape[0], 1), dtype=np.float32))
                        action_log_probs.append(np.zeros((meta_action.shape[0], 1), dtype=np.float32))
                        rnn_states.append(meta_rnn_state)
                        rnn_states_critic.append(meta_rnn_state)
                        
                    else:
                        # Agent 1: Adaptive policy (normal training)
                        self.trainer[agent_id].prep_rollout()

                        # AGENT 1: Obs != dict but share_obs = dict?
                        if self.buffer[agent_id].obs_is_dict:
                            obs_dict = {key: self.buffer[agent_id].obs[key][step] for key in self.buffer[agent_id].obs.keys()}
                        else:
                            obs_dict = self.buffer[agent_id].obs[step]
                        
                        if hasattr(self.buffer[agent_id], 'share_obs_is_dict') and self.buffer[agent_id].share_obs_is_dict:
                            share_obs_agent = {key: self.buffer[agent_id].share_obs[key][step] for key in self.buffer[agent_id].share_obs.keys()}
                        else:
                            share_obs_agent = self.buffer[agent_id].share_obs[step]
                        
                        
                        value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
                            share_obs_agent,  # Critic uses Dict obs (agent 0's obs space) 
                            # Note: When meta-policy was trained, if use_centralized_V=False, 
                            # its critic also used Dict obs. We match that here for meta-adaptive training.
                            obs_dict,  # Actor uses Box obs (agent 1's own obs)
                            self.buffer[agent_id].rnn_states[step],
                            self.buffer[agent_id].rnn_states_critic[step],
                            self.buffer[agent_id].masks[step],
                            self.buffer[agent_id].available_actions[step],
                        )
                        
                        values.append(_t2n(value))
                        actions.append(_t2n(action))
                        action_log_probs.append(_t2n(action_log_prob))
                        rnn_states.append(_t2n(rnn_state))
                        rnn_states_critic.append(_t2n(rnn_state_critic))
                
                # Transpose to match expected format: (n_envs, n_agents, ...)
                values = np.array(values).transpose(1, 0, 2) if len(values[0].shape) > 1 else np.stack(values).transpose(1, 0, 2)
                actions = np.array(actions).transpose(1, 0, 2)
                action_log_probs = np.array(action_log_probs).transpose(1, 0, 2) if len(action_log_probs[0].shape) > 1 else np.stack(action_log_probs).transpose(1, 0, 2)
                rnn_states = np.array(rnn_states).transpose(1, 0, 2, 3)
                rnn_states_critic = np.array(rnn_states_critic).transpose(1, 0, 2, 3)
                
                # Step environment
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step(actions)
                
                # Process observations
                if self.use_hsp_dynamic and isinstance(obs, (list, tuple)) and isinstance(obs[0], tuple):
                    obs_per_agent = self._process_mixed_obs(obs) # return agent0: Dict, agent1: ndarray
                    if not self.use_centralized_V: # we use centralized V so share_obs = ndarray?
                        share_obs = obs_per_agent
                else:
                    obs_per_agent = [obs[:, agent_id] for agent_id in range(self.num_agents)]
                    if not self.use_centralized_V:
                        share_obs = obs
                
                total_num_steps += self.n_rollout_threads
                self.envs.anneal_reward_shaping_factor([total_num_steps] * self.n_rollout_threads)
                
                # Reset meta-policy RNN states for done environments
                for env_idx in range(self.n_rollout_threads):
                    # dones[env_idx] is array([False, False]) for 2 agents, check first agent's done state
                    # In Overcooked, both agents have same done state (cooperative task)
                    if dones[env_idx, 0] or np.all(dones[env_idx]):
                        meta_policy_rnn_states[(env_idx, 0)] = self.meta_policy.default_hidden_state.copy()
                
                data = (
                    obs_per_agent,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )
                
                # Insert data into buffer
                self.insert(data)
            
            # Compute returns and update policy
            # Only agent 1 (adaptive) is trained
            self.compute()
            train_infos = self.train(total_num_steps)
            
            # Log information
            if episode % self.log_interval == 0 or episode == episodes - 1:
                end = time.time()
                eta_t = eta(start, end, self.num_env_steps, total_num_steps)
                logger.info(
                    "Layout {} Algo {} Exp {} Seed {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}, ETA {}.".format(
                        self.all_args.layout_name,
                        self.algorithm_name,
                        self.experiment_name,
                        self.all_args.seed,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        int(total_num_steps / (end - start)),
                        eta_t,
                    )
                )
                
                # Only log agent 1 (adaptive) training info
                train_infos[1]["average_episode_rewards"] = np.mean(self.buffer[1].rewards) * self.episode_length
                logger.info(
                    "agent {} (adaptive) average episode rewards is {}".format(1, train_infos[1]["average_episode_rewards"])
                )
                
                env_infos = defaultdict(list)
                if self.use_wandb:
                    wandb.log({"train/ETA": eta_t}, step=total_num_steps)
                
                if self.env_name == "Overcooked":
                    if self.all_args.overcooked_version == "old":
                        from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                        shaped_info_keys = SHAPED_INFOS
                    else:
                        from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                        shaped_info_keys = SHAPED_INFOS
                    
                    for info in infos:
                        for a in range(self.num_agents):
                            env_infos[f"ep_sparse_r_by_agent{a}"].append(info["episode"]["ep_sparse_r_by_agent"][a])
                            env_infos[f"ep_shaped_r_by_agent{a}"].append(info["episode"]["ep_shaped_r_by_agent"][a])
                            if "ep_hidden_r_by_agent" in info["episode"]:
                                env_infos[f"ep_hidden_r_by_agent{a}"].append(info["episode"]["ep_hidden_r_by_agent"][a])
                            for i, k in enumerate(shaped_info_keys):
                                env_infos[f"ep_{k}_by_agent{a}"].append(info["episode"]["ep_category_r_by_agent"][a][i])
                        env_infos["ep_sparse_r"].append(info["episode"]["ep_sparse_r"])
                        env_infos["ep_shaped_r"].append(info["episode"]["ep_shaped_r"])
                
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)
                logger.info(f'average sparse rewards is {np.mean(env_infos["ep_sparse_r"]):.3f}')
            
            # Save model
            # if episode < 50:
            #     if episode % 2 == 0:
            #         self.save(total_num_steps)
            # elif episode < 100:
            #     if episode % 5 == 0:
            #         self.save(total_num_steps)
            # else:
            #     if episode % self.save_interval == 0 or episode == episodes - 1:
            #         self.save(total_num_steps)
            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save(total_num_steps)
            
            # Evaluation
            if episode % self.eval_interval == 0 and self.use_eval or episode == episodes - 1:
                self.eval_meta_adaptive(total_num_steps)

    def train_adaptive_multi_head_meta(self):
        """
        S2 adaptive training with multi-head meta as partner.
        Each episode: sample head then w (use_adaptive_s2_multi_head_meta); agent 1's critic
        gets agent 0's obs (grid, w, head_id); agent 1 uses head-3 style reward.
        """
        assert hasattr(self, "meta_policy"), "meta_policy must be set before train_adaptive_multi_head_meta"
        assert self.use_hsp_dynamic, "use_hsp_dynamic must be True"
        use_adaptive = getattr(self.all_args, "use_adaptive_s2_multi_head_meta", False)
        assert use_adaptive, "use_adaptive_s2_multi_head_meta must be True"

        meta_policy_rnn_states = {}
        meta_initial_rnn = self._get_meta_initial_rnn_state()
        for e in range(self.n_rollout_threads):
            meta_policy_rnn_states[(e, 0)] = meta_initial_rnn.copy()

        num_groups = getattr(self.all_args, "num_initial_state", 30)
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        start_episode = max(0, int(getattr(self, "_resume_episode", 0)))
        if start_episode >= episodes:
            logger.info(f"Resume episode {start_episode} >= total episodes {episodes}, nothing to train.")
            return
        start_progress = start_episode / episodes if episodes > 0 else 0.0
        self.envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=start_progress)
        if self.use_eval and self.eval_envs is not None:
            self.eval_envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=start_progress)
        self.warmup()
        start = time.time()
        total_num_steps = int(getattr(self, "_resume_total_num_steps", 0))
        logger.info("Starting train_adaptive_multi_head_meta (sample head then w; agent1 critic=grid+w+head_id, reward=head3)")
        h3_eps = float(getattr(self.all_args, "head3_partner_epsilon", 0.5))
        h3_alpha = float(getattr(self.all_args, "head3_partner_soft_update_alpha", 0.1))
        logger.info(
            f"Head3 partner: epsilon-greedy on head3_partner_actor (eps={h3_eps}), soft_update_alpha={h3_alpha}"
        )

        for episode in range(start_episode, episodes):
            if self.use_linear_lr_decay:
                self.trainer[1].policy.lr_decay(episode, episodes)
            training_progress = episode / episodes if episodes > 0 else 0.0
            self.envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=training_progress)
            if self.use_eval and self.eval_envs is not None:
                self.eval_envs.reset_hsp_dynamic_params(num_groups=num_groups, training_progress=training_progress)
            meta_initial_rnn = self._get_meta_initial_rnn_state()
            for e in range(self.n_rollout_threads):
                meta_policy_rnn_states[(e, 0)] = meta_initial_rnn.copy()
            adaptive_head3_initial_rnn = np.zeros(
                (self.trainer[1].policy.actor._recurrent_N, self.trainer[1].policy.actor.hidden_size),
                dtype=np.float32,
            )
            adaptive_as_head3_rnn_states = {
                (e, 0): adaptive_head3_initial_rnn.copy() for e in range(self.n_rollout_threads)
            }

            for step in range(self.episode_length):
                values = []
                actions = []
                action_log_probs = []
                rnn_states = []
                rnn_states_critic = []
                for agent_id in range(self.num_agents):
                    if agent_id == 0:
                        meta_action, meta_rnn_state = self._collect_meta_policy_action(
                            step, agent_id, meta_policy_rnn_states, adaptive_as_head3_rnn_states
                        )
                        actions.append(meta_action)
                        values.append(np.zeros((meta_action.shape[0], 1), dtype=np.float32))
                        action_log_probs.append(np.zeros((meta_action.shape[0], 1), dtype=np.float32))
                        rnn_states.append(meta_rnn_state)
                        rnn_states_critic.append(meta_rnn_state)
                    else:
                        self.trainer[agent_id].prep_rollout()
                        if self.buffer[agent_id].obs_is_dict:
                            obs_dict = {k: self.buffer[agent_id].obs[k][step] for k in self.buffer[agent_id].obs.keys()}
                        else:
                            obs_dict = self.buffer[agent_id].obs[step]
                        if getattr(self.buffer[agent_id], "share_obs_is_dict", False):
                            share_obs_agent = {k: self.buffer[agent_id].share_obs[k][step] for k in self.buffer[agent_id].share_obs.keys()}
                        else:
                            share_obs_agent = self.buffer[agent_id].share_obs[step]
                        value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
                            share_obs_agent, obs_dict,
                            self.buffer[agent_id].rnn_states[step],
                            self.buffer[agent_id].rnn_states_critic[step],
                            self.buffer[agent_id].masks[step],
                            self.buffer[agent_id].available_actions[step],
                        )
                        values.append(_t2n(value))
                        actions.append(_t2n(action))
                        action_log_probs.append(_t2n(action_log_prob))
                        rnn_states.append(_t2n(rnn_state))
                        rnn_states_critic.append(_t2n(rnn_state_critic))

                values = np.array(values).transpose(1, 0, 2) if len(values[0].shape) > 1 else np.stack(values).transpose(1, 0, 2)
                actions = np.array(actions).transpose(1, 0, 2).astype(np.int32)
                action_log_probs = np.array(action_log_probs).transpose(1, 0, 2) if len(action_log_probs[0].shape) > 1 else np.stack(action_log_probs).transpose(1, 0, 2)
                rnn_states = np.array(rnn_states).transpose(1, 0, 2, 3)
                rnn_states_critic = np.array(rnn_states_critic).transpose(1, 0, 2, 3)

                obs, share_obs, rewards, dones, infos, available_actions = self.envs.step(actions)
                if self.use_hsp_dynamic and isinstance(obs, (list, tuple)) and isinstance(obs[0], tuple):
                    obs_per_agent = self._process_mixed_obs(obs)
                    adaptive_slot_ids = self._extract_adaptive_slot_ids_from_raw_obs(obs)
                    # Agent 1 critic: concat_grid when use_adaptive_centralized_share_obs, or buffer[1] Dict grid 40/41ch (robust fallback)
                    need_centralized_share = getattr(self, "use_adaptive_centralized_share_obs", False)
                    if not need_centralized_share and len(self.buffer) > 1 and getattr(self.buffer[1], "share_obs_is_dict", False) and "grid" in getattr(self.buffer[1], "share_obs", {}):
                        grid_ch = self.buffer[1].share_obs["grid"].shape[-1]
                        if grid_ch in (40, 41):
                            need_centralized_share = True
                    if need_centralized_share and getattr(self.all_args, "use_adaptive_s2_multi_head_meta", False):
                        so0, so1, grid1_actor = self._build_adaptive_meta_centralized_share_obs(
                            obs_per_agent, adaptive_slot_ids
                        )
                        share_obs = [so0, so1]
                        obs_per_agent = [obs_per_agent[0], grid1_actor]
                    elif need_centralized_share:
                        # Centralized share_obs (no S2 meta): 先自己、再对方。Agent 0 = (grid0|grid1)，Agent 1 = (grid1|grid0)，均为 2*C。
                        grid0 = np.stack([o["grid"] for o in obs_per_agent[0]]) if isinstance(obs_per_agent[0], list) else obs_per_agent[0]["grid"]
                        grid1 = obs_per_agent[1] if isinstance(obs_per_agent[1], np.ndarray) and len(obs_per_agent[1].shape) > 2 else np.stack(obs_per_agent[1])
                        concat_grid_agent0 = np.concatenate([grid0, grid1], axis=-1).astype(np.float32)
                        concat_grid_agent1 = np.concatenate([grid1, grid0], axis=-1).astype(np.float32)
                        n_env = concat_grid_agent0.shape[0]
                        w_list = [o["w"] for o in obs_per_agent[0]] if isinstance(obs_per_agent[0], list) else [obs_per_agent[0]["w"][i] for i in range(n_env)]
                        head_list = [o["head_id"] for o in obs_per_agent[0]] if isinstance(obs_per_agent[0], list) else [obs_per_agent[0]["head_id"][i] for i in range(n_env)]
                        share_obs_agent0 = [
                            {"grid": concat_grid_agent0[i], "w": np.asarray(w_list[i]).reshape(-1), "head_id": np.asarray(head_list[i]).reshape(-1)}
                            for i in range(n_env)
                        ]
                        share_obs_agent1 = [
                            {"grid": concat_grid_agent1[i], "w": np.asarray(w_list[i]).reshape(-1), "head_id": np.asarray(head_list[i]).reshape(-1)}
                            for i in range(n_env)
                        ]
                        share_obs = [share_obs_agent0, share_obs_agent1]
                    else:
                        share_obs = [obs_per_agent[0], obs_per_agent[1]]
                else:
                    obs_per_agent = [obs[:, a] for a in range(self.num_agents)]
                    adaptive_slot_ids = None
                    if not self.use_centralized_V:
                        share_obs = obs
                if self._use_adaptive_identity_plane() and len(obs_per_agent) > 1 and isinstance(obs_per_agent[1], np.ndarray):
                    expected_ch = self.buffer[1].obs.shape[-1] if len(self.buffer) > 1 and hasattr(self.buffer[1], "obs") else None
                    obs_per_agent[1] = self._append_identity_plane_to_adaptive_obs(
                        obs_per_agent[1], slot_ids=adaptive_slot_ids, expected_channels=expected_ch
                    )
                total_num_steps += self.n_rollout_threads
                self.envs.anneal_reward_shaping_factor([total_num_steps] * self.n_rollout_threads)
                for env_idx in range(self.n_rollout_threads):
                    if dones[env_idx, 0] or np.all(dones[env_idx]):
                        meta_policy_rnn_states[(env_idx, 0)] = self._get_meta_initial_rnn_state().copy()
                        adaptive_as_head3_rnn_states[(env_idx, 0)] = adaptive_head3_initial_rnn.copy()
                data = (obs_per_agent, share_obs, rewards, dones, infos, available_actions, values, actions, action_log_probs, rnn_states, rnn_states_critic)
                self.insert(data)

            self.compute()
            train_infos = self.train(total_num_steps)
            self._soft_update_head3_partner_actor_from_adaptive()
            # Redo hard copy: agent1 -> head3_partner_actor every N episodes
            sync_interval = getattr(self.all_args, "adaptive_head3_sync_interval", 10)
            if sync_interval > 0 and hasattr(self, "head3_partner_actor") and (episode + 1) % sync_interval == 0:
                self.head3_partner_actor.load_state_dict(self.trainer[1].policy.actor.state_dict())
                logger.info(f"Hard copy agent1 -> head3_partner_actor (after {episode + 1} episodes)")
            if episode % self.log_interval == 0 or episode == episodes - 1:
                end = time.time()
                eta_t = eta(start, end, self.num_env_steps, total_num_steps)
                logger.info(
                    "Layout {} train_adaptive_multi_head_meta updates {}/{} episodes, total steps {}/{}, FPS {}, ETA {}.".format(
                        self.all_args.layout_name, episode, episodes, total_num_steps, self.num_env_steps,
                        int(total_num_steps / (end - start)), eta_t,
                    )
                )
                train_infos[1]["average_episode_rewards"] = np.mean(self.buffer[1].rewards) * self.episode_length
                logger.info("agent 1 (adaptive) average episode rewards is {}".format(train_infos[1]["average_episode_rewards"]))
                env_infos = defaultdict(list)
                if self.env_name == "Overcooked":
                    if self.all_args.overcooked_version == "old":
                        from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                    else:
                        from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                    shaped_info_keys = SHAPED_INFOS
                    for info in infos:
                        for a in range(self.num_agents):
                            env_infos[f"ep_sparse_r_by_agent{a}"].append(info["episode"]["ep_sparse_r_by_agent"][a])
                            env_infos[f"ep_shaped_r_by_agent{a}"].append(info["episode"]["ep_shaped_r_by_agent"][a])
                            for i, k in enumerate(shaped_info_keys):
                                env_infos[f"ep_{k}_by_agent{a}"].append(info["episode"]["ep_category_r_by_agent"][a][i])
                        env_infos["ep_sparse_r"].append(info["episode"]["ep_sparse_r"])
                        env_infos["ep_shaped_r"].append(info["episode"]["ep_shaped_r"])
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)
            if episode < 50 and episode % 2 == 0 or episode < 100 and episode % 5 == 0 or episode % self.save_interval == 0 or episode == episodes - 1:
                self.save(total_num_steps)
                if getattr(self.all_args, "adaptive_run_stage", "first") == "first":
                    self.save_adaptive_full_state(episode + 1, total_num_steps, episodes)
            if episode % self.eval_interval == 0 and self.use_eval or episode == episodes - 1:
                self.eval_meta_adaptive(total_num_steps)

    def _get_meta_initial_rnn_state(self):
        """Initial RNN state for meta-policy (dummy zeros). Multi-head meta is not recurrent; this is only for act() API compatibility."""
        args = getattr(self, "meta_policy_args", None)
        if args is None:
            raise RuntimeError("meta_policy_args not set; required for train_adaptive_multi_head_meta")
        return np.zeros((args.recurrent_N, args.hidden_size), dtype=np.float32)

    def _sync_adaptive_to_head3(self):
        """Hard copy adaptive agent actor output head (act) to meta policy head 3. When head 3, use meta head 3 (has adaptive weights). No skip on shape mismatch."""
        meta_actor = self.meta_policy.policy.actor
        if not getattr(meta_actor, "_use_meta_policy_multi_head", False) or not hasattr(meta_actor.act, "__getitem__"):
            return
        adaptive_act = self.trainer[1].policy.actor.act
        meta_actor.act[3].load_state_dict(adaptive_act.state_dict())

    @torch.no_grad()
    def _soft_update_head3_partner_actor_from_adaptive(self):
        """
        E3T-style soft sync: head3_partner_actor (target) <- (1-a)*target + a*adaptive_actor (source).
        Same mixing as R_MAPPO_Target.update_from_source. Only actor is duplicated in this pipeline (no partner critic).
        """
        alpha = float(getattr(self.all_args, "head3_partner_soft_update_alpha", 0.1))
        if alpha <= 0.0 or not hasattr(self, "head3_partner_actor"):
            return
        tgt = self.head3_partner_actor
        src = self.trainer[1].policy.actor
        for tp, sp in zip(tgt.parameters(), src.parameters()):
            tp.data.mul_(1.0 - alpha).add_(sp.data, alpha=alpha)

    @torch.no_grad()
    def _collect_meta_policy_action(self, step, agent_id, meta_policy_rnn_states, adaptive_as_head3_rnn_states=None):
        """
        When head 3: partner uses head3_partner_actor (E3T-style ε on policy action + soft sync after train).
        Otherwise use meta policy.
        """
        use_adaptive_as_head3 = (
            getattr(self.all_args, "use_adaptive_s2_multi_head_meta", False)
            and adaptive_as_head3_rnn_states is not None
        )
        policy = self.meta_policy if getattr(self, '_agent0_policy_source', 'meta') == 'meta' else getattr(self, 'partner_policy', self.meta_policy)
        policy.prep_rollout()
        if use_adaptive_as_head3:
            self.trainer[1].prep_rollout()

        if self.buffer[agent_id].obs_is_dict:
            obs_dict = {key: self.buffer[agent_id].obs[key][step] for key in self.buffer[agent_id].obs.keys()}
        else:
            obs_dict = self.buffer[agent_id].obs[step]

        n_envs = list(obs_dict.values())[0].shape[0]
        meta_actions = []
        meta_rnn_states = []

        for env_idx in range(n_envs):
            env_obs = {key: obs_dict[key][env_idx] for key in obs_dict.keys()}
            head_id = int(env_obs.get("head_id", np.array(0)).flatten()[0]) if "head_id" in env_obs else 0

            if use_adaptive_as_head3 and head_id == 3:
                # E3T-style: always run head3_partner_actor forward, then ε-replace with uniform random LEGAL action.
                available_actions_env = None
                if self.buffer[agent_id].available_actions is not None:
                    available_actions_env = self.buffer[agent_id].available_actions[step][env_idx:env_idx+1]
                # head3_partner_actor is a copy of adaptive actor: must use the same obs as
                # buffer[1] (e.g. +1 identity channel when adaptive_obs_identity_plane), not agent0's dict grid.
                if (
                    len(self.buffer) > 1
                    and not getattr(self.buffer[1], "obs_is_dict", False)
                    and hasattr(self.buffer[1], "obs")
                ):
                    grid = np.asarray(self.buffer[1].obs[step][env_idx], dtype=np.float32)
                else:
                    grid = np.asarray(env_obs["grid"], dtype=np.float32)
                grid_tensor = torch.FloatTensor(grid).unsqueeze(0).to(self.device)
                mask_env = self.buffer[agent_id].masks[step][env_idx:env_idx+1]
                rnn_state_input = adaptive_as_head3_rnn_states.get((env_idx, agent_id))
                rnn_state_input = torch.FloatTensor(rnn_state_input).unsqueeze(0).to(self.device)
                action, _, rnn_state_output = self.head3_partner_actor(
                    grid_tensor,
                    rnn_state_input,
                    torch.FloatTensor(mask_env).to(self.device),
                    available_actions=torch.FloatTensor(available_actions_env).to(self.device) if available_actions_env is not None else None,
                    deterministic=False,
                )
                action_np = _t2n(action).flatten().astype(np.int32)
                rnn_state_np = _t2n(rnn_state_output).squeeze(0)
                adaptive_as_head3_rnn_states[(env_idx, agent_id)] = rnn_state_np.copy()
                eps = float(getattr(self.all_args, "head3_partner_epsilon", 0.5))
                if eps > 0.0 and np.random.uniform(0.0, 1.0) < eps:
                    if available_actions_env is not None:
                        avail = available_actions_env.reshape(-1)
                        valid_idx = np.where(avail > 0)[0]
                        if len(valid_idx) > 0:
                            action_np = np.array([np.random.choice(valid_idx)], dtype=np.int32)
                    else:
                        action_np = np.array([np.random.randint(0, 6)], dtype=np.int32)
                meta_actions.append(action_np)
                meta_rnn_states.append(rnn_state_np)
            else:
                obs_tensor = {}
                for key, value in env_obs.items():
                    if isinstance(value, np.ndarray):
                        if len(value.shape) == 0:
                            obs_tensor[key] = torch.FloatTensor([[value]])
                        elif len(value.shape) == 1:
                            obs_tensor[key] = torch.FloatTensor(value).unsqueeze(0)
                        else:
                            obs_tensor[key] = torch.FloatTensor(value).unsqueeze(0)
                    else:
                        obs_tensor[key] = torch.FloatTensor([[value]])
                mask_env = self.buffer[agent_id].masks[step][env_idx:env_idx+1]
                available_actions_env = None
                if self.buffer[agent_id].available_actions is not None:
                    available_actions_env = self.buffer[agent_id].available_actions[step][env_idx:env_idx+1]
                if (env_idx, agent_id) not in policy.control_agents:
                    policy.register_control_agent(env_idx, agent_id)
                rnn_state_input = meta_policy_rnn_states.get((env_idx, agent_id), self._get_meta_initial_rnn_state().copy())
                rnn_state_input = torch.FloatTensor(rnn_state_input).unsqueeze(0)
                action, rnn_state_output = policy.policy.act(
                    obs_tensor,
                    rnn_state_input,
                    torch.FloatTensor(mask_env),
                    deterministic=False,
                    available_actions=torch.FloatTensor(available_actions_env) if available_actions_env is not None else None,
                )
                meta_actions.append(_t2n(action).flatten().astype(np.int32))
                rnn_state_np = _t2n(rnn_state_output).squeeze(0)
                meta_rnn_states.append(rnn_state_np)
                meta_policy_rnn_states[(env_idx, agent_id)] = rnn_state_np.copy()

        # Unify RNN state shapes so they can stack with agent1's rnn_states in train_adaptive_multi_head_meta.
        # Use agent1 (adaptive) shape so np.array(rnn_states).transpose(1,0,2,3) works and insert() gets same dims.
        if getattr(self.all_args, "use_adaptive_s2_multi_head_meta", False) and hasattr(self, "trainer") and len(self.trainer) > 1:
            target_rnn_shape = (self.trainer[1].policy.actor._recurrent_N, self.trainer[1].policy.actor.hidden_size)
        else:
            target_rnn_shape = self._get_meta_initial_rnn_state().shape
        normalized_rnn = []
        for s in meta_rnn_states:
            s = np.asarray(s, dtype=np.float32)
            if s.shape != target_rnn_shape:
                out = np.zeros(target_rnn_shape, dtype=np.float32)
                flat = s.ravel()
                n = min(flat.size, out.size)
                out.ravel()[:n] = flat[:n]
                normalized_rnn.append(out)
            else:
                normalized_rnn.append(s)
        return np.array(meta_actions), np.array(normalized_rnn)
    
    @torch.no_grad()
    def eval_meta_adaptive(self, total_num_steps):
        """Evaluate meta-adaptive policy"""
        eval_env_infos = defaultdict(list)
        if self.env_name == "Overcooked":
            if self.all_args.overcooked_version == "old":
                from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                shaped_info_keys = SHAPED_INFOS
            else:
                from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS
                shaped_info_keys = SHAPED_INFOS
        
        eval_episode_rewards = []
        eval_obs, _, eval_available_actions = self.eval_envs.reset()
        
        # Process observations
        if self.use_hsp_dynamic:
            if isinstance(eval_obs, (list, tuple)) and len(eval_obs) > 0:
                if isinstance(eval_obs[0], tuple):
                    eval_obs_per_agent = self._process_mixed_obs(eval_obs)
                    eval_slot_ids = self._extract_adaptive_slot_ids_from_raw_obs(eval_obs)
                else:
                    eval_obs = np.stack(eval_obs)
                    eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                    eval_slot_ids = None
            else:
                eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                eval_slot_ids = None
        else:
            eval_obs = np.stack(eval_obs)
            eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
            eval_slot_ids = None
        if self._use_adaptive_identity_plane() and len(eval_obs_per_agent) > 1 and isinstance(eval_obs_per_agent[1], np.ndarray):
            eval_obs_per_agent[1] = self._append_identity_plane_to_adaptive_obs(
                eval_obs_per_agent[1], slot_ids=eval_slot_ids
            )
        
        # Initialize RNN states for agent 1 only
        eval_rnn_states = np.zeros(
            (self.n_eval_rollout_threads, 1, self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
        
        # Meta-policy RNN states for evaluation
        eval_meta_rnn_states = {}
        for e in range(self.n_eval_rollout_threads):
            eval_meta_rnn_states[(e, 0)] = self.meta_policy.default_hidden_state.copy()
        
        for step in range(self.episode_length):
            eval_actions = []
            
            for agent_id in range(self.num_agents):
                if agent_id == 0:
                    # Agent 0: Meta-policy
                    # Use prep_rollout() to set actor and critic to eval mode
                    self.meta_policy.prep_rollout()
                    
                    agent_eval_obs = eval_obs_per_agent[agent_id]
                    if isinstance(agent_eval_obs, list) and len(agent_eval_obs) > 0 and isinstance(agent_eval_obs[0], dict):
                        agent_eval_obs_dict = {key: np.stack([o[key] for o in agent_eval_obs]) for key in agent_eval_obs[0].keys()}
                    else:
                        agent_eval_obs_dict = agent_eval_obs
                    
                    # Get actions from meta-policy
                    meta_actions = []
                    for env_idx in range(self.n_eval_rollout_threads):
                        env_obs = {key: agent_eval_obs_dict[key][env_idx] for key in agent_eval_obs_dict.keys()}
                        obs_tensor = {}
                        for key, value in env_obs.items():
                            if isinstance(value, np.ndarray):
                                if len(value.shape) == 0:
                                    obs_tensor[key] = torch.FloatTensor([[value]])
                                elif len(value.shape) == 1:
                                    obs_tensor[key] = torch.FloatTensor(value).unsqueeze(0)
                                else:
                                    obs_tensor[key] = torch.FloatTensor(value).unsqueeze(0)
                            else:
                                obs_tensor[key] = torch.FloatTensor([[value]])
                        
                        # Register control agent if needed
                        if (env_idx, 0) not in self.meta_policy.control_agents:
                            self.meta_policy.register_control_agent(env_idx, 0)
                        
                        rnn_state_input = eval_meta_rnn_states.get((env_idx, 0), self.meta_policy.default_hidden_state.copy())
                        rnn_state_input = torch.FloatTensor(rnn_state_input).unsqueeze(0)
                        
                        with torch.no_grad():
                            # Handle available_actions shape: should be (1, action_dim)
                            # eval_available_actions shape: (n_eval_rollout_threads, num_agents, action_dim)
                            if eval_available_actions is not None:
                                # Extract for this specific environment and agent
                                avail_actions = eval_available_actions[env_idx, agent_id]  # Shape: (action_dim,)
                                
                                # Convert to numpy array if not already
                                if not isinstance(avail_actions, np.ndarray):
                                    avail_actions = np.array(avail_actions)
                                
                                # Ensure it's 1D: (action_dim,)
                                if avail_actions.ndim == 0:
                                    # Scalar, shouldn't happen but handle it
                                    avail_actions = np.array([avail_actions])
                                elif avail_actions.ndim > 1:
                                    # Multi-dimensional, flatten it
                                    avail_actions = avail_actions.flatten()
                                
                                # Convert to tensor: (action_dim,)
                                avail_actions_tensor = torch.FloatTensor(avail_actions)
                                
                                # Add batch dimension: (1, action_dim)
                                if avail_actions_tensor.dim() == 1:
                                    avail_actions_tensor = avail_actions_tensor.unsqueeze(0)
                                elif avail_actions_tensor.dim() > 2:
                                    # Too many dimensions, squeeze extra ones
                                    while avail_actions_tensor.dim() > 2:
                                        avail_actions_tensor = avail_actions_tensor.squeeze(0)
                                    if avail_actions_tensor.dim() == 1:
                                        avail_actions_tensor = avail_actions_tensor.unsqueeze(0)
                            else:
                                avail_actions_tensor = None
                            
                            action, rnn_state = self.meta_policy.policy.act(
                                obs_tensor,
                                rnn_state_input,
                                torch.FloatTensor(eval_masks[env_idx:env_idx+1, agent_id:agent_id+1]),
                                deterministic=not self.all_args.eval_stochastic,
                                available_actions=avail_actions_tensor,
                            )
                        meta_actions.append(_t2n(action).flatten().astype(np.int32))
                        eval_meta_rnn_states[(env_idx, 0)] = _t2n(rnn_state).squeeze(0)
                    
                    eval_actions.append(np.array(meta_actions))
                else:
                    # Agent 1: Adaptive policy
                    self.trainer[agent_id].prep_rollout()
                    agent_eval_obs = eval_obs_per_agent[agent_id]
                    
                    if isinstance(agent_eval_obs, list) and len(agent_eval_obs) > 0 and isinstance(agent_eval_obs[0], dict):
                        agent_eval_obs_dict = {key: np.stack([o[key] for o in agent_eval_obs]) for key in agent_eval_obs[0].keys()}
                    else:
                        agent_eval_obs_dict = agent_eval_obs
                    
                    eval_action, eval_rnn_state = self.trainer[agent_id].policy.act(
                        agent_eval_obs_dict,
                        eval_rnn_states[:, 0],  # Only agent 1 has RNN states
                        eval_masks[:, agent_id],
                        eval_available_actions[:, agent_id] if eval_available_actions is not None else None,
                        deterministic=not self.all_args.eval_stochastic,
                    )
                    eval_action = _t2n(eval_action)
                    eval_actions.append(eval_action)
                    eval_rnn_states[:, 0] = _t2n(eval_rnn_state)
            
            eval_actions = np.stack(eval_actions).transpose(1, 0, 2).astype(np.int32)
            
            # Step environment
            (
                eval_obs,
                _,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            
            # Process observations
            if self.use_hsp_dynamic:
                if isinstance(eval_obs, (list, tuple)) and len(eval_obs) > 0:
                    if isinstance(eval_obs[0], tuple):
                        eval_obs_per_agent = self._process_mixed_obs(eval_obs)
                        eval_slot_ids = self._extract_adaptive_slot_ids_from_raw_obs(eval_obs)
                    else:
                        eval_obs = np.stack(eval_obs)
                        eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                        eval_slot_ids = None
                else:
                    eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                    eval_slot_ids = None
            else:
                eval_obs = np.stack(eval_obs)
                eval_obs_per_agent = [eval_obs[:, agent_id] for agent_id in range(self.num_agents)]
                eval_slot_ids = None
            if self._use_adaptive_identity_plane() and len(eval_obs_per_agent) > 1 and isinstance(eval_obs_per_agent[1], np.ndarray):
                eval_obs_per_agent[1] = self._append_identity_plane_to_adaptive_obs(
                    eval_obs_per_agent[1], slot_ids=eval_slot_ids
                )
            
            eval_episode_rewards.append(eval_rewards)
            
            # Reset RNN states for done episodes
            # eval_rnn_states shape: (n_eval_rollout_threads, 1, recurrent_N, hidden_size) - only agent 1 has RNN
            # eval_dones shape: (n_eval_rollout_threads, num_agents) - both agents' done states
            # Use agent 1's done state (agent_id=1) to reset RNN states
            agent1_done = eval_dones[:, 1]  # Shape: (n_eval_rollout_threads,)
            eval_rnn_states[agent1_done] = np.zeros(
                (agent1_done.sum(), 1, self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            
            # Reset meta-policy RNN states for done episodes (agent 0)
            for env_idx in range(self.n_eval_rollout_threads):
                # eval_dones[env_idx] is array([False, False]) for 2 agents, check first agent's done state
                # In Overcooked, both agents have same done state (cooperative task)
                if eval_dones[env_idx, 0] or np.all(eval_dones[env_idx]):
                    eval_meta_rnn_states[(env_idx, 0)] = self.meta_policy.default_hidden_state.copy()
            
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)
        
        eval_episode_rewards = np.array(eval_episode_rewards)
        for eval_info in eval_infos:
            for a in range(self.num_agents):
                eval_env_infos[f"eval_ep_sparse_r_by_agent{a}"].append(eval_info["episode"]["ep_sparse_r_by_agent"][a])
                eval_env_infos[f"eval_ep_shaped_r_by_agent{a}"].append(eval_info["episode"]["ep_shaped_r_by_agent"][a])
                for i, k in enumerate(shaped_info_keys):
                    eval_env_infos[f"eval_ep_{k}_by_agent{a}"].append(
                        eval_info["episode"]["ep_category_r_by_agent"][a][i]
                    )
            eval_env_infos["eval_ep_sparse_r"].append(eval_info["episode"]["ep_sparse_r"])
            eval_env_infos["eval_ep_shaped_r"].append(eval_info["episode"]["ep_shaped_r"])
        
        eval_env_infos["eval_average_episode_rewards"] = np.sum(eval_episode_rewards, axis=0)
        logger.success(
            f'eval average sparse rewards {np.mean(eval_env_infos["eval_ep_sparse_r"]):.3f} {len(eval_env_infos["eval_ep_sparse_r"])} episodes, total num timesteps {total_num_steps}/{self.num_env_steps}'
        )
        
        self.log_env(eval_env_infos, total_num_steps)

    def save(self, step, save_critic: bool = False):
        # logger.info(f"save hsp periodic_{step}.pt")
        for agent_id in range(self.num_agents):
            # In meta-adaptive training: only save trainable agents (skip fixed meta-policy at agent 0)
            # In meta-policy training: save both agents (agent 0 = meta-policy, agent 1 = partner)
            # Check if this is meta-adaptive training (has meta_policy attribute)
            is_meta_adaptive = hasattr(self, 'meta_policy')
            
            if is_meta_adaptive:
                # Meta-adaptive training: only save trainable agents
                if hasattr(self, 'trainer_trainable') and len(self.trainer_trainable) > agent_id:
                    if not self.trainer_trainable[agent_id]:
                        logger.debug(f"Skipping save for agent {agent_id} (not trainable in meta-adaptive training)")
                        continue
            else:
                # Meta-policy training: save both agents (same as meta-adaptive saves agent 1)
                # Both agents should be trainable, but we save them regardless
                if hasattr(self, 'trainer_trainable') and len(self.trainer_trainable) > agent_id:
                    if not self.trainer_trainable[agent_id]:
                        logger.warning(f"Agent {agent_id} is not trainable in meta-policy training, but will still save it")
                        # Continue to save even if not trainable (for meta-policy training)
            
            if self.use_single_network:
                policy_model = self.trainer[agent_id].policy.model
                torch.save(
                    policy_model.state_dict(),
                    str(self.save_dir) + f"/model_agent{agent_id}_periodic_{step}.pt",
                )
            else:
                policy_actor = self.trainer[agent_id].policy.actor
                torch.save(
                    policy_actor.state_dict(),
                    str(self.save_dir) + f"/actor_agent{agent_id}_periodic_{step}.pt",
                )
                if save_critic:
                    policy_critic = self.trainer[agent_id].policy.critic
                    torch.save(
                        policy_critic.state_dict(),
                        str(self.save_dir) + f"/critic_agent{agent_id}_periodic_{step}.pt",
                    )
