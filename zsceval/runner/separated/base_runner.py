from bdb import Breakpoint
import copy
import importlib
import os
import pickle
from collections.abc import Iterable

import numpy as np
import torch
import wandb
from loguru import logger
from tensorboardX import SummaryWriter

from zsceval.utils.separated_buffer import SeparatedReplayBuffer

webhook_url = "slack hook url"

# Qs: How to eval


def _t2n(x):
    return x.detach().cpu().numpy()


def make_trainer_policy_cls(algorithm_name, use_single_network=False):
    algorithm_dict = {
        "rmappo": (
            "zsceval.algorithms.r_mappo.r_mappo.R_MAPPO",
            "zsceval.algorithms.r_mappo.algorithm.rMAPPOPolicy.R_MAPPOPolicy",
        ),
        "mappo": (
            "zsceval.algorithms.r_mappo.r_mappo.R_MAPPO",
            "zsceval.algorithms.r_mappo.algorithm.rMAPPOPolicy.R_MAPPOPolicy",
        ),
        "e3t": (
            "zsceval.algorithms.r_mappo.r_mappo_target.R_MAPPO_Target",
            "zsceval.algorithms.r_mappo.algorithm.rMAPPOPolicy_epsilon.R_MAPPOPolicy_Epsilon",
        ),
        "population": (
            "zsceval.algorithms.population.trainer_pool.TrainerPool",
            "zsceval.algorithms.population.policy_pool.PolicyPool",
        ),
        "mep": (
            "zsceval.algorithms.population.mep.MEP_Trainer",
            "zsceval.algorithms.population.policy_pool.PolicyPool",
        ),
        "adaptive": (
            "zsceval.algorithms.population.mep.MEP_Trainer",
            "zsceval.algorithms.population.policy_pool.PolicyPool",
        ),
        "traj": (
            "zsceval.algorithms.population.traj.Traj_Trainer",
            "zsceval.algorithms.population.policy_pool.PolicyPool",
        ),
    }

    if algorithm_name not in algorithm_dict:
        raise NotImplementedError

    train_algo_module, train_algo_class = algorithm_dict[algorithm_name][0].rsplit(".", 1)
    policy_module, policy_class = algorithm_dict[algorithm_name][1].rsplit(".", 1)

    TrainAlgo = getattr(importlib.import_module(train_algo_module), train_algo_class)
    Policy = getattr(importlib.import_module(policy_module), policy_class)

    return TrainAlgo, Policy


class Runner:
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = config["num_agents"]

        # parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_wandb = self.all_args.use_wandb
        self.use_render = self.all_args.use_render
        self.use_single_network = self.all_args.use_single_network
        self.recurrent_N = self.all_args.recurrent_N
        self.num_env_updates = self.all_args.num_env_updates #Shufan: add a self.num_env_updates, specific for hsp_dynamic
        self.use_hsp_dynamic = self.all_args.use_hsp_dynamic #Shufan: add a self.use_hsp_dynamic, specific for hsp_dynamic

        # interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # dir
        self.model_dir = self.all_args.model_dir

        if self.use_render:
            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / "gifs")
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir)
        else:
            if self.use_wandb:
                self.run_dir = self.save_dir = str(wandb.run.dir)
            else:
                self.run_dir = config["run_dir"]
                self.log_dir = str(self.run_dir / "logs")
                if not os.path.exists(self.log_dir):
                    os.makedirs(self.log_dir)
                self.writter = SummaryWriter(self.log_dir)
                self.save_dir = str(self.run_dir / "models")
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)

        TrainAlgo, Policy = make_trainer_policy_cls(self.algorithm_name, use_single_network=self.use_single_network)

        # dump policy config to allow loading population in yaml form
        share_observation_space = (
            self.envs.share_observation_space[0] if self.use_centralized_V else self.envs.observation_space[0]
        )

        logger.info(
            f"Action space {self.envs.action_space[0]}, Obs space {self.envs.observation_space[0].shape}, Share obs space {share_observation_space.shape}"
        )

        self.policy_config = (
            self.all_args,
            self.envs.observation_space[0],
            share_observation_space,
            self.envs.action_space[0],
        )
        policy_config_path = os.path.join(self.run_dir, "policy_config.pkl")
        pickle.dump(self.policy_config, open(policy_config_path, "wb"))
        print(f"Pickle dump policy config at {policy_config_path}")
        
        # Note: agent 1's config will be saved after policy creation (below)
        # to ensure we have the correct args with RNN settings
        
        if "store" in self.experiment_name:
            exit()

        if self.algorithm_name in ["population", "mep", "traj"]:
            # policy network
            self.policy = Policy(
                self.all_args,
                self.envs.observation_space[0],
                share_observation_space,
                self.envs.action_space[0],
                device=self.device,
            )

            if self.model_dir is not None:
                self.restore()

            # algorithm
            self.trainer = TrainAlgo(self.all_args, self.policy, device=self.device)
        else:
            use_meta_multi_head_selfplay = getattr(self.all_args, "use_meta_multi_head_selfplay", False)
            use_adaptive_s2_multi_head_meta = getattr(self.all_args, "use_adaptive_s2_multi_head_meta", False)
            if use_meta_multi_head_selfplay and self.num_agents == 2 and not use_adaptive_s2_multi_head_meta:
                # Shared-weight self-play: 双方共用同一 multi-head 策略，仅 head_id 不同
                share_observation_space = (
                    self.envs.share_observation_space[0]
                    if self.use_centralized_V
                    else self.envs.observation_space[0]
                )
                po = Policy(
                    self.all_args,
                    self.envs.observation_space[0],
                    share_observation_space,
                    self.envs.action_space[0],
                    device=self.device,
                )
                self.policy = [po, po]
                logger.info("use_meta_multi_head_selfplay: both agents share the same policy (shared-weight self-play)")
            else:
                self.policy = []
                agent1_args_for_config = None  # Store agent 1's args for config saving
            if not (use_meta_multi_head_selfplay and self.num_agents == 2) or use_adaptive_s2_multi_head_meta:
                for agent_id in range(self.num_agents):
                    share_observation_space = (
                        self.envs.share_observation_space[agent_id]
                        if self.use_centralized_V
                        else self.envs.observation_space[agent_id]
                    )
                    # Shufan: Configure different policy types for different agents--
                    # Agent 0: MAPPO (no RNN), Agent 1: R_MAPPO (with RNN)
                    if self.use_hsp_dynamic and agent_id == 0:
                        # Agent 0: Create args copy and disable RNN for MAPPO
                        agent_args = copy.deepcopy(self.all_args)
                        agent_args.use_recurrent_policy = False
                        agent_args.use_naive_recurrent_policy = False
                        agent_args.use_recurrent_critic = False
                        logger.info(f"Agent {agent_id}: Using MAPPO (no RNN)")
                    elif self.use_hsp_dynamic and agent_id == 1:
                        # Agent 1: Use original args with RNN enabled for R_MAPPO
                        agent_args = self.all_args
                        agent1_args_for_config = agent_args  # Store for config saving
                        logger.info(f"Agent {agent_id}: Using R_MAPPO (with RNN)")
                    else:
                        # Default: use original args
                        agent_args = self.all_args
                        if agent_id == 1:
                            agent1_args_for_config = agent_args  # Store for config saving
                    #-- Shufan: configure diversity loss for hsp_dynamic
                    # policy network
                    if self.algorithm_name in ["e3t"] and agent_id > 0:  # agent0 is the ego agent
                        po = Policy(
                            agent_args, # Shufan: agent_args = self.all_args 
                            self.envs.observation_space[agent_id],
                            share_observation_space,
                            self.envs.action_space[agent_id],
                            epsilon=self.all_args.epsilon,
                            device=self.device,
                        )
                    else:
                        po = Policy(
                            agent_args, # Shufan: agent_args = self.all_args for other methods, agent_args = self.all_args replace with rnn config for hsp_dynamic
                            self.envs.observation_space[agent_id],
                            share_observation_space,
                            self.envs.action_space[agent_id],
                            device=self.device,
                        )
                    self.policy.append(po)
                    
                    # Save agent 1's config after policy creation (to ensure correct RNN settings)
                    if agent_id == 1 and self.num_agents > 1:
                        share_observation_space_agent1 = (
                            self.envs.share_observation_space[1] if self.use_centralized_V else self.envs.observation_space[1]
                        )
                        agent1_policy_config = (
                            agent_args,  # Use agent_args which has correct RNN settings
                            self.envs.observation_space[1],
                            share_observation_space_agent1,
                            self.envs.action_space[1],
                        )
                        agent1_config_path = os.path.join(self.run_dir, "agent1_policy_config.pkl")
                        pickle.dump(agent1_policy_config, open(agent1_config_path, "wb"))
                        print(f"Pickle dump agent 1 policy config at {agent1_config_path}")

            if self.model_dir is not None:
                self.restore()

            self.trainer = []
            self.buffer = []
            self.trainer_trainable = []
            for agent_id in range(self.num_agents):
                # Shufan: Use agent-specific args for trainer--
                if self.use_hsp_dynamic and agent_id == 0:
                    # Agent 0: Use args without RNN
                    agent_args = copy.deepcopy(self.all_args)
                    agent_args.use_recurrent_policy = False
                    agent_args.use_naive_recurrent_policy = False
                    agent_args.use_recurrent_critic = False
                elif self.use_hsp_dynamic and agent_id == 1:
                    # Agent 1: Use original args with RNN
                    agent_args = self.all_args
                else:
                    agent_args = self.all_args
                #--Shufan: use agent-specific args for trainer--
                # algorithm
                if self.algorithm_name in ["e3t"]:
                    if agent_id > 0:
                        tr = TrainAlgo(
                            agent_args, # Shufan: agent_args = self.all_args for other methods, agent_args = self.all_args replace with rnn config for hsp_dynamic
                            self.policy[agent_id],
                            self.policy[0],
                            device=self.device,
                        )
                        self.trainer_trainable.append(False)
                    else:
                        tr = TrainAlgo(
                            agent_args, # Shufan: agent_args = self.all_args for other methods, agent_args = self.all_args replace with rnn config for hsp_dynamic
                            self.policy[agent_id],
                            None,
                            device=self.device,
                        )
                        self.trainer_trainable.append(True)
                else:
                    tr = TrainAlgo(agent_args, self.policy[agent_id], device=self.device) # Shufan: agent_args = self.all_args for other methods, agent_args = self.all_args replace with rnn config for hsp_dynamic
                    self.trainer_trainable.append(True)
                # buffer
                share_observation_space = (
                    self.envs.share_observation_space[agent_id]
                    if self.use_centralized_V
                    else self.envs.observation_space[agent_id]
                )
                # Shufan: Use agent-specific args for buffer (important for RNN settings)--
                if self.use_hsp_dynamic and agent_id == 0:
                    # Agent 0: Use args without RNN
                    buffer_args = copy.deepcopy(self.all_args)
                    buffer_args.use_recurrent_policy = False
                    buffer_args.use_naive_recurrent_policy = False
                    buffer_args.use_recurrent_critic = False
                elif self.use_hsp_dynamic and agent_id == 1:
                    # Agent 1: Use original args with RNN
                    buffer_args = self.all_args
                else:
                    buffer_args = self.all_args
                #--Shufan: use agent-specific args for buffer--
                # print("Base runner", agent_id, share_observation_space)
                bu = SeparatedReplayBuffer(
                    buffer_args, # Shufan: buffer_args = self.all_args for other methods, buffer_args = self.all_args replace with rnn config for hsp_dynamic
                    self.envs.observation_space[agent_id],
                    share_observation_space,
                    self.envs.action_space[agent_id],
                )
                self.buffer.append(bu)
                self.trainer.append(tr)

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            if not self.trainer_trainable[agent_id]:
                continue
            self.trainer[agent_id].prep_rollout()
            
            # Handle share_obs format (dict or array)
            if self.buffer[agent_id].share_obs_is_dict:
                # share_obs is a dict: {key: array[episode_length+1, n_rollout_threads, ...]}
                share_obs_last = {key: self.buffer[agent_id].share_obs[key][-1] for key in self.buffer[agent_id].share_obs.keys()}
            else:
                # share_obs is an array
                share_obs_last = self.buffer[agent_id].share_obs[-1]
            
            next_value = self.trainer[agent_id].policy.get_values(
                share_obs_last,
                self.buffer[agent_id].rnn_states_critic[-1],
                self.buffer[agent_id].masks[-1],
            )
            next_value = _t2n(next_value)
            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self, num_steps: int = 0):
        use_meta_multi_head_selfplay = getattr(self.all_args, "use_meta_multi_head_selfplay", False)
        if (
            use_meta_multi_head_selfplay
            and self.num_agents == 2
            and self.trainer_trainable[0]
            and self.trainer_trainable[1]
            and hasattr(self.trainer[0], "train_joint")
        ):
            # Joint update: one backward + step for (loss_0 + loss_1) per mini-batch to reduce head conflict
            self.trainer[0].prep_training()
            self.trainer[0].adapt_entropy_coef(num_steps)
            train_info = self.trainer[0].train_joint(self.buffer[0], self.buffer[1])
            train_infos = [train_info, train_info]
            for agent_id in range(self.num_agents):
                if agent_id < len(self.buffer) and self.buffer[agent_id] is not None:
                    self.buffer[agent_id].after_update()
            self.log_system()
            return train_infos
        train_infos = []
        for agent_id in range(self.num_agents):
            if not self.trainer_trainable[agent_id]:
                # Agent is not trainable (e.g., uses fixed policy like meta-policy)
                # Only call update_from_source() if the trainer has this method
                # (e.g., R_MAPPO_Target), otherwise skip (e.g., R_MAPPO with fixed policy)
                if hasattr(self.trainer[agent_id], 'update_from_source'):
                    # logger.info("train: update_from_source")
                    self.trainer[agent_id].update_from_source()
                train_info = {}
            else:
                self.trainer[agent_id].prep_training()
                self.trainer[agent_id].adapt_entropy_coef(num_steps)
                train_info = self.trainer[agent_id].train(self.buffer[agent_id])
            train_infos.append(train_info)
            # Only call after_update() if buffer exists (Agent 0 may not have buffer in meta-adaptive training)
            if agent_id < len(self.buffer) and self.buffer[agent_id] is not None:
                br_train_idx = getattr(self, "br_train_idx", None)
                if br_train_idx is not None and agent_id != br_train_idx:
                    continue
                self.buffer[agent_id].after_update()
        self.log_system()
        return train_infos

    def save(self, steps=None, save_critic: bool = False):
        postfix = f"_{steps}.pt" if steps else ".pt"
        for agent_id in range(self.num_agents):
            if self.use_single_network:
                policy_model = self.trainer[agent_id].policy.model
                torch.save(
                    policy_model.state_dict(),
                    str(self.save_dir) + "/model_agent" + str(agent_id) + postfix,
                )
            else:
                policy_actor = self.trainer[agent_id].policy.actor
                torch.save(
                    policy_actor.state_dict(),
                    str(self.save_dir) + "/actor_agent" + str(agent_id) + postfix,
                )
                if save_critic:
                    policy_critic = self.trainer[agent_id].policy.critic
                    torch.save(
                        policy_critic.state_dict(),
                        str(self.save_dir) + "/critic_agent" + str(agent_id) + postfix,
                    )

    def restore(self):
        for agent_id in range(self.num_agents):
            if self.use_single_network:
                policy_model_state_dict = torch.load(str(self.model_dir) + "/model_agent" + str(agent_id) + ".pt")
                self.policy[agent_id].model.load_state_dict(policy_model_state_dict)
            else:
                policy_actor_state_dict = torch.load(str(self.model_dir) + "/actor_agent" + str(agent_id) + ".pt")
                self.policy[agent_id].actor.load_state_dict(policy_actor_state_dict)
                if not self.use_render:
                    policy_critic_state_dict = torch.load(str(self.model_dir) + "/critic_agent" + str(agent_id) + ".pt")
                    self.policy[agent_id].critic.load_state_dict(policy_critic_state_dict)

    def log_train(self, train_infos, total_num_steps):
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                if isinstance(v, Iterable):
                    if len(v) == 0:
                        continue
                    v = np.mean(v)
                agent_k = f"train/agent{agent_id}/{k}"
                if self.use_wandb:
                    wandb.log({agent_k: v}, step=total_num_steps)
                elif hasattr(self, 'writter') and self.writter is not None:
                    self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)
                # If neither wandb nor writter is available, skip logging (e.g., when use_render=True)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if isinstance(v, Iterable):
                if len(v) == 0:
                    continue
                v = np.mean(v)
                if self.use_wandb:
                    wandb.log({k: v}, step=total_num_steps)
                elif hasattr(self, 'writter') and self.writter is not None:
                    self.writter.add_scalars(k, {k: v}, total_num_steps)
                # If neither wandb nor writter is available, skip logging (e.g., when use_render=True)

    def log_system(self):
        pass
        # RRAM
        # mem = psutil.virtual_memory()
        # total_mem = float(mem.total) / 1024 / 1024 / 1024
        # used_mem = float(mem.used) / 1024 / 1024 / 1024
        # if used_mem / total_mem > 0.95:
        #     slack = slackweb.Slack(url=webhook_url)
        #     host_name = socket.gethostname()
        #     slack.notify(
        #         text="Host {}: occupied memory is *{:.2f}*%!".format(
        #             host_name, used_mem / total_mem * 100
        #         )
        #     )
