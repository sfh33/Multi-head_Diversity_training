"""
Modified from OpenAI Baselines code to work with multi-agent envs
"""

import multiprocessing as mp
from abc import ABC, abstractmethod
from multiprocessing import Pipe, Process
from typing import List, Tuple, Union

import cloudpickle
import numpy as np
import psutil

from zsceval.utils.util import tile_images


class CloudpickleWrapper:
    """
    Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
    """

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        self.x = cloudpickle.loads(ob)


class ShareVecEnv(ABC):
    """
    An abstract asynchronous, vectorized environment.
    Used to batch data from multiple copies of an environment, so that
    each observation becomes an batch of observations, and expected action is a batch of actions to
    be applied per-environment.
    """

    closed = False
    viewer = None

    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(self, num_envs, observation_space, share_observation_space, action_space):
        self.num_envs = num_envs
        self.observation_space = observation_space
        self.share_observation_space = share_observation_space
        self.action_space = action_space

    @abstractmethod
    def reset(self):
        """
        Reset all the environments and return an array of
        observations, or a dict of observation arrays.

        If step_async is still doing work, that work will
        be cancelled and step_wait() should not be called
        until step_async() is invoked again.
        """

    @abstractmethod
    def step_async(self, actions):
        """
        Tell all the environments to start taking a step
        with the given actions.
        Call step_wait() to get the results of the step.

        You should not call this if a step_async run is
        already pending.
        """

    @abstractmethod
    def step_wait(self):
        """
        Wait for the step taken with step_async().

        Returns (obs, rews, dones, infos):
         - obs: an array of observations, or a dict of
                arrays of observations.
         - rews: an array of rewards
         - dones: an array of "episode done" booleans
         - infos: a sequence of info objects
        """

    def close_extras(self):
        """
        Clean up the  extra resources, beyond what's in this base class.
        Only runs when not self.closed.
        """

    def close(self):
        if self.closed:
            return
        if self.viewer is not None:
            self.viewer.close()
        self.close_extras()
        self.closed = True

    def step(self, actions):
        """
        Step the environments synchronously.

        This is available for backwards compatibility.
        """
        self.step_async(actions)
        return self.step_wait()

    def render(self, mode="human"):
        imgs = self.get_images()
        bigimg = tile_images(imgs)
        if mode == "human":
            self.get_viewer().imshow(bigimg)
            return self.get_viewer().isopen
        elif mode == "rgb_array":
            return bigimg
        else:
            raise NotImplementedError

    def get_images(self):
        """
        Return RGB images from each environment
        """
        raise NotImplementedError

    @property
    def unwrapped(self):
        if isinstance(self, VecEnvWrapper):
            return self.venv.unwrapped
        else:
            return self

    def get_viewer(self):
        if self.viewer is None:
            from gym.envs.classic_control import rendering

            self.viewer = rendering.SimpleImageViewer()
        return self.viewer


def worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, done, info = env.step(data)

            if "bool" in done.__class__.__name__:
                if done:
                    ob = env.reset()
            else:
                if np.all(done):
                    ob = env.reset()

            remote.send((ob, reward, done, info))
        elif cmd == "reset":
            ob = env.reset()
            remote.send(ob)
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "get_max_step":
            remote.send(env.max_steps)
        elif cmd == "anneal_reward_shaping_factor":
            env.anneal_reward_shaping_factor(data)
        elif cmd == "reset_featurize_type":
            env.reset_featurize_type(data)
        else:
            raise NotImplementedError


class GuardSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
        self.ps = [
            Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            # MARK
            p.daemon = False  # could cause zombie process
            p.start()
        for remote in self.work_remotes:
            remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        obs = [remote.recv() for remote in self.remotes]
        return np.stack(obs)

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True


class SubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
        self.ps = [
            Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            # MARK
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        obs = [remote.recv() for remote in self.remotes]
        return np.stack(obs)

    def get_max_step(self):
        for remote in self.remotes:
            remote.send(("get_max_step", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True

    def render(self, mode="rgb_array"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame = [remote.recv() for remote in self.remotes]
            return np.stack(frame)

    def anneal_reward_shaping_factor(self, steps):
        for remote, step in zip(self.remotes, steps):
            remote.send(("anneal_reward_shaping_factor", step))

    def reset_featurize_type(self, featurize_types):
        for remote, featurize_type in zip(self.remotes, featurize_types):
            remote.send(("reset_featurize_type", featurize_type))


# Add s_ob and available_actions compared to worker
def shareworker(remote, parent_remote, env_fn_wrapper, worker_id: int = None):
    parent_remote.close()
    env = env_fn_wrapper.x()
    if worker_id is not None:
        psutil.Process().cpu_affinity([worker_id])
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, s_ob, reward, done, info, available_actions = env.step(data)
            if "bool" in done.__class__.__name__:
                if done:
                    ob, s_ob, available_actions = env.reset()
            else:
                if np.all(done):
                    ob, s_ob, available_actions = env.reset()

            remote.send((ob, s_ob, reward, done, info, available_actions))
        elif cmd == "reset":
            ob, s_ob, available_actions = env.reset()
            remote.send((ob, s_ob, available_actions))
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "render_vulnerability":
            fr = env.render_vulnerability(data)
            remote.send(fr)
        elif cmd == "anneal_reward_shaping_factor":
            env.anneal_reward_shaping_factor(data)
        elif cmd == "reset_featurize_type":
            env.reset_featurize_type(data)
        elif cmd == "load_policy":
            env.load_policy(data)
        elif cmd == "get_agent_pos_and_ors":
            agent_ids = data
            remote.send(
                [
                    env.base_env.state.players[int(agent_id)].pos_and_or
                    for agent_id in agent_ids
                ]
            )
        else:
            raise NotImplementedError


class ShareSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
        least_used_cpus = sorted(
            [(c_i, c_percent) for c_i, c_percent in enumerate(psutil.cpu_percent(10, percpu=True))],
            key=lambda x: x[1],
        )
        least_used_cpus = [x[0] for x in least_used_cpus]

        self.ps = [
            Process(
                target=shareworker,
                args=(
                    work_remote,
                    remote,
                    CloudpickleWrapper(env_fn),
                    least_used_cpus[work_id % psutil.cpu_count()],
                ),
            )
            for work_id, (work_remote, remote, env_fn) in enumerate(zip(self.work_remotes, self.remotes, env_fns))
        ]
        for p in self.ps:
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        recveds = [remote.poll() for remote in self.remotes]
        while sum(recveds) == 0:
            recveds = [remote.poll() for remote in self.remotes]
        results = [remote.recv() for remote in self.remotes]

        self.waiting = False
        obs, share_obs, rews, dones, infos, available_actions = zip(*results)
        return (
            obs,
            np.stack(share_obs),
            np.stack(rews),
            np.stack(dones),
            infos,
            np.stack(available_actions),
        )

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        results = [remote.recv() for remote in self.remotes]
        obs, share_obs, available_actions = zip(*results)
        return obs, np.stack(share_obs), np.stack(available_actions)

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def anneal_reward_shaping_factor(self, steps):
        for remote, step in zip(self.remotes, steps):
            remote.send(("anneal_reward_shaping_factor", step))

    def reset_featurize_type(self, featurize_types):
        for remote, featurize_type in zip(self.remotes, featurize_types):
            remote.send(("reset_featurize_type", featurize_type))

    def load_policy(self, load_policy_cfgs):
        for remote, load_policy_cfg in zip(self.remotes, load_policy_cfgs):
            remote.send(("load_policy", load_policy_cfg))

    def get_agent_pos_and_ors(self, env_agent_pairs):
        by_env: dict[int, list[tuple[int, int]]] = {}
        for i, (env_idx, agent_idx) in enumerate(env_agent_pairs):
            by_env.setdefault(int(env_idx), []).append((i, int(agent_idx)))
        result = [None] * len(env_agent_pairs)
        for env_idx, items in by_env.items():
            agent_ids = [agent_idx for _, agent_idx in items]
            self.remotes[env_idx].send(("get_agent_pos_and_ors", agent_ids))
            pos_list = self.remotes[env_idx].recv()
            for (out_i, _), pos in zip(items, pos_list):
                result[out_i] = pos
        return result

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True

    def render(self, mode="rgb_array"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame = [remote.recv() for remote in self.remotes]
            return np.stack(frame)


# Batch Worker
def dummyvecenvworker(remote, parent_remote, env_fns_wrapper: CloudpickleWrapper, worker_id: int = None):
    parent_remote.close()
    env_fns = env_fns_wrapper.x
    share_dummy_vecenv = ShareDummyVecEnv(env_fns)
    # logger.debug("dummyvecenvworker start")
    if worker_id is not None:
        psutil.Process().cpu_affinity([worker_id])
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, s_ob, reward, done, info, available_actions = share_dummy_vecenv.step(data)
            remote.send((ob, s_ob, reward, done, info, available_actions))
        elif cmd == "reset":
            ob, s_ob, available_actions = share_dummy_vecenv.reset()
            remote.send((ob, s_ob, available_actions))
            # logger.debug("dummyvecenvworker reset")
        elif cmd == "reset_task":
            ob = share_dummy_vecenv.reset_task()
            remote.send(ob)
        # Shufan: reset the w0 and lambda--
        elif cmd == "sample_hsp_dynamic_params":
            # data can be (num_groups, training_progress) or just num_groups
            if isinstance(data, tuple):
                num_groups, training_progress = data
            else:
                num_groups, training_progress = data, None
            params = share_dummy_vecenv.sample_hsp_dynamic_params(num_groups=num_groups, training_progress=training_progress)
            remote.send(params)

        elif cmd == "apply_hsp_dynamic_params":
            params = share_dummy_vecenv.apply_hsp_dynamic_params(data)
            remote.send(params)
        
        elif cmd == "get_hsp_dynamic_params":
            # data is a list of environment indices within this batch
            params = share_dummy_vecenv.get_hsp_dynamic_params(data)
            remote.send(params)

        #--Shufan: reset the w0 and lambda
        elif cmd == "render":
            if data == "rgb_array":
                fr = share_dummy_vecenv.render(mode=data)
                remote.send(fr)
            elif data == "human":
                share_dummy_vecenv.render(mode=data)
        elif cmd == "render_env":
            # data = (mode, local_env_index) — render only one env in this batch
            mode, local_idx = data
            if 0 <= local_idx < len(share_dummy_vecenv.envs):
                share_dummy_vecenv.envs[local_idx].render(mode=mode)
        elif cmd == "close":
            share_dummy_vecenv.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send(
                (
                    share_dummy_vecenv.observation_space,
                    share_dummy_vecenv.share_observation_space,
                    share_dummy_vecenv.action_space,
                )
            )
        elif cmd == "anneal_reward_shaping_factor":
            share_dummy_vecenv.anneal_reward_shaping_factor(data)
        elif cmd == "reset_featurize_type":
            share_dummy_vecenv.reset_featurize_type(data)
        elif cmd == "load_policy":
            share_dummy_vecenv.load_policy(data)
        elif cmd == "get_agent_pos_and_ors":
            remote.send(share_dummy_vecenv.get_agent_pos_and_ors(data))
        elif cmd == "update_max_return":
            share_dummy_vecenv.update_max_return(data)
        else:
            raise NotImplementedError


class ShareSubprocDummyBatchVecEnv(ShareVecEnv):
    def __init__(self, env_fns, dummy_batch_size: int = 1, spaces=None):
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        assert nenvs % dummy_batch_size == 0
        nbatchs = nenvs // dummy_batch_size
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nbatchs)])
        self.dummy_batch_size = dummy_batch_size
        self.nbatchs = nbatchs

        env_fn_batchs = self._split_batch(env_fns)

        least_used_cpus = sorted(
            [(c_i, c_percent) for c_i, c_percent in enumerate(psutil.cpu_percent(10, percpu=True))],
            key=lambda x: x[1],
        )
        least_used_cpus = [x[0] for x in least_used_cpus]

        self.ps = [
            Process(
                target=dummyvecenvworker,
                args=(
                    work_remote,
                    remote,
                    CloudpickleWrapper(env_fn_batch),
                    least_used_cpus[work_id % psutil.cpu_count()],
                ),
            )
            for work_id, (work_remote, remote, env_fn_batch) in enumerate(
                zip(self.work_remotes, self.remotes, env_fn_batchs)
            )
        ]
        for p_i, p in enumerate(self.ps):
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()

        for remote in self.work_remotes:
            remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        super().__init__(len(env_fns), observation_space, share_observation_space, action_space)

    def _split_batch(self, data: List):
        return [data[i : i + self.dummy_batch_size] for i in range(0, len(data), self.dummy_batch_size)]

    def _merge_batch(self, data: List[Union[Tuple, List]]):
        return sum(data[1:], start=data[0])

    def step_async(self, actions):
        action_batchs = self._split_batch(actions)
        for remote, action_batch in zip(self.remotes, action_batchs):
            remote.send(("step", action_batch))
        self.waiting = True

    def step_wait(self):
        result_batchs = [remote.recv() for remote in self.remotes]
        self.waiting = False
        (
            obs_batchs,
            share_obs_batchs,
            rew_batchs,
            done_batchs,
            info_batchs,
            available_actions_batchs,
        ) = zip(*result_batchs)
        return (
            self._merge_batch(obs_batchs),
            np.vstack(share_obs_batchs),
            np.vstack(rew_batchs),
            np.vstack(done_batchs),
            self._merge_batch(info_batchs),
            np.vstack(available_actions_batchs),
        )

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        result_batchs = [remote.recv() for remote in self.remotes]
        obs_batchs, share_obs_batchs, available_actions_batchs = zip(*result_batchs)
        return (
            self._merge_batch(obs_batchs),
            np.vstack(share_obs_batchs),
            np.vstack(available_actions_batchs),
        )

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return self._merge_batch([remote.recv() for remote in self.remotes])
    
    #Shufan: reset the environment weight and lambda--
    def reset_hsp_dynamic_params(self, num_groups=None, training_progress=None):
        """
        Reset HSP dynamic parameters by sampling new (w, lambda) groups.
        
        Args:
            num_groups: int, optional
                Number of distinct (w, lambda) groups to sample.
                If None, uses the environment's num_initial_state.
            training_progress: float, optional
                Training progress (0.0 to 1.0) for stage-based sampling strategy.
        """
        # for remote in self.remotes:
        #     remote.send(("reset_hsp_dynamic_params", None))
        # for remote in self.remotes:
        #     remote.recv()
        # 1) 让第一个 worker 采样 num_groups 组参数
        self.remotes[0].send(("sample_hsp_dynamic_params", (num_groups, training_progress)))
        sampled_params = self.remotes[0].recv()   # list of (w0, lam0) with length = num_groups

        # 2) 构造整个 n_rollout_threads 长度的参数列表
        # params may be (w0, lam0), (w0, lam0, head_id), (w0, lam0, h0, h1), or (w0_a0, w0_a1, lam0, h0, h1)
        full_params = []
        for env_idx in range(self.num_envs):
            param_idx = env_idx % len(sampled_params)
            p = sampled_params[param_idx]
            if len(p) >= 5:
                full_params.append((np.copy(p[0]), np.copy(p[1]), p[2], p[3], p[4]))
            elif len(p) >= 4:
                full_params.append((np.copy(p[0]), p[1], p[2], p[3]))
            elif len(p) > 2:
                full_params.append((np.copy(p[0]), p[1], p[2]))
            else:
                full_params.append((np.copy(p[0]), p[1]))

        # 3) 按 batch 拆分并送到各 worker，命令用 apply
        param_batches = self._split_batch(full_params)
        for remote, param_batch in zip(self.remotes, param_batches):
            remote.send(("apply_hsp_dynamic_params", param_batch))
        for remote in self.remotes:
            remote.recv()

    def apply_hsp_dynamic_params(self, sampled=None):
        """
        Apply fixed w0 and lambda to all environments.
        
        Args:
            sampled: tuple (w0, lam0) where w0 is numpy array and lam0 is float.
                    If None, raises ValueError.
        """
        if sampled is None:
            raise ValueError("apply_hsp_dynamic_params requires sampled parameter (w0, lam0)")
        
        w0, lam0 = sampled
        # Make sure w0 is a numpy array
        w0 = np.array(w0, copy=True)
        lam0 = float(lam0)
        
        # Create the same parameters for all environments
        # Use self.num_envs (from ShareVecEnv base class) to get total number of environments
        full_params = [(np.copy(w0), lam0) for _ in range(self.num_envs)]
        
        # Split into batches and send to workers
        param_batches = self._split_batch(full_params)
        for remote, param_batch in zip(self.remotes, param_batches):
            remote.send(("apply_hsp_dynamic_params", param_batch))
        for remote in self.remotes:
            remote.recv()
        
       
    #--Shufan: reset the environment weight and lambda

    def anneal_reward_shaping_factor(self, steps):
        step_batchs = self._split_batch(steps)
        for remote, step_batch in zip(self.remotes, step_batchs):
            remote.send(("anneal_reward_shaping_factor", step_batch))

    def reset_featurize_type(self, featurize_types):
        featurize_type_batchs = self._split_batch(featurize_types)
        for remote, featurize_type_batch in zip(self.remotes, featurize_type_batchs):
            remote.send(("reset_featurize_type", featurize_type_batch))
    
    def get_hsp_dynamic_params(self, env_indices):
        """
        Get HSP dynamic parameters from specified environments.
        
        Args:
            env_indices: list of int
                Global environment indices (0 to num_envs-1)
        
        Returns:
            List of tuples (w0, lam0, curr_w0) for each requested environment, in the same order as env_indices.
        """
        # Create a result list with None placeholders
        result = [None] * len(env_indices)
        
        # Group env_indices by batch
        for batch_idx, remote in enumerate(self.remotes):
            batch_start = batch_idx * self.dummy_batch_size
            batch_end = batch_start + self.dummy_batch_size
            
            # Find env indices that belong to this batch and their positions in env_indices
            batch_info = []
            for pos, idx in enumerate(env_indices):
                if batch_start <= idx < batch_end:
                    local_idx = idx - batch_start
                    batch_info.append((pos, local_idx))
            
            if batch_info:
                # Extract local indices for this batch
                local_indices = [local_idx for _, local_idx in batch_info]
                # Query this batch
                remote.send(("get_hsp_dynamic_params", local_indices))
                batch_params = remote.recv()
                
                # Map results back to original positions
                for (pos, _), params in zip(batch_info, batch_params):
                    result[pos] = params
        
        return result

    def load_policy(self, load_policy_cfgs):
        load_policy_cfg_batchs = self._split_batch(load_policy_cfgs)
        for remote, load_policy_cfg_batch in zip(self.remotes, load_policy_cfg_batchs):
            remote.send(("load_policy", load_policy_cfg_batch))

    def get_agent_pos_and_ors(self, env_agent_pairs):
        """Return player.pos_and_or for each global (env_idx, agent_idx) pair."""
        if not env_agent_pairs:
            return []
        result = [None] * len(env_agent_pairs)
        by_batch: dict[int, list[tuple[int, int, int]]] = {}
        for out_pos, (env_idx, agent_idx) in enumerate(env_agent_pairs):
            env_idx = int(env_idx)
            agent_idx = int(agent_idx)
            batch_idx = env_idx // self.dummy_batch_size
            local_idx = env_idx % self.dummy_batch_size
            by_batch.setdefault(batch_idx, []).append((out_pos, local_idx, agent_idx))

        for batch_idx, items in by_batch.items():
            local_pairs = [(local_idx, agent_idx) for _, local_idx, agent_idx in items]
            self.remotes[batch_idx].send(("get_agent_pos_and_ors", local_pairs))
            pos_list = self.remotes[batch_idx].recv()
            for (out_pos, _, _), pos in zip(items, pos_list):
                result[out_pos] = pos
        return result

    def update_max_return(self, max_returns):
        max_return_batchs = self._split_batch(max_returns)
        for remote, max_return_batch in zip(self.remotes, max_return_batchs):
            remote.send(("update_max_return", max_return_batch))

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True

    def render(self, mode: str = "rgb_array"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame_batchs = [remote.recv() for remote in self.remotes]
            return np.stack(frame_batchs)

    def render_env_i(self, mode: str = "human", env_index: int = 0):
        """Render only the environment at env_index (saves video for one (w0, lambda) group)."""
        batch_idx = env_index // self.dummy_batch_size
        local_idx = env_index % self.dummy_batch_size
        if batch_idx < len(self.remotes):
            self.remotes[batch_idx].send(("render_env", (mode, local_idx)))


# No available_actions and s_ob compared to shareworker
def infoworker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, done, info = env.step(data)
            if "bool" in done.__class__.__name__:
                if done:
                    ob, info = env.reset()
            else:
                if np.all(done):
                    ob, info = env.reset()
            remote.send((ob, reward, done, info))
        elif cmd == "reset":
            ob, info = env.reset()
            remote.send((ob, info))
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "get_short_term_goal":
            fr = env.get_short_term_goal(data)
            remote.send(fr)
        else:
            raise NotImplementedError


class InfoSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        # self.envs = [fn() for fn in env_fns]

        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self._mp_ctx = mp.get_context("forkserver")
        self.remotes, self.work_remotes = zip(*[self._mp_ctx.Pipe(duplex=True) for _ in range(nenvs)])

        self.ps = [
            self._mp_ctx.Process(
                target=infoworker,
                args=(work_remote, remote, CloudpickleWrapper(env_fn)),
            )
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]

        for p in self.ps:
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        results = [remote.recv() for remote in self.remotes]
        obs, infos = zip(*results)
        return np.stack(obs), np.stack(infos)

    def get_short_term_goal(self, data):
        for remote, da in zip(self.remotes, data):
            remote.send(("get_short_term_goal", da))
        return np.stack([remote.recv() for remote in self.remotes])

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True

    def render(self, mode="human"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame = [remote.recv() for remote in self.remotes]
            return np.stack(frame)


def choosesimpleworker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, done, info = env.step(data)
            remote.send((ob, reward, done, info))
            # Qs: why not reset?
        elif cmd == "reset":
            ob = env.reset(data)
            remote.send(ob)
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "get_max_step":
            remote.send(env.max_steps)
        else:
            raise NotImplementedError


class ChooseSimpleSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
        self.ps = [
            Process(
                target=choosesimpleworker,
                args=(work_remote, remote, CloudpickleWrapper(env_fn)),
            )
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self, reset_choose):
        for remote, choose in zip(self.remotes, reset_choose):
            remote.send(("reset", choose))
        obs = [remote.recv() for remote in self.remotes]
        return np.stack(obs)

    def render(self, mode="rgb_array"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame = [remote.recv() for remote in self.remotes]
            return np.stack(frame)

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def get_max_step(self):
        for remote in self.remotes:
            remote.send(("get_max_step", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True


def chooseworker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, s_ob, reward, done, info, available_actions = env.step(data)
            remote.send((ob, s_ob, reward, done, info, available_actions))
        elif cmd == "reset":
            ob, s_ob, available_actions = env.reset(data)
            remote.send((ob, s_ob, available_actions))
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "anneal_reward_shaping_factor":
            env.anneal_reward_shaping_factor(data)
        elif cmd == "reset_featurize_type":
            env.reset_featurize_type(data)
        else:
            raise NotImplementedError


def chooseworker_aff(remote, parent_remote, env_fn_wrapper, worker_id: int = None):
    parent_remote.close()
    env = env_fn_wrapper.x()
    if worker_id is not None:
        psutil.Process().cpu_affinity([worker_id])
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, s_ob, reward, done, info, available_actions = env.step(data)
            remote.send((ob, s_ob, reward, done, info, available_actions))
        elif cmd == "reset":
            ob, s_ob, available_actions = env.reset(data)
            remote.send((ob, s_ob, available_actions))
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "anneal_reward_shaping_factor":
            env.anneal_reward_shaping_factor(data)
        elif cmd == "reset_featurize_type":
            env.reset_featurize_type(data)
        else:
            raise NotImplementedError


class ChooseSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])

        least_used_cpus = sorted(
            [(c_i, c_percent) for c_i, c_percent in enumerate(psutil.cpu_percent(10, percpu=True))],
            key=lambda x: x[1],
        )
        least_used_cpus = [x[0] for x in least_used_cpus]

        self.ps = [
            Process(
                target=chooseworker_aff,
                args=(
                    work_remote,
                    remote,
                    CloudpickleWrapper(env_fn),
                    least_used_cpus[work_id % psutil.cpu_count()],
                ),
            )
            for work_id, (work_remote, remote, env_fn) in enumerate(zip(self.work_remotes, self.remotes, env_fns))
        ]
        for p in self.ps:
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, share_obs, rews, dones, infos, available_actions = zip(*results)
        return (
            obs,
            np.stack(share_obs),
            np.stack(rews),
            np.stack(dones),
            infos,
            np.stack(available_actions),
        )

    def reset(self, reset_choose):
        for remote, choose in zip(self.remotes, reset_choose):
            remote.send(("reset", choose))
        results = [remote.recv() for remote in self.remotes]
        obs, share_obs, available_actions = zip(*results)
        return obs, np.stack(share_obs), np.stack(available_actions)

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def anneal_reward_shaping_factor(self, steps):
        for remote, step in zip(self.remotes, steps):
            remote.send(("anneal_reward_shaping_factor", step))

    def reset_featurize_type(self, featurize_types):
        for remote, featurize_type in zip(self.remotes, featurize_types):
            remote.send(("reset_featurize_type", featurize_type))

    def render(self, mode="rgb_array"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame = [remote.recv() for remote in self.remotes]
            return np.stack(frame)

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True


def chooseguardworker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, done, info = env.step(data)
            remote.send((ob, reward, done, info))
        elif cmd == "reset":
            ob = env.reset(data)
            remote.send(ob)
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        else:
            raise NotImplementedError


class ChooseGuardSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
        self.ps = [
            Process(
                target=chooseguardworker,
                args=(work_remote, remote, CloudpickleWrapper(env_fn)),
            )
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            p.daemon = False  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self, reset_choose):
        for remote, choose in zip(self.remotes, reset_choose):
            remote.send(("reset", choose))
        obs = [remote.recv() for remote in self.remotes]
        return np.stack(obs)

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True


def chooseinfoworker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, done, info = env.step(data)
            remote.send((ob, reward, done, info))
        elif cmd == "reset":
            ob, info = env.reset(data)
            remote.send((ob, info))
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "render":
            if data == "rgb_array":
                fr = env.render(mode=data)
                remote.send(fr)
            elif data == "human":
                env.render(mode=data)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        elif cmd == "get_short_term_goal":
            fr = env.get_short_term_goal(data)
            remote.send(fr)
        elif cmd == "anneal_reward_shaping_factor":
            env.anneal_reward_shaping_factor(data)
        elif cmd == "reset_featurize_type":
            env.reset_featurize_type(data)
        else:
            raise NotImplementedError


class ChooseInfoSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        envs: list of gym environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self._mp_ctx = mp.get_context("forkserver")
        self.remotes, self.work_remotes = zip(*[self._mp_ctx.Pipe(duplex=True) for _ in range(nenvs)])

        self.ps = [
            self._mp_ctx.Process(
                target=chooseinfoworker,
                args=(work_remote, remote, CloudpickleWrapper(env_fn)),
            )
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]

        for p in self.ps:
            p.daemon = True  # if the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        ShareVecEnv.__init__(self, len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self, reset_choose):
        for remote, choose in zip(self.remotes, reset_choose):
            remote.send(("reset", choose))
        results = [remote.recv() for remote in self.remotes]
        obs, infos = zip(*results)
        return np.stack(obs), np.stack(infos)

    def get_short_term_goal(self, data):
        for remote, da in zip(self.remotes, data):
            remote.send(("get_short_term_goal", da))
        return np.stack([remote.recv() for remote in self.remotes])

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True

    def render(self, mode="human"):
        for remote in self.remotes:
            remote.send(("render", mode))
        if mode == "rgb_array":
            frame = [remote.recv() for remote in self.remotes]
            return np.stack(frame)

    def reset_featurize_type(self, featurize_types):
        for remote, featurize_type in zip(self.remotes, featurize_types):
            remote.send(("reset_featurize_type", featurize_type))


# single env
class DummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        ShareVecEnv.__init__(
            self,
            len(env_fns),
            env.observation_space,
            env.share_observation_space,
            env.action_space,
        )
        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, rews, dones, infos = map(np.array, zip(*results))
        for i, done in enumerate(dones):
            if "bool" in done.__class__.__name__:
                if done:
                    obs[i] = self.envs[i].reset()
            else:
                if np.all(done):
                    obs[i] = self.envs[i].reset()

        self.actions = None
        return obs, rews, dones, infos

    def reset(self):
        obs = [env.reset() for env in self.envs]
        return np.array(obs)

    def get_max_step(self):
        return [env.max_steps for env in self.envs]

    def anneal_reward_shaping_factor(self, steps):
        for step, env in zip(steps, self.envs):
            env.anneal_reward_shaping_factor(step)

    def reset_featurize_type(self, featurize_types):
        for featurize_type, env in zip(featurize_types, self.envs):
            env.reset_featurize_type(featurize_type)

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, mode="human", playeridx=None):
        if mode == "rgb_array":
            if playeridx == None:
                return np.array([env.render(mode=mode) for env in self.envs])
            else:
                return np.array([env.render(mode=mode, playeridx=playeridx) for env in self.envs])
        elif mode == "human":
            for env in self.envs:
                if playeridx == None:
                    env.render(mode=mode)
                else:
                    env.render(mode=mode, playeridx=playeridx)
        else:
            raise NotImplementedError


class ShareDummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        ShareVecEnv.__init__(
            self,
            len(env_fns),
            env.observation_space,
            env.share_observation_space,
            env.action_space,
        )

        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, share_obs, rews, dones, infos, available_actions = map(list, zip(*results))

        for i, done in enumerate(dones):
            if "bool" in done.__class__.__name__:
                if done:
                    obs[i], share_obs[i], available_actions[i] = self.envs[i].reset()
            else:
                if np.all(done):
                    obs[i], share_obs[i], available_actions[i] = self.envs[i].reset()
        self.actions = None

        return (
            obs,
            np.array(share_obs),
            np.array(rews),
            np.array(dones),
            infos,
            np.array(available_actions),
        )

    def reset(self):
        results = [env.reset() for env in self.envs]
        obs, share_obs, available_actions = zip(*results)
        # logger.debug("DummyVecEnv reset")
        # logger.debug(f"share_obs: {type(share_obs)} {len(share_obs)} {share_obs[0].shape}")
        return obs, np.array(share_obs), np.array(available_actions)

    def reset_task(self):
        results = [env.reset() for env in self.envs]
        return np.stack(results)
    
    #Shufan: reset w0 and lambda--
    def sample_hsp_dynamic_params(self, num_groups=None, training_progress=None):
        """
        Sample HSP dynamic parameters.
        
        Args:
            num_groups: int, optional
                Number of distinct (w, lambda) groups to sample.
                If None, uses the environment's num_initial_state.
            training_progress: float, optional
                Training progress (0.0 to 1.0) for stage-based sampling strategy.
        
        Returns:
            List of (w0, lam0) tuples, length = num_groups
        """
        first_env = self.envs[0]
        if num_groups is None:
            num_groups = getattr(first_env, "num_initial_state", len(self.envs))
        
        # S2 adaptive training with multi-head meta: sample head then w; agent 1 gets head-3 reward
        use_adaptive_s2_multi_head_meta = getattr(first_env, "use_adaptive_s2_multi_head_meta", False)
        if use_adaptive_s2_multi_head_meta:
            from zsceval.utils.meta_head_sampling import sample_head_then_w_for_adaptive_training
            w0_dim = len(first_env.w0_min)
            lam0_list = getattr(first_env, "lam0_list", [0.0])
            seed = getattr(getattr(first_env, "all_args", None), "seed", None)
            # Ablation: partner head 3 only -> head_weights [0,0,0,1]
            # Otherwise, optionally use user-provided non-uniform weights "w0,w1,w2,w3".
            head3_only = getattr(first_env, "adaptive_partner_head3_only", False)
            if head3_only:
                head_weights = [0.0, 0.0, 0.0, 1.0]
            else:
                hw_raw = getattr(first_env, "adaptive_head_weights", None)
                head_weights = None
                if hw_raw is not None:
                    try:
                        if isinstance(hw_raw, str):
                            vals = [float(x.strip()) for x in hw_raw.split(",") if x.strip() != ""]
                        else:
                            vals = [float(x) for x in hw_raw]
                        if len(vals) != 4:
                            raise ValueError(f"need 4 weights, got {len(vals)}")
                        if any(v < 0 for v in vals):
                            raise ValueError("weights must be non-negative")
                        if float(sum(vals)) <= 0.0:
                            raise ValueError("sum(weights) must be > 0")
                        head_weights = vals
                    except Exception as e:
                        raise ValueError(
                            f"Invalid adaptive_head_weights={hw_raw!r}. Expected 'w0,w1,w2,w3' with non-negative "
                            f"values and positive sum, e.g. '0.1,0.2,0.3,0.4'."
                        ) from e
            params = sample_head_then_w_for_adaptive_training(
                num_groups, w0_dim=w0_dim, lam0_list=lam0_list, seed=seed, head_weights=head_weights
            )
            return params
        
        # Shared-weight self-play: 双方同一 multi-head 策略，每局 (agent0_head, agent1_head) 从固定组合采样
        use_meta_multi_head_selfplay = getattr(first_env, "use_meta_multi_head_selfplay", False)
        if use_meta_multi_head_selfplay:
            from zsceval.utils.meta_head_sampling import sample_w0_lam0_multi_head_selfplay
            w0_dim = len(first_env.w0_min)
            lam0_list = getattr(first_env, "lam0_list", [0.0])
            seed = getattr(getattr(first_env, "all_args", None), "seed", None)
            params = sample_w0_lam0_multi_head_selfplay(
                num_groups, w0_dim=w0_dim, lam0_list=lam0_list, seed=seed
            )
            return params
        
        # Multi-head meta-policy: sample head then w0 for that head; return (w0, lam0, head_id)
        use_meta_multi_head = getattr(first_env, "use_meta_multi_head", False)
        if use_meta_multi_head:
            from zsceval.utils.meta_head_sampling import sample_w0_lam0_multi_head
            w0_dim = len(first_env.w0_min)
            lam0_list = getattr(first_env, "lam0_list", [0.0])
            seed = getattr(getattr(first_env, "all_args", None), "seed", None)
            params = sample_w0_lam0_multi_head(
                num_groups, w0_dim=w0_dim, lam0_list=lam0_list, seed=seed
            )
            return params
        
        # Check if stratified sampling is enabled
        use_stratified = getattr(first_env, "use_stratified_sampling", False)
        
        if use_stratified:
            # Use stratified sampling
            from zsceval.utils.stratified_sampling import (
                stratified_sampling,
                mixed_stratified_sampling,
                identify_changeable_dimensions
            )
            
            w0_min = first_env.w0_min
            w0_max = first_env.w0_max
            lam0_min = min(first_env.lam0_list) if hasattr(first_env, 'lam0_list') and first_env.lam0_list else 0.0
            lam0_max = max(first_env.lam0_list) if hasattr(first_env, 'lam0_list') and first_env.lam0_list else 3.0

            # Use discrete candidates from w0 range (e.g. [-20:0:10] -> {-20, 0, 10}) when available
            w0_candidates = None
            if hasattr(first_env, "w0_list") and first_env.w0_list is not None and len(first_env.w0_list) == len(w0_min):
                w0_candidates = [np.asarray(lst, dtype=np.float32) for lst in first_env.w0_list]

            # Determine which stratum to use based on training progress
            sampling_stratum = getattr(first_env, "sampling_stratum", "baseline")
            sampling_stage_strategy = getattr(first_env, "sampling_stage_strategy", None)
            
            # Stage-based strategy selection
            if sampling_stage_strategy is not None and training_progress is not None:
                # Parse stage strategy, e.g., "0-0.3:baseline,0.3-0.7:rule,0.7-1.0:chao"
                stages = sampling_stage_strategy.split(',')
                for i, stage in enumerate(stages):
                    stage_range, stratum = stage.split(':')
                    start, end = map(float, stage_range.split('-'))
                    is_last_stage = (i == len(stages) - 1)
                    if is_last_stage:
                        if start <= training_progress <= end:
                            sampling_stratum = stratum
                            break
                    else:
                        if start <= training_progress < end:
                            sampling_stratum = stratum
                            break
            
            # Get stratum weights for mixed sampling
            stratum_weights = None
            if sampling_stratum == "mixed":
                stratum_weights_str = getattr(first_env, "stratum_weights", None)
                if stratum_weights_str:
                    stratum_weights = {}
                    for pair in stratum_weights_str.split(','):
                        stratum, weight = pair.split(':')
                        stratum_weights[stratum.strip()] = float(weight.strip())
            
            n_active_dims = getattr(first_env, "n_active_dims", 2)
            seed = getattr(first_env.all_args, "seed", None)
            print("seed",seed)
            
            if sampling_stratum == "mixed" and stratum_weights:
                # Mixed stratified sampling (discrete active dims from w0_list when available)
                params = mixed_stratified_sampling(
                    w0_min, w0_max, lam0_min, lam0_max, num_groups,
                    stratum_weights=stratum_weights,
                    n_active_dims=n_active_dims,
                    seed=seed,
                    w0_candidates=w0_candidates,
                )
            else:
                # Single stratum sampling (discrete active dims from w0_list when available)
                params = stratified_sampling(
                    w0_min, w0_max, lam0_min, lam0_max, num_groups,
                    stratum=sampling_stratum,
                    n_active_dims=n_active_dims,
                    seed=seed,
                    w0_candidates=w0_candidates,
                )
            
            return params
        else:
            # Original sampling method
            params = []
            for i in range(num_groups):
            
                # Use modulo to cycle through environments if num_groups > len(self.envs)
                env_idx = i % len(self.envs)
                env = self.envs[env_idx]
                # Only log for the first len(self.envs) samples to avoid excessive logging
                log_flag = (i < len(self.envs))
                env.reset_hsp_dynamic_parameters(log=log_flag)
                params.append((np.copy(env.w0), env.lam0))
            
            return params
    
    def apply_hsp_dynamic_params(self, params):
        for env, param in zip(self.envs, params):
            if len(param) >= 5:
                w0_agent0 = np.array(param[0], copy=True)
                w0_agent1 = np.array(param[1], copy=True)
                lam0 = float(param[2])
                head_id_agent0 = int(param[3])
                head_id_agent1 = int(param[4])
                env.reset_hsp_dynamic_parameters(sampled=(w0_agent0, lam0), w0_agent1=w0_agent1, head_id_agent0=head_id_agent0, head_id_agent1=head_id_agent1, log=False)
            else:
                lam0 = float(param[1])
                if len(param) >= 4:
                    w0 = np.array(param[0], copy=True)
                    head_id_agent0 = int(param[2])
                    head_id_agent1 = int(param[3])
                    env.reset_hsp_dynamic_parameters(sampled=(w0, lam0), head_id_agent0=head_id_agent0, head_id_agent1=head_id_agent1, log=False)
                else:
                    w0 = np.array(param[0], copy=True)
                    head_id = int(param[2]) if len(param) > 2 else None
                    env.reset_hsp_dynamic_parameters(sampled=(w0, lam0), head_id=head_id, log=False)
    
    def get_hsp_dynamic_params(self, env_indices=None):
        """
        Get HSP dynamic parameters from specified environments.
        When use_meta_multi_head: returns (w0, lam0, head_id). Otherwise (w0, lam0, curr_w0).
        """
        if env_indices is None:
            env_indices = list(range(len(self.envs)))
        
        params = []
        for idx in env_indices:
            if 0 <= idx < len(self.envs):
                env = self.envs[idx]
                if hasattr(env, 'w0') and hasattr(env, 'lam0'):
                    if getattr(env, 'use_meta_multi_head', False):
                        head_id = int(getattr(env, 'current_head_id', 0))
                        params.append((np.copy(env.w0), float(env.lam0), head_id))
                    elif hasattr(env, 'curr_w0'):
                        params.append((np.copy(env.w0), float(env.lam0), np.copy(env.curr_w0)))
                    else:
                        params.append((np.copy(env.w0), float(env.lam0), None))
                else:
                    params.append((None, None, None))
            else:
                params.append((None, None, None))
        
        return params
    #--Shufan: reset w0 and lambda

    def get_agent_pos_and_ors(self, env_agent_pairs):
        result = []
        for env_idx, agent_idx in env_agent_pairs:
            player = self.envs[int(env_idx)].base_env.state.players[int(agent_idx)]
            result.append(player.pos_and_or)
        return result

    def anneal_reward_shaping_factor(self, steps):
        for env, step in zip(self.envs, steps):
            env.anneal_reward_shaping_factor(step)

    def reset_featurize_type(self, featurize_types):
        for env, featurize_type in zip(self.envs, featurize_types):
            env.reset_featurize_type(featurize_type)

    def load_policy(self, load_policy_cfgs):
        for env, load_policy_cfg in zip(self.envs, load_policy_cfgs):
            env.load_policy(load_policy_cfg)

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, mode="human"):
        from loguru import logger
        logger.info(f"ShareDummyVecEnv.render(mode={mode}) called for {len(self.envs)} environments")
        if mode == "rgb_array":
            # Try to call with mode parameter, fallback to no parameter if not supported
            try:
                return np.array([env.render(mode=mode) for env in self.envs])
            except TypeError:
                # Environment doesn't support mode parameter
                return np.array([env.render() for env in self.envs])
        elif mode == "human":
            # Try to call with mode parameter, fallback to no parameter if not supported
            for i, env in enumerate(self.envs):
                try:
                    logger.info(f"Calling env[{i}].render(mode={mode})")
                    env.render(mode=mode)
                except TypeError:
                    # Environment doesn't support mode parameter, call without it
                    logger.info(f"Calling env[{i}].render() without mode parameter")
                    env.render()
                except Exception as e:
                    logger.error(f"Error calling env[{i}].render(): {e}")
        else:
            raise NotImplementedError


class InfoDummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        ShareVecEnv.__init__(
            self,
            len(env_fns),
            env.observation_space,
            env.share_observation_space,
            env.action_space,
        )
        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, rews, dones, infos = map(np.array, zip(*results))

        for i, done in enumerate(dones):
            if "bool" in done.__class__.__name__:
                if done:
                    obs[i], infos[i] = self.envs[i].reset()
            else:
                if np.all(done):
                    obs[i], infos[i] = self.envs[i].reset()
        self.actions = None

        return obs, rews, dones, infos

    def reset(self):
        results = [env.reset() for env in self.envs]
        obs, infos = map(np.array, zip(*results))
        return obs, infos

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, mode="human"):
        if mode == "rgb_array":
            return np.array([env.render(mode=mode) for env in self.envs])
        elif mode == "human":
            for env in self.envs:
                env.render(mode=mode)
        else:
            raise NotImplementedError

    def get_short_term_goal(self, data):
        return [env.get_short_term_goal(d) for d, env in zip(data, self.envs)]


class ChooseDummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        ShareVecEnv.__init__(
            self,
            len(env_fns),
            env.observation_space,
            env.share_observation_space,
            env.action_space,
        )
        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, share_obs, rews, dones, infos, available_actions = zip(*results)
        self.actions = None
        return (
            obs,
            np.stack(share_obs),
            np.stack(rews),
            np.stack(dones),
            infos,
            np.stack(available_actions),
        )

    def reset(self, reset_choose):
        results = [env.reset(choose) for (env, choose) in zip(self.envs, reset_choose)]
        obs, share_obs, available_actions = zip(*results)
        return obs, np.stack(share_obs), np.stack(available_actions)

    def anneal_reward_shaping_factor(self, steps):
        for step, env in zip(steps, self.envs):
            env.anneal_reward_shaping_factor(step)

    def reset_featurize_type(self, featurize_types):
        for featurize_type, env in zip(featurize_types, self.envs):
            env.reset_featurize_type(featurize_type)

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, mode="human"):
        if mode == "rgb_array":
            return np.array([env.render(mode=mode) for env in self.envs])
        elif mode == "human":
            for env in self.envs:
                env.render(mode=mode)
        else:
            raise NotImplementedError


class ChooseSimpleDummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        ShareVecEnv.__init__(
            self,
            len(env_fns),
            env.observation_space,
            env.share_observation_space,
            env.action_space,
        )
        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, rews, dones, infos = map(np.array, zip(*results))
        self.actions = None
        return obs, rews, dones, infos

    def reset(self, reset_choose):
        obs = [env.reset(choose) for (env, choose) in zip(self.envs, reset_choose)]
        return np.array(obs)

    def close(self):
        for env in self.envs:
            env.close()

    def get_max_step(self):
        return [env.max_steps for env in self.envs]

    def render(self, mode="human"):
        if mode == "rgb_array":
            return np.array([env.render(mode=mode) for env in self.envs])
        elif mode == "human":
            for env in self.envs:
                env.render(mode=mode)
        else:
            raise NotImplementedError


class ChooseInfoDummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        ShareVecEnv.__init__(
            self,
            len(env_fns),
            env.observation_space,
            env.share_observation_space,
            env.action_space,
        )
        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, rews, dones, infos = map(np.array, zip(*results))
        self.actions = None
        return obs, rews, dones, infos

    def reset(self, reset_choose):
        results = [env.reset(choose) for (env, choose) in zip(self.envs, reset_choose)]
        obs, infos = map(np.array, zip(*results))
        return obs, infos

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, mode="human"):
        if mode == "rgb_array":
            return np.array([env.render(mode=mode) for env in self.envs])
        elif mode == "human":
            for env in self.envs:
                env.render(mode=mode)
        else:
            raise NotImplementedError

    def get_short_term_goal(self, data):
        return [env.get_short_term_goal(d) for d, env in zip(data, self.envs)]

    def ft_get_actions(self, args, mode=""):
        assert mode in [
            "apf",
            "utility",
            "nearest",
            "rrt",
        ], "frontier global mode should be in [apf, utility, nearest, rrt]"
        results = [env.ft_get_actions(args, mode=mode) for env in self.envs]
        actions, goals = map(np.array, zip(*results))
        return actions, goals
