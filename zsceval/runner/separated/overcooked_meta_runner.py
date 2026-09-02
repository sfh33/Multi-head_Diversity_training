import time
from collections import defaultdict

import numpy as np
import torch
import wandb
from icecream import ic
from loguru import logger

from zsceval.runner.separated.base_runner import Runner
from zsceval.utils.log_util import eta
from zsceval.runner.separated.overcooked_runner import OvercookedRunner as Runner
import random


def _t2n(x): #tensot to numpy
    return x.detach().cpu().numpy()

class OvercookedMetaRunner:
    def __init__(self, config):
        self.config = config
        self.continue_sample = config["all_args"].continue_sample
        self.w0_min = self.string2array(config["all_args"].w0_min)
        self.w0_max = self.string2array(config["all_args"].w0_max)
        self.lam0_list = config["all_args"].lam0_list
        self.w0_list = config["all_args"].w0_list
        self.num_env_updates = config["all_args"].num_env_updates
    
    def string2array(self, weight):
        w = []
        for s in weight.split(","):
            w.append(float(s))
        return np.array(w)


    
    def run(self):
        num_inter = self.num_env_updates # number of re-sample the w0 and lambda
        new_config = self.config
        
        # Initialize runner and policy only once (before the first meta-iteration)
        runner = Runner(new_config)
        # w0_max = self.string2array(new_config["all_args"].w0_max)
        # n_elements_in_w0 = len(w0_max)# 18 for old envs
        # eval_w0 = np.zeros(n_elements_in_w0)
        # eval_lam0 = 0.0
        # new_config["eval_envs"].apply_hsp_dynamic_params(sampled=(eval_w0, eval_lam0)) # Bug: the eval_env has w0 = np.zeros(18) and lambda = 0, which is different from the train_envs
        #                                                                             # This will lead to the human behaviours in eval stage different from in training stage
        #                                                                             # The eval performance will have no useful information
        #                                                                             #TODO:  return the w0 and lambda used in training stage and construct the eval_env with them. In every meta-iteration, we should use the w0 and lambda used in training stage to construct the eval_env.
        for meta_iter in range(num_inter):

            # Step 0: Random sample wo and lambda

            
            # Step 1: Sample new params to construct new reward function for environments
            # Training: sample 3 groups (default num_initial_state)
            new_config["envs"].reset_hsp_dynamic_params(num_groups=20)
            # Evaluation: sample 30 groups for more comprehensive evaluation
            new_config["eval_envs"].reset_hsp_dynamic_params(num_groups=20)
            
            # Step 2 & 3: Collect trajectories and update policy (one meta-iteration)
            runner.run_one_meta_iter(meta_iter)
            
        # Save final checkpoint after all meta-iterations
        runner.save(runner._total_meta_steps)

            


      
       


