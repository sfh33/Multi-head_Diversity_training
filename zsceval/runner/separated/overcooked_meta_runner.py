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
      
        for meta_iter in range(num_inter):

            # Step 1: Sample new params to construct new reward function for environments
            # Training: sample 3 groups (default num_initial_state)
            new_config["envs"].reset_hsp_dynamic_params(num_groups=20)
            # Evaluation: sample 30 groups for more comprehensive evaluation
            new_config["eval_envs"].reset_hsp_dynamic_params(num_groups=20)
            
            # Step 2 & 3: Collect trajectories and update policy (one meta-iteration)
            runner.run_one_meta_iter(meta_iter)
            
        # Save final checkpoint after all meta-iterations
        runner.save(runner._total_meta_steps)

            


      
       


