"""
Diversity loss computation for meta-learning with different w and lambda parameters.

This module provides functions to compute diversity loss that encourages
the meta-policy to exhibit different behaviors under different w and lambda parameters.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from loguru import logger


def compute_diversity_loss(action_dists):
    """
    Compute diversity loss based on action distributions from different w and lambda parameters.
    
    This function computes a mutual information style diversity term that encourages
    the meta-policy to have diverse behaviors under different w and lambda parameters.
    
    Args:
        action_dists: List[Categorical] 
            A list of length K, representing action distributions π(a|s, w_i, lambda_i)
            output by the meta-policy under K different (w, lambda) parameter groups
            for the same batch of states.
            Each Categorical should have probs shape [batch, action_dim]
    
    Returns:
        L_div: torch.Tensor (scalar)
            Diversity loss term. Higher value means more diversity.
            This should be subtracted from the policy loss to encourage diversity.
    
    Formula:
        L_div = H(π̄) - λ * E[H(π(a|w_i, lambda_i))]
        where:
            - π̄ is the mixed distribution: average of all action distributions
            - H(π̄) is the entropy of the mixed distribution
            - E[H(π(a|w_i, lambda_i))] is the average conditional entropy
            - λ (lambda_cond) is a hyperparameter (typically 0.1 ~ 0.3)
    """
    K = len(action_dists)
    assert K > 1, "Diversity term requires multiple w and lambda samples."
    
    # ---------- 1. Collect probability tensors ----------
    # probs_list shape: K * [batch, action_dim]
    probs_list = []
    for dist in action_dists:
        if isinstance(dist, Categorical):
            probs = dist.probs
        elif isinstance(dist, torch.Tensor):
            # If action_dists is already a list of probability tensors
            probs = dist
        else:
            raise TypeError(f"Unsupported type for action_dists: {type(dist)}")
        probs_list.append(probs)
    
    # ---------- 2. Compute mixed distribution π̄ ----------
    # Stack: [K, batch, action_dim], then mean over K: [batch, action_dim]
    mixed_probs = torch.stack(probs_list, dim=0).mean(dim=0)
    breakpoint()# check whether the mix_probs contain mean probability for various actions.
    # ---------- 3. Entropy of mixed distribution H(π̄) ----------
    # H_mix = - Σ mixed_probs * log(mixed_probs)
    # Add small epsilon to avoid log(0)
    eps = 1e-8
    H_mix = -(mixed_probs * (mixed_probs + eps).log()).sum(dim=-1).mean()
    
    # ---------- 4. Average conditional entropy E[H(π(a|w_i, lambda_i))] ----------
    cond_entropies = []
    for probs in probs_list:
        # H_w = - Σ probs * log(probs) for each distribution
        H_w = -(probs * (probs + eps).log()).sum(dim=-1)  # [batch]
        cond_entropies.append(H_w.mean())  # scalar
    
    H_cond = torch.stack(cond_entropies).mean()  # scalar
    
    # ---------- 5. Mutual information style diversity term ----------
    # L_div = H_mix - λ * H_cond
    # λ typically 0.1 ~ 0.3
    lambda_cond = 0.2
    L_div = H_mix - lambda_cond * H_cond
    
    return L_div


def compute_diversity_loss_from_probs(probs_list, lambda_cond=0.2):
    """
    Compute diversity loss directly from probability tensors.
    
    This is a convenience function that accepts probability tensors directly
    instead of Categorical distributions.
    
    Args:
        probs_list: List[torch.Tensor]
            List of K probability tensors, each with shape [batch, action_dim]
            representing action distributions under different (w, lambda) parameters
        lambda_cond: float (default: 0.2)
            Weight for conditional entropy term
    
    Returns:
        L_div: torch.Tensor (scalar)
            Diversity loss term
    """
    K = len(probs_list)
    assert K > 1, "Diversity term requires multiple w and lambda samples."
    
    # Ensure all probs have the same shape
    batch_size = probs_list[0].shape[0]
    action_dim = probs_list[0].shape[-1]
    for i, probs in enumerate(probs_list):
        assert probs.shape == (batch_size, action_dim), \
            f"Probability tensor {i} has shape {probs.shape}, expected ({batch_size}, {action_dim})"
    
    # Compute mixed distribution
    mixed_probs = torch.stack(probs_list, dim=0).mean(dim=0)  # [batch, action_dim]
    
    # Entropy of mixed distribution
    eps = 1e-8
    H_mix = -(mixed_probs * (mixed_probs + eps).log()).sum(dim=-1).mean()
    
    # Average conditional entropy
    cond_entropies = []
    for probs in probs_list:
        H_w = -(probs * (probs + eps).log()).sum(dim=-1).mean()
        cond_entropies.append(H_w)
    
    H_cond = torch.stack(cond_entropies).mean()
    
    # Diversity loss
    L_div = H_mix - lambda_cond * H_cond
    
    return L_div


def get_action_dists_for_diversity(
    policy,
    obs_batch,
    rnn_states_batch,
    masks_batch,
    w_lambda_pairs,
    available_actions_batch=None,
    device=None
):
    """
    Get action distributions for the same batch of states under different (w, lambda) parameters.
    
    This function is designed for meta-learning scenarios where the observation space
    includes w and lambda as part of the Dict observation (for agent 0).
    
    Args:
        policy: R_MAPPOPolicy
            The policy network
        obs_batch: dict or torch.Tensor
            Batch of observations. If dict, should contain 'grid', 'w' keys for agent 0.
            Shape: [batch, ...] or dict with same batch dimension
        rnn_states_batch: torch.Tensor
            RNN states, shape [batch, recurrent_N, hidden_size]
        masks_batch: torch.Tensor
            Masks, shape [batch, 1]
        w_lambda_pairs: List[Tuple[np.ndarray, float]]
            List of K (w, lambda) pairs to evaluate
            Each tuple is (w_array, lambda_value)
        available_actions_batch: torch.Tensor, optional
            Available actions, shape [batch, action_dim]
        device: torch.device, optional
            Device to use. If None, uses policy's device.
    
    Returns:
        action_dists: List[torch.Tensor]
            List of K action probability tensors, each with shape [batch, action_dim]
    """
    if device is None:
        device = policy.device
    
    K = len(w_lambda_pairs)
    assert K > 1, "Need at least 2 (w, lambda) pairs for diversity computation"
    
    policy.actor.eval()
    action_dists = []
    
    with torch.no_grad():
        for w, lam in w_lambda_pairs:
            # Modify observation to include current w and lambda
            if isinstance(obs_batch, dict):
                # For Dict observation space (agent 0 with use_hsp_dynamic)
                modified_obs = obs_batch.copy()
                # Convert w and lambda to tensors
                batch_size = obs_batch['grid'].shape[0]
                if isinstance(w, np.ndarray):
                    w_tensor = torch.from_numpy(w).float().to(device)
                else:
                    w_tensor = torch.tensor(w, dtype=torch.float32).to(device)
                
                # Expand to batch dimension
                w_tensor = w_tensor.unsqueeze(0).expand(batch_size, -1)  # [batch, w_dim]
                
                modified_obs['w'] = w_tensor
                # Keep 'grid' unchanged
                modified_obs['grid'] = obs_batch['grid']
            else:
                # For Box observation space (agent 1 or non-hsp_dynamic)
                # In this case, w and lambda are not part of observation
                # We can't modify them, so we just use the original observation
                modified_obs = obs_batch
            
            # Get action probabilities
            action_probs, _ = policy.get_probs(
                modified_obs,
                rnn_states_batch,
                masks_batch,
                available_actions=available_actions_batch
            )
            
            action_dists.append(action_probs)
    
    policy.actor.train()
    return action_dists

