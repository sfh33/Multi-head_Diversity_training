"""
Independent module to compute diversity loss for HSP population policies.

This module is designed for debugging purposes to check the diversity of
selected sub-population from the original HSP population. It uses the same
mutual information style diversity loss as used in hsp_dynamic training.

The code is kept independent from the main training code as much as possible.
"""

import numpy as np
import torch
from typing import List, Dict, Tuple
from loguru import logger

from zsceval.algorithms.utils.diversity_loss import compute_diversity_loss_from_probs


def compute_population_diversity_loss(
    policy_pool: Dict[str, any],
    population_names: List[str],
    envs,
    num_episodes: int = 20,
    agent_id: int = 0,
    device: torch.device = None,
) -> Tuple[float, Dict]:
    """
    Compute diversity loss for a population of policies.
    
    This function collects state samples from the environment, then computes
    action distributions for each policy in the population on the same states.
    Finally, it computes the mutual information style diversity loss.
    
    Args:
        policy_pool: Dict[str, Policy]
            Dictionary mapping policy names to policy objects
        population_names: List[str]
            List of policy names in the sub-population to evaluate
        envs: Environment
            Environment to collect state samples from
        num_episodes: int (default: 20)
            Number of episodes to run for collecting state samples
        agent_id: int (default: 0)
            Agent ID to compute diversity for (usually agent 0 for HSP)
        device: torch.device, optional
            Device to use. If None, uses CPU.
    
    Returns:
        diversity_loss: float
            The computed diversity loss value
        info: Dict
            Additional information including:
            - H_mix: Entropy of mixed distribution
            - H_cond: Average conditional entropy
            - num_policies: Number of policies evaluated
            - num_states: Number of state samples used
    """
    if device is None:
        device = torch.device("cpu")
    
    # Filter policies that exist in the pool
    valid_policies = [name for name in population_names if name in policy_pool]
    if len(valid_policies) < 2:
        logger.warning(f"Need at least 2 policies for diversity computation, got {len(valid_policies)}")
        return 0.0, {"error": "Insufficient policies"}
    
    logger.info(f"Computing diversity loss for {len(valid_policies)} policies: {valid_policies}")
    
    # Step 1: Collect state samples from environment by running episodes
    logger.info(f"Running {num_episodes} episodes to collect state samples...")
    obs_samples = []
    available_actions_samples = []
    
    max_steps_per_episode = 400  # Typical episode length
    
    for episode in range(num_episodes):
        # Reset environment for new episode
        obs, share_obs, available_actions = envs.reset()
        episode_samples = 0
        
        # Collect observations from current episode
        for step in range(max_steps_per_episode):
            
            # Extract observation for the specified agent from first environment
            # Handle different observation formats
            try:
                if isinstance(obs, list):
                    # List of observations (one per environment)
                    if len(obs) > 0:
                        first_env_obs = obs[0]
                        if isinstance(first_env_obs, dict):
                            # Dict observation space
                            agent_obs = first_env_obs.copy()
                        elif isinstance(first_env_obs, (tuple, list)):
                            # Tuple/list of observations per agent
                            agent_obs = first_env_obs[agent_id]
                        else:
                            # Single observation (assuming it's for the agent)
                            agent_obs = first_env_obs
                    else:
                        continue
                elif isinstance(obs, dict):
                    # Dict observation for all agents
                    agent_obs = {}
                    for k, v in obs.items():
                        if isinstance(v, np.ndarray):
                            if len(v.shape) > 1:
                                agent_obs[k] = v[0, agent_id] if v.shape[0] > 0 else v[agent_id]
                            else:
                                agent_obs[k] = v[agent_id] if len(v) > agent_id else v
                        else:
                            agent_obs[k] = v
                else:
                    # Array observation
                    if isinstance(obs, np.ndarray):
                        if len(obs.shape) > 1:
                            agent_obs = obs[0, agent_id] if obs.shape[0] > 0 else obs[agent_id]
                        else:
                            agent_obs = obs[agent_id] if len(obs) > agent_id else obs
                    else:
                        agent_obs = obs
                
                # Store sample
                obs_samples.append(agent_obs)
                episode_samples += 1
                
                # Handle available actions
                if available_actions is not None:
                    if isinstance(available_actions, list):
                        if len(available_actions) > 0:
                            available_actions_samples.append(available_actions[0][agent_id] if isinstance(available_actions[0], (list, tuple, np.ndarray)) else available_actions[0])
                        else:
                            available_actions_samples.append(None)
                    elif isinstance(available_actions, np.ndarray):
                        if len(available_actions.shape) > 1:
                            available_actions_samples.append(available_actions[0, agent_id] if available_actions.shape[0] > 0 else available_actions[agent_id])
                        else:
                            available_actions_samples.append(available_actions[agent_id] if len(available_actions) > agent_id else available_actions)
                    else:
                        available_actions_samples.append(None)
                else:
                    available_actions_samples.append(None)
            except Exception as e:
                logger.warning(f"Error extracting observation at step {step}: {e}")
                continue
            
            # Take a step to continue the episode (unless this is the last step)
            if step < max_steps_per_episode - 1:  # Don't step after the last observation
                # Use random actions
                try:
                    # Determine number of environments
                    num_envs = len(obs) if isinstance(obs, list) else 1
                    
                    # Build actions in correct format for ShareDummyVecEnv
                    # Actions should be a list of tuples, one per environment
                    # Each tuple contains actions for all agents in that environment
                    # For PartialPolicyEnv wrapped environments, actions should be a tuple (action0, action1)
                    if hasattr(envs, 'envs') and len(envs.envs) > 0:
                        # Get action space from first environment (may be wrapped in PartialPolicyEnv)
                        first_env = envs.envs[0]
                        # Unwrap if it's PartialPolicyEnv
                        if hasattr(first_env, '__env'):
                            unwrapped_env = first_env.__env
                        else:
                            unwrapped_env = first_env
                        
                        # Get action space - PartialPolicyEnv has action_space attribute
                        if hasattr(first_env, 'action_space'):
                            action_space = first_env.action_space
                        elif hasattr(unwrapped_env, 'action_space'):
                            action_space = unwrapped_env.action_space
                        else:
                            action_space = None
                        
                        if action_space is not None:
                            if isinstance(action_space, list):
                                # List of action spaces (one per agent)
                                actions = [tuple(space.sample() for space in action_space) for _ in range(num_envs)]
                            else:
                                # Single action space - assume 2 agents, sample from the same space
                                # action_space.sample() returns an integer, so we need to call it twice
                                actions = [tuple(action_space.sample() for _ in range(2)) for _ in range(num_envs)]
                        else:
                            # Fallback: use zeros
                            actions = [(0, 0) for _ in range(num_envs)]
                    elif hasattr(envs, 'action_space'):
                        # Try envs.action_space directly
                        action_space = envs.action_space
                        if isinstance(action_space, list):
                            actions = [tuple(space.sample() for space in action_space) for _ in range(num_envs)]
                        else:
                            actions = [tuple(action_space.sample() for _ in range(2)) for _ in range(num_envs)]
                    else:
                        # Fallback: use zeros
                        actions = [(0, 0) for _ in range(num_envs)]
                    
                    # Ensure actions is a list of nested lists
                    # Overcooked._action_convertor expects [[action0], [action1]] format
                    # ShareDummyVecEnv.step_wait() calls env.step(a) where a is one element from actions
                    # PartialPolicyEnv.step() will handle the conversion to nested format
                    if not isinstance(actions, list):
                        actions = [actions]
                    
                    validated_actions = []
                    for a in actions:
                        if isinstance(a, (int, np.integer)):
                            # Single integer - convert to nested format with 2 agents
                            validated_actions.append([[a], [a]])
                        elif isinstance(a, (list, tuple)):
                            # Already a list or tuple - convert to nested format
                            if len(a) >= 2:
                                validated_actions.append([[a[0]], [a[1]]])
                            else:
                                # Pad with zeros if needed
                                a_list = list(a) + [0] * (2 - len(a))
                                validated_actions.append([[a_list[0]], [a_list[1]]])
                        else:
                            # Unknown type - use zeros
                            validated_actions.append([[0], [0]])
                    actions = validated_actions
                    
                    # Debug: print actions format before calling step
                    logger.debug(f"Actions type: {type(actions)}, Actions: {actions}")
                    if isinstance(actions, list) and len(actions) > 0:
                        logger.debug(f"First action type: {type(actions[0])}, First action: {actions[0]}")
                    
                    try:
                        step_result = envs.step(actions)
                    except Exception as step_error:
                        logger.error(f"Error in envs.step(): {step_error}")
                        logger.error(f"Actions passed to step: {actions}")
                        logger.error(f"Actions type: {type(actions)}")
                        if isinstance(actions, list) and len(actions) > 0:
                            logger.error(f"First action type: {type(actions[0])}, First action: {actions[0]}")
                        import traceback
                        logger.error(traceback.format_exc())
                        raise
                    
                    # Handle different return formats
                    if len(step_result) == 6:
                        obs, share_obs, rewards, dones, infos, available_actions = step_result
                    elif len(step_result) == 4:
                        # Some environments return (obs, rewards, dones, infos)
                        obs, rewards, dones, infos = step_result
                        share_obs = obs  # Use obs as share_obs if not provided
                        available_actions = None
                    else:
                        logger.warning(f"Unexpected step return format: {len(step_result)} values")
                        break
                    
                    # Check if episode is done
                    episode_done = False
                    if isinstance(dones, (list, np.ndarray)):
                        if len(dones) > 0 and (isinstance(dones[0], (bool, np.bool_)) or (isinstance(dones, np.ndarray) and dones.dtype == bool)):
                            if np.all(dones):
                                episode_done = True
                        elif np.all(dones):
                            episode_done = True
                    elif isinstance(dones, (bool, np.bool_)) or (isinstance(dones, (int, np.integer)) and dones):
                        # Single boolean or integer done flag
                        if dones:
                            episode_done = True
                    
                    # If episode is done, break inner loop to start next episode
                    if episode_done:
                        break
                except Exception as e:
                    logger.warning(f"Error stepping environment: {e}")
                    break
        
        logger.debug(f"Episode {episode + 1}/{num_episodes}: collected {episode_samples} state samples")
    
    if len(obs_samples) < 2:
        logger.error(f"Failed to collect enough state samples. Got {len(obs_samples)} samples.")
        return 0.0, {"error": "Insufficient state samples"}
    
    logger.info(f"Collected {len(obs_samples)} state samples")
    
    # Step 2: Compute action distributions for each policy on the same states
    logger.info("Computing action distributions for each policy...")
    action_probs_list = []
    
    for policy_name in valid_policies:
        policy = policy_pool[policy_name]
        
        # Ensure policy is in eval mode
        if hasattr(policy, 'actor'):
            policy.actor.eval()
        elif hasattr(policy, 'policy') and hasattr(policy.policy, 'actor'):
            policy.policy.actor.eval()
        
        # Prepare policy for rollout
        if hasattr(policy, 'prep_rollout'):
            policy.prep_rollout()
        elif hasattr(policy, 'policy') and hasattr(policy.policy, 'prep_rollout'):
            policy.policy.prep_rollout()
        
        policy_probs = []
        
        with torch.no_grad():
            for i, agent_obs in enumerate(obs_samples):
                # Convert observation to tensor
                # Ensure proper batch dimension (should be 1 for single sample)
                if isinstance(agent_obs, dict):
                    # Dict observation
                    obs_tensor = {}
                    for k, v in agent_obs.items():
                        if isinstance(v, np.ndarray):
                            v_tensor = torch.from_numpy(v).float()
                            # Remove any extra leading dimensions (like batch or sequence dimensions)
                            # For image-like obs, we want (H, W, C) -> (1, H, W, C)
                            while len(v_tensor.shape) > 3 and v_tensor.shape[0] == 1:
                                # Remove leading singleton dimensions
                                v_tensor = v_tensor.squeeze(0)
                            # Now add batch dimension if needed
                            if len(v_tensor.shape) == 3:  # (H, W, C)
                                obs_tensor[k] = v_tensor.unsqueeze(0).to(device)  # -> (1, H, W, C)
                            elif len(v_tensor.shape) == 2:  # (H, W)
                                obs_tensor[k] = v_tensor.unsqueeze(0).to(device)  # -> (1, H, W)
                            elif len(v_tensor.shape) == 1:  # (features,)
                                obs_tensor[k] = v_tensor.unsqueeze(0).to(device)  # -> (1, features)
                            else:
                                # Unexpected shape, try to fix by removing leading dimensions
                                while len(v_tensor.shape) > 4:
                                    v_tensor = v_tensor.squeeze(0)
                                if len(v_tensor.shape) == 4 and v_tensor.shape[0] == 1:
                                    obs_tensor[k] = v_tensor.to(device)  # Already has batch dimension
                                else:
                                    obs_tensor[k] = v_tensor.unsqueeze(0).to(device)
                        else:
                            v_tensor = torch.tensor(v, dtype=torch.float32)
                            # Similar processing for non-array values
                            while len(v_tensor.shape) > 3 and v_tensor.shape[0] == 1:
                                v_tensor = v_tensor.squeeze(0)
                            if len(v_tensor.shape) < 4:
                                obs_tensor[k] = v_tensor.unsqueeze(0).to(device)
                            else:
                                obs_tensor[k] = v_tensor.to(device)
                else:
                    # Array observation
                    if isinstance(agent_obs, np.ndarray):
                        obs_tensor = torch.from_numpy(agent_obs).float()
                    else:
                        obs_tensor = torch.tensor(agent_obs, dtype=torch.float32)
                    
                    # Remove any extra leading singleton dimensions
                    while len(obs_tensor.shape) > 3 and obs_tensor.shape[0] == 1:
                        obs_tensor = obs_tensor.squeeze(0)
                    
                    # Add batch dimension if not already present
                    # For Overcooked, obs is typically (H, W, C) = (5, 5, 20), we want (1, H, W, C)
                    if len(obs_tensor.shape) == 3:  # (H, W, C)
                        obs_tensor = obs_tensor.unsqueeze(0).to(device)  # -> (1, H, W, C)
                    elif len(obs_tensor.shape) == 2:  # (H, W) or (features,)
                        obs_tensor = obs_tensor.unsqueeze(0).to(device)  # -> (1, H, W) or (1, features)
                    elif len(obs_tensor.shape) == 1:  # (features,)
                        obs_tensor = obs_tensor.unsqueeze(0).to(device)  # -> (1, features)
                    elif len(obs_tensor.shape) == 4:  # Already has batch dimension (1, H, W, C)
                        obs_tensor = obs_tensor.to(device)
                    else:
                        # Too many dimensions, try to fix
                        while len(obs_tensor.shape) > 4:
                            obs_tensor = obs_tensor.squeeze(0)
                        obs_tensor = obs_tensor.to(device)
                
                # Prepare RNN states and masks
                # Assume no RNN for simplicity (can be extended if needed)
                rnn_states = torch.zeros((1, 1, 1), device=device)  # Dummy RNN state
                masks = torch.ones((1, 1), device=device)
                
                # Prepare available actions
                # available_actions should be shape (batch, num_actions) = (1, 6) for Overcooked
                available_actions_tensor = None
                if available_actions_samples[i] is not None:
                    if isinstance(available_actions_samples[i], np.ndarray):
                        aa_tensor = torch.from_numpy(available_actions_samples[i]).float()
                    else:
                        aa_tensor = torch.tensor(available_actions_samples[i], dtype=torch.float32)
                    
                    # Ensure proper shape: should be (num_actions,) -> (1, num_actions)
                    # Remove any extra dimensions first
                    while len(aa_tensor.shape) > 1 and aa_tensor.shape[0] == 1:
                        aa_tensor = aa_tensor.squeeze(0)
                    
                    # Add batch dimension if needed
                    if len(aa_tensor.shape) == 1:  # (num_actions,)
                        available_actions_tensor = aa_tensor.unsqueeze(0).to(device)  # -> (1, num_actions)
                    elif len(aa_tensor.shape) == 2:  # Already has batch dimension
                        if aa_tensor.shape[0] == 1:
                            available_actions_tensor = aa_tensor.to(device)  # (1, num_actions)
                        else:
                            # Multiple batches, take first one
                            available_actions_tensor = aa_tensor[0:1].to(device)  # -> (1, num_actions)
                    else:
                        # Unexpected shape, try to fix
                        while len(aa_tensor.shape) > 2:
                            aa_tensor = aa_tensor.squeeze(0)
                        if len(aa_tensor.shape) == 1:
                            available_actions_tensor = aa_tensor.unsqueeze(0).to(device)
                        else:
                            available_actions_tensor = aa_tensor.to(device)
                else:
                    # Create default available actions (all actions available)
                    # Shape should be (1, 6) for Overcooked
                    available_actions_tensor = torch.ones((1, 6), device=device, dtype=torch.float32)
                
                # Get action probabilities
                try:
                    # Ensure all tensors have consistent batch dimension
                    # Check obs_tensor batch size
                    if isinstance(obs_tensor, dict):
                        batch_size = next(iter(obs_tensor.values())).shape[0]
                    else:
                        batch_size = obs_tensor.shape[0]
                    
                    # Ensure masks and available_actions match batch size
                    if masks.shape[0] != batch_size:
                        masks = masks.expand(batch_size, -1)
                    if available_actions_tensor is not None and available_actions_tensor.shape[0] != batch_size:
                        available_actions_tensor = available_actions_tensor.expand(batch_size, -1)
                    
                    if hasattr(policy, 'get_probs'):
                        action_probs, _ = policy.get_probs(
                            obs_tensor,
                            rnn_states,
                            masks,
                            available_actions=available_actions_tensor
                        )
                    elif hasattr(policy, 'policy') and hasattr(policy.policy, 'get_probs'):
                        action_probs, _ = policy.policy.get_probs(
                            obs_tensor,
                            rnn_states,
                            masks,
                            available_actions=available_actions_tensor
                        )
                    else:
                        logger.warning(f"Policy {policy_name} does not have get_probs method, skipping...")
                        continue
                    
                    # Ensure action_probs has correct batch dimension (should be 1 for single sample)
                    if action_probs.shape[0] > 1:
                        # Take first batch if multiple batches returned
                        action_probs = action_probs[0:1]
                    
                    policy_probs.append(action_probs)
                except Exception as e:
                    logger.warning(f"Error computing probs for policy {policy_name} on sample {i}: {e}")
                    continue
        
        if len(policy_probs) > 0:
            # Stack all probabilities for this policy: [num_samples, action_dim]
            stacked_probs = torch.cat(policy_probs, dim=0)
            action_probs_list.append(stacked_probs)
            logger.debug(f"Policy {policy_name}: collected {len(policy_probs)} action distributions")
        else:
            logger.warning(f"No valid action distributions collected for policy {policy_name}")
    
    if len(action_probs_list) < 2:
        logger.error(f"Need at least 2 policies with valid action distributions, got {len(action_probs_list)}")
        return 0.0, {"error": "Insufficient valid action distributions"}
    
    # Ensure all probability tensors have the same number of samples
    min_samples = min(probs.shape[0] for probs in action_probs_list)
    action_probs_list = [probs[:min_samples] for probs in action_probs_list]
    
    logger.info(f"Computing diversity loss from {len(action_probs_list)} policies with {min_samples} state samples each")
    
    # Step 3: Compute micro diversity loss (same as before - using all states)
    # This is the "micro" diversity: computes diversity across all individual states
    logger.info("Computing micro diversity loss (using all state samples)...")
    micro_diversity_loss = compute_diversity_loss_from_probs(action_probs_list, lambda_cond=0.2)
    
    # Compute additional metrics for micro diversity
    # H_mix: entropy of mixed distribution
    mixed_probs = torch.stack(action_probs_list, dim=0).mean(dim=0)  # [batch, action_dim]
    eps = 1e-8
    micro_H_mix = -(mixed_probs * (mixed_probs + eps).log()).sum(dim=-1).mean().item()
    
    # H_cond: average conditional entropy
    cond_entropies = []
    for probs in action_probs_list:
        H_w = -(probs * (probs + eps).log()).sum(dim=-1).mean()
        cond_entropies.append(H_w)
    micro_H_cond = torch.stack(cond_entropies).mean().item()
    
    # Step 4: Compute macro diversity loss (same as training - average across states first)
    # This is the "macro" diversity: averages probabilities across states first, then computes diversity
    logger.info("Computing macro diversity loss (averaging across states first, matching training approach)...")
    
    # For each policy, average action probabilities across states: [num_samples, action_dim] -> [1, action_dim]
    macro_action_probs_list = []
    for probs in action_probs_list:
        # Average over states: [num_samples, action_dim] -> [1, action_dim]
        probs_mean = probs.mean(dim=0, keepdim=True)  # [1, action_dim]
        macro_action_probs_list.append(probs_mean)
    
    # Compute diversity loss on averaged probabilities
    macro_diversity_loss = compute_diversity_loss_from_probs(macro_action_probs_list, lambda_cond=0.2)
    
    # Compute additional metrics for macro diversity
    # Mixed distribution: average of all averaged policy distributions
    macro_mixed_probs = torch.stack(macro_action_probs_list, dim=0).mean(dim=0)  # [1, action_dim]
    macro_H_mix = -(macro_mixed_probs * (macro_mixed_probs + eps).log()).sum(dim=-1).item()
    
    # Average conditional entropy: entropy of each averaged policy distribution
    macro_cond_entropies = []
    for probs in macro_action_probs_list:
        H_w = -(probs * (probs + eps).log()).sum(dim=-1).item()
        macro_cond_entropies.append(H_w)
    macro_H_cond = torch.stack([torch.tensor(h) for h in macro_cond_entropies]).mean().item()
    
    info = {
        # Micro diversity (original method)
        "micro_diversity_loss": micro_diversity_loss.item(),
        "micro_H_mix": micro_H_mix,
        "micro_H_cond": micro_H_cond,
        # Macro diversity (training-style method)
        "macro_diversity_loss": macro_diversity_loss.item(),
        "macro_H_mix": macro_H_mix,
        "macro_H_cond": macro_H_cond,
        # Common info
        "num_policies": len(action_probs_list),
        "num_states": min_samples,
        "policy_names": valid_policies,
    }
    
    logger.info("=" * 60)
    logger.info("MICRO DIVERSITY (using all state samples):")
    logger.info(f"  Diversity Loss: {micro_diversity_loss.item():.6f}")
    logger.info(f"  H_mix (entropy of mixed): {micro_H_mix:.6f}")
    logger.info(f"  H_cond (avg conditional entropy): {micro_H_cond:.6f}")
    logger.info("=" * 60)
    logger.info("MACRO DIVERSITY (averaging across states first, matching training):")
    logger.info(f"  Diversity Loss: {macro_diversity_loss.item():.6f}")
    logger.info(f"  H_mix (entropy of mixed): {macro_H_mix:.6f}")
    logger.info(f"  H_cond (avg conditional entropy): {macro_H_cond:.6f}")
    logger.info("=" * 60)
    
    # Return micro diversity loss for backward compatibility (old behavior)
    return micro_diversity_loss.item(), info

