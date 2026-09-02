from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from zsceval.algorithms.utils.util import check
from zsceval.utils.util import get_gard_norm, huber_loss, mse_loss
from zsceval.utils.valuenorm import ValueNorm

from .algorithm.rMAPPOPolicy import R_MAPPOPolicy
from zsceval.algorithms.utils.diversity_loss import compute_diversity_loss_from_probs


class R_MAPPO:
    def __init__(self, args, policy: R_MAPPOPolicy, device=torch.device("cpu")):
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.policy_value_loss_coef = args.policy_value_loss_coef
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coefs = args.entropy_coefs
        self.entropy_coef_horizons = args.entropy_coef_horizons

        self.max_grad_norm = args.max_grad_norm
        self.huber_delta = args.huber_delta
        self.share_policy = args.share_policy

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_policy_vhead = args.use_policy_vhead
        self._use_task_v_out = getattr(args, "use_task_v_out", False)
        self._use_hsp_dynamic = getattr(args, "use_hsp_dynamic", False)
        self._diversity_coef = getattr(args, "diversity_coef", 0.01)  # Diversity loss coefficient

        assert (
            self._use_popart and self._use_valuenorm
        ) == False, "self._use_popart and self._use_valuenorm can not be set True simultaneously"

        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
            if self._use_policy_vhead:
                self.policy_value_normalizer = self.policy.actor.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
            if self._use_policy_vhead:
                self.policy_value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None
            if self._use_policy_vhead:
                self.policy_value_normalizer = None

    def adapt_entropy_coef(self, num_steps: int):
        n = len(self.entropy_coef_horizons)
        for i in range(n - 1):
            if self.entropy_coef_horizons[i] <= num_steps < self.entropy_coef_horizons[i + 1]:
                start_steps = self.entropy_coef_horizons[i]
                end_steps = self.entropy_coef_horizons[i + 1]
                start_coef = self.entropy_coefs[i]
                end_coef = self.entropy_coefs[i + 1]
                fraction = (num_steps - start_steps) / (end_steps - start_steps)
                self.entropy_coef = (1 - fraction) * start_coef + fraction * end_coef
                break
        else:  # num_steps >= the last horizon
            self.entropy_coef = self.entropy_coefs[-1]

        logger.trace(
            f"entropy_coef: {self.entropy_coef:.5f} at {num_steps} steps, schedule {self.entropy_coefs} {self.entropy_coef_horizons}"
        )

    def cal_value_loss(
        self,
        value_normalizer,
        values,
        value_preds_batch,
        return_batch,
        active_masks_batch,
    ):
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)

        if self._use_popart or self._use_valuenorm:
            value_normalizer.update(return_batch)
            error_clipped = value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(
        self,
        sample,
        turn_on: bool = True,
        actor_zero_grad: bool = True,
        critic_zero_grad: bool = True,
        backward_step: bool = True,
    ):
        if self.share_policy:
            # Check if sample has 13 values (with other_policy_id_batch) or 12 values (without)
            if len(sample) == 13:
                (
                    share_obs_batch,
                    obs_batch,
                    rnn_states_batch,
                    rnn_states_critic_batch,
                    actions_batch,
                    value_preds_batch,
                    return_batch,
                    masks_batch,
                    active_masks_batch,
                    old_action_log_probs_batch,
                    adv_targ,
                    available_actions_batch,
                    other_policy_id_batch,
                ) = sample
            else:
                # Sample has 12 values, other_policy_id_batch is not provided
                (
                    share_obs_batch,
                    obs_batch,
                    rnn_states_batch,
                    rnn_states_critic_batch,
                    actions_batch,
                    value_preds_batch,
                    return_batch,
                    masks_batch,
                    active_masks_batch,
                    old_action_log_probs_batch,
                    adv_targ,
                    available_actions_batch,
                ) = sample
                other_policy_id_batch = None
        else:
            (
                share_obs_batch,
                obs_batch,
                rnn_states_batch,
                rnn_states_critic_batch,
                actions_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
                active_masks_batch,
                old_action_log_probs_batch,
                adv_targ,
                available_actions_batch,
            ) = sample
            other_policy_id_batch = None
               
        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        if self._use_task_v_out and other_policy_id_batch is not None:
            other_policy_id_batch = check(other_policy_id_batch).to(**self.tpdv)

        action_probs_list_for_cleanup = None  # set in diversity-loss block when used; cleanup after backward
        diversity_loss = 0.0  # not used in multi-head meta; set in diversity-loss block when enabled

        # Reshape to do in a single forward pass for all steps
        (
            values,
            action_log_probs,
            dist_entropy,
            policy_values,
        ) = self.policy.evaluate_actions(
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            masks_batch,
            available_actions_batch,
            active_masks_batch,
            task_id=other_policy_id_batch if self._use_task_v_out else None,
        )
        # actor update: ensure same shape for ratio (avoid broadcast ambiguity; both -> (batch, 1))
        if action_log_probs.dim() == 1 and old_action_log_probs_batch.dim() == 2:
            action_log_probs = action_log_probs.unsqueeze(-1)
        elif action_log_probs.dim() == 2 and old_action_log_probs_batch.dim() == 1:
            old_action_log_probs_batch = old_action_log_probs_batch.unsqueeze(-1)
        ratio = torch.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = ratio * adv_targ
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        if self._use_policy_active_masks:
            policy_action_loss = (
                -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * active_masks_batch
            ).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        if self._use_policy_vhead:
            policy_value_loss = self.cal_value_loss(
                self.policy_value_normalizer,
                policy_values,
                value_preds_batch,
                return_batch,
                active_masks_batch,
            )
            policy_loss = policy_action_loss + policy_value_loss * self.policy_value_loss_coef
        else:
            policy_loss = policy_action_loss

        if backward_step and actor_zero_grad:
            self.policy.actor_optimizer.zero_grad()

        if backward_step and turn_on:
            # Subtract diversity loss to encourage diversity (maximize diversity)
            # dist_entropy may be (batch,) with multi-head; reduce to scalar for loss.backward()
            entropy_scalar = dist_entropy.mean() if dist_entropy.dim() > 0 else dist_entropy
            loss = policy_loss - entropy_scalar * self.entropy_coef #- diversity_loss * self._diversity_coef
            loss.backward()
            
            # Release action_probs_list after backward pass to free memory
            # This is safe because backward() has already computed gradients
            if action_probs_list_for_cleanup is not None:
                del action_probs_list_for_cleanup
                # Force garbage collection and clear CUDA cache to free memory immediately
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters())

        if backward_step:
            self.policy.actor_optimizer.step()
        upper_rate = torch.sum((1.0 * ratio) > (1 + self.clip_param)) / torch.numel(ratio)
        lower_rate = torch.sum((1.0 * ratio) < (1 - self.clip_param)) / torch.numel(ratio)

        upper_rate = torch.sum((1.0 * ratio) > (1 + self.clip_param)) / torch.numel(ratio)
        lower_rate = torch.sum((1.0 * ratio) < (1 - self.clip_param)) / torch.numel(ratio)

        # critic update
        value_loss = self.cal_value_loss(
            self.value_normalizer,
            values,
            value_preds_batch,
            return_batch,
            active_masks_batch,
        )

        if backward_step and critic_zero_grad:
            self.policy.critic_optimizer.zero_grad()

        if backward_step:
            (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())

        if backward_step:
            self.policy.critic_optimizer.step()

        # dist_entropy may be (batch,) with multi-head; return scalar for logging
        dist_entropy_out = dist_entropy.mean() if dist_entropy.dim() > 0 else dist_entropy
        return (
            value_loss,
            critic_grad_norm,
            policy_loss,
            dist_entropy_out,
            actor_grad_norm,
            ratio,
            upper_rate,
            lower_rate,
            self.entropy_coef,
            diversity_loss.item() if isinstance(diversity_loss, torch.Tensor) else diversity_loss,# 0.0 when not using diversity loss (e.g. multi-head meta)
        )

    def update_actor(self):
        if self._use_max_grad_norm:
            nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            get_gard_norm(self.policy.actor.parameters())

        self.policy.actor_optimizer.step()

    def compute_advantages(self, buffer):
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        return advantages

    def _normalize_advantages(self, advantages, active_masks):
        """Normalize advantages (per-buffer), return flattened (T*N, 1)."""
        advantages_copy = advantages.copy()
        advantages_copy[active_masks == 0.0] = np.nan
        mean_adv = np.nanmean(advantages_copy)
        std_adv = np.nanstd(advantages_copy)
        adv = (advantages - mean_adv) / (std_adv + 1e-5)
        return adv.reshape(-1, 1)

    def train_joint(self, buffer_0, buffer_1, turn_on=True, **kwargs):
        """Joint update: sum policy loss and value loss from both heads, one backward + step per mini-batch.
        Uses same mini-batch indices for both buffers. Only supports feed_forward (no recurrent)."""
        if self._use_recurrent_policy or self._use_naive_recurrent:
            raise NotImplementedError("train_joint only supports feed-forward policy (no recurrent).")
        adv_0 = self.compute_advantages(buffer_0)
        adv_1 = self.compute_advantages(buffer_1)
        adv_0 = self._normalize_advantages(adv_0, buffer_0.active_masks[:-1])
        adv_1 = self._normalize_advantages(adv_1, buffer_1.active_masks[:-1])
        indices_list = buffer_0.feed_forward_sampler_indices(self.num_mini_batch)
        train_info = defaultdict(float)
        train_info["value_loss"] = 0.0
        train_info["policy_loss"] = 0.0
        train_info["dist_entropy"] = 0.0
        train_info["actor_grad_norm"] = 0.0
        train_info["critic_grad_norm"] = 0.0
        train_info["ratio"] = 0.0
        train_info["upper_clip_rate"] = 0.0
        train_info["lower_clip_rate"] = 0.0
        train_info["entropy_coef"] = 0.0
        train_info["diversity_loss"] = 0.0
        num_updates = 0
        for _ in range(self.ppo_epoch):
            for indices in indices_list:
                batch_0 = buffer_0.get_batch(adv_0, indices)
                batch_1 = buffer_1.get_batch(adv_1, indices)
                sample_0 = (
                    batch_0[0], batch_0[1], batch_0[2], batch_0[3], batch_0[4],
                    batch_0[5], batch_0[6], batch_0[7], batch_0[8], batch_0[9],
                    batch_0[10], batch_0[11],
                )
                sample_1 = (
                    batch_1[0], batch_1[1], batch_1[2], batch_1[3], batch_1[4],
                    batch_1[5], batch_1[6], batch_1[7], batch_1[8], batch_1[9],
                    batch_1[10], batch_1[11],
                )
                out_0 = self.ppo_update(sample_0, turn_on, actor_zero_grad=False, critic_zero_grad=False, backward_step=False)
                out_1 = self.ppo_update(sample_1, turn_on, actor_zero_grad=False, critic_zero_grad=False, backward_step=False)
                (v_loss_0, cgn_0, p_loss_0, ent_0, agn_0, ratio_0, up_0, lo_0, ec_0, div_0) = out_0
                (v_loss_1, cgn_1, p_loss_1, ent_1, agn_1, ratio_1, up_1, lo_1, ec_1, div_1) = out_1
                ent_0_scalar = ent_0.mean() if ent_0.dim() > 0 else ent_0
                ent_1_scalar = ent_1.mean() if ent_1.dim() > 0 else ent_1
                total_actor_loss = (p_loss_0 + p_loss_1) - (ent_0_scalar + ent_1_scalar) * self.entropy_coef
                self.policy.actor_optimizer.zero_grad()
                total_actor_loss.backward()

                # Debug: quick check that actor gradients are non-zero (valid update)
                _actor_grad_norm_raw = get_gard_norm(self.policy.actor.parameters())
                _norm_val = _actor_grad_norm_raw.item() if torch.is_tensor(_actor_grad_norm_raw) else _actor_grad_norm_raw
                if _norm_val < 1e-6:
                    logger.warning(
                        "Debug actor grad: gradient norm near zero ({:.2e}), policy may not be updating. "
                        "Check advantage scale, active_masks, or head_id in obs.",
                        _norm_val,
                    )
                if self._use_max_grad_norm:
                    actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
                else:
                    actor_grad_norm = get_gard_norm(self.policy.actor.parameters())
                self.policy.actor_optimizer.step()
                self.policy.critic_optimizer.zero_grad()
                ((v_loss_0 + v_loss_1) * self.value_loss_coef).backward()
                if self._use_max_grad_norm:
                    critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
                else:
                    critic_grad_norm = get_gard_norm(self.policy.critic.parameters())
                self.policy.critic_optimizer.step()
                train_info["value_loss"] += (v_loss_0.item() + v_loss_1.item()) / 2.0
                train_info["policy_loss"] += (p_loss_0.item() + p_loss_1.item()) / 2.0
                train_info["dist_entropy"] += (ent_0.item() + ent_1.item()) / 2.0
                train_info["actor_grad_norm"] += actor_grad_norm.item() if torch.is_tensor(actor_grad_norm) else actor_grad_norm
                train_info["critic_grad_norm"] += critic_grad_norm.item() if torch.is_tensor(critic_grad_norm) else critic_grad_norm
                train_info["ratio"] += (ratio_0.mean().item() + ratio_1.mean().item()) / 2.0
                train_info["upper_clip_rate"] += (up_0.item() + up_1.item()) / 2.0
                train_info["lower_clip_rate"] += (lo_0.item() + lo_1.item()) / 2.0
                train_info["entropy_coef"] += (ec_0 + ec_1) / 2.0
                train_info["diversity_loss"] += (div_0 if isinstance(div_0, float) else div_0.item()) + (div_1 if isinstance(div_1, float) else div_1.item())
                num_updates += 1
        for k in train_info:
            train_info[k] /= max(num_updates, 1)
        return train_info

    def train(self, buffer, turn_on=True, **kwargs):
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan # at the terminal state, it should not have advantanges because ADV(s)=r+\gamma ADV(s')?
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        train_info = defaultdict(float)

        train_info["value_loss"] = 0
        train_info["policy_loss"] = 0
        train_info["dist_entropy"] = 0
        train_info["actor_grad_norm"] = 0
        train_info["critic_grad_norm"] = 0
        train_info["ratio"] = 0
        train_info["upper_clip_rate"] = 0
        train_info["lower_clip_rate"] = 0
        train_info["entropy_coef"] = 0
        train_info["diversity_loss"] = 0

        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)

            for sample in data_generator:
                (
                    value_loss,
                    critic_grad_norm,
                    policy_loss,
                    dist_entropy,
                    actor_grad_norm,
                    ratio,
                    upper_rate,
                    lower_rate,
                    entropy_coef,
                    diversity_loss,
                ) = self.ppo_update(sample, turn_on, **kwargs)

                train_info["value_loss"] += value_loss.item()
                train_info["policy_loss"] += policy_loss.item()
                train_info["dist_entropy"] += dist_entropy.item()

                if int(torch.__version__[2]) < 5:
                    train_info["actor_grad_norm"] += actor_grad_norm.item()
                    train_info["critic_grad_norm"] += critic_grad_norm.item()
                else:
                    train_info["actor_grad_norm"] += actor_grad_norm.item()
                    train_info["critic_grad_norm"] += critic_grad_norm.item()

                train_info["ratio"] += ratio.mean().item()
                train_info["upper_clip_rate"] += upper_rate.item()
                train_info["lower_clip_rate"] += lower_rate.item()
                train_info["entropy_coef"] += entropy_coef
                train_info["diversity_loss"] += diversity_loss

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates

        return train_info

    def prep_training(self):
        self.policy.actor.train()
        self.policy.critic.train()

    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.critic.eval()

    def to(self, device):
        self.policy.to(device)
