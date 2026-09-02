import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from zsceval.algorithms.utils.act import ACTLayer
from zsceval.algorithms.utils.cnn import CNNBase
from zsceval.algorithms.utils.mix import MIXBase
from zsceval.algorithms.utils.mlp import MLPBase, MLPLayer
from zsceval.algorithms.utils.popart import PopArt
from zsceval.algorithms.utils.rnn import RNNLayer
from zsceval.algorithms.utils.util import check, init
from zsceval.utils.util import get_shape_from_obs_space


class R_Actor(nn.Module):
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super().__init__()
        self.hidden_size = args.hidden_size

        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._activation_id = args.activation_id
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_influence_policy = args.use_influence_policy
        self._influence_layer_N = args.influence_layer_N
        self._use_policy_vhead = args.use_policy_vhead
        self._use_popart = args.use_popart
        self._recurrent_N = args.recurrent_N
        self._layer_after_N = getattr(args, "layer_after_N", 0)
        self._use_meta_policy_multi_head = getattr(args, "use_meta_policy_multi_head", False)
        self.tpdv = dict(dtype=torch.float32, device=device)

        obs_shape = get_shape_from_obs_space(obs_space)

        # logger.debug(f"actor obs shape: {obs_shape}")
        logger.trace(f"actor obs shape: {obs_shape}")
        if "Dict" in obs_shape.__class__.__name__:
            self._mixed_obs = True
            self.base = MIXBase(args, obs_shape, cnn_layers_params=args.cnn_layers_params)
        else:
            self._mixed_obs = False
            # MARK: MLPBase will not be used
            self.base = (
                CNNBase(args, obs_shape, cnn_layers_params=args.cnn_layers_params)
                if len(obs_shape) == 3
                else MLPBase(
                    args,
                    obs_shape,
                    use_attn_internal=args.use_attn_internal,
                    use_cat_self=True,
                )
            )

        input_size = self.base.output_size

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(
                input_size,
                self.hidden_size,
                self._recurrent_N,
                self._use_orthogonal,
            )
            input_size = self.hidden_size

        if self._use_influence_policy:
            self.mlp = MLPLayer(
                obs_shape[0],
                self.hidden_size,
                self._influence_layer_N,
                self._use_orthogonal,
                self._activation_id,
            )
            input_size += self.hidden_size

        if self._layer_after_N > 0:
            self.mlp_after = MLPLayer(
                input_size,
                input_size,
                self._layer_after_N,
                self._use_orthogonal,
                self._activation_id,
            )

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_meta_policy_multi_head:
            self._num_meta_heads = 4
            self.act = nn.ModuleList([
                ACTLayer(action_space, input_size, self._use_orthogonal, self._gain)
                for _ in range(self._num_meta_heads)
            ])
        else:
            self.act = ACTLayer(action_space, input_size, self._use_orthogonal, self._gain)

        if self._use_policy_vhead:
            if self._use_meta_policy_multi_head:
                self.v_out = nn.ModuleList([
                    init_(nn.Linear(input_size, 1)) for _ in range(self._num_meta_heads)
                ])
            elif self._use_popart:
                self.v_out = init_(PopArt(input_size, 1, device=device))
            else:
                self.v_out = init_(nn.Linear(input_size, 1))

        self.to(device)

    def _head_id_from_obs(self, obs):
        """Get head_id indices (batch,) long, in [0, 3]. Returns None if not multi-head or no head_id."""
        if not self._use_meta_policy_multi_head or not self._mixed_obs or "head_id" not in obs:
            return None
        h = check(obs["head_id"]).to(**self.tpdv)
        return h.squeeze(-1).long().clamp(0, self._num_meta_heads - 1)

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        if self._mixed_obs:
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        if self._layer_after_N > 0:
            actor_features = self.mlp_after(actor_features)

        if self._use_influence_policy:
            mlp_obs = self.mlp(obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1)

        head_id = self._head_id_from_obs(obs)
        if head_id is not None:
            # all_* shape: (batch, 4, ...); 用 torch.gather 只取当前 head 的输出
            all_actions, all_log_probs = [], []
            for h in range(self._num_meta_heads):
                a, lp = self.act[h](actor_features, available_actions, deterministic)
                all_actions.append(a)
                all_log_probs.append(lp)
            actions = torch.stack(all_actions, dim=1)  # (batch, 4, act_dim)
            action_log_probs = torch.stack(all_log_probs, dim=1)  # (batch, 4) or (batch, 4, 1)
            if action_log_probs.dim() > 2:
                action_log_probs = action_log_probs.squeeze(-1)
            head_idx = head_id.unsqueeze(-1)
            action_log_probs = torch.gather(action_log_probs, 1, head_idx).squeeze(-1)
            head_idx_exp = head_idx.unsqueeze(-1).expand(-1, -1, actions.size(-1))
            actions = torch.gather(actions, 1, head_idx_exp).squeeze(1)
        else:
            actions, action_log_probs = self.act(actor_features, available_actions, deterministic)

        return actions, action_log_probs, rnn_states

    def evaluate_transitions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        # ! only work for rnn model
        if self._mixed_obs:
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)

        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        if self._use_influence_policy:
            mlp_obs = self.mlp(obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1)

        if self._layer_after_N > 0:
            actor_features = self.mlp_after(actor_features)

        head_id = self._head_id_from_obs(obs)
        if head_id is not None:
            all_lp, all_entropy = [], []
            for h in range(self._num_meta_heads):
                lp, ent = self.act[h].evaluate_actions(
                    actor_features, action, available_actions,
                    active_masks=active_masks if self._use_policy_active_masks else None,
                )
                all_lp.append(lp)
                all_entropy.append(ent)
            action_log_probs = torch.stack(all_lp, dim=1)
            if action_log_probs.dim() > 2:
                action_log_probs = action_log_probs.squeeze(-1)
            head_idx = head_id.unsqueeze(-1)
            action_log_probs = torch.gather(action_log_probs, 1, head_idx).squeeze(-1)
            # ACTLayer discrete returns scalar entropy (0D) per head; stack(dim=0) -> (num_heads,), then index
            dist_entropy = torch.stack(all_entropy, dim=0)
            if dist_entropy.dim() == 1:
                dist_entropy = dist_entropy[head_id.squeeze(-1)]
            else:
                if dist_entropy.dim() > 2:
                    dist_entropy = dist_entropy.squeeze(-1)
                dist_entropy = torch.gather(dist_entropy.transpose(0, 1), 1, head_idx).squeeze(-1)
            if self._use_policy_vhead:
                values = torch.stack([self.v_out[h](actor_features) for h in range(self._num_meta_heads)], dim=1)
                values = torch.gather(values, 1, head_idx.unsqueeze(-1))
            else:
                values = None
        else:
            action_log_probs, dist_entropy = self.act.evaluate_actions(
                actor_features,
                action,
                available_actions,
                active_masks=active_masks if self._use_policy_active_masks else None,
            )
            values = self.v_out(actor_features) if self._use_policy_vhead else None

        return action_log_probs, dist_entropy, values, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        if self._mixed_obs:
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)

        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)
        if self._use_influence_policy:
            mlp_obs = self.mlp(obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1)
        if self._layer_after_N > 0:
            actor_features = self.mlp_after(actor_features)

        head_id = self._head_id_from_obs(obs)
        if head_id is not None:
            all_lp, all_entropy = [], []
            for h in range(self._num_meta_heads):
                lp, ent = self.act[h].evaluate_actions(
                    actor_features, action, available_actions,
                    active_masks=active_masks if self._use_policy_active_masks else None,
                )
                all_lp.append(lp)
                all_entropy.append(ent)
            action_log_probs = torch.stack(all_lp, dim=1)
            if action_log_probs.dim() > 2:
                action_log_probs = action_log_probs.squeeze(-1)
            head_idx = head_id.unsqueeze(-1)
            action_log_probs = torch.gather(action_log_probs, 1, head_idx).squeeze(-1)
            # ACTLayer discrete returns scalar entropy (0D) per head; stack(dim=0) -> (num_heads,), then index
            dist_entropy = torch.stack(all_entropy, dim=0)
            if dist_entropy.dim() == 1:
                dist_entropy = dist_entropy[head_id.squeeze(-1)]
            else:
                if dist_entropy.dim() > 2:
                    dist_entropy = dist_entropy.squeeze(-1)
                dist_entropy = torch.gather(dist_entropy.transpose(0, 1), 1, head_idx).squeeze(-1)
            if self._use_policy_vhead:
                values = torch.stack([self.v_out[h](actor_features) for h in range(self._num_meta_heads)], dim=1)
                values = torch.gather(values, 1, head_idx.unsqueeze(-1))
            else:
                values = None
        else:
            action_log_probs, dist_entropy = self.act.evaluate_actions(
                actor_features,
                action,
                available_actions,
                active_masks=active_masks if self._use_policy_active_masks else None,
            )
            values = self.v_out(actor_features) if self._use_policy_vhead else None

        return action_log_probs, dist_entropy, values

    def get_policy_values(self, obs, rnn_states, masks):
        if self._mixed_obs:
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)
        if self._use_influence_policy:
            mlp_obs = self.mlp(obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1)
        if self._layer_after_N > 0:
            actor_features = self.mlp_after(actor_features)

        head_id = self._head_id_from_obs(obs)
        if head_id is not None and self._use_policy_vhead:
            all_v = torch.stack([self.v_out[h](actor_features) for h in range(self._num_meta_heads)], dim=1)
            values = torch.gather(all_v, 1, head_id.unsqueeze(-1).unsqueeze(-1)).squeeze(-1)
        else:
            values = self.v_out(actor_features) if self._use_policy_vhead else None

        return values

    def get_probs(self, obs, rnn_states, masks, available_actions=None):
        if self._mixed_obs:
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)

        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)
        if self._use_influence_policy:
            mlp_obs = self.mlp(obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1)
        if self._layer_after_N > 0:
            actor_features = self.mlp_after(actor_features)

        head_id = self._head_id_from_obs(obs)
        if head_id is not None:
            all_probs = [self.act[h].get_probs(actor_features, available_actions) for h in range(self._num_meta_heads)]
            stacked = torch.stack(all_probs, dim=1)
            action_probs = torch.gather(stacked, 1, head_id.unsqueeze(-1).expand(-1, -1, stacked.size(-1))).squeeze(1)
        else:
            action_probs = self.act.get_probs(actor_features, available_actions)

        return action_probs, rnn_states

    def get_action_log_probs(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        if self._mixed_obs:
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)

        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)
        if self._use_influence_policy:
            mlp_obs = self.mlp(obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1)
        if self._layer_after_N > 0:
            actor_features = self.mlp_after(actor_features)

        head_id = self._head_id_from_obs(obs)
        if head_id is not None:
            all_lp, all_entropy = [], []
            for h in range(self._num_meta_heads):
                lp, ent = self.act[h].evaluate_actions(
                    actor_features, action, available_actions,
                    active_masks=active_masks if self._use_policy_active_masks else None,
                )
                all_lp.append(lp)
                all_entropy.append(ent)
            action_log_probs = torch.stack(all_lp, dim=1)
            if action_log_probs.dim() > 2:
                action_log_probs = action_log_probs.squeeze(-1)
            head_idx = head_id.unsqueeze(-1)
            action_log_probs = torch.gather(action_log_probs, 1, head_idx).squeeze(-1)
            # ACTLayer discrete returns scalar entropy (0D) per head; stack(dim=0) -> (num_heads,), then index
            dist_entropy = torch.stack(all_entropy, dim=0)
            if dist_entropy.dim() == 1:
                dist_entropy = dist_entropy[head_id.squeeze(-1)]
            else:
                if dist_entropy.dim() > 2:
                    dist_entropy = dist_entropy.squeeze(-1)
                dist_entropy = torch.gather(dist_entropy.transpose(0, 1), 1, head_idx).squeeze(-1)
            values = torch.stack([self.v_out[h](actor_features) for h in range(self._num_meta_heads)], dim=1) if self._use_policy_vhead else None
            if values is not None:
                values = torch.gather(values, 1, head_idx.unsqueeze(-1))
        else:
            action_log_probs, dist_entropy = self.act.evaluate_actions(
                actor_features,
                action,
                available_actions,
                active_masks=active_masks if self._use_policy_active_masks else None,
            )
            values = self.v_out(actor_features) if self._use_policy_vhead else None

        return action_log_probs, dist_entropy, values, rnn_states


class R_Critic(nn.Module):
    def __init__(self, args, share_obs_space, device=torch.device("cpu")):
        super().__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._activation_id = args.activation_id
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_influence_policy = args.use_influence_policy
        self._use_popart = args.use_popart
        self._influence_layer_N = args.influence_layer_N
        self._recurrent_N = args.recurrent_N
        self._layer_after_N = getattr(args, "layer_after_N", 0)
        self._num_v_out = getattr(args, "num_v_out", 1)
        self._use_meta_policy_multi_head = getattr(args, "use_meta_policy_multi_head", False)
        self._num_meta_heads = 4 if self._use_meta_policy_multi_head else 1
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        share_obs_shape = get_shape_from_obs_space(share_obs_space)

        logger.trace(f"critic share obs shape: {share_obs_shape}")

        if "Dict" in share_obs_shape.__class__.__name__:
            self._mixed_obs = True
            self.base = MIXBase(args, share_obs_shape, cnn_layers_params=args.cnn_layers_params)
        else:
            self._mixed_obs = False
            # MARK: MLPBase will not be used
            self.base = (
                CNNBase(args, share_obs_shape, cnn_layers_params=args.cnn_layers_params)
                if len(share_obs_shape) == 3
                else MLPBase(
                    args,
                    share_obs_shape,
                    use_attn_internal=True,
                    use_cat_self=args.use_cat_self,
                )
            )

        input_size = self.base.output_size

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(input_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            input_size = self.hidden_size

        if self._use_influence_policy:
            self.mlp = MLPLayer(
                share_obs_shape[0],
                self.hidden_size,
                self._influence_layer_N,
                self._use_orthogonal,
                self._activation_id,
            )
            input_size += self.hidden_size

        if self._layer_after_N > 0:
            self.mlp_after = MLPLayer(
                input_size,
                input_size,
                self._layer_after_N,
                self._use_orthogonal,
                self._activation_id,
            )

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_meta_policy_multi_head:
            self.v_out = nn.ModuleList([
                init_(nn.Linear(input_size, self._num_v_out)) for _ in range(self._num_meta_heads)
            ])
        elif self._use_popart:
            self.v_out = init_(PopArt(input_size, self._num_v_out, device=device))
        else:
            self.v_out = init_(nn.Linear(input_size, self._num_v_out))

        self.to(device)

    def _head_id_from_obs(self, share_obs):
        if not self._use_meta_policy_multi_head or not self._mixed_obs or "head_id" not in share_obs:
            return None
        h = check(share_obs["head_id"]).to(**self.tpdv)
        return h.squeeze(-1).long().clamp(0, self._num_meta_heads - 1)

    def forward(self, share_obs, rnn_states, masks, task_id=None):
        if self._mixed_obs:
            for key in share_obs.keys():
                share_obs[key] = check(share_obs[key]).to(**self.tpdv)
        else:
            share_obs = check(share_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        critic_features = self.base(share_obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)

        if self._use_influence_policy:
            mlp_share_obs = self.mlp(share_obs)
            critic_features = torch.cat([critic_features, mlp_share_obs], dim=1)

        if self._layer_after_N > 0:
            critic_features = self.mlp_after(critic_features)

        # Multi-Head Critic: V(s) 依赖策略 π，同一状态对不同 Head 价值不同，GAE 必须用对应 Head 的 Value
        head_id = self._head_id_from_obs(share_obs)
        if head_id is not None:
            all_v = torch.stack([self.v_out[h](critic_features) for h in range(self._num_meta_heads)], dim=1)
            values = torch.gather(all_v, 1, head_id.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, all_v.size(-1))).squeeze(1)
        else:
            values = self.v_out(critic_features)

        if self._num_v_out > 1 and task_id is not None and head_id is None:
            assert len(task_id.shape) == len(values.shape) and np.prod(task_id.shape) * self._num_v_out == np.prod(
                values.shape
            ), (task_id.shape, values.shape)
            values = torch.gather(values, -1, task_id.long())

        return values, rnn_states
