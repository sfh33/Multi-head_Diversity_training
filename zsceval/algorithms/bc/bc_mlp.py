"""PyTorch MLP behaviour-cloning policy (no TensorFlow / Stable-Baselines)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCMLPPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 6,
        hidden_sizes: Sequence[int] = (256, 256),
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        layers: List[nn.Module] = []
        prev = self.obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.ReLU())
            prev = int(h)
        layers.append(nn.Linear(prev, self.num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        return self.net(obs.float())

    def action_logits(self, obs: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(np.asarray(obs, dtype=np.float32))
        return self.forward(obs)

    def action_probability(self, obs: np.ndarray) -> np.ndarray:
        """SB/GAIL-compatible API for BCEvalPolicy."""
        self.eval()
        with torch.no_grad():
            dev = next(self.parameters()).device
            obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(dev)
            logits = self.forward(obs_t)
            probs = F.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    def save_checkpoint(self, path: str, extra: dict | None = None) -> None:
        payload = {"state_dict": self.state_dict(), "obs_dim": self.obs_dim, "num_actions": self.num_actions}
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str, device: torch.device | None = None) -> Tuple["BCMLPPolicy", dict]:
        device = device or torch.device("cpu")
        ckpt = torch.load(path, map_location=device)
        hidden_sizes = ckpt.get("extra", {}).get("hidden_sizes", (256, 256))
        policy = cls(
            obs_dim=int(ckpt["obs_dim"]),
            num_actions=int(ckpt.get("num_actions", 6)),
            hidden_sizes=hidden_sizes,
        )
        policy.load_state_dict(ckpt["state_dict"])
        policy.to(device)
        return policy, ckpt
