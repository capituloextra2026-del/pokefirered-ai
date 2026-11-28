"""Implementação limpa de PPO (GAE, clipping, entropia) em PyTorch."""
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula vantagens GAE e retornos. Shapes: (T, N)."""
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        next_val = last_values if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class PPOTrainer:
    def __init__(
        self,
        policy: nn.Module,
        device: torch.device,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.02,
        max_grad_norm: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 64,
    ):
        self.policy = policy.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch_size = minibatch_size

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        frames = torch.as_tensor(batch["frames"], dtype=torch.float32, device=self.device)
        states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        old_logp = torch.as_tensor(batch["log_probs"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        masks = torch.as_tensor(batch["action_masks"], dtype=torch.bool, device=self.device) if "action_masks" in batch else None
        t_dpos = torch.as_tensor(batch["next_dpos"], dtype=torch.float32, device=self.device) if "next_dpos" in batch else None
        t_col = torch.as_tensor(batch["next_col"], dtype=torch.float32, device=self.device) if "next_col" in batch else None
        t_dlg = torch.as_tensor(batch["next_dlg"], dtype=torch.float32, device=self.device) if "next_dlg" in batch else None
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = frames.shape[0]
        mb = min(self.minibatch_size, n)
        pg_losses, vf_losses, ents, kls, gnorms = [], [], [], [], []

        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                am = masks[idx] if masks is not None else None
                logits, values, _ = self.policy(frames[idx], states[idx], action_mask=am)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                log_ratio = new_logp - old_logp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

                pg1 = -adv[idx] * ratio
                pg2 = -adv[idx] * torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                vf_loss = 0.5 * ((values - returns[idx]) ** 2).mean()
                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy
                if t_dpos is not None and hasattr(self.policy, "last_aux"):
                    ap, ac, ad = self.policy.last_aux
                    loss = loss + 0.05 * ((ap - t_dpos[idx]) ** 2).mean()
                    loss = loss + 0.05 * nn.functional.binary_cross_entropy_with_logits(ac, t_col[idx])
                    loss = loss + 0.05 * nn.functional.binary_cross_entropy_with_logits(ad, t_dlg[idx])

                self.optimizer.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ents.append(float(entropy.item()))
                kls.append(float(approx_kl))
                gnorms.append(float(gn.item() if hasattr(gn, "item") else gn))

        with torch.no_grad():
            _, all_v, _ = self.policy(frames, states)
            var_y = torch.var(returns)
            ev = float((1.0 - torch.var(returns - all_v) / (var_y + 1e-8)).item()) if var_y > 1e-8 else 0.0

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "vf_loss": float(np.mean(vf_losses)),
            "entropy": float(np.mean(ents)),
            "kl": float(np.mean(kls)),
            "grad_norm": float(np.mean(gnorms)),
            "explained_var": ev,
        }
