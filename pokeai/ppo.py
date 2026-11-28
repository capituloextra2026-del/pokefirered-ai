"""Implementação limpa de PPO + symlog (DreamerV3) + PPG (Phasic Policy Gradient) + SIL (Self-Imitation Learning)."""
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.clamp(torch.abs(x), max=12.0))


class SILBuffer:
    """Self-Imitation Learning: guarda transições raras onde R > V(s) para consolidar marcos fortuitos."""

    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self.data: List[Tuple[np.ndarray, np.ndarray, int, np.ndarray, float]] = []

    def add_batch(self, frames: np.ndarray, states: np.ndarray, actions: np.ndarray, masks: np.ndarray, returns: np.ndarray, values: np.ndarray) -> None:
        for i in range(len(actions)):
            if returns[i] > values[i] + 0.05:
                if len(self.data) >= self.capacity:
                    self.data.pop(0)
                self.data.append((frames[i], states[i], int(actions[i]), masks[i], float(returns[i])))

    def sample(self, batch_size: int):
        if len(self.data) < 16:
            return None
        n = min(batch_size, len(self.data))
        idxs = np.random.choice(len(self.data), size=n, replace=False)
        fs, ss, acs, ms, rets = zip(*(self.data[j] for j in idxs))
        return (
            np.stack(fs, axis=0),
            np.stack(ss, axis=0),
            np.array(acs, dtype=np.int64),
            np.stack(ms, axis=0),
            np.array(rets, dtype=np.float32),
        )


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
        self.use_symlog = True
        self.sil_coef = 0.10
        self.ppg_kl_coef = 0.50
        self.router_l1_coef = 0.005
        self.sil_buf = SILBuffer(capacity=2048)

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
        b_ah = torch.as_tensor(batch["act_hist"], dtype=torch.float32, device=self.device) if "act_hist" in batch else None
        b_r5 = torch.as_tensor(batch["rad5_xy"], dtype=torch.float32, device=self.device) if "rad5_xy" in batch else None
        b_mv = torch.as_tensor(batch["mem_vec"], dtype=torch.float32, device=self.device) if "mem_vec" in batch else None
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = frames.shape[0]
        mb = min(self.minibatch_size, n)
        pg_losses, vf_losses, ents, kls, gnorms = [], [], [], [], []
        target_v = symlog(returns) if self.use_symlog else returns

        # Fase 1 (PPO Política Pura - sem interferência de gradientes auxiliares)
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                am = masks[idx] if masks is not None else None
                ah_i = b_ah[idx] if b_ah is not None else None
                r5_i = b_r5[idx] if b_r5 is not None else None
                mv_i = b_mv[idx] if b_mv is not None else None
                logits, values, _ = self.policy(frames[idx], states[idx], action_mask=am, act_hist=ah_i, rad5_xy=r5_i, mem_vec=mv_i)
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
                vf_loss = 0.5 * ((values - target_v[idx]) ** 2).mean()
                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy
                if hasattr(self.policy, "last_router_stats"):
                    rw, rent, rlb = self.policy.last_router_stats
                    loss = loss + self.router_l1_coef * rw + 0.01 * rlb - 0.005 * rent

                self.optimizer.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ents.append(float(entropy.item()))
                kls.append(float(approx_kl))
                gnorms.append(float(gn.item() if hasattr(gn, "item") else gn))

        # Fase 2 (PPG Auxiliar com âncora KL + RND Predictor)
        if t_dpos is not None and hasattr(self.policy, "last_aux"):
            with torch.no_grad():
                ref_logits, all_v_raw, _ = self.policy(frames, states, action_mask=masks)
                ref_probs = torch.softmax(ref_logits, dim=-1)
                pred_v_real = symexp(all_v_raw) if self.use_symlog else all_v_raw
            # Alimenta SIL buffer com trajetórias onde R > V(s)
            m_np = batch["action_masks"] if "action_masks" in batch else np.ones((n, 9), dtype=np.bool_)
            self.sil_buf.add_batch(batch["frames"], batch["states"], batch["actions"], m_np, batch["returns"], pred_v_real.cpu().numpy())

            perm = torch.randperm(n, device=self.device)[:mb]
            am = masks[perm] if masks is not None else None
            logits_aux, _, _ = self.policy(frames[perm], states[perm], action_mask=am)
            ap, ac, ad = self.policy.last_aux
            kl_anchor = (ref_probs[perm] * (torch.log(ref_probs[perm] + 1e-8) - torch.log_softmax(logits_aux, dim=-1))).sum(dim=-1).mean()
            aux_loss = (
                0.05 * ((ap - t_dpos[perm]) ** 2).mean()
                + 0.05 * nn.functional.binary_cross_entropy_with_logits(ac, t_col[perm])
                + 0.05 * nn.functional.binary_cross_entropy_with_logits(ad, t_dlg[perm])
                + self.ppg_kl_coef * kl_anchor
            )
            if hasattr(self.policy, "rnd_loss"):
                aux_loss = aux_loss + self.policy.rnd_loss(states[perm])
            self.optimizer.zero_grad()
            aux_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        # Fase 3 (SIL - Self-Imitation Learning off-policy para consolidar marcos raros)
        if self.sil_coef > 0.0:
            sb = self.sil_buf.sample(mb)
            if sb is not None:
                sf, ss, sa, sm, sr = sb
                sf_t = torch.as_tensor(sf, dtype=torch.float32, device=self.device)
                ss_t = torch.as_tensor(ss, dtype=torch.float32, device=self.device)
                sa_t = torch.as_tensor(sa, dtype=torch.long, device=self.device)
                sm_t = torch.as_tensor(sm, dtype=torch.bool, device=self.device)
                sr_t = torch.as_tensor(sr, dtype=torch.float32, device=self.device)
                s_logits, s_val, _ = self.policy(sf_t, ss_t, action_mask=sm_t)
                s_val_real = symexp(s_val) if self.use_symlog else s_val
                sil_adv = torch.clamp(sr_t - s_val_real.detach(), min=0.0, max=10.0)
                s_logp = Categorical(logits=s_logits).log_prob(sa_t)
                s_target = symlog(sr_t) if self.use_symlog else sr_t
                sil_loss = self.sil_coef * ((-s_logp * sil_adv).mean() + 0.5 * ((s_val - s_target) ** 2).mean())
                self.optimizer.zero_grad()
                sil_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

        with torch.no_grad():
            _, all_v, _ = self.policy(frames, states)
            all_v_real = symexp(all_v) if self.use_symlog else all_v
            var_y = torch.var(returns)
            ev = float((1.0 - torch.var(returns - all_v_real) / (var_y + 1e-8)).item()) if var_y > 1e-8 else 0.0

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "vf_loss": float(np.mean(vf_losses)),
            "entropy": float(np.mean(ents)),
            "kl": float(np.mean(kls)),
            "grad_norm": float(np.mean(gnorms)),
            "explained_var": ev,
        }
