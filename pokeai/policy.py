"""Rede neural CNN + DenseNet-MLP dinâmica (todas as fileiras conectadas a todas + largura/profundidade ao vivo)."""
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ACTION_NAMES = ["NADA", "A", "B", "START", "↑", "↓", "←", "→", "SELECT"]
ACTION_KEYS = [0x000, 0x001, 0x002, 0x008, 0x040, 0x080, 0x020, 0x010, 0x004]
NUM_ACTIONS = len(ACTION_KEYS)
STATE_DIM = 48


def encode_state_vector(obs: dict) -> np.ndarray:
    v = np.zeros(STATE_DIM, dtype=np.float32)
    v[0] = obs["map_group"] / 32.0
    v[1] = obs["map_num"] / 64.0
    v[2] = obs["x"] / 64.0
    v[3] = obs["y"] / 64.0
    v[4] = obs["facing"] / 4.0
    v[5] = float(obs["in_battle"])
    v[6] = float(obs["dialog_active"])
    v[7] = float(obs["player_free"])
    v[8] = bin(obs["badges"]).count("1") / 8.0
    v[9] = min(obs["money"] / 50000.0, 1.0)
    v[10] = obs["party_count"] / 6.0
    key = (obs["map_group"], obs["map_num"])
    main_maps = [(4, 1), (4, 0), (3, 0), (4, 3), (3, 19), (3, 1), (3, 20), (1, 0), (3, 2), (7, 0)]
    if key in main_maps:
        v[11 + main_maps.index(key)] = 1.0
    for i, p in enumerate(obs["party"][:6]):
        v[21 + i * 2] = p["level"] / 100.0
        v[22 + i * 2] = (p["hp"] / float(p["max_hp"])) if p["max_hp"] > 0 else 0.0
    v[33] = obs["enemy_level"] / 100.0
    v[34] = (obs["enemy_hp"] / float(obs["enemy_max_hp"])) if obs["enemy_max_hp"] > 0 else 0.0
    v[35] = 1.0 if obs["enemy_species"] > 0 else 0.0
    fb = obs.get("flags_bitmap", 0)
    for b in range(8):
        v[36 + b] = 1.0 if (fb & (1 << b)) else 0.0
    adj = obs.get("adj_tiles", [0, 0, 0, 0])
    for d in range(4):
        v[44 + d] = adj[d] / 7.0
    return v


def _pool_1d(t: torch.Tensor, k: int) -> List[float]:
    x = t.detach().float().cpu().flatten()
    if x.numel() == 0:
        return [0.0] * k
    chunks = torch.chunk(x, k)
    vals = [float(c.mean().item()) for c in chunks]
    while len(vals) < k:
        vals.append(0.0)
    mx = max(abs(a) for a in vals) or 1.0
    return [round(a / mx, 3) for a in vals]


def _resize_in_slice(lin: nn.Linear, offset: int, old_w: int, new_w: int, keep: Optional[torch.Tensor]) -> nn.Linear:
    """Redimensiona um bloco [offset : offset+old_w] nas colunas de entrada de `lin`."""
    dev = lin.weight.device
    out_f, in_f = lin.out_features, lin.in_features
    nlin = nn.Linear(in_f - old_w + new_w, out_f, device=dev)
    if offset > 0:
        nlin.weight[:, :offset].copy_(lin.weight[:, :offset])
    if keep is None:
        nlin.weight[:, offset : offset + old_w].copy_(lin.weight[:, offset : offset + old_w])
        nlin.weight[:, offset + old_w : offset + new_w].zero_()
    else:
        nlin.weight[:, offset : offset + new_w].copy_(lin.weight[:, offset + keep])
    tail = in_f - (offset + old_w)
    if tail > 0:
        nlin.weight[:, offset + new_w :].copy_(lin.weight[:, offset + old_w :])
    nlin.bias.copy_(lin.bias)
    return nlin


class FireRedPolicy(nn.Module):
    """DenseNet-MLP: cada fileira recebe [CNN, Estado, MLP1, ..., MLP_{k-1}] e Actor/Critic leem tudo."""

    def __init__(
        self,
        frame_stack: int = 4,
        state_dim: int = STATE_DIM,
        num_actions: int = NUM_ACTIONS,
        cnn_dim: int = 128,
        mlp_dims: Optional[List[int]] = None,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.cnn_dim = cnn_dim
        self.mlp_dims: List[int] = list(mlp_dims) if mlp_dims else [256, 128]
        self.cnn = nn.Sequential(
            nn.Conv2d(frame_stack, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, frame_stack, 80, 120)
            cnn_out = self.cnn(dummy).shape[1]
        self.cnn_fc = nn.Sequential(nn.Linear(cnn_out, cnn_dim), nn.ReLU())

        layers = []
        cum_in = cnn_dim + state_dim
        for d in self.mlp_dims:
            layers.append(nn.Linear(cum_in, d))
            cum_in += d
        self.mlps = nn.ModuleList(layers)
        self.actor = nn.Linear(cum_in, num_actions)
        self.critic = nn.Linear(cum_in, 1)

    def _total_in(self) -> int:
        return self.cnn_dim + self.state_dim + sum(self.mlp_dims)

    @torch.no_grad()
    def add_layer(self) -> List[int]:
        """Adiciona nova fileira conectada a todas as anteriores (preserva 100% da saída atual)."""
        if len(self.mlp_dims) >= 6:
            return list(self.mlp_dims)
        dev = self.actor.weight.device
        cum_in = self._total_in()
        d = self.mlp_dims[-1]
        new_lin = nn.Linear(cum_in, d, device=dev)
        new_lin.weight.zero_()
        # Identidade a partir da última fileira existente
        new_lin.weight[:, cum_in - d : cum_in].copy_(torch.eye(d, device=dev))
        new_lin.bias.zero_()
        self.mlps.append(new_lin)
        self.mlp_dims.append(d)

        # Actor e Critic passam a ler também a nova fileira (pesos novos zerados -> saída preservada!)
        nact = nn.Linear(cum_in + d, self.actor.out_features, device=dev)
        nact.weight[:, :cum_in].copy_(self.actor.weight)
        nact.weight[:, cum_in:].zero_()
        nact.bias.copy_(self.actor.bias)

        ncri = nn.Linear(cum_in + d, 1, device=dev)
        ncri.weight[:, :cum_in].copy_(self.critic.weight)
        ncri.weight[:, cum_in:].zero_()
        ncri.bias.copy_(self.critic.bias)

        self.actor, self.critic = nact, ncri
        return list(self.mlp_dims)

    @torch.no_grad()
    def remove_layer(self) -> List[int]:
        if len(self.mlp_dims) <= 1:
            return list(self.mlp_dims)
        dev = self.actor.weight.device
        self.mlps.pop(len(self.mlps) - 1)
        self.mlp_dims.pop()
        new_in = self._total_in()
        nact = nn.Linear(new_in, self.actor.out_features, device=dev)
        nact.weight.copy_(self.actor.weight[:, :new_in])
        nact.bias.copy_(self.actor.bias)
        ncri = nn.Linear(new_in, 1, device=dev)
        ncri.weight.copy_(self.critic.weight[:, :new_in])
        ncri.bias.copy_(self.critic.bias)
        self.actor, self.critic = nact, ncri
        return list(self.mlp_dims)

    @torch.no_grad()
    def resize_hidden(self, layer: str, delta: int) -> Tuple[int, List[int]]:
        dev = self.actor.weight.device
        if layer == "cnn":
            old_c = self.cnn_fc[0].out_features
            new_c = max(32, min(512, old_c + delta))
            if new_c == old_c:
                return self.cnn_dim, list(self.mlp_dims)
            nc = nn.Linear(self.cnn_fc[0].in_features, new_c, device=dev)
            if new_c > old_c:
                nc.weight[:old_c].copy_(self.cnn_fc[0].weight)
                nc.bias[:old_c].copy_(self.cnn_fc[0].bias)
                nc.weight[old_c:].mul_(0.05)
                nc.bias[old_c:].zero_()
                keep = None
            else:
                keep = torch.topk(self.cnn_fc[0].weight.abs().sum(dim=1), new_c, largest=True).indices.sort().values
                nc.weight.copy_(self.cnn_fc[0].weight[keep])
                nc.bias.copy_(self.cnn_fc[0].bias[keep])
            self.cnn_fc = nn.Sequential(nc, nn.ReLU())
            for j in range(len(self.mlps)):
                self.mlps[j] = _resize_in_slice(self.mlps[j], 0, old_c, new_c, keep)
            self.actor = _resize_in_slice(self.actor, 0, old_c, new_c, keep)
            self.critic = _resize_in_slice(self.critic, 0, old_c, new_c, keep)
            self.cnn_dim = new_c
            return self.cnn_dim, list(self.mlp_dims)

        if layer.startswith("mlp"):
            idx = int(layer[3:])
            if not (0 <= idx < len(self.mlps)):
                return self.cnn_dim, list(self.mlp_dims)
            cur = self.mlps[idx]
            old_d = cur.out_features
            new_d = max(32, min(1024, old_d + delta))
            if new_d == old_d:
                return self.cnn_dim, list(self.mlp_dims)
            ncur = nn.Linear(cur.in_features, new_d, device=dev)
            if new_d > old_d:
                ncur.weight[:old_d].copy_(cur.weight)
                ncur.bias[:old_d].copy_(cur.bias)
                ncur.weight[old_d:].mul_(0.05)
                ncur.bias[old_d:].zero_()
                keep = None
            else:
                keep = torch.topk(cur.weight.abs().sum(dim=1), new_d, largest=True).indices.sort().values
                ncur.weight.copy_(cur.weight[keep])
                ncur.bias.copy_(cur.bias[keep])
            self.mlps[idx] = ncur
            off = self.cnn_dim + self.state_dim + sum(self.mlp_dims[:idx])
            for j in range(idx + 1, len(self.mlps)):
                self.mlps[j] = _resize_in_slice(self.mlps[j], off, old_d, new_d, keep)
            self.actor = _resize_in_slice(self.actor, off, old_d, new_d, keep)
            self.critic = _resize_in_slice(self.critic, off, old_d, new_d, keep)
            self.mlp_dims[idx] = new_d
        return self.cnn_dim, list(self.mlp_dims)

    def forward(
        self, frames: torch.Tensor, state: torch.Tensor, capture: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        c = self.cnn_fc(self.cnn(frames))
        feats = [c, state]
        mlp_acts = []
        for idx, lin in enumerate(self.mlps):
            h = torch.relu(lin(torch.cat(feats, dim=-1)))
            feats.append(h)
            if capture:
                vis_n = max(6, min(28, self.mlp_dims[idx] // 12))
                mlp_acts.append(_pool_1d(h[0], vis_n))
        all_h = torch.cat(feats, dim=-1)
        logits = self.actor(all_h)
        value = self.critic(all_h).squeeze(-1)
        acts: Dict = {}
        if capture:
            probs = torch.softmax(logits[0], dim=-1).detach().cpu().tolist()
            st12 = [round(float(x), 3) for x in state[0][:12].detach().cpu().tolist()]
            vis_c = max(6, min(28, self.cnn_dim // 10))
            acts = {
                "input_state": st12,
                "cnn": _pool_1d(c[0], vis_c),
                "mlps": mlp_acts,
                "probs": [round(float(p), 4) for p in probs],
                "value": round(float(value[0].item()), 4),
                "cnn_dim": self.cnn_dim,
                "mlp_dims": list(self.mlp_dims),
            }
        return logits, value, acts

    @torch.no_grad()
    def act(self, frames: torch.Tensor, state: torch.Tensor, deterministic: bool = False, capture: bool = False):
        logits, value, acts = self.forward(frames, state, capture=capture)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, acts
