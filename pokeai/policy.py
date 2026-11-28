"""Rede neural CNN + MLP dinâmica (largura e profundidade editáveis ao vivo: Net2Wider + Net2Deeper)."""
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# 9 ações discretas mapeadas para bits GBA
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
    # Tiles adjacentes nas 4 direções (↑, ↓, ←, →) normalizados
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


class FireRedPolicy(nn.Module):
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
        layers, injects = [], []
        in_d = cnn_dim + state_dim
        for d in self.mlp_dims:
            layers.append(nn.Linear(in_d, d))
            inj = nn.Linear(state_dim, d, bias=False)
            nn.init.zeros_(inj.weight)
            injects.append(inj)
            in_d = d
        self.mlps = nn.ModuleList(layers)
        self.state_inject = nn.ModuleList(injects)
        self.actor = nn.Linear(in_d, num_actions)
        self.critic = nn.Linear(in_d, 1)

    @torch.no_grad()
    def add_layer(self) -> List[int]:
        """Adiciona uma nova fileira oculta (Net2Deeper + injeção direta de estado do mapa)."""
        if len(self.mlp_dims) >= 6:
            return list(self.mlp_dims)
        dev = self.actor.weight.device
        d = self.mlp_dims[-1]
        new_lin = nn.Linear(d, d, device=dev)
        nn.init.eye_(new_lin.weight)
        new_lin.bias.zero_()
        new_inj = nn.Linear(self.state_dim, d, bias=False, device=dev)
        nn.init.zeros_(new_inj.weight)
        self.mlps.append(new_lin)
        self.state_inject.append(new_inj)
        self.mlp_dims.append(d)
        return list(self.mlp_dims)

    @torch.no_grad()
    def remove_layer(self) -> List[int]:
        """Remove a última fileira oculta (mínimo 1 fileira)."""
        if len(self.mlp_dims) <= 1:
            return list(self.mlp_dims)
        dev = self.actor.weight.device
        self.mlps.pop(len(self.mlps) - 1)
        self.state_inject.pop(len(self.state_inject) - 1)
        self.mlp_dims.pop()
        new_last = self.mlp_dims[-1]
        old_last = self.actor.in_features
        nact = nn.Linear(new_last, self.actor.out_features, device=dev)
        ncri = nn.Linear(new_last, 1, device=dev)
        k = min(new_last, old_last)
        nact.weight[:, :k].copy_(self.actor.weight[:, :k])
        nact.bias.copy_(self.actor.bias)
        ncri.weight[:, :k].copy_(self.critic.weight[:, :k])
        ncri.bias.copy_(self.critic.bias)
        self.actor, self.critic = nact, ncri
        return list(self.mlp_dims)

    @torch.no_grad()
    def resize_hidden(self, layer: str, delta: int) -> Tuple[int, List[int]]:
        """Adiciona ou remove neurônios em 'cnn' ou 'mlp0', 'mlp1', ... preservando pesos."""
        dev = self.actor.weight.device
        if layer == "cnn":
            old_c = self.cnn_fc[0].out_features
            new_c = max(32, min(512, old_c + delta))
            if new_c == old_c:
                return self.cnn_dim, list(self.mlp_dims)
            nc = nn.Linear(self.cnn_fc[0].in_features, new_c, device=dev)
            m0 = self.mlps[0]
            nm0 = nn.Linear(new_c + self.state_dim, m0.out_features, device=dev)
            if new_c > old_c:
                nc.weight[:old_c].copy_(self.cnn_fc[0].weight)
                nc.bias[:old_c].copy_(self.cnn_fc[0].bias)
                nc.weight[old_c:].mul_(0.05)
                nc.bias[old_c:].zero_()
                nm0.weight[:, :old_c].copy_(m0.weight[:, :old_c])
                nm0.weight[:, old_c:new_c].zero_()
            else:
                keep = torch.topk(self.cnn_fc[0].weight.abs().sum(dim=1), new_c, largest=True).indices.sort().values
                nc.weight.copy_(self.cnn_fc[0].weight[keep])
                nc.bias.copy_(self.cnn_fc[0].bias[keep])
                nm0.weight[:, :new_c].copy_(m0.weight[:, keep])
            nm0.weight[:, new_c:].copy_(m0.weight[:, old_c:])
            nm0.bias.copy_(m0.bias)
            self.cnn_fc = nn.Sequential(nc, nn.ReLU())
            self.mlps[0] = nm0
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
            # Redimensiona também a injeção direta de estado desta camada
            old_inj = self.state_inject[idx]
            ninj = nn.Linear(self.state_dim, new_d, bias=False, device=dev)
            if keep is None:
                ninj.weight[:old_d].copy_(old_inj.weight)
                ninj.weight[old_d:].zero_()
            else:
                ninj.weight.copy_(old_inj.weight[keep])
            self.state_inject[idx] = ninj
            self.mlp_dims[idx] = new_d

            if idx + 1 < len(self.mlps):
                nxt = self.mlps[idx + 1]
                nnxt = nn.Linear(new_d, nxt.out_features, device=dev)
                if keep is None:
                    nnxt.weight[:, :old_d].copy_(nxt.weight)
                    nnxt.weight[:, old_d:].zero_()
                else:
                    nnxt.weight.copy_(nxt.weight[:, keep])
                nnxt.bias.copy_(nxt.bias)
                self.mlps[idx + 1] = nnxt
            else:
                nact = nn.Linear(new_d, self.actor.out_features, device=dev)
                ncri = nn.Linear(new_d, 1, device=dev)
                if keep is None:
                    nact.weight[:, :old_d].copy_(self.actor.weight)
                    nact.weight[:, old_d:].zero_()
                    ncri.weight[:, :old_d].copy_(self.critic.weight)
                    ncri.weight[:, old_d:].zero_()
                else:
                    nact.weight.copy_(self.actor.weight[:, keep])
                    ncri.weight.copy_(self.critic.weight[:, keep])
                nact.bias.copy_(self.actor.bias)
                ncri.bias.copy_(self.critic.bias)
                self.actor, self.critic = nact, ncri
        return self.cnn_dim, list(self.mlp_dims)

    def forward(
        self, frames: torch.Tensor, state: torch.Tensor, capture: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        c = self.cnn_fc(self.cnn(frames))
        h = torch.cat([c, state], dim=-1)
        mlp_acts = []
        for idx, lin in enumerate(self.mlps):
            h = torch.relu(lin(h) + self.state_inject[idx](state))
            if capture:
                vis_n = max(6, min(28, self.mlp_dims[idx] // 12))
                mlp_acts.append(_pool_1d(h[0], vis_n))
        logits = self.actor(h)
        value = self.critic(h).squeeze(-1)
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
