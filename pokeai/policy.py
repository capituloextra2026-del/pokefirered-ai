"""Rede neural CNN + MLP com captura de ativações reais para o painel web."""
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# 9 ações discretas mapeadas para bits GBA
# 0: NADA, 1: A, 2: B, 3: START, 4: UP, 5: DOWN, 6: LEFT, 7: RIGHT, 8: SELECT
ACTION_NAMES = ["NADA", "A", "B", "START", "↑", "↓", "←", "→", "SELECT"]
ACTION_KEYS = [0x000, 0x001, 0x002, 0x008, 0x040, 0x080, 0x020, 0x010, 0x004]
NUM_ACTIONS = len(ACTION_KEYS)
STATE_DIM = 48


def encode_state_vector(obs: dict) -> np.ndarray:
    """Codifica estado estruturado do jogo em vetor float32 de tamanho STATE_DIM."""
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
    # One-hot simplificado dos 10 mapas principais (indices 11..20)
    key = (obs["map_group"], obs["map_num"])
    main_maps = [(4, 1), (4, 0), (3, 0), (4, 3), (3, 19), (3, 1), (3, 20), (1, 0), (3, 2), (7, 0)]
    if key in main_maps:
        v[11 + main_maps.index(key)] = 1.0
    # Party (até 6 Pokémon: nível, razão HP) -> 12 floats (indices 21..32)
    for i, p in enumerate(obs["party"][:6]):
        v[21 + i * 2] = p["level"] / 100.0
        v[22 + i * 2] = (p["hp"] / float(p["max_hp"])) if p["max_hp"] > 0 else 0.0
    # Inimigo em batalha (indices 33..35)
    v[33] = obs["enemy_level"] / 100.0
    v[34] = (obs["enemy_hp"] / float(obs["enemy_max_hp"])) if obs["enemy_max_hp"] > 0 else 0.0
    v[35] = 1.0 if obs["enemy_species"] > 0 else 0.0
    # Flags bitmap (12 bits -> indices 36..47)
    fb = obs.get("flags_bitmap", 0)
    for b in range(12):
        v[36 + b] = 1.0 if (fb & (1 << b)) else 0.0
    return v


def _pool_1d(t: torch.Tensor, k: int) -> List[float]:
    """Resume um vetor 1D de ativações em k valores normalizados [-1, 1] para visualização."""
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
    def __init__(self, frame_stack: int = 4, state_dim: int = STATE_DIM, num_actions: int = NUM_ACTIONS, cnn_dim: int = 128, h1: int = 256, h2: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.cnn_dim = cnn_dim
        self.h1_dim = h1
        self.h2_dim = h2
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
        self.fc1 = nn.Linear(cnn_dim + state_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.actor = nn.Linear(h2, num_actions)
        self.critic = nn.Linear(h2, 1)

    @torch.no_grad()
    def resize_hidden(self, layer: str, delta: int) -> Tuple[int, int]:
        """Adiciona ou remove neurônios modularmente em MLP1 ou MLP2 preservando os pesos mais importantes."""
        dev = self.fc1.weight.device
        old_c, old_h1, old_h2 = self.cnn_fc[0].out_features, self.fc1.out_features, self.fc2.out_features
        if layer == "cnn":
            new_c = max(32, min(512, old_c + delta))
            if new_c == old_c:
                return old_h1, old_h2
            nc = nn.Linear(self.cnn_fc[0].in_features, new_c, device=dev)
            nfc1 = nn.Linear(new_c + self.state_dim, old_h1, device=dev)
            if new_c > old_c:
                nc.weight[:old_c].copy_(self.cnn_fc[0].weight)
                nc.bias[:old_c].copy_(self.cnn_fc[0].bias)
                nc.weight[old_c:].mul_(0.05)
                nc.bias[old_c:].zero_()
                nfc1.weight[:, :old_c].copy_(self.fc1.weight[:, :old_c])
                nfc1.weight[:, old_c:new_c].zero_()
            else:
                keep = torch.topk(self.cnn_fc[0].weight.abs().sum(dim=1), new_c, largest=True).indices.sort().values
                nc.weight.copy_(self.cnn_fc[0].weight[keep])
                nc.bias.copy_(self.cnn_fc[0].bias[keep])
                nfc1.weight[:, :new_c].copy_(self.fc1.weight[:, keep])
            nfc1.weight[:, new_c:].copy_(self.fc1.weight[:, old_c:])
            nfc1.bias.copy_(self.fc1.bias)
            self.cnn_fc = nn.Sequential(nc, nn.ReLU())
            self.fc1 = nfc1
            self.cnn_dim = new_c
        elif layer == "mlp1":
            new_h1 = max(32, min(1024, old_h1 + delta))
            if new_h1 == old_h1:
                return old_h1, old_h2
            nfc1 = nn.Linear(self.fc1.in_features, new_h1, device=dev)
            nfc2 = nn.Linear(new_h1, old_h2, device=dev)
            if new_h1 > old_h1:
                nfc1.weight[:old_h1].copy_(self.fc1.weight)
                nfc1.bias[:old_h1].copy_(self.fc1.bias)
                nfc1.weight[old_h1:].mul_(0.05)
                nfc1.bias[old_h1:].zero_()
                nfc2.weight[:, :old_h1].copy_(self.fc2.weight)
                nfc2.weight[:, old_h1:].zero_()
            else:
                keep = torch.topk(self.fc1.weight.abs().sum(dim=1), new_h1, largest=True).indices.sort().values
                nfc1.weight.copy_(self.fc1.weight[keep])
                nfc1.bias.copy_(self.fc1.bias[keep])
                nfc2.weight.copy_(self.fc2.weight[:, keep])
            nfc2.bias.copy_(self.fc2.bias)
            self.fc1, self.fc2 = nfc1, nfc2
            self.h1_dim = new_h1
        elif layer == "mlp2":
            new_h2 = max(32, min(512, old_h2 + delta))
            if new_h2 == old_h2:
                return old_h1, old_h2
            nfc2 = nn.Linear(old_h1, new_h2, device=dev)
            nact = nn.Linear(new_h2, self.actor.out_features, device=dev)
            ncri = nn.Linear(new_h2, 1, device=dev)
            if new_h2 > old_h2:
                nfc2.weight[:old_h2].copy_(self.fc2.weight)
                nfc2.bias[:old_h2].copy_(self.fc2.bias)
                nfc2.weight[old_h2:].mul_(0.05)
                nfc2.bias[old_h2:].zero_()
                nact.weight[:, :old_h2].copy_(self.actor.weight)
                nact.weight[:, old_h2:].zero_()
                ncri.weight[:, :old_h2].copy_(self.critic.weight)
                ncri.weight[:, old_h2:].zero_()
            else:
                keep = torch.topk(self.fc2.weight.abs().sum(dim=1), new_h2, largest=True).indices.sort().values
                nfc2.weight.copy_(self.fc2.weight[keep])
                nfc2.bias.copy_(self.fc2.bias[keep])
                nact.weight.copy_(self.actor.weight[:, keep])
                ncri.weight.copy_(self.critic.weight[:, keep])
            nact.bias.copy_(self.actor.bias)
            ncri.bias.copy_(self.critic.bias)
            self.fc2, self.actor, self.critic = nfc2, nact, ncri
            self.h2_dim = new_h2
        return self.h1_dim, self.h2_dim

    @torch.no_grad()
    def grow_hidden(self, add_h1: int = 64, add_h2: int = 32) -> Tuple[int, int]:
        self.resize_hidden("mlp1", add_h1)
        return self.resize_hidden("mlp2", add_h2)

    def forward(
        self, frames: torch.Tensor, state: torch.Tensor, capture: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, List[float]]]:
        c = self.cnn_fc(self.cnn(frames))
        fused = torch.cat([c, state], dim=-1)
        h1 = torch.relu(self.fc1(fused))
        h2 = torch.relu(self.fc2(h1))
        logits = self.actor(h2)
        value = self.critic(h2).squeeze(-1)
        acts: Dict[str, List[float]] = {}
        if capture:
            probs = torch.softmax(logits[0], dim=-1).detach().cpu().tolist()
            st12 = [round(float(x), 3) for x in state[0][:12].detach().cpu().tolist()]
            vis_c = max(6, min(32, self.cnn_dim // 10))
            vis_h1 = max(6, min(32, self.h1_dim // 16))
            vis_h2 = max(6, min(32, self.h2_dim // 10))
            acts = {
                "input_state": st12,
                "cnn": _pool_1d(c[0], vis_c),
                "mlp1": _pool_1d(h1[0], vis_h1),
                "mlp2": _pool_1d(h2[0], vis_h2),
                "probs": [round(float(p), 4) for p in probs],
                "value": round(float(value[0].item()), 4),
                "cnn_dim": self.cnn_dim,
                "h1_dim": self.h1_dim,
                "h2_dim": self.h2_dim,
            }
        return logits, value, acts

    @torch.no_grad()
    def act(self, frames: torch.Tensor, state: torch.Tensor, deterministic: bool = False, capture: bool = False):
        logits, value, acts = self.forward(frames, state, capture=capture)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, acts
