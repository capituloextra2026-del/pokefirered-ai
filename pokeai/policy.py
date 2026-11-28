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
    def __init__(self, frame_stack: int = 4, state_dim: int = STATE_DIM, num_actions: int = NUM_ACTIONS):
        super().__init__()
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
        self.cnn_fc = nn.Sequential(nn.Linear(cnn_out, 128), nn.ReLU())
        self.fc1 = nn.Linear(128 + state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.actor = nn.Linear(128, num_actions)
        self.critic = nn.Linear(128, 1)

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
            acts = {
                "input_state": st12,
                "cnn": _pool_1d(c[0], 16),
                "mlp1": _pool_1d(h1[0], 16),
                "mlp2": _pool_1d(h2[0], 12),
                "probs": [round(float(p), 4) for p in probs],
                "value": round(float(value[0].item()), 4),
            }
        return logits, value, acts

    @torch.no_grad()
    def act(self, frames: torch.Tensor, state: torch.Tensor, deterministic: bool = False, capture: bool = False):
        logits, value, acts = self.forward(frames, state, capture=capture)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, acts
