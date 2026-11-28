"""Rede neural CNN + DenseNet-MLP dinâmica (todas as fileiras conectadas a todas + sensores modulares ao vivo)."""
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ACTION_NAMES = ["NADA", "A", "B", "START", "↑", "↓", "←", "→", "SELECT"]
ACTION_KEYS = [0x000, 0x001, 0x002, 0x008, 0x040, 0x080, 0x020, 0x010, 0x004]
NUM_ACTIONS = len(ACTION_KEYS)
FRAME_CHANNELS = 5
STATE_DIM = 135

# Grupos modulares de sensores (ligar/desligar ao vivo no Dashboard sem perder pesos)
SENSOR_SLICES: Dict[str, Tuple[int, int]] = {
    "local_grid":     (48, 56),   # + canal 4 da CNN (grade egocêntrica 11x11)
    "entities_vec":   (56, 66),   # vetores (dx, dy) p/ porta/NPC/item + fronteira N/S/W/E
    "battle_tactics": (66, 96),   # golpes, PP, poder, tipos, efetividade Gen 3, cursores
    "bag_pokedex":    (96, 108),  # Pokébolas, Poções, HMs, itens-chave, Pokédex
    "story_flags":    (108, 124), # flags de história bits 8..22 + menu_open
    "temporal_mem":   (124, 135), # última ação, travado, tempo s/ ponto, objetivo + menu_id/cursor/opção
}

DEFAULT_SENSOR_TOGGLES: Dict[str, bool] = {k: True for k in SENSOR_SLICES}

# Matriz de efetividade de tipos Gen 3 (FireRed): índices 0..17 conforme constants/pokemon.h
# 0:NOR 1:FIG 2:FLY 3:POI 4:GRO 5:ROC 6:BUG 7:GHO 8:STE 9:MYS 10:FIR 11:WAT 12:GRA 13:ELE 14:PSY 15:ICE 16:DRA 17:DAR
_TYPE_CHART_SPARS = {
    (0, 5): 0.5, (0, 7): 0.0, (0, 8): 0.5,
    (1, 0): 2.0, (1, 2): 0.5, (1, 3): 0.5, (1, 5): 2.0, (1, 6): 0.5, (1, 7): 0.0, (1, 8): 2.0, (1, 14): 0.5, (1, 15): 2.0, (1, 17): 2.0,
    (2, 1): 2.0, (2, 5): 0.5, (2, 6): 2.0, (2, 8): 0.5, (2, 12): 2.0, (2, 13): 0.5,
    (3, 3): 0.5, (3, 4): 0.5, (3, 5): 0.5, (3, 7): 0.5, (3, 8): 0.0, (3, 12): 2.0,
    (4, 2): 0.0, (4, 3): 2.0, (4, 5): 2.0, (4, 6): 0.5, (4, 8): 2.0, (4, 10): 2.0, (4, 12): 0.5, (4, 13): 2.0,
    (5, 1): 0.5, (5, 2): 2.0, (5, 4): 0.5, (5, 6): 2.0, (5, 8): 0.5, (5, 10): 2.0, (5, 15): 2.0,
    (6, 1): 0.5, (6, 2): 0.5, (6, 3): 0.5, (6, 7): 0.5, (6, 8): 0.5, (6, 10): 0.5, (6, 12): 2.0, (6, 14): 2.0, (6, 17): 2.0,
    (7, 0): 0.0, (7, 7): 2.0, (7, 8): 0.5, (7, 14): 2.0, (7, 17): 0.5,
    (8, 5): 2.0, (8, 8): 0.5, (8, 10): 0.5, (8, 11): 0.5, (8, 13): 0.5, (8, 15): 2.0,
    (10, 5): 0.5, (10, 6): 2.0, (10, 8): 2.0, (10, 10): 0.5, (10, 11): 0.5, (10, 12): 2.0, (10, 15): 2.0, (10, 16): 0.5,
    (11, 4): 2.0, (11, 5): 2.0, (11, 10): 2.0, (11, 11): 0.5, (11, 12): 0.5, (11, 16): 0.5,
    (12, 2): 0.5, (12, 3): 0.5, (12, 4): 2.0, (12, 5): 2.0, (12, 6): 0.5, (12, 8): 0.5, (12, 10): 0.5, (12, 11): 2.0, (12, 12): 0.5, (12, 16): 0.5,
    (13, 2): 2.0, (13, 4): 0.0, (13, 11): 2.0, (13, 12): 0.5, (13, 13): 0.5, (13, 16): 0.5,
    (14, 1): 2.0, (14, 3): 2.0, (14, 8): 0.5, (14, 14): 0.5, (14, 17): 0.0,
    (15, 2): 2.0, (15, 4): 2.0, (15, 8): 0.5, (15, 10): 0.5, (15, 11): 0.5, (15, 12): 2.0, (15, 15): 0.5, (15, 16): 2.0,
    (16, 8): 0.5, (16, 16): 2.0,
    (17, 1): 0.5, (17, 7): 2.0, (17, 8): 0.5, (17, 14): 2.0, (17, 17): 0.5,
}


def type_effectiveness(move_type: int, def_t1: int, def_t2: int = 255) -> float:
    """Retorna multiplicador real Gen 3 (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)."""
    if move_type < 0 or move_type >= 18:
        return 1.0
    m = 1.0
    if 0 <= def_t1 < 18:
        m *= _TYPE_CHART_SPARS.get((move_type, def_t1), 1.0)
    if 0 <= def_t2 < 18 and def_t2 != def_t1:
        m *= _TYPE_CHART_SPARS.get((move_type, def_t2), 1.0)
    return m


def _norm_eff(mult: float) -> float:
    if mult <= 0.0:
        return 0.0
    if mult <= 0.25:
        return 0.15
    if mult <= 0.5:
        return 0.30
    if mult <= 1.0:
        return 0.50
    if mult <= 2.0:
        return 0.80
    return 1.0


def compute_valid_action_mask(obs: dict, use_masking: bool = True) -> np.ndarray:
    """Módulo 1 (IAM Contextual): mascara apenas direções bloqueadas por parede quando livre no overworld."""
    mask = np.ones(NUM_ACTIONS, dtype=np.bool_)
    if not use_masking:
        return mask
    if obs.get("player_free") and not obs.get("in_battle") and not obs.get("dialog_active") and not obs.get("menu_open"):
        adj = obs.get("adj_tiles", [0, 0, 0, 0])
        for d in range(4):
            if adj[d] == 1:  # Parede/Colisão
                mask[4 + d] = False
        if not mask[4:8].any():
            mask[4:8] = True
    return mask


def encode_state_vector(obs: dict, ctx: Optional[dict] = None) -> np.ndarray:
    v = np.zeros(STATE_DIM, dtype=np.float32)
    # --- Bloco base [0..47] (100% compatível com checkpoints anteriores) ---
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

    # --- 1. local_grid + geometria [48..55] ---
    v[48] = min(obs.get("map_width", 0) / 64.0, 1.0)
    v[49] = min(obs.get("map_height", 0) / 64.0, 1.0)
    cm = obs.get("map_conn_mask", 0)
    v[50] = 1.0 if (cm & 1) else 0.0  # N
    v[51] = 1.0 if (cm & 2) else 0.0  # S
    v[52] = 1.0 if (cm & 4) else 0.0  # W
    v[53] = 1.0 if (cm & 8) else 0.0  # E
    v[54] = min(obs.get("player_elevation", 0) / 15.0, 1.0)
    lg = obs.get("local_grid")
    if lg is not None and len(lg) == 121:
        v[55] = float(np.sum((lg == 0) | (lg == 2) | (lg == 3))) / 121.0

    # --- 2. entities_vec [56..65] ---
    px, py = obs["x"], obs["y"]
    ents = obs.get("entities", [])
    for idx_k, target_kind in enumerate((3, 1, 2)):  # Porta, NPC, Item
        best_d = 9999
        bdx, bdy = 0.0, 0.0
        for e in ents:
            if e["kind"] == target_kind:
                dx = e["x"] - px
                dy = e["y"] - py
                dist = abs(dx) + abs(dy)
                if dist < best_d:
                    best_d = dist
                    bdx = max(-1.0, min(1.0, dx / 15.0))
                    bdy = max(-1.0, min(1.0, dy / 15.0))
        v[56 + idx_k * 2] = bdx
        v[57 + idx_k * 2] = bdy
    if ctx and "quad_unexplored" in ctx:
        qu = ctx["quad_unexplored"]
        for qi in range(4):
            v[62 + qi] = float(qu[qi])

    # --- 3. battle_tactics [66..95] ---
    bf = obs.get("battle_flags", 0)
    v[66] = 1.0 if (bf & 1) else 0.0  # trainer
    v[67] = 1.0 if (bf & 2) else 0.0  # double
    v[68] = 1.0 if (bf & 4) else 0.0  # safari
    v[69] = 1.0 if (bf & 8) else 0.0  # legendary
    v[70] = min(obs.get("battle_action_cursor", 0) / 3.0, 1.0)
    v[71] = min(obs.get("battle_move_cursor", 0) / 3.0, 1.0)
    v[72] = min(obs.get("active_party_idx", 0) / 5.0, 1.0)
    v[73] = 1.0 if obs.get("player_status", 0) else 0.0
    v[74] = 1.0 if obs.get("enemy_status", 0) else 0.0
    pt1 = obs.get("player_type1", 255)
    pt2 = obs.get("player_type2", 255)
    et1 = obs.get("enemy_type1", 255)
    et2 = obs.get("enemy_type2", 255)
    v[75] = (pt1 / 18.0) if pt1 < 18 else 0.0
    v[76] = (pt2 / 18.0) if pt2 < 18 else 0.0
    v[77] = (et1 / 18.0) if et1 < 18 else 0.0
    v[78] = (et2 / 18.0) if et2 < 18 else 0.0
    moves = obs.get("active_moves", [])
    best_score, best_m = -1.0, 0
    for mi in range(4):
        base = 79 + mi * 4
        if mi < len(moves) and moves[mi].get("move_id", 0) > 0:
            mv = moves[mi]
            pp_n = min(mv.get("pp", 0) / 35.0, 1.0)
            pw_n = min(mv.get("power", 0) / 150.0, 1.0)
            eff = type_effectiveness(mv.get("type", 255), et1, et2) if obs["in_battle"] else 1.0
            eff_n = _norm_eff(eff)
            v[base] = 1.0
            v[base + 1] = pp_n
            v[base + 2] = pw_n
            v[base + 3] = eff_n
            sc = pw_n * eff if mv.get("pp", 0) > 0 else -1.0
            if sc > best_score:
                best_score, best_m = sc, mi
    v[95] = best_m / 3.0

    # --- 4. bag_pokedex [96..107] ---
    v[96] = min(obs.get("pokeballs_count", 0) / 20.0, 1.0)
    v[97] = min(obs.get("potions_count", 0) / 20.0, 1.0)
    v[98] = min(obs.get("status_heals_count", 0) / 10.0, 1.0)
    v[99] = min(obs.get("dex_seen", 0) / 151.0, 1.0)
    v[100] = min(obs.get("dex_caught", 0) / 151.0, 1.0)
    v[101] = bin(obs.get("party_status_mask", 0)).count("1") / 6.0
    v[102] = bin(obs.get("hm_mask", 0)).count("1") / 6.0
    km = obs.get("key_items_mask", 0)
    v[103] = 1.0 if (km & (1 << 0)) else 0.0  # Oak's Parcel
    v[104] = 1.0 if (km & (1 << 2)) else 0.0  # Bicycle
    v[105] = 1.0 if (km & (1 << 3)) else 0.0  # Poke Flute
    v[106] = 1.0 if (km & (1 << 4)) else 0.0  # Silph Scope
    v[107] = 1.0 if (km & (1 << 5)) else 0.0  # S.S. Ticket

    # --- 5. story_flags bits 8..22 [108..122] + menu_open [123] ---
    for i in range(15):
        v[108 + i] = 1.0 if (fb & (1 << (8 + i))) else 0.0
    v[123] = float(obs.get("menu_open", 1 if (not obs["in_battle"] and not obs["dialog_active"] and not obs["player_free"]) else 0))

    # --- 6. temporal_mem + próximo objetivo [124..131] ---
    if ctx:
        v[124] = float(ctx.get("last_action", 0)) / max(1, NUM_ACTIONS - 1)
        v[125] = min(float(ctx.get("stuck_steps", 0)) / 30.0, 1.0)
        v[126] = min(float(ctx.get("steps_since_reward", 0)) / 60.0, 1.0)
        v[127] = min(float(ctx.get("ep_progress", 0.0)), 1.0)
        wp = ctx.get("waypoint")
        if wp is not None:
            dx_w = wp[0] - px
            dy_w = wp[1] - py
            v[128] = 1.0
            v[129] = max(-1.0, min(1.0, dx_w / 32.0))
            v[130] = max(-1.0, min(1.0, dy_w / 32.0))
            v[131] = min((abs(dx_w) + abs(dy_w)) / 64.0, 1.0)
    v[132] = obs.get("menu_id", 0) / 6.0
    v[133] = min(obs.get("menu_cursor", 0) / 8.0, 1.0)
    v[134] = min(obs.get("menu_option", 0) / 8.0, 1.0)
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
    """DenseNet-MLP: cada fileira recebe [CNN, Estado(128), MLP1, ..., MLP_{k-1}] e Actor/Critic leem tudo."""

    def __init__(
        self,
        frame_stack: int = FRAME_CHANNELS,
        state_dim: int = STATE_DIM,
        num_actions: int = NUM_ACTIONS,
        cnn_dim: int = 128,
        mlp_dims: Optional[List[int]] = None,
        thought_cycles: int = 2,
    ):
        super().__init__()
        self.frame_stack = frame_stack
        self.state_dim = state_dim
        self.cnn_dim = cnn_dim
        self.mlp_dims: List[int] = list(mlp_dims) if mlp_dims else [256, 128]
        self.thought_cycles: int = max(1, min(4, int(thought_cycles)))
        self.trace_k: int = 20
        self.action_hist_k: int = 16
        self.mem_k: int = 32
        self.use_transformer: bool = True
        self.attn_strength: float = 1.0
        self.sensor_toggles: Dict[str, bool] = dict(DEFAULT_SENSOR_TOGGLES)
        self.register_buffer("state_mask", torch.ones(state_dim, dtype=torch.float32), persistent=False)
        self._use_local_grid_ch = True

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
        # Feedback total (Última camada -> Primeira camada e todas as camadas nos ciclos de pensamento)
        self.feedback_proj = nn.Linear(self.mlp_dims[-1], cnn_dim)
        nn.init.zeros_(self.feedback_proj.weight)
        nn.init.zeros_(self.feedback_proj.bias)
        # Memória dos últimos K neurônios percorridos antes da camada atual (K desbloqueado 0..512 ao vivo)
        self.trace_proj = nn.Linear(512, cnn_dim)
        nn.init.zeros_(self.trace_proj.weight)
        nn.init.zeros_(self.trace_proj.bias)
        # Memória das últimas A ações escolhidas (A desbloqueado 0..256 ao vivo)
        self.act_hist_proj = nn.Linear(256, cnn_dim)
        nn.init.zeros_(self.act_hist_proj.weight)
        nn.init.zeros_(self.act_hist_proj.bias)
        # Projeção (dx, dy, valor_modular) de cada um dos 121 objetos/colisões no raio de 5 blocos
        self.rad5_proj = nn.Linear(363, cnn_dim)
        nn.init.zeros_(self.rad5_proj.weight)
        nn.init.zeros_(self.rad5_proj.bias)
        # Memória Scratchpad gravável pela IA (0..256 caracteres ajustável no HUD)
        self.mem_read_proj = nn.Linear(256, cnn_dim)
        nn.init.zeros_(self.mem_read_proj.weight)
        nn.init.zeros_(self.mem_read_proj.bias)
        self.mem_write_head = nn.Linear(cum_in, 256)
        nn.init.zeros_(self.mem_write_head.weight)
        nn.init.zeros_(self.mem_write_head.bias)
        # Bloco Transformer (Multi-Head Self-Attention entre Visão, Estado, Memória, Ações e Raio 5)
        self.state_tok_proj = nn.Linear(state_dim, cnn_dim)
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=cnn_dim, nhead=4, dim_feedforward=cnn_dim * 2, dropout=0.0, batch_first=True, activation="gelu"
        )
        self.attn_gate = nn.Parameter(torch.zeros(1))
        # Módulo 8: Cabeças auxiliares de World Model (próxima posição dx/dy, colisão, diálogo)
        self.aux_pos_head = nn.Linear(cum_in, 2)
        self.aux_col_head = nn.Linear(cum_in, 1)
        self.aux_dlg_head = nn.Linear(cum_in, 1)
        # Módulo RND: Random Network Distillation sobre estado (curiosidade semântica além de X,Y)
        self.rnd_target = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        for p in self.rnd_target.parameters():
            p.requires_grad = False
        self.rnd_pred = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        # Computação condicional estruturada (Slimmable Soft-Gating 25%/50%/75%/100% por roteador suave)
        self.budget_head = nn.Linear(cnn_dim + state_dim, 4)
        nn.init.zeros_(self.budget_head.weight)
        nn.init.zeros_(self.budget_head.bias)
        self.actor = nn.Linear(cum_in, num_actions)
        self.critic = nn.Linear(cum_in, 1)

    def _sync_feedback_proj(self, dev) -> None:
        in_d, out_d = self.mlp_dims[-1], self.cnn_dim
        if self.feedback_proj.in_features != in_d or self.feedback_proj.out_features != out_d:
            nfb = nn.Linear(in_d, out_d, device=dev)
            nn.init.zeros_(nfb.weight)
            nn.init.zeros_(nfb.bias)
            ci = min(in_d, self.feedback_proj.in_features)
            co = min(out_d, self.feedback_proj.out_features)
            nfb.weight[:co, :ci].copy_(self.feedback_proj.weight[:co, :ci])
            nfb.bias[:co].copy_(self.feedback_proj.bias[:co])
            self.feedback_proj = nfb
        if self.trace_proj.out_features != out_d:
            ntp = nn.Linear(512, out_d, device=dev)
            nn.init.zeros_(ntp.weight)
            nn.init.zeros_(ntp.bias)
            co = min(out_d, self.trace_proj.out_features)
            ntp.weight[:co, :].copy_(self.trace_proj.weight[:co, :])
            ntp.bias[:co].copy_(self.trace_proj.bias[:co])
            self.trace_proj = ntp
        if self.act_hist_proj.out_features != out_d:
            nap = nn.Linear(256, out_d, device=dev)
            nn.init.zeros_(nap.weight)
            nn.init.zeros_(nap.bias)
            co = min(out_d, self.act_hist_proj.out_features)
            nap.weight[:co, :].copy_(self.act_hist_proj.weight[:co, :])
            nap.bias[:co].copy_(self.act_hist_proj.bias[:co])
            self.act_hist_proj = nap
        if self.rad5_proj.out_features != out_d:
            nrp = nn.Linear(363, out_d, device=dev)
            nn.init.zeros_(nrp.weight)
            nn.init.zeros_(nrp.bias)
            co = min(out_d, self.rad5_proj.out_features)
            nrp.weight[:co, :].copy_(self.rad5_proj.weight[:co, :])
            nrp.bias[:co].copy_(self.rad5_proj.bias[:co])
            self.rad5_proj = nrp
        if self.mem_read_proj.out_features != out_d:
            nmr = nn.Linear(256, out_d, device=dev)
            nn.init.zeros_(nmr.weight)
            nn.init.zeros_(nmr.bias)
            co = min(out_d, self.mem_read_proj.out_features)
            nmr.weight[:co, :].copy_(self.mem_read_proj.weight[:co, :])
            nmr.bias[:co].copy_(self.mem_read_proj.bias[:co])
            self.mem_read_proj = nmr
        tot_in = self._total_in()
        if self.mem_write_head.in_features != tot_in:
            nmw = nn.Linear(tot_in, 256, device=dev)
            nn.init.zeros_(nmw.weight)
            nn.init.zeros_(nmw.bias)
            ci = min(tot_in, self.mem_write_head.in_features)
            nmw.weight[:, :ci].copy_(self.mem_write_head.weight[:, :ci])
            nmw.bias.copy_(self.mem_write_head.bias)
            self.mem_write_head = nmw
            for attr, out_f in (("aux_pos_head", 2), ("aux_col_head", 1), ("aux_dlg_head", 1)):
                old_h = getattr(self, attr)
                nh = nn.Linear(tot_in, out_f, device=dev)
                nn.init.zeros_(nh.weight)
                nn.init.zeros_(nh.bias)
                nh.weight[:, :ci].copy_(old_h.weight[:, :ci])
                nh.bias.copy_(old_h.bias)
                setattr(self, attr, nh)
        if self.state_tok_proj.out_features != out_d:
            nst = nn.Linear(self.state_dim, out_d, device=dev)
            nn.init.xavier_uniform_(nst.weight)
            nn.init.zeros_(nst.bias)
            self.state_tok_proj = nst
            nhead = 4 if out_d % 4 == 0 else (2 if out_d % 2 == 0 else 1)
            self.attn_layer = nn.TransformerEncoderLayer(
                d_model=out_d, nhead=nhead, dim_feedforward=out_d * 2, dropout=0.0, batch_first=True, activation="gelu"
            ).to(dev)
        b_in, b_out = self.cnn_dim + self.state_dim, 4
        if self.budget_head.in_features != b_in or self.budget_head.out_features != b_out:
            nb = nn.Linear(b_in, b_out, device=dev)
            nn.init.zeros_(nb.weight)
            nn.init.zeros_(nb.bias)
            ci = min(b_in, self.budget_head.in_features)
            co = min(b_out, self.budget_head.out_features)
            nb.weight[:co, :ci].copy_(self.budget_head.weight[:co, :ci])
            nb.bias[:co].copy_(self.budget_head.bias[:co])
            self.budget_head = nb

    def set_sensor_toggles(self, toggles: Dict[str, bool]) -> None:
        for k, v in toggles.items():
            if k in self.sensor_toggles:
                self.sensor_toggles[k] = bool(v)
        mask = torch.ones(self.state_dim, dtype=torch.float32, device=self.state_mask.device)
        for k, (lo, hi) in SENSOR_SLICES.items():
            if not self.sensor_toggles.get(k, True) and hi <= self.state_dim:
                mask[lo:hi] = 0.0
        self.state_mask.copy_(mask)
        self._use_local_grid_ch = bool(self.sensor_toggles.get("local_grid", True))

    @torch.no_grad()
    def load_compatible_state_dict(self, sd: Dict[str, torch.Tensor]) -> str:
        """Carrega pesos exatos ou migra automaticamente checkpoints antigos (4ch/48dim -> 5ch/128dim)."""
        cur = self.state_dict()
        if all(k in sd and sd[k].shape == v.shape for k, v in cur.items()):
            self.load_state_dict(sd)
            return "exact"
        new_sd = {}
        for k, v in cur.items():
            if k not in sd:
                new_sd[k] = v.clone()
                continue
            old = sd[k]
            if old.shape == v.shape:
                new_sd[k] = old
            elif k == "cnn.0.weight" and old.ndim == 4 and v.ndim == 4 and old.shape[0] == v.shape[0] and old.shape[2:] == v.shape[2:]:
                t = torch.zeros_like(v)
                cmin = min(old.shape[1], v.shape[1])
                t[:, :cmin, :, :].copy_(old[:, :cmin, :, :])
                new_sd[k] = t
            elif old.ndim == 2 and v.ndim == 2 and old.shape[0] == v.shape[0] and old.shape[1] < v.shape[1]:
                # Expansão de STATE_DIM (48 -> 128): preserva [0 : cnn_dim+48] e a cauda das MLPs
                diff = v.shape[1] - old.shape[1]
                old_sdim = self.state_dim - diff
                split = self.cnn_dim + old_sdim
                t = torch.zeros_like(v)
                if 0 < split <= old.shape[1]:
                    t[:, :split].copy_(old[:, :split])
                    tail = old.shape[1] - split
                    if tail > 0 and split + diff + tail <= v.shape[1]:
                        t[:, split + diff : split + diff + tail].copy_(old[:, split:])
                else:
                    t[:, : old.shape[1]].copy_(old)
                new_sd[k] = t
            else:
                new_sd[k] = v.clone()
        self.load_state_dict(new_sd)
        return "migrated"

    def _total_in(self) -> int:
        return self.cnn_dim + self.state_dim + sum(self.mlp_dims)

    @torch.no_grad()
    def add_layer(self) -> List[int]:
        """Adiciona nova fileira conectada a todas as anteriores (preserva 100% da saída atual, sem limite fixo)."""
        dev = self.actor.weight.device
        cum_in = self._total_in()
        d = self.mlp_dims[-1]
        new_lin = nn.Linear(cum_in, d, device=dev)
        new_lin.weight.zero_()
        new_lin.weight[:, cum_in - d : cum_in].copy_(torch.eye(d, device=dev))
        new_lin.bias.zero_()
        self.mlps.append(new_lin)
        self.mlp_dims.append(d)

        nact = nn.Linear(cum_in + d, self.actor.out_features, device=dev)
        nact.weight[:, :cum_in].copy_(self.actor.weight)
        nact.weight[:, cum_in:].zero_()
        nact.bias.copy_(self.actor.bias)

        ncri = nn.Linear(cum_in + d, 1, device=dev)
        ncri.weight[:, :cum_in].copy_(self.critic.weight)
        ncri.weight[:, cum_in:].zero_()
        ncri.bias.copy_(self.critic.bias)

        self.actor, self.critic = nact, ncri
        self._sync_feedback_proj(dev)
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
        self._sync_feedback_proj(dev)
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
            self._sync_feedback_proj(dev)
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
            self._sync_feedback_proj(dev)
        return self.cnn_dim, list(self.mlp_dims)

    def forward(
        self,
        frames: torch.Tensor,
        state: torch.Tensor,
        capture: bool = False,
        act_hist: Optional[torch.Tensor] = None,
        rad5_xy: Optional[torch.Tensor] = None,
        mem_vec: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        if not self._use_local_grid_ch and frames.shape[1] >= 5:
            frames = frames.clone()
            frames[:, 4] = 0.0
        if not all(self.sensor_toggles.values()):
            state = state * self.state_mask.to(state.device)
        c_base = self.cnn_fc(self.cnn(frames))
        ahk = max(0, int(self.action_hist_k))
        tok_ah = torch.zeros_like(c_base)
        if act_hist is not None and ahk > 0:
            ah = act_hist.to(frames.device)
            if ahk < 256:
                ah = ah.clone()
                ah[:, ahk:] = 0.0
            tok_ah = torch.tanh(self.act_hist_proj(ah))
        tok_r5 = torch.tanh(self.rad5_proj(rad5_xy.to(frames.device))) if (rad5_xy is not None and self._use_local_grid_ch) else torch.zeros_like(c_base)
        mk = max(0, min(256, int(self.mem_k)))
        tok_mem = torch.zeros_like(c_base)
        if mem_vec is not None and mk > 0:
            mv = mem_vec.to(frames.device)
            if mk < 256:
                mv = mv.clone()
                mv[:, mk:] = 0.0
            tok_mem = torch.tanh(self.mem_read_proj(mv))
        tok_st = torch.tanh(self.state_tok_proj(state))
        # Transformer Self-Attention entre os 5 tokens multimodais (Visão, Estado, Ações, Raio5, Memória)
        if self.use_transformer:
            tokens = torch.stack([c_base, tok_st, tok_ah, tok_r5, tok_mem], dim=1)  # [B, 5, cnn_dim]
            attn_out = self.attn_layer(tokens)[:, 0, :]
            c_base = torch.relu(c_base + float(self.attn_strength) * torch.tanh(self.attn_gate) * attn_out + 0.25 * (tok_ah + tok_r5 + tok_mem))
        else:
            c_base = torch.relu(c_base + 0.25 * (tok_ah + tok_r5 + tok_mem))
        c = c_base
        cycles = max(1, min(4, int(self.thought_cycles)))
        mlp_acts = []
        last_h = None
        feats = [c, state]
        layer_active_counts = []
        tk = max(0, int(self.trace_k))
        trace_vec = torch.zeros((frames.shape[0], 512), device=frames.device, dtype=torch.float32)
        for cyc in range(cycles):
            if cyc > 0 and last_h is not None:
                # Última camada chama a primeira e realimenta todas as camadas + trilha dos últimos K neurônios!
                fb = torch.tanh(self.feedback_proj(last_h))
                tr_fb = torch.tanh(self.trace_proj(trace_vec)) if tk > 0 else 0.0
                c = torch.relu(c_base + 0.5 * fb + 0.25 * tr_fb)
            feats = [c, state]
            # Roteador suave Slimmable (25% / 50% / 75% / 100% largura contígua estruturada)
            r_probs = torch.softmax(self.budget_head(torch.cat([c, state], dim=-1)), dim=-1)  # [B, 4]
            # Cumulative tail weights: [1.0, p1+p2+p3, p2+p3, p3]
            q0 = torch.ones((r_probs.shape[0], 1), device=r_probs.device, dtype=r_probs.dtype)
            q1 = (r_probs[:, 1:4].sum(dim=-1, keepdim=True))
            q2 = (r_probs[:, 2:4].sum(dim=-1, keepdim=True))
            q3 = r_probs[:, 3:4]
            width_frac = 0.25 * (q0 + q1 + q2 + q3).squeeze(-1)
            r_ent = -(r_probs * torch.log(r_probs + 1e-8)).sum(dim=-1)
            # Load-balancing loss para evitar Routing Collapse
            mean_rp = r_probs.mean(dim=0)
            self.last_router_stats = (width_frac.mean(), r_ent.mean(), ((mean_rp - 0.25) ** 2).sum() * 4.0)
            if cyc == cycles - 1:
                mlp_acts = []
            for idx, lin in enumerate(self.mlps):
                # Cada camada recebe c enriquecido com a trilha dos últimos K neurônios percorridos antes dela
                if idx > 0 and tk > 0:
                    c_tr = torch.relu(c + 0.25 * torch.tanh(self.trace_proj(trace_vec)))
                    in_vec = torch.cat([c_tr, state] + feats[2:], dim=-1)
                else:
                    in_vec = torch.cat(feats, dim=-1)
                raw_h = lin(in_vec)
                # Aplica máscara estruturada contígua Slimmable (4 blocos de 25%) com Soft Gating
                D = raw_h.shape[1]
                b1, b2, b3 = D // 4, D // 2, (3 * D) // 4
                w_mask = torch.cat([
                    q0.expand(-1, b1),
                    q1.expand(-1, b2 - b1),
                    q2.expand(-1, b3 - b2),
                    q3.expand(-1, D - b3),
                ], dim=-1)
                h = torch.relu(raw_h) * torch.sigmoid(raw_h) * w_mask
                feats.append(h)
                last_h = h
                if tk > 0:
                    kk = min(tk, h.shape[1])
                    top_idx = torch.topk(h.detach(), k=kk, dim=-1).indices.float() / max(1.0, float(h.shape[1]))
                    if kk <= 512:
                        trace_vec = torch.zeros((h.shape[0], 512), device=h.device, dtype=torch.float32)
                        trace_vec[:, :kk] = top_idx
                    else:
                        trace_vec = torch.nn.functional.adaptive_avg_pool1d(top_idx.unsqueeze(1), 512).squeeze(1)
                fired = (h > 0.05).float().sum(dim=-1)
                if idx >= len(layer_active_counts):
                    layer_active_counts.append(fired)
                else:
                    layer_active_counts[idx] = layer_active_counts[idx] + fired
                if capture and cyc == cycles - 1:
                    vis_n = max(6, min(28, self.mlp_dims[idx] // 12))
                    mlp_acts.append(_pool_1d(h[0], vis_n))
        all_h = torch.cat(feats, dim=-1)
        logits = self.actor(all_h)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool().to(logits.device), -1e9)
        value = self.critic(all_h).squeeze(-1)
        mem_out = torch.sigmoid(self.mem_write_head(all_h))
        self.last_mem_write = mem_out.detach()
        self.last_aux = (self.aux_pos_head(all_h), self.aux_col_head(all_h).squeeze(-1), self.aux_dlg_head(all_h).squeeze(-1))

        # Contagem literal de neurônios percorridos por camada (para pontuação modular no treino)
        self.last_layer_neurons = torch.stack(layer_active_counts, dim=-1).detach()  # [B, num_layers]
        total_fired = self.last_layer_neurons.sum(dim=-1)
        self.last_thought_score = total_fired
        acts: Dict = {}
        if capture:
            probs = torch.softmax(logits[0], dim=-1).detach().cpu().tolist()
            s0 = state[0].detach().cpu()
            st24 = [
                float(s0[0]), float(s0[1]), float(s0[2]), float(s0[3]), float(s0[4]),
                float(s0[5]), float(s0[6]), float(s0[7]), float(s0[123]), float(s0[8]),
                float(s0[44]), float(s0[45]), float(s0[46]), float(s0[47]),
                float(s0[129]), float(s0[130]), float(s0[131]),
                float(s0[55]), float(s0[56:58].abs().mean()), float(s0[58:60].abs().mean()),
                float(s0[62:66].mean()), float(max(s0[82], s0[86], s0[90], s0[94])),
                float(s0[96:99].mean()), float(s0[125]),
            ]
            st12 = [round(x, 3) for x in st24]
            vis_c = max(6, min(28, self.cnn_dim // 10))
            cnn_fired = int((c[0] > 0.05).float().sum().item())
            layer_stats = [{
                "name": "CNN",
                "fired": cnn_fired,
                "total": int(self.cnn_dim),
                "freq": round(100.0 * cnn_fired / max(1, self.cnn_dim), 1),
            }]
            for li, dim in enumerate(self.mlp_dims):
                lf = int(self.last_layer_neurons[0, li].item())
                lt = int(dim * cycles)
                layer_stats.append({
                    "name": f"MLP{li + 1}",
                    "fired": lf,
                    "total": lt,
                    "freq": round(100.0 * lf / max(1, lt), 1),
                })
            acts = {
                "input_state": st12,
                "cnn": _pool_1d(c[0], vis_c),
                "mlps": mlp_acts,
                "probs": [round(float(p), 4) for p in probs],
                "value": round(float(value[0].item()), 4),
                "cnn_dim": self.cnn_dim,
                "mlp_dims": list(self.mlp_dims),
                "thought_cycles": cycles,
                "trace_k": tk,
                "action_hist_k": ahk,
                "mem_k": mk,
                "mem_text": "".join("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.,!?#@ "[min(44, int(v * 45))] for v in mem_out[0, :mk].detach().cpu().tolist()) if mk > 0 else "",
                "neurons_fired": int(total_fired[0].item()),
                "neurons_total": int(sum(self.mlp_dims) * cycles),
                "router_width_pct": round(float(self.last_router_stats[0].item()) * 100.0, 1),
                "router_entropy": round(float(self.last_router_stats[1].item()), 3),
                "layer_stats": layer_stats,
            }
        return logits, value, acts

    @torch.no_grad()
    def rnd_intrinsic(self, state: torch.Tensor) -> torch.Tensor:
        """Erro de predição RND (novidade semântica de inventário, equipe, flags e mapa)."""
        t = self.rnd_target(state)
        p = self.rnd_pred(state)
        return ((t - p) ** 2).mean(dim=-1).clamp(0.0, 1.0)

    def rnd_loss(self, state: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t = self.rnd_target(state)
        p = self.rnd_pred(state)
        return ((t - p) ** 2).mean()

    @torch.no_grad()
    def act(
        self,
        frames: torch.Tensor,
        state: torch.Tensor,
        deterministic: bool = False,
        capture: bool = False,
        act_hist: Optional[torch.Tensor] = None,
        rad5_xy: Optional[torch.Tensor] = None,
        mem_vec: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ):
        logits, value, acts = self.forward(
            frames, state, capture=capture, act_hist=act_hist, rad5_xy=rad5_xy, mem_vec=mem_vec, action_mask=action_mask
        )
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, acts
