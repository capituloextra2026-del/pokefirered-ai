"""Definição do currículo em estágios e cálculo de recompensas estruturadas (anti-exploit)."""
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

# Mapas principais de Kanto (map_group, map_num) em FireRed
MAP_BEDROOM_2F = (4, 1)
MAP_HOUSE_1F = (4, 0)
MAP_PALLET = (3, 0)
MAP_OAK_LAB = (4, 3)
MAP_ROUTE_1 = (3, 19)
MAP_VIRIDIAN = (3, 1)
MAP_ROUTE_2 = (3, 20)
MAP_VIRIDIAN_FOREST = (1, 0)
MAP_PEWTER = (3, 2)
MAP_PEWTER_GYM = (7, 0)

MAP_NAMES: Dict[Tuple[int, int], str] = {
    MAP_BEDROOM_2F: "Quarto (2º Andar)",
    MAP_HOUSE_1F: "Casa do Jogador (1º Andar)",
    MAP_PALLET: "Cidade de Pallet",
    MAP_OAK_LAB: "Laboratório do Prof. Carvalho",
    MAP_ROUTE_1: "Rota 1",
    MAP_VIRIDIAN: "Cidade de Viridian",
    MAP_ROUTE_2: "Rota 2",
    MAP_VIRIDIAN_FOREST: "Floresta de Viridian",
    MAP_PEWTER: "Cidade de Pewter",
    MAP_PEWTER_GYM: "Ginásio de Pewter",
}

# Multiplicador progressivo de pontos/XP por área (quanto mais avançada a região, maior o valor)
AREA_MULTIPLIER: Dict[Tuple[int, int], float] = {
    MAP_BEDROOM_2F: 1.0,
    MAP_HOUSE_1F: 1.25,
    MAP_PALLET: 1.5,
    MAP_OAK_LAB: 1.8,
    MAP_ROUTE_1: 2.0,
    MAP_VIRIDIAN: 2.5,
    MAP_ROUTE_2: 3.0,
    MAP_VIRIDIAN_FOREST: 3.5,
    MAP_PEWTER: 4.0,
    MAP_PEWTER_GYM: 5.0,
}

# Pontos de saída/alvo por mapa para shaping de distância (high-water mark, impossível de farmar)
MAP_WAYPOINTS: Dict[Tuple[int, int], Tuple[int, int]] = {
    MAP_BEDROOM_2F: (10, 2),  # Escada para o 1º andar
    MAP_HOUSE_1F: (4, 8),     # Tapete da porta para Pallet
    MAP_PALLET: (12, 0),      # Saída norte para Rota 1
    MAP_OAK_LAB: (6, 12),     # Porta de saída do Laboratório para Pallet
    MAP_ROUTE_1: (12, 0),     # Saída norte para Viridian
    MAP_VIRIDIAN: (19, 0),    # Saída norte para Rota 2
    MAP_ROUTE_2: (6, 0),      # Entrada da Floresta de Viridian
    MAP_PEWTER: (16, 17),     # Porta do Ginásio de Pewter
}

STAGES = {
    1: {
        "name": "Estágio 1 — Casa → Pallet → Rota 1 → Viridian",
        "checkpoint": "stage1_bedroom.pfrstate",
        "max_steps": 400,
        "goal_maps": {MAP_VIRIDIAN},
        "milestones": {
            "left_bedroom": (MAP_HOUSE_1F, 5.0),
            "reached_pallet": (MAP_PALLET, 10.0),
            "reached_route1": (MAP_ROUTE_1, 15.0),
            "reached_viridian": (MAP_VIRIDIAN, 30.0),
        },
    },
    2: {
        "name": "Estágio 2 — Laboratório, Inicial e Rival",
        "checkpoint": "stage2_pallet.pfrstate",
        "max_steps": 600,
        "goal_maps": set(),
        "milestones": {
            "entered_lab": (MAP_OAK_LAB, 10.0),
        },
    },
    3: {
        "name": "Estágio 3 — Viridian → Rota 2 → Floresta",
        "checkpoint": "stage3_viridian.pfrstate",
        "max_steps": 800,
        "goal_maps": {MAP_VIRIDIAN_FOREST},
        "milestones": {
            "reached_route2": (MAP_ROUTE_2, 15.0),
            "reached_forest": (MAP_VIRIDIAN_FOREST, 30.0),
        },
    },
    4: {
        "name": "Estágio 4 — Atravessar Floresta → Pewter",
        "checkpoint": "stage4_forest.pfrstate",
        "max_steps": 1000,
        "goal_maps": {MAP_PEWTER},
        "milestones": {
            "reached_pewter": (MAP_PEWTER, 40.0),
        },
    },
    5: {
        "name": "Estágio 5 — Ginásio de Pewter (Brock)",
        "checkpoint": "stage5_pewter.pfrstate",
        "max_steps": 1200,
        "goal_maps": set(),
        "milestones": {
            "entered_gym": (MAP_PEWTER_GYM, 15.0),
        },
    },
}


def map_label(group: int, num: int) -> str:
    return MAP_NAMES.get((group, num), f"Mapa {group}.{num}")


def _party_hp_ratio(obs: dict) -> float:
    tot_max = sum(p["max_hp"] for p in obs["party"])
    if tot_max <= 0:
        return 1.0
    return sum(p["hp"] for p in obs["party"]) / float(tot_max)


def _party_alive(obs: dict) -> int:
    return sum(1 for p in obs["party"] if p["hp"] > 0)


# Espécies iniciais (e evoluções) usam curva Medium-Slow na Gen 3; padrão usa Medium-Fast (n^3)
MEDIUM_SLOW_SPECIES = {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 18, 29, 30, 31, 32, 33, 34, 43, 44, 45, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 74, 75, 76, 92, 93, 94}


def exp_for_level(species: int, level: int) -> int:
    if level <= 1:
        return 0
    if species in MEDIUM_SLOW_SPECIES:
        return max(0, int(1.2 * (level ** 3) - 15 * (level ** 2) + 100 * level - 140))
    return level ** 3


def exp_curve_info(species: int, level: int, exp: int) -> dict:
    """Retorna XP atual, XP no nível, XP necessário e XP faltando para subir de nível."""
    cur_base = exp_for_level(species, level)
    nxt_base = exp_for_level(species, min(100, level + 1))
    span = max(1, nxt_base - cur_base)
    in_lvl = max(0, exp - cur_base)
    missing = max(0, nxt_base - exp)
    pct = min(100.0, max(0.0, (in_lvl / float(span)) * 100.0))
    return {
        "exp": exp,
        "exp_in_level": in_lvl,
        "exp_for_next": span,
        "exp_missing": missing,
        "exp_pct": round(pct, 1),
    }


DEFAULT_WEIGHTS: Dict[str, float] = {
    # Exploração & Mapas
    "tile_new": 0.25,
    "tile_global": 0.35,
    "tile_revisit": -0.015,
    "map_new": 2.5,
    "map_global": 6.0,
    "waypoint": 0.35,
    "area_scale": 1.0,
    "map_stay_limit_s": 45.0,
    "map_overstay_per_neuron": -0.00005,
    "time_bonus_per_pt": 0.5,
    "time_cap_s": 600.0,
    # Interações & História
    "dialog_new": 0.50,
    "dialog_global": 1.0,
    "dialog_repeat": -0.10,
    "story_pokedex": 20.0,
    "story_first_pokemon": 25.0,
    "story_boots": 10.0,
    "story_money": 0.002,
    "save_game": 8.0,
    "save_cooldown_s": 120.0,
    "mem_write_bonus": 0.25,
    "mem_write_cooldown_s": 30.0,
    "cutscene_event": 12.0,
    "cutscene_mult_step": 0.25,
    "coord_event": 8.0,
    "event_approach_mult": 0.40,
    "trainer_battle_start": 15.0,
    # Pokémon, XP & Captura
    "mon_seen": 3.0,
    "mon_seen_global": 5.0,
    "mon_caught": 12.0,
    "mon_new_species": 18.0,
    "exp_gain": 0.02,
    "lvl_up_base": 5.0,
    "lvl_up_prog": 0.15,
    # Batalha, Sobrevivência & Disciplina
    "battle_dmg": 2.5,
    "battle_ko": 4.0,
    "hp_loss": -0.8,
    "hp_heal": 1.5,
    "faint_pen": -3.0,
    "blackout_pen": -10.0,
    "exit_game_pen": -50.0,
    "map_pingpong_pen": -2.0,
    "badge_gain": 50.0,
    "step_pen": -0.001,
    "stuck_pen": -0.03,
    "wall_bump": -0.04,
    "dialog_move_pen": -0.02,
    "pts_per_neuron": 0.0,
    "layer_depth_mult": 0.25,
    # Valores numéricos modulares dos 8 tipos de objeto/colisão no raio de 5 blocos (11x11)
    "tile_val_0": 0.12,
    "tile_val_1": 0.0,
    "tile_val_2": 0.98,
    "tile_val_3": 0.38,
    "tile_val_4": 0.52,
    "tile_val_5": 0.66,
    "tile_val_6": 0.80,
    "tile_val_7": 0.90,
    # Custo/bônus variável por neurônio ativo em cada fileira MLP (padrão 0.0)
    "layer_cost_0": 0.0,
    "layer_cost_1": 0.0,
    "layer_cost_2": 0.0,
    "layer_cost_3": 0.0,
    "layer_cost_4": 0.0,
    "layer_cost_5": 0.0,
    "layer_cost_6": 0.0,
    "layer_cost_7": 0.0,
    "layer_cost_8": 0.0,
    "layer_cost_9": 0.0,
    "layer_cost_10": 0.0,
    "layer_cost_11": 0.0,
    # Custo/bônus variável individual por ação (0=NADA,1=A,2=B,3=START,4=↑,5=↓,6=←,7=→,8=SELECT)
    "act_cost_0": 0.0,
    "act_cost_1": 0.0,
    "act_cost_2": 0.0,
    "act_cost_3": 0.0,
    "act_cost_4": 0.0,
    "act_cost_5": 0.0,
    "act_cost_6": 0.0,
    "act_cost_7": 0.0,
    "act_cost_8": 0.0,
}


@dataclass
class RewardTracker:
    stage: int = 1
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    visited_tiles: Set[Tuple[int, int, int, int]] = field(default_factory=set)
    visited_maps: Set[Tuple[int, int]] = field(default_factory=set)
    global_tile_visits: Dict[Tuple[int, int, int, int], int] = field(default_factory=dict)
    global_map_visits: Dict[Tuple[int, int], int] = field(default_factory=dict)
    global_talked_tiles: Dict[Tuple[int, int, int, int], int] = field(default_factory=dict)
    global_seen_species: Dict[int, int] = field(default_factory=dict)
    global_caught_species: Dict[int, int] = field(default_factory=dict)
    talked_tiles: Dict[Tuple[int, int, int, int], int] = field(default_factory=dict)
    seen_species: Set[int] = field(default_factory=set)
    caught_species: Set[int] = field(default_factory=set)
    triggered_milestones: Set[str] = field(default_factory=set)
    seen_cutscenes: Set[Tuple[int, int]] = field(default_factory=set)
    seen_coord_events: Set[Tuple[int, int, int, int]] = field(default_factory=set)
    best_event_dist_by_map: Dict[Tuple[int, int], int] = field(default_factory=dict)
    seen_trainer_battles: Set[Tuple[int, int, int, int]] = field(default_factory=set)
    last_in_battle: int = 0
    cur_map_id: Tuple[int, int] = (-1, -1)
    map_stay_steps: int = 0
    best_dist_by_map: Dict[Tuple[int, int], int] = field(default_factory=dict)
    recent_pos: List[Tuple[int, int, int, int]] = field(default_factory=list)
    recent_maps: List[Tuple[int, int]] = field(default_factory=list)
    party_levels: List[int] = field(default_factory=list)
    max_exp_sum: int = 0
    max_badges: int = 0
    max_party_count: int = 0
    max_money: int = 0
    seen_flags: int = 0
    last_pos: Tuple[int, int, int, int] = (-1, -1, -1, -1)
    stuck_steps: int = 0
    last_dialog: int = 0
    last_save_counter: int = 0
    steps_since_save: int = 99999
    steps_since_mem_bonus: int = 99999
    last_mem_vec: object = None
    last_enemy_hp: int = 0
    last_hp_ratio: float = 1.0
    last_alive: int = 0
    exited_game: bool = False

    def reset(self, obs: dict) -> None:
        self.visited_tiles.clear()
        self.visited_maps.clear()
        self.talked_tiles.clear()
        self.seen_species.clear()
        self.caught_species.clear()
        self.triggered_milestones.clear()
        self.seen_cutscenes.clear()
        self.seen_coord_events.clear()
        self.best_event_dist_by_map.clear()
        self.seen_trainer_battles.clear()
        self.last_in_battle = obs["in_battle"]
        self.cur_map_id = (obs["map_group"], obs["map_num"])
        self.map_stay_steps = 0
        self.best_dist_by_map.clear()
        self.recent_pos.clear()
        cur_map = (obs["map_group"], obs["map_num"])
        self.recent_maps = [cur_map]
        if cur_map != self.cur_map_id:
            self.cur_map_id = cur_map
            self.map_stay_steps = 0
        elif not obs["in_battle"]:
            self.map_stay_steps += 1
        pos = (obs["map_group"], obs["map_num"], obs["x"], obs["y"])
        self.visited_tiles.add(pos)
        self.visited_maps.add(cur_map)
        self.recent_pos.append(pos)
        if cur_map in MAP_WAYPOINTS:
            wx, wy = MAP_WAYPOINTS[cur_map]
            self.best_dist_by_map[cur_map] = abs(obs["x"] - wx) + abs(obs["y"] - wy)
        self.last_pos = pos
        self.stuck_steps = 0
        self.last_dialog = obs["dialog_active"]
        self.last_save_counter = obs.get("menu_state", 0)
        self.steps_since_save = 99999
        self.steps_since_mem_bonus = 99999
        self.last_mem_vec = None
        self.max_party_count = obs["party_count"]
        self.party_levels = [p["level"] for p in obs["party"]]
        for p in obs["party"]:
            self.caught_species.add(p["species"])
        self.max_exp_sum = sum(p["exp"] for p in obs["party"])
        self.max_badges = bin(obs["badges"]).count("1")
        self.max_money = obs["money"]
        self.seen_flags = obs.get("flags_bitmap", 0)
        self.last_enemy_hp = obs["enemy_hp"]
        self.last_hp_ratio = _party_hp_ratio(obs)
        self.last_alive = _party_alive(obs)
        self.exited_game = False

    def compute(self, obs: dict, action: int = -1) -> Tuple[float, Dict[str, float], bool]:
        """Retorna (recompensa_total, breakdown_por_parte, atingiu_meta)."""
        w = self.weights
        parts = {
            "explore": 0.0,
            "waypoint": 0.0,
            "dialog": 0.0,
            "milestone": 0.0,
            "story": 0.0,
            "battle": 0.0,
            "exp_lvl": 0.0,
            "hp_heal": 0.0,
            "badge": 0.0,
            "step_pen": w["step_pen"] + (w.get(f"act_cost_{action}", 0.0) if 0 <= action < 9 else 0.0),
            "stuck_pen": 0.0,
            "wall": 0.0,
        }
        cur_map = (obs["map_group"], obs["map_num"])
        if cur_map != self.cur_map_id:
            self.cur_map_id = cur_map
            self.map_stay_steps = 0
            if cur_map != (0, 0):
                self.recent_maps.append(cur_map)
                if len(self.recent_maps) > 20:
                    self.recent_maps.pop(0)
                seen_pair = set()
                run_len = 0
                for m in reversed(self.recent_maps):
                    if m not in seen_pair and len(seen_pair) >= 2:
                        break
                    seen_pair.add(m)
                    run_len += 1
                if run_len > 5:
                    parts["stuck_pen"] += w.get("map_pingpong_pen", -2.0) * min(6, run_len - 5)
        elif not obs["in_battle"]:
            self.map_stay_steps += 1
        pos = (obs["map_group"], obs["map_num"], obs["x"], obs["y"])
        area_mult = 1.0 + (AREA_MULTIPLIER.get(cur_map, 1.0 + 0.25 * len(self.visited_maps)) - 1.0) * w["area_scale"]

        # 1. Exploração de tiles estritamente não repetidos no episódio + bônus global decrescente
        if pos not in self.visited_tiles:
            self.visited_tiles.add(pos)
            g_cnt = self.global_tile_visits.get(pos, 0) + 1
            self.global_tile_visits[pos] = g_cnt
            parts["explore"] += (w["tile_new"] + (w["tile_global"] / (g_cnt ** 0.5))) * area_mult
        elif pos != self.last_pos and not obs["in_battle"] and not obs["dialog_active"]:
            parts["explore"] += w["tile_revisit"]
        if cur_map != (0, 0) and cur_map not in self.visited_maps:
            self.visited_maps.add(cur_map)
            gm_cnt = self.global_map_visits.get(cur_map, 0) + 1
            self.global_map_visits[cur_map] = gm_cnt
            parts["explore"] += (w["map_new"] + (w["map_global"] / (gm_cnt ** 0.5))) * area_mult

        # Cutscene real (ex: Prof. Oak levando ao laboratório): jogador move/muda de mapa enquanto script controla (player_free=0)
        if obs["dialog_active"] and not obs["player_free"] and not obs["in_battle"] and pos != self.last_pos:
            if cur_map not in self.seen_cutscenes:
                self.seen_cutscenes.add(cur_map)
                parts["story"] += w["cutscene_event"] * area_mult

        # Gatilho/colisor de evento acionado (coordEvent kind=4 em X, Y) + mesh de aproximação anti-exploit
        ev_dists = []
        for ent in obs.get("entities", []):
            if ent.get("kind") == 4:
                ex, ey = ent.get("x", 0), ent.get("y", 0)
                epos = (cur_map[0], cur_map[1], ex, ey)
                if ex == obs["x"] and ey == obs["y"]:
                    if pos not in self.seen_coord_events:
                        self.seen_coord_events.add(pos)
                        parts["story"] += w.get("coord_event", 8.0) * area_mult
                elif epos not in self.seen_coord_events:
                    ev_dists.append(abs(obs["x"] - ex) + abs(obs["y"] - ey))
        ev_mult = w.get("event_approach_mult", 0.40)
        if ev_dists and ev_mult != 0.0 and not obs["in_battle"]:
            d_ev = min(ev_dists)
            prev_ev = self.best_event_dist_by_map.get(cur_map)
            if prev_ev is None:
                self.best_event_dist_by_map[cur_map] = d_ev
            elif d_ev < prev_ev:
                parts["story"] += (prev_ev - d_ev) * ev_mult * area_mult
                self.best_event_dist_by_map[cur_map] = d_ev

        # Penalidade ao andar em direção a uma parede (ações 4=↑, 5=↓, 6=←, 7=→ contra adj_tiles[d]==1)
        if 4 <= action <= 7 and obs["player_free"] and not obs["in_battle"] and not obs["dialog_active"] and pos == self.last_pos:
            adj = obs.get("adj_tiles", [0, 0, 0, 0])
            if adj[action - 4] == 1:
                parts["wall"] += w.get("wall_bump", -0.08)

        # Penalidade por usar teclas de movimento durante uma caixa de diálogo
        if obs["dialog_active"] and 4 <= action <= 7:
            parts["dialog"] += w.get("dialog_move_pen", -0.05)

        # Início de batalha contra treinador (ex: Rival no lab, treinadores de rota, líderes de ginásio)
        if obs["in_battle"] and not self.last_in_battle and (obs.get("battle_flags", 0) & 1):
            tb_key = (cur_map[0], cur_map[1], obs.get("enemy_species", 0), obs.get("enemy_level", 0))
            if tb_key not in self.seen_trainer_battles:
                self.seen_trainer_battles.add(tb_key)
                parts["battle"] += w["trainer_battle_start"] * area_mult
        self.last_in_battle = obs["in_battle"]

        # 2. Waypoint shaping (high-water mark: só pontua ao bater recorde de proximidade)
        wp = MAP_WAYPOINTS.get(cur_map)
        if self.stage == 2 and cur_map == MAP_PALLET:
            wp = (16, 13)  # Porta do Lab. Carvalho no Estágio 2
        if wp is not None:
            dist = abs(obs["x"] - wp[0]) + abs(obs["y"] - wp[1])
            prev_best = self.best_dist_by_map.get(cur_map)
            if prev_best is None:
                self.best_dist_by_map[cur_map] = dist
            elif dist < prev_best:
                parts["waypoint"] += w["waypoint"] * (prev_best - dist) * area_mult
                self.best_dist_by_map[cur_map] = dist

        # 3. Interação produtiva com NPCs/objetos (1x positiva; repetir no mesmo tile perde pontos!)
        if obs["dialog_active"] and not self.last_dialog:
            cnt = self.talked_tiles.get(pos, 0) + 1
            self.talked_tiles[pos] = cnt
            if cnt == 1:
                gt_cnt = self.global_talked_tiles.get(pos, 0) + 1
                self.global_talked_tiles[pos] = gt_cnt
                parts["dialog"] += w["dialog_new"] + (w["dialog_global"] / (gt_cnt ** 0.5))
            elif not (cur_map == MAP_OAK_LAB and self.max_party_count == 0):
                parts["dialog"] += max(-0.60, w["dialog_repeat"] * (cnt - 1))
        self.last_dialog = obs["dialog_active"]
        self.last_save_counter = obs.get("menu_state", 0)
        self.steps_since_save = 99999
        self.steps_since_mem_bonus = 99999
        self.last_mem_vec = None

        # 4. Anti-travamento e anti-oscilação A-B-A-B
        self.recent_pos.append(pos)
        if len(self.recent_pos) > 10:
            self.recent_pos.pop(0)
        if pos == self.last_pos and not obs["in_battle"] and not obs["dialog_active"]:
            self.stuck_steps += 1
            if self.stuck_steps >= 8:
                parts["stuck_pen"] += w["stuck_pen"]
        else:
            self.stuck_steps = 0
            self.last_pos = pos
            if len(self.recent_pos) == 10 and len(set(self.recent_pos)) <= 2 and not obs["in_battle"]:
                parts["stuck_pen"] += w["stuck_pen"] * 0.8

        # 5. Marcos do estágio
        cfg = STAGES.get(self.stage, STAGES[1])
        for m_name, (m_map, m_rew) in cfg["milestones"].items():
            if cur_map == m_map and m_name not in self.triggered_milestones:
                self.triggered_milestones.add(m_name)
                parts["milestone"] += m_rew

        # 6. Flags de história (Pokédex, Tênis de Corrida) + dinheiro novo (high-water mark)
        fb = obs.get("flags_bitmap", 0)
        new_flags = fb & ~self.seen_flags
        if new_flags:
            if new_flags & (1 << 1):  # FLAG_SYS_POKEDEX_GET
                parts["story"] += w["story_pokedex"]
            if new_flags & (1 << 2):  # FLAG_SYS_B_DASH
                parts["story"] += w["story_boots"]
            self.seen_flags |= fb
        if obs["money"] > self.max_money:
            parts["story"] += min(5.0, (obs["money"] - self.max_money) * w["story_money"])
            self.max_money = obs["money"]

        # 6b. Salvar o jogo (1x a cada save_cooldown_s segundos de jogo; 1 passo ≈ 0.4s)
        self.steps_since_save += 1
        cur_save = obs.get("menu_state", 0)
        if cur_save != self.last_save_counter:
            self.last_save_counter = cur_save
            if (self.steps_since_save * 0.4) >= w.get("save_cooldown_s", 120.0):
                parts["story"] += w.get("save_game", 8.0)
                self.steps_since_save = 0

        # 7. Monstros encontrados, capturados, novos capturados, EXP e Level Up progressivo
        if obs["in_battle"] and obs["enemy_species"] > 0:
            esp = obs["enemy_species"]
            if esp not in self.seen_species:
                self.seen_species.add(esp)
                gs_cnt = self.global_seen_species.get(esp, 0) + 1
                self.global_seen_species[esp] = gs_cnt
                parts["battle"] += w["mon_seen"] + (w["mon_seen_global"] / (gs_cnt ** 0.5))

        if obs["party_count"] > self.max_party_count:
            parts["milestone"] += w["mon_caught"] * (obs["party_count"] - self.max_party_count)
            self.max_party_count = obs["party_count"]

        for p in obs["party"]:
            sp = p["species"]
            if sp not in self.caught_species:
                self.caught_species.add(sp)
                gc_cnt = self.global_caught_species.get(sp, 0) + 1
                self.global_caught_species[sp] = gc_cnt
                parts["milestone"] += w["mon_new_species"] + (25.0 / (gc_cnt ** 0.5))

        exp_sum = sum(p["exp"] for p in obs["party"])
        if exp_sum > self.max_exp_sum:
            parts["exp_lvl"] += min(4.0, (exp_sum - self.max_exp_sum) * w["exp_gain"])
            self.max_exp_sum = exp_sum

        cur_levels = [p["level"] for p in obs["party"]]
        for i, lv in enumerate(cur_levels):
            prev_lv = self.party_levels[i] if i < len(self.party_levels) else lv
            if lv > prev_lv:
                for reached in range(prev_lv + 1, lv + 1):
                    parts["exp_lvl"] += w["lvl_up_base"] * (1.0 + w["lvl_up_prog"] * reached)
        self.party_levels = cur_levels

        # 8. Combate: dano líquido + bônus de KO + gestão de HP/cura
        if obs["in_battle"] and obs["enemy_max_hp"] > 0:
            if self.last_enemy_hp > 0 and obs["enemy_hp"] < self.last_enemy_hp:
                dmg_frac = (self.last_enemy_hp - obs["enemy_hp"]) / float(obs["enemy_max_hp"])
                parts["battle"] += w["battle_dmg"] * dmg_frac
                if obs["enemy_hp"] == 0:
                    parts["battle"] += w["battle_ko"]
            self.last_enemy_hp = obs["enemy_hp"]
        else:
            self.last_enemy_hp = 0

        if obs["party_count"] > 0:
            hp_ratio = _party_hp_ratio(obs)
            alive = _party_alive(obs)
            if hp_ratio < self.last_hp_ratio:
                parts["hp_heal"] += w["hp_loss"] * (self.last_hp_ratio - hp_ratio)
            elif hp_ratio > self.last_hp_ratio + 0.25 and self.last_hp_ratio < 0.5:
                parts["hp_heal"] += w["hp_heal"]
            if alive < self.last_alive:
                parts["hp_heal"] += w["faint_pen"] * (self.last_alive - alive)
                if alive == 0:
                    parts["hp_heal"] += w["blackout_pen"]
            self.last_hp_ratio = hp_ratio
            self.last_alive = alive

        # 9. Insígnias
        badges = bin(obs["badges"]).count("1")
        if badges > self.max_badges:
            parts["badge"] += w["badge_gain"] * (badges - self.max_badges)
            self.max_badges = badges

        # 10. Penalidade severa por sair do jogo / voltar à tela inicial / recriar save
        wtxt = str(obs.get("window_text", "") or "").lower()
        title_or_new_game = any(k in wtxt for k in (
            "new game", "novo jogo", "press start", "aperte start",
            "erase all saved", "apagar todos", "the previous save file will be", "o arquivo salvo anterior",
        ))
        save_wiped = (
            (self.max_party_count > 0 and obs["party_count"] == 0)
            or (badges < self.max_badges)
            or ((self.seen_flags & ~obs.get("flags_bitmap", 0)) != 0)
        )
        if cur_map == (0, 0) or save_wiped or title_or_new_game:
            parts["stuck_pen"] += w.get("exit_game_pen", -50.0)
            self.exited_game = True

        goal_reached = cur_map in cfg["goal_maps"] or (self.stage == 5 and badges > 0)
        total = sum(parts.values())
        cs_cnt = len(self.seen_cutscenes) + len(self.seen_coord_events)
        if cs_cnt > 0 and total > 0.0:
            total *= (1.0 + cs_cnt * w.get("cutscene_mult_step", 0.25))
        return total, parts, goal_reached

    def mem_write_reward(self, mem_vec) -> float:
        """Pequeno incentivo periódico (com cooldown) quando a IA sobrescreve a própria memória."""
        self.steps_since_mem_bonus += 1
        if mem_vec is None:
            return 0.0
        w = self.weights
        bonus = float(w.get("mem_write_bonus", 0.25))
        cd_s = float(w.get("mem_write_cooldown_s", 30.0))
        if bonus == 0.0:
            return 0.0
        changed = self.last_mem_vec is None or float(max(abs(a - b) for a, b in zip(mem_vec, self.last_mem_vec))) > 0.05
        if changed and (self.steps_since_mem_bonus * 0.4) >= cd_s:
            self.last_mem_vec = list(mem_vec)
            self.steps_since_mem_bonus = 0
            return bonus
        return 0.0
