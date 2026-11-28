"""Definição do currículo em estágios e cálculo de recompensas estruturadas."""
from dataclasses import dataclass, field
from typing import Dict, Set, Tuple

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


@dataclass
class RewardTracker:
    stage: int = 1
    visited_tiles: Set[Tuple[int, int, int, int]] = field(default_factory=set)
    visited_maps: Set[Tuple[int, int]] = field(default_factory=set)
    triggered_milestones: Set[str] = field(default_factory=set)
    max_level_sum: int = 0
    max_badges: int = 0
    max_party_count: int = 0
    last_pos: Tuple[int, int, int, int] = (-1, -1, -1, -1)
    stuck_steps: int = 0
    last_enemy_hp: int = 0

    def reset(self, obs: dict) -> None:
        self.visited_tiles.clear()
        self.visited_maps.clear()
        self.triggered_milestones.clear()
        pos = (obs["map_group"], obs["map_num"], obs["x"], obs["y"])
        self.visited_tiles.add(pos)
        self.visited_maps.add((obs["map_group"], obs["map_num"]))
        self.last_pos = pos
        self.stuck_steps = 0
        self.max_party_count = obs["party_count"]
        self.max_level_sum = sum(p["level"] for p in obs["party"])
        self.max_badges = bin(obs["badges"]).count("1")
        self.last_enemy_hp = obs["enemy_hp"]

    def compute(self, obs: dict) -> Tuple[float, Dict[str, float], bool]:
        """Retorna (recompensa_total, breakdown_por_parte, atingiu_meta)."""
        parts = {
            "explore": 0.0,
            "milestone": 0.0,
            "battle": 0.0,
            "level": 0.0,
            "badge": 0.0,
            "step_pen": -0.01,
            "stuck_pen": 0.0,
        }
        cur_map = (obs["map_group"], obs["map_num"])
        pos = (obs["map_group"], obs["map_num"], obs["x"], obs["y"])

        if pos not in self.visited_tiles:
            self.visited_tiles.add(pos)
            parts["explore"] += 0.25
        if cur_map not in self.visited_maps:
            self.visited_maps.add(cur_map)
            parts["explore"] += 2.0

        if pos == self.last_pos and not obs["in_battle"] and not obs["dialog_active"]:
            self.stuck_steps += 1
            if self.stuck_steps >= 8:
                parts["stuck_pen"] = -0.05
        else:
            self.stuck_steps = 0
            self.last_pos = pos

        # Marcos do estágio
        cfg = STAGES.get(self.stage, STAGES[1])
        for m_name, (m_map, m_rew) in cfg["milestones"].items():
            if cur_map == m_map and m_name not in self.triggered_milestones:
                self.triggered_milestones.add(m_name)
                parts["milestone"] += m_rew

        # Ganho de Pokémon (ex.: inicial)
        if obs["party_count"] > self.max_party_count:
            parts["milestone"] += 15.0 * (obs["party_count"] - self.max_party_count)
            self.max_party_count = obs["party_count"]

        # Ganho de nível
        lvl_sum = sum(p["level"] for p in obs["party"])
        if lvl_sum > self.max_level_sum:
            parts["level"] += 5.0 * (lvl_sum - self.max_level_sum)
            self.max_level_sum = lvl_sum

        # Dano em batalha
        if obs["in_battle"] and obs["enemy_max_hp"] > 0:
            if self.last_enemy_hp > 0 and obs["enemy_hp"] < self.last_enemy_hp:
                dmg_frac = (self.last_enemy_hp - obs["enemy_hp"]) / float(obs["enemy_max_hp"])
                parts["battle"] += 2.0 * dmg_frac
            self.last_enemy_hp = obs["enemy_hp"]
        else:
            self.last_enemy_hp = 0

        # Insígnias
        badges = bin(obs["badges"]).count("1")
        if badges > self.max_badges:
            parts["badge"] += 50.0 * (badges - self.max_badges)
            self.max_badges = badges

        goal_reached = cur_map in cfg["goal_maps"] or (self.stage == 5 and badges > 0)
        total = sum(parts.values())
        return total, parts, goal_reached
