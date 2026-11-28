"""Sistema Híbrido Neuro-Simbólico em 3 Camadas:
1. Reward Machine da Campanha + Go-Explore (save states por marco)
2. Grafo Topológico + Busca A* + Frontier-Based Exploration
3. Macros seguras de Diálogo/Menu + Especialista Tático de Batalha
"""
import heapq
import os
from typing import Dict, List, Optional, Set, Tuple

from .policy import type_effectiveness
from .rewards import MAP_BEDROOM_2F, MAP_HOUSE_1F, MAP_OAK_LAB, MAP_PALLET, MAP_ROUTE_1, MAP_VIRIDIAN, MAP_WAYPOINTS


class CampaignRewardMachine:
    """Autômato finito de marcos da campanha ancorado nas event flags e mapa da RAM."""

    @staticmethod
    def current_subgoal(obs: dict) -> Tuple[str, Optional[Tuple[int, int]]]:
        mg, mn = obs.get("map_group", 0), obs.get("map_num", 0)
        cur = (mg, mn)
        fb = obs.get("flags_bitmap", 0)
        has_mon = bool(fb & (1 << 0)) or obs.get("party_count", 0) > 0
        has_dex = bool(fb & (1 << 1))

        if obs.get("in_battle"):
            return "VENCER_BATALHA", None
        if cur == MAP_BEDROOM_2F:
            return "DESCER_ESCADA (10,2)", (10, 2)
        if cur == MAP_HOUSE_1F:
            return "SAIR_DE_CASA (4,8)", (4, 8)
        if cur == MAP_PALLET:
            if not has_mon:
                return "IR_LAB_CARVALHO / NORTE", (12, 0)
            return "ROTA_1_NORTE (12,0)", (12, 0)
        if cur == MAP_OAK_LAB:
            if not has_mon:
                balls = [e for e in obs.get("entities", []) if e.get("kind") == 2]
                if balls:
                    b0 = balls[0]
                    return f"PEGAR_1_POKEMON ({b0['x']},{b0['y']})", (b0["x"], b0["y"] + 1)
                return "PEGAR_1_POKEMON", (8, 4)
            warps = [e for e in obs.get("entities", []) if e.get("kind") == 3]
            if warps:
                ex = max(warps, key=lambda w: w.get("y", 0))
                return f"SAIR_DO_LAB ({ex['x']},{ex['y']})", (ex["x"], ex["y"])
            return "SAIR_DO_LAB (6,12)", (6, 12)
        if cur == MAP_ROUTE_1:
            return "CHEGAR_VIRIDIAN (12,0)", (12, 0)
        if cur == MAP_VIRIDIAN:
            return "EXPLORAR_VIRIDIAN", MAP_WAYPOINTS.get(cur)
        return f"EXPLORAR_MAPA_{mg}_{mn}", MAP_WAYPOINTS.get(cur)


class TopologicalNavigator:
    """Constrói grade de colisão por mapa a partir do raio 11x11 e resolve rotas via A* + Frontier."""

    def __init__(self):
        # (mg, mn) -> {(x, y): tile_code}
        self.map_tiles: Dict[Tuple[int, int], Dict[Tuple[int, int], int]] = {}
        # ((mg, mn), (x, y)) -> dst_map
        self.warp_edges: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[int, int]] = {}
        self._last_pos: Optional[Tuple[int, int, int, int]] = None

    def observe(self, obs: dict) -> None:
        mg, mn = obs.get("map_group", 0), obs.get("map_num", 0)
        cur = (mg, mn)
        if cur == (0, 0) or obs.get("in_battle"):
            return
        px, py = int(obs.get("x", 0)), int(obs.get("y", 0))
        grid = self.map_tiles.setdefault(cur, {})
        lg = obs.get("local_grid")
        if lg is not None and len(lg) == 121:
            for dy in range(-5, 6):
                for dx in range(-5, 6):
                    grid[(px + dx, py + dy)] = int(lg[(dy + 5) * 11 + (dx + 5)])
        if self._last_pos is not None:
            pmg, pmn, ox, oy = self._last_pos
            if (pmg, pmn) != cur and (pmg, pmn) != (0, 0):
                self.warp_edges[((pmg, pmn), (ox, oy))] = cur
        self._last_pos = (mg, mn, px, py)

    def _passable(self, code: int, dx: int = 0, dy: int = 0) -> bool:
        if code in (0, 2, 3):
            return True
        # Barranco saltável só é passável na direção do salto: 5=↓, 8=↑, 9=←, 10=→
        if code == 5:
            return (dx, dy) == (0, 1)
        if code == 8:
            return (dx, dy) == (0, -1)
        if code == 9:
            return (dx, dy) == (-1, 0)
        if code == 10:
            return (dx, dy) == (1, 0)
        return False

    def astar_action(
        self,
        obs: dict,
        target_xy: Optional[Tuple[int, int]],
        visited_tiles: Set[Tuple[int, int, int, int]],
    ) -> Optional[int]:
        """Retorna ação (4=↑, 5=↓, 6=←, 7=→) pelo caminho ótimo A* até o alvo ou fronteira."""
        mg, mn = obs.get("map_group", 0), obs.get("map_num", 0)
        cur = (mg, mn)
        grid = self.map_tiles.get(cur)
        if not grid:
            return None
        sx, sy = int(obs.get("x", 0)), int(obs.get("y", 0))

        # Se não há target explícito ou target está fora, busca fronteira (tile conhecido adj. a desconhecido)
        goal = target_xy
        if goal is None or (goal == (sx, sy)):
            best_f = None
            best_d = 999999
            for (tx, ty), code in grid.items():
                if not self._passable(code):
                    continue
                is_frontier = ((mg, mn, tx, ty) not in visited_tiles) or any(
                    (tx + dx, ty + dy) not in grid for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
                )
                if is_frontier:
                    d = abs(tx - sx) + abs(ty - sy)
                    if 0 < d < best_d:
                        best_d = d
                        best_f = (tx, ty)
            goal = best_f
        if goal is None:
            return None

        # A* limitado a 350 expansões para rodar em < 0.2 ms
        gx, gy = goal
        pq: List[Tuple[int, int, Tuple[int, int]]] = [(abs(gx - sx) + abs(gy - sy), 0, (sx, sy))]
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sx, sy): None}
        g_score: Dict[Tuple[int, int], int] = {(sx, sy): 0}
        best_node = (sx, sy)
        best_h = abs(gx - sx) + abs(gy - sy)
        dirs = ((0, -1, 4), (0, 1, 5), (-1, 0, 6), (1, 0, 7))
        steps = 0

        while pq and steps < 350:
            steps += 1
            _, cg, (cx, cy) = heapq.heappop(pq)
            if (cx, cy) == (gx, gy):
                best_node = (cx, cy)
                break
            for dx, dy, _act in dirs:
                nx, ny = cx + dx, cy + dy
                code = grid.get((nx, ny), 0)
                if not self._passable(code, dx, dy) and (nx, ny) != (gx, gy):
                    continue
                ng = cg + 1
                if ng < g_score.get((nx, ny), 999999):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    h = abs(gx - nx) + abs(gy - ny)
                    if h < best_h:
                        best_h = h
                        best_node = (nx, ny)
                    heapq.heappush(pq, (ng + h, ng, (nx, ny)))

        # Reconstrói primeiro passo
        node = best_node
        while node != (sx, sy) and came_from.get(node) not in (None, (sx, sy)):
            node = came_from[node]  # type: ignore[assignment]
        if node == (sx, sy):
            return None
        dx, dy = node[0] - sx, node[1] - sy
        for ddx, ddy, act in dirs:
            if (ddx, ddy) == (dx, dy):
                return act
        return None


def symbolic_macro_action(obs: dict, nav: TopologicalNavigator, visited_tiles: Set[Tuple[int, int, int, int]]) -> Optional[int]:
    """Camada 3: Macros determinísticas para Diálogo/Menu + A* para navegação + Expectimax simples em batalha."""
    cur = (obs.get("map_group", 0), obs.get("map_num", 0))
    has_mon = bool(obs.get("flags_bitmap", 0) & 1) or obs.get("party_count", 0) > 0
    if obs.get("dialog_active") or obs.get("menu_id") == 5:
        return 1  # A para avançar diálogo / confirmar escolha Sim
    if obs.get("menu_open"):
        # No Lab sem Pokémon (tela de escolher inicial), confirma com A em vez de cancelar com B!
        if cur == MAP_OAK_LAB and not has_mon:
            return 1
        return 2  # B para sair de menus acidentais
    if cur == MAP_OAK_LAB and not has_mon and obs.get("player_free"):
        px, py = int(obs.get("x", 0)), int(obs.get("y", 0))
        for e in obs.get("entities", []):
            ex, ey = int(e.get("x", 0)), int(e.get("y", 0))
            if e.get("kind") == 2 and abs(ex - px) + abs(ey - py) == 1:
                # Gen 3 facing: 1=↓, 2=↑, 3=←, 4=→
                want_face, turn_act = (2, 4) if ey < py else ((1, 5) if ey > py else ((3, 6) if ex < px else (4, 7)))
                if obs.get("facing") == want_face:
                    return 1  # A para pegar o primeiro Pokémon!
                return turn_act
    if obs.get("in_battle"):
        # Se estiver no menu de escolha de golpe, escolhe o golpe com maior dano esperado
        moves = obs.get("active_moves", [])
        et1, et2 = obs.get("enemy_type1", 255), obs.get("enemy_type2", 255)
        best_i, best_sc = 0, -1.0
        for i, mv in enumerate(moves[:4]):
            if mv.get("move_id", 0) > 0 and mv.get("pp", 0) > 0:
                sc = max(1, mv.get("power", 0)) * type_effectiveness(mv.get("type", 255), et1, et2)
                if sc > best_sc:
                    best_sc, best_i = sc, i
        cur_m = obs.get("battle_move_cursor", 0)
        if best_sc > 0 and cur_m != best_i:
            # Cursor de golpes é 2x2: [0,1] / [2,3]
            if (cur_m // 2) != (best_i // 2):
                return 5 if (best_i // 2) > (cur_m // 2) else 4
            return 7 if (best_i % 2) > (cur_m % 2) else 6
        return 1  # A para confirmar ação/golpe
    if obs.get("player_free"):
        _, target_xy = CampaignRewardMachine.current_subgoal(obs)
        return nav.astar_action(obs, target_xy, visited_tiles)
    return None


class GoExploreArchive:
    """Indexa e salva checkpoints .pfrstate automaticamente ao descobrir mapas ou flags inéditos."""

    def __init__(self, archive_dir: str):
        self.archive_dir = archive_dir
        os.makedirs(archive_dir, exist_ok=True)
        self.cells: Dict[Tuple[int, int, int], str] = {}  # (mg, mn, flags_low) -> path

    def maybe_archive(self, env, obs: dict) -> Optional[str]:
        mg, mn = obs.get("map_group", 0), obs.get("map_num", 0)
        if (mg, mn) == (0, 0) or obs.get("in_battle"):
            return None
        key = (mg, mn, int(obs.get("flags_bitmap", 0)) & 0xFFFF)
        if key in self.cells:
            return None
        path = os.path.join(self.archive_dir, f"cell_{mg}_{mn}_{key[2]:x}.pfrstate")
        try:
            if env.save_checkpoint(path):
                self.cells[key] = path
                return path
        except Exception:
            pass
        return None
