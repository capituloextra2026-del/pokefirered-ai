"""Ambiente Gym-like que conversa com `pokefirered.exe --agent` via pipes binários (Protocolo v2)."""
import os
import struct
import subprocess
from collections import deque
from typing import Dict, Optional, Tuple
import numpy as np

from .policy import ACTION_KEYS, NUM_ACTIONS, encode_state_vector
from .rewards import MAP_PALLET, MAP_WAYPOINTS, STAGES, RewardTracker

# Assinatura fixa e espaçada por tipo de tile na grade local 11x11 (canal 4 da CNN):
# 0=livre(0.12), 1=parede(0.0), 2=porta(0.98), 3=mato(0.38), 4=água(0.52), 5=pulo↓(0.66), 6=NPC(0.80), 7=item(0.90), 8=pulo↑(0.70), 9=pulo←(0.74), 10=pulo→(0.78)
_GRID_LUT = np.array([0.12, 0.0, 0.98, 0.38, 0.52, 0.66, 0.80, 0.90, 0.70, 0.74, 0.78], dtype=np.float32)


def make_visited_map_channel(obs: dict, visited_tiles: set, stage: int) -> np.ndarray:
    """Canal espacial 3 (80x120): todos os tiles já andados no mapa atual + entidades + saída."""
    ch = np.zeros((80, 120), dtype=np.float32)
    mg, mn = obs["map_group"], obs["map_num"]
    for (g, n, tx, ty) in visited_tiles:
        if g == mg and n == mn and 0 <= tx < 60 and 0 <= ty < 40:
            ch[ty * 2 : ty * 2 + 2, tx * 2 : tx * 2 + 2] = 0.35
    # Pessoas/NPCs (0.70), Portas/Escadas (0.85), Itens (0.92) e Cutscenes/CoordEvents (0.62) na visão da CNN
    for ent in obs.get("entities", []):
        ex, ey, ek = ent["x"], ent["y"], ent["kind"]
        if 0 <= ex < 60 and 0 <= ey < 40:
            ch[ey * 2 : ey * 2 + 2, ex * 2 : ex * 2 + 2] = 0.92 if ek == 2 else (0.85 if ek == 3 else (0.62 if ek == 4 else 0.70))
    wp = MAP_WAYPOINTS.get((mg, mn))
    if stage == 2 and (mg, mn) == MAP_PALLET:
        wp = (16, 13)
    if wp is not None and 0 <= wp[0] < 60 and 0 <= wp[1] < 40:
        ch[wp[1] * 2 : wp[1] * 2 + 2, wp[0] * 2 : wp[0] * 2 + 2] = 0.80
    px, py = obs["x"], obs["y"]
    if 0 <= px < 60 and 0 <= py < 40:
        ch[py * 2 : py * 2 + 2, px * 2 : px * 2 + 2] = 1.0
    return ch


def _get_tile_lut(weights: Optional[dict] = None) -> np.ndarray:
    if not weights:
        return _GRID_LUT
    return np.array([float(weights.get(f"tile_val_{i}", _GRID_LUT[i])) for i in range(11)], dtype=np.float32)


def make_local_grid_channel(obs: dict, weights: Optional[dict] = None) -> np.ndarray:
    """Canal espacial 4 (80x120): grade egocêntrica 11x11 (blocos 7x7px centrados no agente)."""
    ch = np.zeros((80, 120), dtype=np.float32)
    lg = obs.get("local_grid")
    if lg is None or len(lg) != 121:
        return ch
    lut = _get_tile_lut(weights)
    grid2d = lut[np.clip(lg, 0, 10)].reshape(11, 11)
    # 11 * 7 = 77px -> centraliza em 80x120 (y0=1, x0=21)
    up = np.repeat(np.repeat(grid2d, 7, axis=0), 7, axis=1)
    ch[1:78, 21:98] = up
    # Marca o jogador exatamente no centro (bloco [5,5]) com 1.0
    ch[1 + 5 * 7 : 1 + 6 * 7, 21 + 5 * 7 : 21 + 6 * 7] = 1.0
    return ch


# Coordenadas relativas fixas (dx/5, dy/5) dos 121 blocos no raio 5 (-5..+5)
_RAD5_DX = np.array([(dx / 5.0) for _dy in range(-5, 6) for dx in range(-5, 6)], dtype=np.float32)
_RAD5_DY = np.array([(dy / 5.0) for dy in range(-5, 6) for _dx in range(-5, 6)], dtype=np.float32)


def make_rad5_xy_val_vec(obs: dict, weights: Optional[dict] = None) -> np.ndarray:
    """Vetor 363 floats: (dx/5, dy/5, valor_modular) para cada um dos 121 tiles/colisões no raio de 5 blocos."""
    v = np.zeros((121, 3), dtype=np.float32)
    lg = obs.get("local_grid")
    if lg is None or len(lg) != 121:
        return v.reshape(-1)
    lut = _get_tile_lut(weights)
    v[:, 0] = _RAD5_DX
    v[:, 1] = _RAD5_DY
    v[:, 2] = lut[np.clip(lg, 0, 10)]
    return v.reshape(-1)


def _quad_unexplored(obs: dict, visited_tiles: set) -> Tuple[float, float, float, float]:
    """Fração de tiles livres ainda não visitados em N/S/W/E dentro da grade 11x11."""
    lg = obs.get("local_grid")
    if lg is None or len(lg) != 121:
        return (0.0, 0.0, 0.0, 0.0)
    mg, mn, px, py = obs["map_group"], obs["map_num"], obs["x"], obs["y"]
    counts = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if dx == 0 and dy == 0:
                continue
            code = int(lg[(dy + 5) * 11 + (dx + 5)])
            if code not in (0, 2, 3):  # livre, porta ou mato
                continue
            # Classifica no quadrante dominante (0=N, 1=S, 2=W, 3=E)
            q = (0 if dy < 0 else 1) if abs(dy) >= abs(dx) else (2 if dx < 0 else 3)
            totals[q] += 1
            if (mg, mn, px + dx, py + dy) not in visited_tiles:
                counts[q] += 1
    return tuple((counts[i] / float(totals[i])) if totals[i] > 0 else 0.0 for i in range(4))


CMD_STEP = 1
CMD_SAVE_CKPT = 3
CMD_LOAD_CKPT = 4
CMD_QUIT = 9

# Layout exatamente igual ao #pragma pack(push, 1) de agent_pc.c (v2)
MON_FMT = "<HBHHI"       # 11 bytes
MON_SIZE = struct.calcsize(MON_FMT)
ENT_FMT = "<hhB"         # 5 bytes (x, y, kind)
ENT_SIZE = struct.calcsize(ENT_FMT)
MOVE_FMT = "<HBBB"       # 5 bytes (move_id, pp, power, type)
MOVE_SIZE = struct.calcsize(MOVE_FMT)
HEADER_FMT = "<IBBhhBBBBBBIB"  # 21 bytes
TAIL_FMT = "<HBHHQB"           # 16 bytes
ADJ_FMT = "<4B"                # 4 bytes
ADJ_SIZE = struct.calcsize(ADJ_FMT)
MAP_GEO_FMT = "<HHBB"          # 6 bytes (map_width, map_height, map_conn_mask, player_elevation)
LOCAL_GRID_BYTES = 121         # 11 x 11
BATTLE_HDR_FMT = "<10B"        # 10 bytes (flags, act_cur, mov_cur, active_idx, pt1, pt2, et1, et2, pst, est)
BAG_DEX_FMT = "<6BHH3B"        # 13 bytes (balls, pots, heals, key_mask, hm_mask, pstat_mask, dex_seen, dex_caught, menu_id, menu_cursor, menu_option)
WIN_TEXT_BYTES = 128
TILE_KIND_NAMES = ["Livre", "Parede", "Porta/Warp", "Mato", "Água", "Pulo", "NPC", "Item"]
FACING_NAMES = {0: "—", 1: "↓", 2: "↑", 3: "←", 4: "→"}
MENU_NAMES = {0: "Livre", 1: "Start Menu", 2: "Mochila", 3: "Equipe", 4: "Submenu", 5: "Diálogo/Escolha", 6: "Batalha"}
START_OPT_NAMES = {0: "Pokédex", 1: "Pokémon", 2: "Mochila", 3: "Treinador", 4: "Salvar", 5: "Opções", 6: "Sair", 7: "Retirar"}
SCREEN_BYTES = 120 * 80
OBS_STRUCT_SIZE = (
    struct.calcsize(HEADER_FMT)
    + 6 * MON_SIZE
    + struct.calcsize(TAIL_FMT)
    + 16 * ENT_SIZE
    + ADJ_SIZE
    + struct.calcsize(MAP_GEO_FMT)
    + LOCAL_GRID_BYTES
    + struct.calcsize(BATTLE_HDR_FMT)
    + 4 * MOVE_SIZE
    + struct.calcsize(BAG_DEX_FMT)
    + WIN_TEXT_BYTES
    + SCREEN_BYTES
)
RGB_BYTES = 240 * 160 * 3


def _read_exact(pipe, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = pipe.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Pipe fechado após {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def parse_obs(raw: bytes) -> dict:
    off = 0
    hs = struct.calcsize(HEADER_FMT)
    (
        frame, map_group, map_num, x, y, facing,
        in_battle, dialog_active, menu_state, player_free,
        badges, money, party_count,
    ) = struct.unpack_from(HEADER_FMT, raw, off)
    off += hs
    party = []
    for _ in range(6):
        sp, lv, hp, mhp, exp = struct.unpack_from(MON_FMT, raw, off)
        off += MON_SIZE
        if sp > 0:
            party.append({"species": sp, "level": lv, "hp": hp, "max_hp": mhp, "exp": exp})
    ts = struct.calcsize(TAIL_FMT)
    enemy_species, enemy_level, enemy_hp, enemy_max_hp, flags_bitmap, entity_count = struct.unpack_from(TAIL_FMT, raw, off)
    off += ts
    entities = []
    for i in range(16):
        ex, ey, ek = struct.unpack_from(ENT_FMT, raw, off)
        off += ENT_SIZE
        if i < entity_count and ek > 0:
            entities.append({"x": ex, "y": ey, "kind": ek})
    adj_tiles = list(struct.unpack_from(ADJ_FMT, raw, off))
    off += ADJ_SIZE

    map_width, map_height, map_conn_mask, player_elevation = struct.unpack_from(MAP_GEO_FMT, raw, off)
    off += struct.calcsize(MAP_GEO_FMT)
    local_grid = np.frombuffer(raw, dtype=np.uint8, count=LOCAL_GRID_BYTES, offset=off).copy()
    off += LOCAL_GRID_BYTES
    (
        battle_flags, battle_action_cursor, battle_move_cursor, active_party_idx,
        player_type1, player_type2, enemy_type1, enemy_type2, player_status, enemy_status,
    ) = struct.unpack_from(BATTLE_HDR_FMT, raw, off)
    off += struct.calcsize(BATTLE_HDR_FMT)
    active_moves = []
    for _ in range(4):
        mid, pp, pw, mtype = struct.unpack_from(MOVE_FMT, raw, off)
        off += MOVE_SIZE
        active_moves.append({"move_id": mid, "pp": pp, "power": pw, "type": mtype})
    (
        pokeballs_count, potions_count, status_heals_count,
        key_items_mask, hm_mask, party_status_mask, dex_seen, dex_caught,
        menu_id, menu_cursor, menu_option,
    ) = struct.unpack_from(BAG_DEX_FMT, raw, off)
    off += struct.calcsize(BAG_DEX_FMT)
    win_raw = raw[off : off + WIN_TEXT_BYTES]
    win_text = win_raw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
    off += WIN_TEXT_BYTES
    screen_gray = np.frombuffer(raw, dtype=np.uint8, count=SCREEN_BYTES, offset=off).reshape(80, 120).copy()
    return {
        "frame": frame,
        "map_group": map_group,
        "map_num": map_num,
        "x": x,
        "y": y,
        "facing": facing,
        "facing_name": FACING_NAMES.get(facing, "—"),
        "in_battle": in_battle,
        "dialog_active": dialog_active,
        "menu_state": menu_state,
        "player_free": player_free,
        "menu_open": 1 if (not in_battle and not dialog_active and not player_free) else 0,
        "badges": badges,
        "money": money,
        "party_count": party_count,
        "party": party,
        "enemy_species": enemy_species,
        "enemy_level": enemy_level,
        "enemy_hp": enemy_hp,
        "enemy_max_hp": enemy_max_hp,
        "flags_bitmap": flags_bitmap,
        "entities": entities,
        "adj_tiles": adj_tiles,
        "adj_names": [TILE_KIND_NAMES[t] if t < len(TILE_KIND_NAMES) else "?" for t in adj_tiles],
        "map_width": map_width,
        "map_height": map_height,
        "map_conn_mask": map_conn_mask,
        "player_elevation": player_elevation,
        "local_grid": local_grid,
        "battle_flags": battle_flags,
        "battle_action_cursor": battle_action_cursor,
        "battle_move_cursor": battle_move_cursor,
        "active_party_idx": active_party_idx,
        "player_type1": player_type1,
        "player_type2": player_type2,
        "enemy_type1": enemy_type1,
        "enemy_type2": enemy_type2,
        "player_status": player_status,
        "enemy_status": enemy_status,
        "active_moves": active_moves,
        "pokeballs_count": pokeballs_count,
        "potions_count": potions_count,
        "status_heals_count": status_heals_count,
        "key_items_mask": key_items_mask,
        "hm_mask": hm_mask,
        "party_status_mask": party_status_mask,
        "dex_seen": dex_seen,
        "dex_caught": dex_caught,
        "menu_id": menu_id,
        "menu_name": MENU_NAMES.get(menu_id, "Menu"),
        "menu_cursor": menu_cursor,
        "menu_option": menu_option,
        "menu_option_name": START_OPT_NAMES.get(menu_option, f"Op#{menu_option}") if menu_id == 1 else f"Cur#{menu_cursor}",
        "window_text": win_text,
        "screen_gray": screen_gray,
    }


class FireRedEnv:
    """Wrapper persistente de um processo `pokefirered.exe --agent`."""

    def __init__(
        self,
        exe_path: str,
        checkpoint_path: str,
        stage: int = 1,
        frameskip: int = 24,
        frame_stack: int = 3,
        workdir: Optional[str] = None,
    ):
        self.exe_path = os.path.abspath(exe_path)
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.stage = stage
        self.frameskip = frameskip
        self.frame_stack = frame_stack
        self.max_steps = STAGES.get(stage, STAGES[1])["max_steps"]
        self.workdir = workdir or os.path.dirname(self.exe_path)
        self.proc: Optional[subprocess.Popen] = None
        self.tracker = RewardTracker(stage=stage)
        self.stack: deque = deque(maxlen=frame_stack)
        self.step_count = 0
        self.bonus_steps = 0.0
        self.ep_return = 0.0
        self.last_obs: Optional[dict] = None
        self.last_action = 0
        self.action_hist: deque = deque()
        self.ai_mem = np.zeros(256, dtype=np.float32)
        self.stuck_steps = 0
        self.steps_since_reward = 0
        self._prev_pos = (0, 0, 0, 0)
        self._start_proc()

    def _start_proc(self) -> None:
        self.close()
        os.makedirs(self.workdir, exist_ok=True)
        env = dict(os.environ)
        env["PFR_HANG_EXIT"] = "1"
        self.proc = subprocess.Popen(
            [self.exe_path, "--agent"],
            cwd=self.workdir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        raw = _read_exact(self.proc.stdout, OBS_STRUCT_SIZE)
        self.last_obs = parse_obs(raw)

    def _ensure_alive(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start_proc()

    def load_checkpoint(self, path: str) -> dict:
        self._ensure_alive()
        b = os.path.abspath(path).encode("utf-8")
        self.proc.stdin.write(struct.pack("<BH", CMD_LOAD_CKPT, len(b)) + b)
        self.proc.stdin.flush()
        ok = _read_exact(self.proc.stdout, 1)[0]
        raw = _read_exact(self.proc.stdout, OBS_STRUCT_SIZE)
        if not ok:
            raise RuntimeError(f"Falha ao carregar checkpoint: {path}")
        self.last_obs = parse_obs(raw)
        return self.last_obs

    def save_checkpoint(self, path: str) -> bool:
        self._ensure_alive()
        b = os.path.abspath(path).encode("utf-8")
        self.proc.stdin.write(struct.pack("<BH", CMD_SAVE_CKPT, len(b)) + b)
        self.proc.stdin.flush()
        return _read_exact(self.proc.stdout, 1)[0] == 1

    def raw_step(self, keys_mask: int, frames: int, want_rgb: bool = False) -> Tuple[dict, Optional[np.ndarray]]:
        self._ensure_alive()
        self.proc.stdin.write(struct.pack("<BBHB", CMD_STEP, max(1, min(255, frames)), keys_mask, 1 if want_rgb else 0))
        self.proc.stdin.flush()
        raw = _read_exact(self.proc.stdout, OBS_STRUCT_SIZE)
        obs = parse_obs(raw)
        rgb = None
        if want_rgb:
            rgb_raw = _read_exact(self.proc.stdout, RGB_BYTES)
            rgb = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(160, 240, 3).copy()
        self.last_obs = obs
        return obs, rgb

    def _build_ctx(self, obs: dict) -> dict:
        mg, mn = obs["map_group"], obs["map_num"]
        wp = MAP_WAYPOINTS.get((mg, mn))
        if self.stage == 2 and (mg, mn) == MAP_PALLET:
            wp = (16, 13)
        return {
            "last_action": self.last_action,
            "stuck_steps": self.stuck_steps,
            "steps_since_reward": self.steps_since_reward,
            "ep_progress": self.step_count / max(1.0, float(self.max_steps)),
            "quad_unexplored": _quad_unexplored(obs, self.tracker.visited_tiles),
            "waypoint": wp,
        }

    def reset(self) -> Tuple[np.ndarray, np.ndarray, dict]:
        obs = self.load_checkpoint(self.checkpoint_path)
        self.tracker.reset(obs)
        self.step_count = 0
        self.bonus_steps = 0.0
        self.ep_return = 0.0
        self.last_action = 0
        self.action_hist.clear()
        self.ai_mem.fill(0.0)
        self.stuck_steps = 0
        self.steps_since_reward = 0
        self._prev_pos = (obs["map_group"], obs["map_num"], obs["x"], obs["y"])
        g = obs["screen_gray"].astype(np.float32) / 255.0
        self.stack.clear()
        for _ in range(self.frame_stack):
            self.stack.append(g)
        vmap = make_visited_map_channel(obs, self.tracker.visited_tiles, self.stage)
        lgrid = make_local_grid_channel(obs, self.tracker.weights)
        return np.stack(list(self.stack) + [vmap, lgrid], axis=0), encode_state_vector(obs, self._build_ctx(obs)), obs

    def step(self, action: int, want_rgb: bool = False):
        act_i = int(action) % NUM_ACTIONS
        keys = ACTION_KEYS[act_i]
        obs, rgb = self.raw_step(keys, self.frameskip, want_rgb=want_rgb)
        self.step_count += 1
        self.last_action = act_i
        cur_pos = (obs["map_group"], obs["map_num"], obs["x"], obs["y"])
        moved = 1.0 if cur_pos != self._prev_pos else 0.0
        self.stuck_steps = 0 if moved else (self.stuck_steps + 1)
        self._prev_pos = cur_pos

        reward, parts, goal = self.tracker.compute(obs, action=act_i)
        # Grava no histórico: ação normalizada + sinal se moveu + sinal se pontuou
        self.action_hist.append(((float(act_i) + 1.0) / float(NUM_ACTIONS)) * (1.0 if moved else 0.5) + (0.15 if reward > 0.05 else 0.0))
        self.steps_since_reward = 0 if reward > 0.05 else (self.steps_since_reward + 1)
        self.ep_return += reward
        tb_rate = float(self.tracker.weights.get("time_bonus_per_pt", 0.5))
        if reward > 0.0 and tb_rate > 0.0:
            self.bonus_steps += reward * tb_rate * 2.5
        cap_s = float(self.tracker.weights.get("time_cap_s", 600.0))
        eff_max = int(self.max_steps + self.bonus_steps)
        if cap_s > 0.0:
            eff_max = min(eff_max, max(self.max_steps, int(cap_s * 2.5)))
        self.effective_max_steps = eff_max
        unlim = getattr(self, "unlimited_time", False)
        done = self.tracker.exited_game or ((not unlim) and (goal or (self.step_count >= eff_max)))
        g = obs["screen_gray"].astype(np.float32) / 255.0
        self.stack.append(g)
        vmap = make_visited_map_channel(obs, self.tracker.visited_tiles, self.stage)
        lgrid = make_local_grid_channel(obs, self.tracker.weights)
        frames_arr = np.stack(list(self.stack) + [vmap, lgrid], axis=0)
        state_vec = encode_state_vector(obs, self._build_ctx(obs))
        info = {
            "obs": obs,
            "reward_parts": parts,
            "goal": goal,
            "exited_game": self.tracker.exited_game,
            "ep_return": self.ep_return,
            "step_count": self.step_count,
            "rgb": rgb,
        }
        return frames_arr, state_vec, float(reward), bool(done), info

    def action_hist_vec(self, k: int = 256) -> np.ndarray:
        """Vetor de 256 floats com as últimas `k` ações (ilimitado: se k > 256, agrupa em 256 blocos)."""
        v = np.zeros(256, dtype=np.float32)
        if k <= 0 or not self.action_hist:
            return v
        recent = list(self.action_hist)[-k:]
        recent.reverse()
        vals = np.array([float(x) for x in recent], dtype=np.float32)
        if len(vals) <= 256:
            v[: len(vals)] = vals
        else:
            chunks = np.array_split(vals, 256)
            v[:] = [float(c.mean()) for c in chunks]
        return v

    def rad5_xy_vec(self) -> np.ndarray:
        if self.last_obs is None:
            return np.zeros(363, dtype=np.float32)
        return make_rad5_xy_val_vec(self.last_obs, self.tracker.weights)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.stdin.write(struct.pack("<B", CMD_QUIT))
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
