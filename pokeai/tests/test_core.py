"""Testes unitários do protocolo v2, efetividade Gen 3, sensores modulares, migração de pesos, GAE e PPO."""
import numpy as np
import torch

from pokeai.env import OBS_STRUCT_SIZE, make_local_grid_channel, parse_obs
from pokeai.policy import (
    FRAME_CHANNELS,
    STATE_DIM,
    FireRedPolicy,
    compute_valid_action_mask,
    encode_state_vector,
    type_effectiveness,
)
from pokeai.hybrid import TopologicalNavigator
from pokeai.ppo import PPOTrainer, compute_gae
from pokeai.rewards import MAP_BEDROOM_2F, MAP_HOUSE_1F, MAP_PALLET, RewardTracker
from pokeai.vecenv import VecFireRedEnv


def _fake_obs(mg=4, mn=1, x=3, y=3, party_count=0, level=0, hp=20, max_hp=20, exp=0, badges=0,
              dialog=0, in_battle=0, enemy_hp=0, enemy_max_hp=0, money=3000, flags=0, menu_state=0):
    party = [{"species": 4, "level": level, "hp": hp, "max_hp": max_hp, "exp": exp}] if party_count else []
    return {
        "frame": 1, "map_group": mg, "map_num": mn, "x": x, "y": y, "facing": 2,
        "in_battle": in_battle, "dialog_active": dialog, "menu_state": menu_state, "player_free": 1,
        "badges": badges, "money": money, "party_count": party_count, "party": party,
        "enemy_species": 19 if in_battle else 0, "enemy_level": 3 if in_battle else 0,
        "enemy_hp": enemy_hp, "enemy_max_hp": enemy_max_hp,
        "flags_bitmap": flags, "entities": [], "adj_tiles": [0, 1, 0, 2],
        "local_grid": np.zeros(121, dtype=np.uint8),
        "screen_gray": np.zeros((80, 120), dtype=np.uint8),
    }


def test_obs_v2_size_and_parse():
    assert OBS_STRUCT_SIZE == 10085
    obs = parse_obs(bytes(OBS_STRUCT_SIZE))
    assert obs["local_grid"].shape == (121,)
    assert len(obs["active_moves"]) == 4
    ch4 = make_local_grid_channel(obs)
    assert ch4.shape == (80, 120) and ch4[1 + 5 * 7, 21 + 5 * 7] == 1.0


def test_gen3_type_effectiveness():
    assert type_effectiveness(11, 5, 4) == 4.0   # Water vs Rock/Ground = 4x
    assert type_effectiveness(0, 7, 255) == 0.0  # Normal vs Ghost = 0x
    assert type_effectiveness(10, 12, 6) == 4.0  # Fire vs Grass/Bug = 4x
    assert type_effectiveness(13, 4, 255) == 0.0 # Electric vs Ground = 0x


def test_rewards_stage1_milestones_and_anti_exploit():
    tr = RewardTracker(stage=1)
    tr.reset(_fake_obs(*MAP_BEDROOM_2F, 3, 3))
    _, p1, _ = tr.compute(_fake_obs(*MAP_BEDROOM_2F, 5, 3))
    assert p1["waypoint"] > 0
    _, p_back, _ = tr.compute(_fake_obs(*MAP_BEDROOM_2F, 3, 3))
    assert p_back["waypoint"] == 0.0
    _, p_again, _ = tr.compute(_fake_obs(*MAP_BEDROOM_2F, 5, 3))
    assert p_again["waypoint"] == 0.0

    _, pd1, _ = tr.compute(_fake_obs(*MAP_BEDROOM_2F, 5, 3, dialog=1))
    assert pd1["dialog"] >= 1.49
    tr.compute(_fake_obs(*MAP_BEDROOM_2F, 5, 3, dialog=0))
    _, pd2, _ = tr.compute(_fake_obs(*MAP_BEDROOM_2F, 5, 3, dialog=1))
    assert pd2["dialog"] == -0.10

    _, p2, g2 = tr.compute(_fake_obs(*MAP_HOUSE_1F, 2, 2))
    assert p2["milestone"] == 5.0 and not g2
    _, p3, g3 = tr.compute(_fake_obs(*MAP_PALLET, 6, 8))
    assert p3["milestone"] == 10.0 and not g3

    tr.compute(_fake_obs(*MAP_PALLET, 6, 8, party_count=1, level=5, hp=20, max_hp=20, in_battle=1, enemy_hp=10, enemy_max_hp=10))
    _, pko, _ = tr.compute(_fake_obs(*MAP_PALLET, 6, 8, party_count=1, level=5, hp=20, max_hp=20, exp=50, in_battle=1, enemy_hp=0, enemy_max_hp=10, flags=(1 << 1)))
    assert pko["battle"] >= 6.5
    assert pko["exp_lvl"] > 0
    assert pko["story"] == 20.0

    _, pexit, _ = tr.compute(_fake_obs(0, 0, 0, 0, party_count=0))
    assert pexit["stuck_pen"] <= -50.0 and tr.exited_game

    tr_pp = RewardTracker(stage=1)
    tr_pp.reset(_fake_obs(*MAP_BEDROOM_2F, 3, 3))
    seq = [MAP_HOUSE_1F, MAP_BEDROOM_2F, MAP_HOUSE_1F, MAP_BEDROOM_2F, MAP_HOUSE_1F]
    for i, mp in enumerate(seq):
        _, ppp, _ = tr_pp.compute(_fake_obs(*mp, 3, 3))
        if i < 4:
            assert ppp["stuck_pen"] == 0.0
        else:
            assert ppp["stuck_pen"] <= -2.0


def test_vecenv_waits_for_best_before_reset():
    from concurrent.futures import ThreadPoolExecutor

    class _FakeEnv:
        def __init__(self, done_at, ret):
            self.done_at = done_at
            self.ret = ret
            self.step_count = 0
            self.ep_return = 0.0
            self.last_obs = _fake_obs()
            self.resets = 0

        def reset(self):
            self.resets += 1
            self.step_count = 0
            self.ep_return = 0.0
            return np.zeros((6, 80, 120), dtype=np.float32), np.zeros(STATE_DIM, dtype=np.float32), self.last_obs

        def step(self, act, want_rgb=False):
            self.step_count += 1
            self.ep_return = self.ret
            d = self.step_count >= self.done_at
            return np.zeros((6, 80, 120), dtype=np.float32), np.zeros(STATE_DIM, dtype=np.float32), 1.0, d, {"obs": self.last_obs, "reward_parts": {}, "ep_return": self.ep_return, "goal": False}

    vec = VecFireRedEnv.__new__(VecFireRedEnv)
    vec.envs = [_FakeEnv(1, 5.0), _FakeEnv(3, 25.0)]
    vec.num_envs = 2
    vec.pool = ThreadPoolExecutor(max_workers=2)
    vec.reset()

    _, _, _, d1, inf1 = vec.step(np.array([0, 0]))
    assert d1[0] == 1.0 and d1[1] == 0.0 and not vec.all_finished()
    assert vec.envs[0].resets == 1  # env_0 deve esperar a melhor (env_1) encerrar

    _, _, r2, d2, inf2 = vec.step(np.array([0, 0]))
    assert inf2[0].get("waiting") and r2[0] == 0.0 and not vec.all_finished()

    vec.step(np.array([0, 0]))
    assert vec.all_finished() and vec.best_finished_idx() == 1
    vec.pool.shutdown(wait=False)


def test_directional_ledge_jump_sides():
    # adj_tiles = [UP, DOWN, LEFT, RIGHT]; código 5=pulo↓, 8=pulo↑, 9=pulo←, 10=pulo→
    obs_south = _fake_obs()
    obs_south["adj_tiles"] = [5, 5, 1, 0]  # UP tem barranco↓ (bloqueado!), DOWN tem barranco↓ (saltável!)
    m = compute_valid_action_mask(obs_south, use_masking=True)
    assert (not m[4]) and m[5] and (not m[6]) and m[7]

    nav = TopologicalNavigator()
    assert nav._passable(5, 0, 1) and not nav._passable(5, 0, -1)
    assert nav._passable(8, 0, -1) and not nav._passable(8, 0, 1)
    assert nav._passable(9, -1, 0) and not nav._passable(9, 1, 0)
    assert nav._passable(10, 1, 0) and not nav._passable(10, -1, 0)

    tr_m = RewardTracker(stage=1)
    tr_m.reset(_fake_obs())
    assert tr_m.mem_write_reward([0.1, 0.2]) == 0.25
    assert tr_m.mem_write_reward([0.9, 0.8]) == 0.0  # em cooldown, não ganha toda vez


def test_gae_reference():
    rewards = np.array([[1.0], [1.0]], dtype=np.float32)
    values = np.array([[0.5], [0.5]], dtype=np.float32)
    dones = np.array([[0.0], [1.0]], dtype=np.float32)
    last_v = np.array([0.0], dtype=np.float32)
    adv, ret = compute_gae(rewards, values, dones, last_v, gamma=0.9, gae_lambda=0.5)
    assert np.isclose(adv[1, 0], 0.5, atol=1e-5)
    assert np.isclose(adv[0, 0], (1.0 + 0.9 * 0.5 - 0.5) + 0.9 * 0.5 * 0.5, atol=1e-5)
    assert np.allclose(ret, adv + values)


def test_policy_forward_migration_and_sensor_toggles():
    # Simula checkpoint antigo (4ch, 48dim) -> migra para novo (5ch, 128dim) preservando saída!
    old_pol = FireRedPolicy(frame_stack=4, state_dim=48, cnn_dim=128, mlp_dims=[256, 128])
    new_pol = FireRedPolicy(frame_stack=FRAME_CHANNELS, state_dim=STATE_DIM, cnn_dim=128, mlp_dims=[256, 128])
    mode = new_pol.load_compatible_state_dict(old_pol.state_dict())
    assert mode == "migrated"

    f4 = torch.randn((2, 4, 80, 120))
    f5 = torch.cat([f4, torch.zeros((2, 1, 80, 120))], dim=1)
    s48 = torch.randn((2, 48))
    s128 = torch.cat([s48, torch.zeros((2, STATE_DIM - 48))], dim=1)
    with torch.no_grad():
        l_old, v_old, _ = old_pol(f4, s48)
        l_new, v_new, _ = new_pol(f5, s128)
    assert torch.allclose(l_old, l_new, atol=1e-5)
    assert torch.allclose(v_old, v_new, atol=1e-5)

    # Toggle modular de sensores funciona sem quebrar shapes
    new_pol.set_sensor_toggles({"local_grid": False, "battle_tactics": False})
    frames = torch.zeros((4, FRAME_CHANNELS, 80, 120), dtype=torch.float32)
    states = torch.stack([torch.as_tensor(encode_state_vector(_fake_obs())) for _ in range(4)])
    logits, val, acts = new_pol(frames, states, capture=True)
    assert logits.shape == (4, 9) and val.shape == (4,)
    assert len(acts["probs"]) == 9 and acts["cnn_dim"] == 128

    trainer = PPOTrainer(new_pol, device=torch.device("cpu"), epochs=1, minibatch_size=4)
    out = trainer.update({
        "frames": frames.numpy(),
        "states": states.numpy(),
        "actions": np.array([0, 1, 2, 3], dtype=np.int64),
        "log_probs": np.zeros(4, dtype=np.float32),
        "advantages": np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32),
        "returns": np.array([1.0, 0.0, 0.5, 0.0], dtype=np.float32),
    })
    assert "pg_loss" in out and "entropy" in out
