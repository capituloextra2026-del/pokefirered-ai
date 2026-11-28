"""Testes unitários do protocolo, recompensas, GAE e PPO."""
import numpy as np
import torch

from pokeai.policy import FireRedPolicy, encode_state_vector
from pokeai.ppo import PPOTrainer, compute_gae
from pokeai.rewards import MAP_BEDROOM_2F, MAP_HOUSE_1F, MAP_PALLET, RewardTracker


def _fake_obs(mg=4, mn=1, x=3, y=3, party_count=0, level=0, badges=0):
    party = [{"species": 4, "level": level, "hp": 20, "max_hp": 20, "exp": 0}] if party_count else []
    return {
        "frame": 1, "map_group": mg, "map_num": mn, "x": x, "y": y, "facing": 0,
        "in_battle": 0, "dialog_active": 0, "menu_state": 0, "player_free": 1,
        "badges": badges, "money": 3000, "party_count": party_count, "party": party,
        "enemy_species": 0, "enemy_level": 0, "enemy_hp": 0, "enemy_max_hp": 0,
        "flags_bitmap": 0, "screen_gray": np.zeros((80, 120), dtype=np.uint8),
    }


def test_rewards_stage1_milestones():
    tr = RewardTracker(stage=1)
    tr.reset(_fake_obs(*MAP_BEDROOM_2F, 3, 3))
    r1, p1, g1 = tr.compute(_fake_obs(*MAP_BEDROOM_2F, 4, 3))
    assert p1["explore"] > 0 and not g1
    r2, p2, g2 = tr.compute(_fake_obs(*MAP_HOUSE_1F, 2, 2))
    assert p2["milestone"] == 5.0 and not g2
    r3, p3, g3 = tr.compute(_fake_obs(*MAP_PALLET, 6, 8))
    assert p3["milestone"] == 10.0 and not g3


def test_gae_reference():
    rewards = np.array([[1.0], [1.0]], dtype=np.float32)
    values = np.array([[0.5], [0.5]], dtype=np.float32)
    dones = np.array([[0.0], [1.0]], dtype=np.float32)
    last_v = np.array([0.0], dtype=np.float32)
    adv, ret = compute_gae(rewards, values, dones, last_v, gamma=0.9, gae_lambda=0.5)
    assert np.isclose(adv[1, 0], 0.5, atol=1e-5)
    assert np.isclose(adv[0, 0], (1.0 + 0.9 * 0.5 - 0.5) + 0.9 * 0.5 * 0.5, atol=1e-5)
    assert np.allclose(ret, adv + values)


def test_policy_forward_and_ppo_step():
    pol = FireRedPolicy()
    frames = torch.zeros((4, 3, 80, 120), dtype=torch.float32)
    states = torch.stack([torch.as_tensor(encode_state_vector(_fake_obs())) for _ in range(4)])
    logits, val, acts = pol(frames, states, capture=True)
    assert logits.shape == (4, 9) and val.shape == (4,)
    assert len(acts["cnn"]) == 16 and len(acts["probs"]) == 9

    trainer = PPOTrainer(pol, device=torch.device("cpu"), epochs=1, minibatch_size=4)
    out = trainer.update({
        "frames": frames.numpy(),
        "states": states.numpy(),
        "actions": np.array([0, 1, 2, 3], dtype=np.int64),
        "log_probs": np.zeros(4, dtype=np.float32),
        "advantages": np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32),
        "returns": np.array([1.0, 0.0, 0.5, 0.0], dtype=np.float32),
    })
    assert "pg_loss" in out and "entropy" in out
