"""Ambiente vetorizado (N processos `pokefirered.exe --agent` em paralelo com resize ao vivo)."""
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple
import numpy as np

from .env import FireRedEnv


class VecFireRedEnv:
    def __init__(self, num_envs: int, exe_path: str, checkpoint_path: str, stage: int = 1, frameskip: int = 24, work_root: str = ""):
        self.exe_path = exe_path
        self.checkpoint_path = checkpoint_path
        self.stage = stage
        self.frameskip = frameskip
        self.work_root = work_root
        self.num_envs = max(1, int(num_envs))
        self.envs: List[FireRedEnv] = []
        for i in range(self.num_envs):
            self.envs.append(self._make_env(i))
        self.pool = ThreadPoolExecutor(max_workers=max(1, self.num_envs))

    def _make_env(self, idx: int) -> FireRedEnv:
        wd = os.path.join(self.work_root, f"env_{idx}") if self.work_root else os.path.dirname(self.exe_path)
        return FireRedEnv(self.exe_path, self.checkpoint_path, stage=self.stage, frameskip=self.frameskip, workdir=wd)

    def resize(self, new_num: int, frames: np.ndarray, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Altera dinamicamente o número de simulações paralelas sem interromper o treino."""
        target = max(1, min(12, int(new_num)))
        cur = len(self.envs)
        if target == cur:
            return frames, states
        if target < cur:
            for e in self.envs[target:]:
                e.close()
            self.envs = self.envs[:target]
            frames = frames[:target].copy()
            states = states[:target].copy()
        else:
            extra_f, extra_s = [], []
            for i in range(cur, target):
                e = self._make_env(i)
                f, s, _ = e.reset()
                self.envs.append(e)
                extra_f.append(f)
                extra_s.append(s)
            frames = np.concatenate([frames, np.stack(extra_f, axis=0)], axis=0)
            states = np.concatenate([states, np.stack(extra_s, axis=0)], axis=0)
        self.num_envs = target
        self.pool.shutdown(wait=False)
        self.pool = ThreadPoolExecutor(max_workers=target)
        return frames, states

    def reset(self) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
        res = list(self.pool.map(lambda e: e.reset(), self.envs))
        frames = np.stack([r[0] for r in res], axis=0)
        states = np.stack([r[1] for r in res], axis=0)
        infos = [r[2] for r in res]
        return frames, states, infos

    def step(self, actions: np.ndarray, rgb_ids=None):
        rgb_set = set(rgb_ids) if rgb_ids else set()

        def _one(args):
            idx, env, act = args
            try:
                f, s, r, d, info = env.step(int(act), want_rgb=(idx in rgb_set))
            except (EOFError, BrokenPipeError, OSError):
                env._start_proc()
                f, s, obs = env.reset()
                return f, s, -1.0, True, {"obs": obs, "ep_return": env.ep_return, "goal": False, "recovered": True}
            if d:
                final_ret = info["ep_return"]
                final_goal = info["goal"]
                f, s, _ = env.reset()
                info["episode_end_return"] = final_ret
                info["episode_end_goal"] = final_goal
            return f, s, r, d, info

        res = list(self.pool.map(_one, [(i, e, a) for i, (e, a) in enumerate(zip(self.envs, actions))]))
        frames = np.stack([r[0] for r in res], axis=0)
        states = np.stack([r[1] for r in res], axis=0)
        rewards = np.array([r[2] for r in res], dtype=np.float32)
        dones = np.array([r[3] for r in res], dtype=np.float32)
        infos = [r[4] for r in res]
        return frames, states, rewards, dones, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.pool.shutdown(wait=False)
