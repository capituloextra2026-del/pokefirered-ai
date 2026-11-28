"""Ambiente vetorizado (N processos `pokefirered.exe --agent` em paralelo)."""
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple
import numpy as np

from .env import FireRedEnv


class VecFireRedEnv:
    def __init__(self, num_envs: int, exe_path: str, checkpoint_path: str, stage: int = 1, frameskip: int = 24, work_root: str = ""):
        self.num_envs = num_envs
        self.envs: List[FireRedEnv] = []
        for i in range(num_envs):
            wd = os.path.join(work_root, f"env_{i}") if work_root else os.path.dirname(exe_path)
            self.envs.append(FireRedEnv(exe_path, checkpoint_path, stage=stage, frameskip=frameskip, workdir=wd))
        self.pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
        res = list(self.pool.map(lambda e: e.reset(), self.envs))
        frames = np.stack([r[0] for r in res], axis=0)
        states = np.stack([r[1] for r in res], axis=0)
        infos = [r[2] for r in res]
        return frames, states, infos

    def step(self, actions: np.ndarray):
        def _one(args):
            env, act = args
            try:
                f, s, r, d, info = env.step(int(act))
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

        res = list(self.pool.map(_one, zip(self.envs, actions)))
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
