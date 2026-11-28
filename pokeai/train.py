"""Loop principal de treino PPO + processo showcase + servidor do painel web."""
import argparse
import json
import os
import threading
import time
import numpy as np
import torch

from .dashboard.server import DashboardState, start_dashboard_server
from .env import FireRedEnv
from .policy import ACTION_NAMES, FireRedPolicy
from .ppo import PPOTrainer, compute_gae
from .rewards import DEFAULT_WEIGHTS, STAGES, exp_curve_info, map_label
from .vecenv import VecFireRedEnv


def default_exe_path() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for rel in (
        os.path.join("native-firered", "build-pc", "pokefirered.exe"),
        os.path.join("dist", "Pokemon-FireRed-PTBR-PC", "pokefirered.exe"),
    ):
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return "pokefirered.exe"


def run_showcase_loop(
    exe_path: str,
    ckpt_path: str,
    stage: int,
    frameskip: int,
    policy: FireRedPolicy,
    policy_lock: threading.Lock,
    device: torch.device,
    dash: DashboardState,
    stop_evt: threading.Event,
    work_dir: str,
):
    """Processo dedicado que roda a melhor política em tempo real com RGB + ativações."""
    env = FireRedEnv(exe_path, ckpt_path, stage=stage, frameskip=frameskip, workdir=work_dir)
    try:
        frames, state, obs = env.reset()
        cur_map = (obs["map_group"], obs["map_num"])
        explored = [(obs["x"], obs["y"])]
        while not stop_evt.is_set():
            if dash.paused:
                time.sleep(0.1)
                continue
            try:
                env.max_steps = dash.max_steps
                if dash.reward_weights:
                    env.tracker.weights.update(dash.reward_weights)
                ft = torch.as_tensor(frames[None], dtype=torch.float32, device=device)
                st = torch.as_tensor(state[None], dtype=torch.float32, device=device)
                with policy_lock:
                    action, _, _, acts = policy.act(ft, st, deterministic=dash.deterministic, capture=True)
                act_i = int(action.item())
                frames, state, rew, done, info = env.step(act_i, want_rgb=True)
            except Exception:
                try:
                    env._start_proc()
                    frames, state, obs = env.reset()
                    cur_map = (obs["map_group"], obs["map_num"])
                    explored = [(obs["x"], obs["y"])]
                except Exception:
                    time.sleep(0.2)
                continue
            obs = info["obs"]
            if info["rgb"] is not None:
                dash.update_frame(info["rgb"])
            new_map = (obs["map_group"], obs["map_num"])
            if new_map != cur_map:
                cur_map = new_map
                explored = []
            pt = (obs["x"], obs["y"])
            if pt not in explored:
                explored.append(pt)
                if len(explored) > 250:
                    explored.pop(0)
            party_rich = [{**p, **exp_curve_info(p["species"], p["level"], p["exp"])} for p in obs["party"]]
            dash.update_payload(
                action_name=ACTION_NAMES[act_i],
                step_reward=rew,
                ep_return=info["ep_return"],
                reward_parts=info["reward_parts"],
                activations=acts,
                explored_points=list(explored),
                entities=obs.get("entities", []),
                game={
                    "map_name": map_label(obs["map_group"], obs["map_num"]),
                    "x": obs["x"],
                    "y": obs["y"],
                    "adj_names": obs.get("adj_names", ["—", "—", "—", "—"]),
                    "badges": bin(obs["badges"]).count("1"),
                    "money": obs["money"],
                    "in_battle": obs["in_battle"],
                    "party": party_rich,
                },
            )
            if done:
                frames, state, obs = env.reset()
                explored = [(obs["x"], obs["y"])]
            time.sleep(0.06)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description="Treino PPO + Painel Web para Pokémon FireRed Nativo")
    ap.add_argument("--exe", default=default_exe_path())
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--frameskip", type=int, default=24)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--total-steps", type=int, default=200000)
    ap.add_argument("--minutes", type=float, default=0.0, help="Limite opcional em minutos")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--checkpoint", default="")
    args = ap.parse_args()

    stage_cfg = STAGES.get(args.stage, STAGES[1])
    proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ckpt_path = args.checkpoint or os.path.join(proj_root, "checkpoints", stage_cfg["checkpoint"])
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")

    run_dir = args.run_dir or os.path.join(proj_root, "runs", f"stage{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_label = f"CUDA ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "CPU"
    autosave_path = os.path.join(proj_root, "checkpoints", f"latest_stage{args.stage}.pt")
    cnn_init, mlp_dims_init, total_steps, prior_elapsed = 128, [256, 128], 0, 0.0
    saved_blob = None
    if os.path.isfile(autosave_path):
        try:
            saved_blob = torch.load(autosave_path, map_location="cpu", weights_only=False)
            cnn_init = int(saved_blob.get("cnn", 128))
            mlp_dims_init = list(saved_blob.get("mlp_dims", [256, 128]))
            total_steps = int(saved_blob.get("total_steps", 0))
            prior_elapsed = float(saved_blob.get("elapsed_s", 0.0))
        except Exception:
            saved_blob = None
    policy = FireRedPolicy(cnn_dim=cnn_init, mlp_dims=mlp_dims_init)
    if saved_blob is not None:
        try:
            policy.load_state_dict(saved_blob["state_dict"])
            print(f"[pokeai] Pesos retomados de {autosave_path} (CNN={cnn_init}, MLPs={mlp_dims_init}, steps={total_steps})")
        except Exception:
            total_steps = 0
            prior_elapsed = 0.0
    trainer = PPOTrainer(policy, device=device)

    dash = DashboardState()
    dash.max_steps = int(saved_blob.get("max_steps", stage_cfg["max_steps"])) if saved_blob else stage_cfg["max_steps"]
    dash.reward_weights = dict(DEFAULT_WEIGHTS)
    if saved_blob and isinstance(saved_blob.get("reward_weights"), dict):
        dash.reward_weights.update(saved_blob["reward_weights"])
    dash.update_payload(stage=args.stage, stage_name=stage_cfg["name"], device=dev_label, reward_weights=dict(dash.reward_weights))
    srv = start_dashboard_server(dash, port=args.port)
    print(f"[pokeai] Painel web ativo em http://127.0.0.1:{args.port} | device={dev_label}")

    stop_evt = threading.Event()
    policy_lock = threading.Lock()
    show_thread = threading.Thread(
        target=run_showcase_loop,
        args=(args.exe, ckpt_path, args.stage, args.frameskip, policy, policy_lock, device, dash, stop_evt, os.path.join(run_dir, "showcase")),
        daemon=True,
    )
    show_thread.start()

    vec = VecFireRedEnv(args.envs, args.exe, ckpt_path, stage=args.stage, frameskip=args.frameskip, work_root=os.path.join(run_dir, "envs"))
    frames, states, _ = vec.reset()
    T, N = args.rollout, args.envs
    t0 = time.time()
    recent_returns = []
    hist_steps, hist_ret, hist_pg, hist_ent = [], [], [], []

    try:
        while total_steps < args.total_steps:
            if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
                break
            if dash.paused:
                time.sleep(0.1)
                continue
            for _e in vec.envs:
                _e.max_steps = dash.max_steps
                if dash.reward_weights:
                    _e.tracker.weights.update(dash.reward_weights)

            buf_f = np.zeros((T, N, 4, 80, 120), dtype=np.float32)
            buf_s = np.zeros((T, N, states.shape[1]), dtype=np.float32)
            buf_a = np.zeros((T, N), dtype=np.int64)
            buf_lp = np.zeros((T, N), dtype=np.float32)
            buf_r = np.zeros((T, N), dtype=np.float32)
            buf_d = np.zeros((T, N), dtype=np.float32)
            buf_v = np.zeros((T, N), dtype=np.float32)

            for t in range(T):
                buf_f[t] = frames
                buf_s[t] = states
                ft = torch.as_tensor(frames, dtype=torch.float32, device=device)
                st = torch.as_tensor(states, dtype=torch.float32, device=device)
                act, lp, val, _ = policy.act(ft, st)
                act_np = act.cpu().numpy()
                buf_a[t] = act_np
                buf_lp[t] = lp.cpu().numpy()
                buf_v[t] = val.cpu().numpy()

                frames, states, rew, done, infos = vec.step(act_np)
                buf_r[t] = rew
                buf_d[t] = done
                total_steps += N
                for inf in infos:
                    if "episode_end_return" in inf:
                        recent_returns.append(inf["episode_end_return"])

            with torch.no_grad():
                _, last_v, _ = policy(
                    torch.as_tensor(frames, dtype=torch.float32, device=device),
                    torch.as_tensor(states, dtype=torch.float32, device=device),
                )
                last_v_np = last_v.cpu().numpy()

            adv, ret = compute_gae(buf_r, buf_v, buf_d, last_v_np)
            batch = {
                "frames": buf_f.reshape(-1, 4, 80, 120),
                "states": buf_s.reshape(-1, states.shape[1]),
                "actions": buf_a.reshape(-1),
                "log_probs": buf_lp.reshape(-1),
                "advantages": adv.reshape(-1),
                "returns": ret.reshape(-1),
            }
            stats = trainer.update(batch)
            session_elapsed = time.time() - t0
            total_elapsed = prior_elapsed + session_elapsed
            sps = (total_steps - (saved_blob.get("total_steps", 0) if saved_blob else 0)) / max(session_elapsed, 1e-6)
            mean_ret = float(np.mean(recent_returns[-20:])) if recent_returns else float(np.mean([e.ep_return for e in vec.envs]))

            hist_steps.append(total_steps)
            hist_ret.append(round(mean_ret, 3))
            hist_pg.append(round(stats["pg_loss"], 4))
            hist_ent.append(round(stats["entropy"], 4))

            ranking = []
            for i, e in enumerate(vec.envs):
                o = e.last_obs or {"map_group": 0, "map_num": 0, "x": 0, "y": 0}
                ranking.append({
                    "id": i,
                    "ret": round(e.ep_return, 2),
                    "map": map_label(o["map_group"], o["map_num"]),
                    "x": o["x"],
                    "y": o["y"],
                    "tiles": len(e.tracker.visited_tiles),
                    "steps": e.step_count,
                })
            ranking.sort(key=lambda r: r["ret"], reverse=True)
            best_env = ranking[0]["id"] if ranking else 0

            # Agrega lugares/mapas, NPCs, espécies encontradas e capturadas únicos
            discovered = {}
            all_npcs, all_seen, all_caught = set(), set(), set()
            for e in vec.envs:
                for (mg, mn, _x, _y) in e.tracker.global_tile_visits:
                    lbl = map_label(mg, mn)
                    discovered[lbl] = discovered.get(lbl, 0) + 1
                all_npcs.update(e.tracker.global_talked_tiles.keys())
                all_seen.update(e.tracker.global_seen_species.keys())
                all_caught.update(e.tracker.global_caught_species.keys())
            discovered_list = [{"map": k, "tiles": v} for k, v in sorted(discovered.items(), key=lambda kv: -kv[1])]

            dash.update_payload(
                total_steps=total_steps,
                sps=sps,
                elapsed_s=total_elapsed,
                best_env=best_env,
                ranking=ranking,
                discovered_maps=discovered_list,
                npcs_talked=len(all_npcs),
                species_seen=len(all_seen),
                species_caught=len(all_caught),
                history={"steps": hist_steps[-80:], "mean_return": hist_ret[-80:], "pg_loss": hist_pg[-80:], "entropy": hist_ent[-80:]},
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"steps": total_steps, "sps": round(sps, 1), "mean_return": round(mean_ret, 3), **stats}) + "\n")

            def _save_full(target_path: str) -> None:
                tmp_pt = target_path + ".tmp"
                torch.save({
                    "state_dict": policy.state_dict(),
                    "cnn": policy.cnn_dim,
                    "mlp_dims": list(policy.mlp_dims),
                    "total_steps": total_steps,
                    "elapsed_s": round(total_elapsed, 1),
                    "max_steps": dash.max_steps,
                    "reward_weights": dict(dash.reward_weights),
                }, tmp_pt)
                os.replace(tmp_pt, target_path)

            if dash.resize_queue:
                with dash.lock:
                    reqs = list(dash.resize_queue)
                    dash.resize_queue.clear()
                with policy_lock:
                    for kind, lyr, dlt in reqs:
                        if kind == "resize":
                            policy.resize_hidden(lyr, dlt)
                        elif kind == "depth":
                            if dlt > 0:
                                policy.add_layer()
                            elif dlt < 0:
                                policy.remove_layer()
                    trainer.optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
                _save_full(autosave_path)

            # Auto-save atômico completo (pesos + cronômetro + arquitetura + tempo ep + 29 pesos)
            _save_full(autosave_path)

            if dash.save_requested:
                _save_full(os.path.join(run_dir, f"policy_{total_steps}.pt"))
                dash.save_requested = False

        torch.save(policy.state_dict(), os.path.join(run_dir, "policy_final.pt"))
        print(f"[pokeai] Treino concluído: {total_steps} passos em {time.time()-t0:.1f}s ({total_steps/max(time.time()-t0,1e-6):.1f} pass/s)")
    finally:
        stop_evt.set()
        vec.close()
        srv.shutdown()


if __name__ == "__main__":
    main()
