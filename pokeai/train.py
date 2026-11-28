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
from .hybrid import CampaignRewardMachine, GoExploreArchive, TopologicalNavigator, symbolic_macro_action
from .policy import (
    ACTION_NAMES,
    DEFAULT_SENSOR_TOGGLES,
    FRAME_CHANNELS,
    FireRedPolicy,
    compute_valid_action_mask,
    type_effectiveness,
)
from .ppo import PPOTrainer, compute_gae, symexp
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
    """Processo dedicado que roda a melhor política em tempo real com RGB + ativações + sensores."""
    env = FireRedEnv(exe_path, ckpt_path, stage=stage, frameskip=frameskip, workdir=work_dir)
    show_nav = TopologicalNavigator()
    try:
        frames, state, obs = env.reset()
        show_nav.observe(obs)
        cur_map = (obs["map_group"], obs["map_num"])
        explored = [(obs["x"], obs["y"])]
        while not stop_evt.is_set():
            if dash.paused:
                time.sleep(0.1)
                continue
            try:
                if dash.restart_showcase:
                    dash.restart_showcase = False
                    frames, state, obs = env.reset()
                    explored = [(obs["x"], obs["y"])]
                    continue
                env.max_steps = dash.max_steps
                env.unlimited_time = dash.unlimited_time
                env.frameskip = int(dash.env_vars.get("frameskip", frameskip))
                if dash.reward_weights:
                    env.tracker.weights.update(dash.reward_weights)
                ft = torch.as_tensor(frames[None], dtype=torch.float32, device=device)
                st = torch.as_tensor(state[None], dtype=torch.float32, device=device)
                ah = torch.as_tensor(env.action_hist_vec(dash.action_hist_k)[None], dtype=torch.float32, device=device)
                r5 = torch.as_tensor(env.rad5_xy_vec()[None], dtype=torch.float32, device=device)
                mv = torch.as_tensor(env.ai_mem[None], dtype=torch.float32, device=device)
                with policy_lock:
                    policy.set_sensor_toggles(dash.sensor_toggles)
                    policy.thought_cycles = dash.thought_cycles
                    policy.trace_k = dash.trace_k
                    policy.action_hist_k = dash.action_hist_k
                    policy.mem_k = dash.mem_k
                    policy.use_transformer = bool(dash.env_vars.get("use_transformer", True))
                    policy.attn_strength = float(dash.env_vars.get("attn_strength", 1.0))
                    action, _, _, acts = policy.act(ft, st, deterministic=dash.deterministic, capture=True, act_hist=ah, rad5_xy=r5, mem_vec=mv)
                    env.ai_mem = policy.last_mem_write[0].cpu().numpy()
                    ln = policy.last_layer_neurons[0].cpu().numpy()
                    lmult = float(dash.reward_weights.get("layer_depth_mult", 0.25))
                    ppn = float(dash.reward_weights.get("pts_per_neuron", 0.00001))
                    t_bonus = float(sum(ln[i] * (1.0 + lmult * i) for i in range(len(ln)))) * ppn
                    l_cost = float(sum(ln[i] * float(dash.reward_weights.get(f"layer_cost_{i}", 0.0)) for i in range(len(ln))))
                    fired_tot = float(ln.sum())
                act_i = int(action.item())
                frames, state, rew, done, info = env.step(act_i, want_rgb=True)
                rew += t_bonus + l_cost
                mb = env.tracker.mem_write_reward(env.ai_mem[: max(1, dash.mem_k)].tolist() if dash.mem_k > 0 else None)
                if mb != 0.0:
                    rew += mb
                    info["reward_parts"]["mem"] = round(mb, 4)
                info["reward_parts"]["neuron"] = round(t_bonus + l_cost, 5)
                mlim = float(dash.reward_weights.get("map_stay_limit_s", 45.0))
                mpen = float(dash.reward_weights.get("map_overstay_per_neuron", -0.00005))
                if mlim > 0 and mpen != 0.0 and not info["obs"]["in_battle"] and env.tracker.map_stay_steps > mlim * 2.5:
                    ov = fired_tot * mpen
                    rew += ov
                    info["reward_parts"]["overstay"] = round(ov, 4)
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
            show_nav.observe(obs)
            rm_goal, _ = CampaignRewardMachine.current_subgoal(obs)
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
            et1, et2 = obs.get("enemy_type1", 255), obs.get("enemy_type2", 255)
            moves_rich = []
            for mv in obs.get("active_moves", []):
                if mv["move_id"] > 0:
                    eff = type_effectiveness(mv["type"], et1, et2) if obs["in_battle"] else 1.0
                    moves_rich.append({**mv, "eff": eff})
            lg = obs.get("local_grid")
            dash.update_payload(
                action_name=ACTION_NAMES[act_i],
                step_reward=rew,
                ep_return=info["ep_return"],
                reward_parts=info["reward_parts"],
                activations=acts,
                explored_points=list(explored),
                entities=obs.get("entities", []),
                local_grid=lg.tolist() if lg is not None else [],
                game={
                    "map_name": map_label(obs["map_group"], obs["map_num"]),
                    "rm_goal": rm_goal,
                    "map_stay_s": round(env.tracker.map_stay_steps / 2.5, 1),
                    "map_limit_s": float(dash.reward_weights.get("map_stay_limit_s", 45.0)),
                    "ep_s": round(env.step_count / 2.5, 1),
                    "ep_max_s": "∞" if dash.unlimited_time else round(getattr(env, "effective_max_steps", env.max_steps) / 2.5, 1),
                    "ep_bonus_s": round(env.bonus_steps / 2.5, 1),
                    "x": obs["x"],
                    "y": obs["y"],
                    "facing": obs.get("facing_name", "—"),
                    "map_conn_mask": obs.get("map_conn_mask", 0),
                    "adj_names": obs.get("adj_names", ["—", "—", "—", "—"]),
                    "badges": bin(obs["badges"]).count("1"),
                    "money": obs["money"],
                    "in_battle": obs["in_battle"],
                    "dialog_active": obs["dialog_active"],
                    "menu_open": obs.get("menu_open", 0),
                    "menu_id": obs.get("menu_id", 0),
                    "menu_name": obs.get("menu_name", "Livre"),
                    "menu_cursor": obs.get("menu_cursor", 0),
                    "menu_option_name": obs.get("menu_option_name", ""),
                    "window_text": obs.get("window_text", ""),
                    "battle_flags": obs.get("battle_flags", 0),
                    "battle_action_cursor": obs.get("battle_action_cursor", 0),
                    "battle_move_cursor": obs.get("battle_move_cursor", 0),
                    "pokeballs": obs.get("pokeballs_count", 0),
                    "potions": obs.get("potions_count", 0),
                    "heals": obs.get("status_heals_count", 0),
                    "hm_count": bin(obs.get("hm_mask", 0)).count("1"),
                    "dex_seen": obs.get("dex_seen", 0),
                    "dex_caught": obs.get("dex_caught", 0),
                    "active_moves": moves_rich,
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
    ap.add_argument("--envs", type=int, default=0, help="Simulações paralelas (0 = retomar do checkpoint ou 6)")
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

    policy = FireRedPolicy(frame_stack=FRAME_CHANNELS, cnn_dim=cnn_init, mlp_dims=mlp_dims_init)
    if saved_blob is not None and "state_dict" in saved_blob:
        try:
            mode = policy.load_compatible_state_dict(saved_blob["state_dict"])
            print(f"[pokeai] Pesos retomados ({mode}) de {autosave_path} (CNN={cnn_init}, MLPs={mlp_dims_init}, steps={total_steps})")
        except Exception as exc:
            print(f"[pokeai] Aviso ao carregar pesos antigos ({exc}); iniciando pesos novos.")
            total_steps = 0
            prior_elapsed = 0.0

    trainer = PPOTrainer(policy, device=device)

    dash = DashboardState()
    dash.max_steps = int(saved_blob.get("max_steps", stage_cfg["max_steps"])) if saved_blob else stage_cfg["max_steps"]
    dash.thought_cycles = max(1, min(4, int(saved_blob.get("thought_cycles", 2)))) if saved_blob else 2
    dash.trace_k = max(0, int(saved_blob.get("trace_k", 20))) if saved_blob else 20
    dash.action_hist_k = max(0, int(saved_blob.get("action_hist_k", 16))) if saved_blob else 16
    dash.mem_k = max(0, min(256, int(saved_blob.get("mem_k", 32)))) if saved_blob else 32
    policy.thought_cycles = dash.thought_cycles
    policy.trace_k = dash.trace_k
    policy.action_hist_k = dash.action_hist_k
    policy.mem_k = dash.mem_k
    init_envs = args.envs if args.envs > 0 else (int(saved_blob.get("num_envs", 6)) if saved_blob else 6)
    dash.num_envs = max(1, min(12, init_envs))
    dash.reward_weights = dict(DEFAULT_WEIGHTS)
    if saved_blob and isinstance(saved_blob.get("reward_weights"), dict):
        dash.reward_weights.update(saved_blob["reward_weights"])
    dash.sensor_toggles = dict(DEFAULT_SENSOR_TOGGLES)
    if saved_blob and isinstance(saved_blob.get("sensor_toggles"), dict):
        for k, v in saved_blob["sensor_toggles"].items():
            if k in dash.sensor_toggles:
                dash.sensor_toggles[k] = bool(v)
    if saved_blob and isinstance(saved_blob.get("env_vars"), dict):
        dash.env_vars.update(saved_blob["env_vars"])
    policy.set_sensor_toggles(dash.sensor_toggles)
    policy.use_transformer = bool(dash.env_vars.get("use_transformer", True))
    policy.attn_strength = float(dash.env_vars.get("attn_strength", 1.0))

    policy_lock = threading.Lock()
    save_lock = threading.Lock()
    t0 = time.time()
    base_saved_steps = total_steps

    def _save_full(target_path: str) -> None:
        with save_lock:
            cur_elapsed = prior_elapsed + (time.time() - t0)
            with policy_lock:
                sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                cnn_d = policy.cnn_dim
                mlps_d = list(policy.mlp_dims)
            with dash.lock:
                rw = dict(dash.reward_weights)
                stog = dict(dash.sensor_toggles)
                ms = dash.max_steps
                ne = dash.num_envs
            tmp_pt = target_path + ".tmp"
            torch.save({
                "state_dict": sd,
                "cnn": cnn_d,
                "mlp_dims": mlps_d,
                "total_steps": total_steps,
                "elapsed_s": round(cur_elapsed, 1),
                "max_steps": ms,
                "num_envs": ne,
                "thought_cycles": dash.thought_cycles,
                "trace_k": dash.trace_k,
                "action_hist_k": dash.action_hist_k,
                "mem_k": dash.mem_k,
                "env_vars": dict(dash.env_vars),
                "reward_weights": rw,
                "sensor_toggles": stog,
            }, tmp_pt)
            for _attempt in range(5):
                try:
                    os.replace(tmp_pt, target_path)
                    break
                except PermissionError:
                    time.sleep(0.05)

    def _on_cfg_change() -> None:
        with policy_lock:
            policy.set_sensor_toggles(dash.sensor_toggles)
        _save_full(autosave_path)

    dash.on_config_change = _on_cfg_change
    dash.update_payload(
        stage=args.stage,
        stage_name=stage_cfg["name"],
        device=dev_label,
        reward_weights=dict(dash.reward_weights),
        sensor_toggles=dict(dash.sensor_toggles),
        num_envs=dash.num_envs,
    )
    srv = start_dashboard_server(dash, port=args.port)
    print(f"[pokeai] Painel web ativo em http://127.0.0.1:{args.port} | device={dev_label} | envs={dash.num_envs}")

    stop_evt = threading.Event()
    show_thread = threading.Thread(
        target=run_showcase_loop,
        args=(args.exe, ckpt_path, args.stage, args.frameskip, policy, policy_lock, device, dash, stop_evt, os.path.join(run_dir, "showcase")),
        daemon=True,
    )
    show_thread.start()

    vec = VecFireRedEnv(dash.num_envs, args.exe, ckpt_path, stage=args.stage, frameskip=args.frameskip, work_root=os.path.join(run_dir, "envs"))
    frames, states, _ = vec.reset()
    navs: Dict[int, TopologicalNavigator] = {}
    go_archive = GoExploreArchive(os.path.join(proj_root, "checkpoints", "go_explore"))
    T = args.rollout
    recent_returns = []
    hist_steps, hist_ret, hist_pg, hist_ent = [], [], [], []
    act_neuron_sum = np.zeros(len(ACTION_NAMES), dtype=np.float64)
    act_neuron_cnt = np.zeros(len(ACTION_NAMES), dtype=np.int64)
    cur_stage = args.stage
    consecutive_passes = 0
    best_gen_ret = float("-inf")
    best_gen_sd = None

    try:
        while total_steps < args.total_steps:
            if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
                break
            if dash.paused:
                time.sleep(0.1)
                continue

            # Resize dinâmico do número de simulações paralelas
            if dash.num_envs != vec.num_envs:
                frames, states = vec.resize(dash.num_envs, frames, states)
                _save_full(autosave_path)

            N = vec.num_envs
            for _e in vec.envs:
                _e.max_steps = dash.max_steps
                _e.unlimited_time = dash.unlimited_time
                _e.frameskip = int(dash.env_vars.get("frameskip", args.frameskip))
                if dash.reward_weights:
                    _e.tracker.weights.update(dash.reward_weights)
            trainer.ent_coef = float(dash.env_vars.get("ent_coef", 0.02))
            trainer.clip_eps = float(dash.env_vars.get("clip_eps", 0.2))
            trainer.use_symlog = bool(dash.env_vars.get("use_symlog", True))
            trainer.sil_coef = float(dash.env_vars.get("sil_coef", 0.10))
            _lr = float(dash.env_vars.get("lr", 3e-4))
            for _pg in trainer.optimizer.param_groups:
                _pg["lr"] = _lr
            with policy_lock:
                policy.set_sensor_toggles(dash.sensor_toggles)
                policy.use_transformer = bool(dash.env_vars.get("use_transformer", True))
                policy.attn_strength = float(dash.env_vars.get("attn_strength", 1.0))

            buf_f = np.zeros((T, N, FRAME_CHANNELS, 80, 120), dtype=np.float32)
            buf_s = np.zeros((T, N, states.shape[1]), dtype=np.float32)
            buf_a = np.zeros((T, N), dtype=np.int64)
            buf_lp = np.zeros((T, N), dtype=np.float32)
            buf_r = np.zeros((T, N), dtype=np.float32)
            buf_d = np.zeros((T, N), dtype=np.float32)
            buf_v = np.zeros((T, N), dtype=np.float32)
            buf_m = np.ones((T, N, 9), dtype=np.bool_)
            buf_dpos = np.zeros((T, N, 2), dtype=np.float32)
            buf_col = np.zeros((T, N), dtype=np.float32)
            buf_dlg = np.zeros((T, N), dtype=np.float32)
            buf_ah = np.zeros((T, N, 256), dtype=np.float32)
            buf_r5 = np.zeros((T, N, 363), dtype=np.float32)
            buf_mv = np.zeros((T, N, 256), dtype=np.float32)

            restarted_manual = False
            use_iam = bool(dash.env_vars.get("use_action_masking", True))
            for t in range(T):
                if dash.restart_best_requested:
                    dash.restart_best_requested = False
                    b_idx = max(range(len(vec.envs)), key=lambda i: vec.envs[i].ep_return)
                    b_ret = float(vec.envs[b_idx].ep_return)
                    b_env = vec.envs[b_idx]
                    b_mem = b_env.ai_mem.copy()
                    b_weights = dict(b_env.tracker.weights)
                    if best_gen_sd is not None:
                        with policy_lock:
                            policy.load_state_dict(best_gen_sd)
                    frames, states, _ = vec.reset()
                    for _ve in vec.envs:
                        _ve.ai_mem = b_mem.copy()
                        _ve.tracker.weights.update(b_weights)
                    best_gen_ret = float("-inf")
                    best_gen_sd = None
                    restarted_manual = True
                    print(f"[pokeai] Restart manual (protocolo do melhor): env_{b_idx} (ret={b_ret:.2f}) copiado para todas as {len(vec.envs)} simulações.")
                    break
                buf_f[t] = frames
                buf_s[t] = states
                ft = torch.as_tensor(frames, dtype=torch.float32, device=device)
                st = torch.as_tensor(states, dtype=torch.float32, device=device)
                ah_np = np.stack([_e.action_hist_vec(dash.action_hist_k) for _e in vec.envs], axis=0)
                r5_np = np.stack([_e.rad5_xy_vec() for _e in vec.envs], axis=0)
                mv_np = np.stack([_e.ai_mem for _e in vec.envs], axis=0)
                buf_ah[t] = ah_np
                buf_r5[t] = r5_np
                buf_mv[t] = mv_np
                ah_batch = torch.as_tensor(ah_np, dtype=torch.float32, device=device)
                r5_batch = torch.as_tensor(r5_np, dtype=torch.float32, device=device)
                mv_batch = torch.as_tensor(mv_np, dtype=torch.float32, device=device)
                am_np = np.stack([compute_valid_action_mask(_e.last_obs or {}, use_iam) for _e in vec.envs], axis=0)
                buf_m[t] = am_np
                am_t = torch.as_tensor(am_np, dtype=torch.bool, device=device)
                with policy_lock:
                    policy.thought_cycles = dash.thought_cycles
                    policy.trace_k = dash.trace_k
                    policy.action_hist_k = dash.action_hist_k
                    policy.mem_k = dash.mem_k
                    policy.use_transformer = bool(dash.env_vars.get("use_transformer", True))
                    policy.attn_strength = float(dash.env_vars.get("attn_strength", 1.0))
                    act, lp, val, _ = policy.act(ft, st, act_hist=ah_batch, rad5_xy=r5_batch, mem_vec=mv_batch, action_mask=am_t)
                    new_mems = policy.last_mem_write.cpu().numpy()
                    rnd_b = policy.rnd_intrinsic(st).cpu().numpy()
                    if trainer.use_symlog:
                        val = symexp(val)
                for _idx, _e in enumerate(vec.envs):
                    _e.ai_mem = new_mems[_idx]
                    ln_batch = policy.last_layer_neurons.cpu().numpy()  # [N, L]
                act_np = act.cpu().numpy()
                use_hyb = bool(dash.env_vars.get("use_hybrid", True))
                hyb_prob = float(dash.env_vars.get("hybrid_assist", 0.35))
                if use_hyb and hyb_prob > 0.0:
                    for _ei, _e in enumerate(vec.envs):
                        _nav = navs.setdefault(_ei, TopologicalNavigator())
                        _o = _e.last_obs or {}
                        _nav.observe(_o)
                        if np.random.random() < hyb_prob:
                            _sa = symbolic_macro_action(_o, _nav, _e.tracker.visited_tiles)
                            if _sa is not None and am_np[_ei, _sa]:
                                act_np[_ei] = _sa
                                buf_lp[t, _ei] = float(torch.log_softmax(policy(ft[_ei:_ei+1], st[_ei:_ei+1], action_mask=am_t[_ei:_ei+1])[0], dim=-1)[0, _sa].item())
                fired_per_env = ln_batch.sum(axis=1)
                for _ai, _fn in zip(act_np, fired_per_env):
                    idx_a = int(_ai) % len(ACTION_NAMES)
                    act_neuron_sum[idx_a] += float(_fn)
                    act_neuron_cnt[idx_a] += 1
                buf_a[t] = act_np
                buf_lp[t] = lp.cpu().numpy()
                buf_v[t] = val.cpu().numpy()

                want_ids = None
                if t % 4 == 0:
                    with dash.lock:
                        if dash.watched_envs:
                            want_ids = list(dash.watched_envs)
                prev_xy = [((_e.last_obs or {}).get("x", 0), (_e.last_obs or {}).get("y", 0)) for _e in vec.envs]
                frames, states, rew, done, infos = vec.step(act_np, rgb_ids=want_ids)
                if bool(dash.env_vars.get("use_go_explore", True)):
                    for _ei, _e in enumerate(vec.envs):
                        if _e.last_obs is not None:
                            go_archive.maybe_archive(_e, _e.last_obs)
                for _i, _inf in enumerate(infos):
                    _no = _inf.get("obs") or {}
                    _dx = max(-1.0, min(1.0, float(_no.get("x", 0) - prev_xy[_i][0])))
                    _dy = max(-1.0, min(1.0, float(_no.get("y", 0) - prev_xy[_i][1])))
                    buf_dpos[t, _i] = (_dx, _dy)
                    buf_col[t, _i] = 1.0 if (_inf.get("reward_parts", {}).get("wall", 0.0) < 0.0) else 0.0
                    buf_dlg[t, _i] = 1.0 if _no.get("dialog_active", 0) else 0.0
                if want_ids:
                    for eid in want_ids:
                        if 0 <= eid < len(infos) and infos[eid].get("rgb") is not None:
                            dash.update_extra_frame(eid, infos[eid]["rgb"])
                ppn = float(dash.reward_weights.get("pts_per_neuron", 0.00001))
                lmult = float(dash.reward_weights.get("layer_depth_mult", 0.25))
                if ppn != 0.0:
                    w_layers = np.array([1.0 + lmult * i for i in range(ln_batch.shape[1])], dtype=np.float32)
                    rew = rew + (ln_batch @ w_layers) * ppn
                l_costs = np.array([float(dash.reward_weights.get(f"layer_cost_{i}", 0.0)) for i in range(ln_batch.shape[1])], dtype=np.float32)
                if np.any(l_costs != 0.0):
                    rew = rew + (ln_batch @ l_costs)
                mlim = float(dash.reward_weights.get("map_stay_limit_s", 45.0))
                mpen = float(dash.reward_weights.get("map_overstay_per_neuron", -0.00005))
                if mlim > 0 and mpen != 0.0:
                    lim_steps = mlim * 2.5
                    over_mask = np.array(
                        [1.0 if (e.tracker.map_stay_steps > lim_steps and not (e.last_obs or {}).get("in_battle", 0)) else 0.0 for e in vec.envs],
                        dtype=np.float32,
                    )
                    rew = rew + over_mask * fired_per_env * mpen
                rnd_c = float(dash.env_vars.get("rnd_coef", 0.05))
                if rnd_c > 0.0:
                    rew = rew + rnd_b * rnd_c
                for _wi, _inf in enumerate(infos):
                    if _inf.get("waiting"):
                        rew[_wi] = 0.0
                    elif dash.mem_k > 0:
                        _mb = vec.envs[_wi].tracker.mem_write_reward(vec.envs[_wi].ai_mem[: dash.mem_k].tolist())
                        if _mb != 0.0:
                            rew[_wi] += _mb
                buf_r[t] = rew
                buf_d[t] = done
                total_steps += N
                for _ei_b, _e_b in enumerate(vec.envs):
                    if _e_b.ep_return > best_gen_ret:
                        best_gen_ret = _e_b.ep_return
                        with policy_lock:
                            best_gen_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                for _idx_inf, inf in enumerate(infos):
                    if "episode_end_return" in inf:
                        recent_returns.append(inf["episode_end_return"])
                        if inf.get("episode_end_goal"):
                            consecutive_passes += 1
                            req_pass = int(dash.env_vars.get("stage_pass_streak", 5))
                            if req_pass > 0 and consecutive_passes >= req_pass and (cur_stage + 1) in STAGES:
                                nxt_stage = cur_stage + 1
                                nxt_cfg = STAGES[nxt_stage]
                                nxt_ckpt = os.path.join(proj_root, "checkpoints", nxt_cfg["checkpoint"])
                                if not os.path.isfile(nxt_ckpt):
                                    vec.envs[_idx_inf].save_checkpoint(nxt_ckpt)
                                if os.path.isfile(nxt_ckpt):
                                    cur_stage = nxt_stage
                                    consecutive_passes = 0
                                    for _ve in vec.envs:
                                        _ve.stage = cur_stage
                                        _ve.checkpoint_path = nxt_ckpt
                                        _ve.tracker.stage = cur_stage
                                    dash.max_steps = nxt_cfg["max_steps"]
                                    dash.update_payload(stage=cur_stage, stage_name=nxt_cfg["name"])
                                    print(f"[pokeai] PROMOÇÃO AUTOMÁTICA! Avançou para {nxt_cfg['name']} após {req_pass} aprovações seguidas!")
                        else:
                            consecutive_passes = 0

                if vec.all_finished():
                    b_idx = vec.best_finished_idx()
                    b_ret = float(vec.final_returns[b_idx])
                    b_env = vec.envs[b_idx]
                    b_mem = b_env.ai_mem.copy()
                    b_weights = dict(b_env.tracker.weights)
                    if best_gen_sd is not None:
                        with policy_lock:
                            policy.load_state_dict(best_gen_sd)
                    frames, states, _ = vec.reset()
                    for _ve in vec.envs:
                        _ve.ai_mem = b_mem.copy()
                        _ve.tracker.weights.update(b_weights)
                    best_gen_ret = float("-inf")
                    best_gen_sd = None
                    print(f"[pokeai] Todas as {len(vec.envs)} simulações aguardaram a melhor (env_{b_idx}, ret={b_ret:.2f}) e copiaram seus pesos para a nova geração.")

            if restarted_manual:
                continue

            with torch.no_grad():
                with policy_lock:
                    _, last_v, _ = policy(
                        torch.as_tensor(frames, dtype=torch.float32, device=device),
                        torch.as_tensor(states, dtype=torch.float32, device=device),
                    )
                    if trainer.use_symlog:
                        last_v = symexp(last_v)
                last_v_np = last_v.cpu().numpy()

            adv, ret = compute_gae(buf_r, buf_v, buf_d, last_v_np, gamma=float(dash.env_vars.get("gamma", 0.99)))
            batch = {
                "frames": buf_f.reshape(-1, FRAME_CHANNELS, 80, 120),
                "states": buf_s.reshape(-1, states.shape[1]),
                "actions": buf_a.reshape(-1),
                "log_probs": buf_lp.reshape(-1),
                "advantages": adv.reshape(-1),
                "returns": ret.reshape(-1),
                "action_masks": buf_m.reshape(-1, 9),
                "next_dpos": buf_dpos.reshape(-1, 2),
                "next_col": buf_col.reshape(-1),
                "next_dlg": buf_dlg.reshape(-1),
                "act_hist": buf_ah.reshape(-1, 256),
                "rad5_xy": buf_r5.reshape(-1, 363),
                "mem_vec": buf_mv.reshape(-1, 256),
            }
            with policy_lock:
                stats = trainer.update(batch)
            session_elapsed = time.time() - t0
            total_elapsed = prior_elapsed + session_elapsed
            sps = (total_steps - base_saved_steps) / max(session_elapsed, 1e-6)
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
                    "waiting": bool(vec.finished[i]) if i < len(vec.finished) else False,
                })
            ranking.sort(key=lambda r: r["ret"], reverse=True)
            best_env = ranking[0]["id"] if ranking else 0
            _mk = max(0, min(256, int(dash.mem_k)))
            _alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.,!?#@ "
            best_mem_text = (
                "".join(_alpha[min(44, int(v * 45))] for v in vec.envs[best_env].ai_mem[:_mk].tolist())
                if (_mk > 0 and 0 <= best_env < len(vec.envs))
                else ""
            )
            all_mems = [
                {
                    "id": i,
                    "ret": round(e.ep_return, 2),
                    "mem": "".join(_alpha[min(44, int(v * 45))] for v in e.ai_mem[:_mk].tolist()) if _mk > 0 else "",
                }
                for i, e in enumerate(vec.envs)
            ]

            discovered = {}
            all_npcs, all_seen, all_caught = set(), set(), set()
            for e in vec.envs:
                for (mg, mn, _x, _y) in e.tracker.global_tile_visits:
                    if (mg, mn) == (0, 0):
                        continue
                    lbl = map_label(mg, mn)
                    discovered[lbl] = discovered.get(lbl, 0) + 1
                all_npcs.update(e.tracker.global_talked_tiles.keys())
                all_seen.update(e.tracker.global_seen_species.keys())
                all_caught.update(e.tracker.global_caught_species.keys())
            discovered_list = [{"map": k, "tiles": v} for k, v in sorted(discovered.items(), key=lambda kv: -kv[1])]

            act_neuron_avg = [
                round(float(act_neuron_sum[i] / act_neuron_cnt[i]), 1) if act_neuron_cnt[i] > 0 else 0.0
                for i in range(len(ACTION_NAMES))
            ]
            dash.update_payload(
                total_steps=total_steps,
                sps=sps,
                elapsed_s=total_elapsed,
                best_env=best_env,
                best_mem_text=best_mem_text,
                all_mems=all_mems,
                ranking=ranking,
                env_grids=[((_e.last_obs or {}).get("local_grid").tolist() if (_e.last_obs or {}).get("local_grid") is not None else []) for _e in vec.envs],
                action_neuron_avg=act_neuron_avg,
                discovered_maps=discovered_list,
                npcs_talked=len(all_npcs),
                species_seen=len(all_seen),
                species_caught=len(all_caught),
                explained_var=round(stats.get("explained_var", 0.0), 3),
                grad_norm=round(stats.get("grad_norm", 0.0), 3),
                go_cells=len(go_archive.cells),
                consecutive_passes=consecutive_passes,
                history={"steps": hist_steps[-80:], "mean_return": hist_ret[-80:], "pg_loss": hist_pg[-80:], "entropy": hist_ent[-80:]},
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"steps": total_steps, "sps": round(sps, 1), "mean_return": round(mean_ret, 3), **stats}) + "\n")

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

            _save_full(autosave_path)

            if dash.save_requested:
                _save_full(os.path.join(run_dir, f"policy_{total_steps}.pt"))
                dash.save_requested = False

        _save_full(os.path.join(run_dir, "policy_final.pt"))
        print(f"[pokeai] Treino concluído: {total_steps} passos em {time.time()-t0:.1f}s ({total_steps/max(time.time()-t0,1e-6):.1f} pass/s)")
    finally:
        stop_evt.set()
        vec.close()
        srv.shutdown()


if __name__ == "__main__":
    main()
