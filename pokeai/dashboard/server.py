"""Servidor HTTP + SSE (stdlib) para o painel web em tempo real do pokefirered-ai."""
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional
from PIL import Image

from ..policy import DEFAULT_SENSOR_TOGGLES

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class DashboardState:
    def __init__(self):
        self.lock = threading.Lock()
        self.paused = False
        self.deterministic = False
        self.follow_best = True
        self.pinned_env = 0
        self.save_requested = False
        self.restart_best_requested = False
        self.restart_showcase = False
        self.unlimited_time = False
        self.config_dirty = False
        self.config_rev = 1
        self.on_config_change: Optional[Callable[[], None]] = None
        self.resize_queue = []
        self.max_steps = 400
        self.num_envs = 6
        self.thought_cycles = 2
        self.trace_k = 20
        self.action_hist_k = 16
        self.mem_k = 32
        self.env_vars: Dict[str, Any] = {
            "use_transformer": True,
            "use_action_masking": True,
            "use_symlog": True,
            "use_hybrid": True,
            "hybrid_assist": 0.35,
            "use_go_explore": True,
            "stage_pass_streak": 5,
            "rnd_coef": 0.05,
            "sil_coef": 0.10,
            "attn_strength": 1.0,
            "frameskip": 24,
            "lr": 0.0003,
            "ent_coef": 0.02,
            "gamma": 0.99,
            "clip_eps": 0.2,
        }
        self.watched_envs = set()
        self.extra_frames: Dict[str, str] = {}
        self.reward_weights: Dict[str, float] = {}
        self.sensor_toggles: Dict[str, bool] = dict(DEFAULT_SENSOR_TOGGLES)
        self.frame_b64 = ""
        self.payload: Dict[str, Any] = {
            "stage": 1,
            "stage_name": "Estágio 1",
            "total_steps": 0,
            "sps": 0.0,
            "elapsed_s": 0.0,
            "device": "cpu",
            "paused": False,
            "deterministic": False,
            "unlimited_time": False,
            "max_steps": 400,
            "num_envs": 6,
            "config_rev": 1,
            "reward_weights": {},
            "sensor_toggles": dict(DEFAULT_SENSOR_TOGGLES),
            "env_vars": dict(self.env_vars),
            "best_env": 0,
            "action_name": "NADA",
            "step_reward": 0.0,
            "ep_return": 0.0,
            "reward_parts": {},
            "game": {"map_name": "—", "x": 0, "y": 0, "facing": "—", "badges": 0, "money": 0, "in_battle": 0, "party": []},
            "activations": {"input_state": [0]*12, "cnn": [0]*16, "mlp_dims": [256, 128], "mlps": [], "probs": [0]*9, "value": 0.0},
            "history": {"steps": [], "mean_return": [], "pg_loss": [], "entropy": []},
            "explored_points": [],
            "ranking": [],
        }

    def update_frame(self, rgb_arr) -> None:
        im = Image.fromarray(rgb_arr, mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=1)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        with self.lock:
            self.frame_b64 = b64

    def update_extra_frame(self, env_id: int, rgb_arr) -> None:
        im = Image.fromarray(rgb_arr, mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=1)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        with self.lock:
            self.extra_frames[str(env_id)] = b64

    def update_payload(self, **kwargs) -> None:
        with self.lock:
            self.payload.update(kwargs)
            self.payload["paused"] = self.paused
            self.payload["deterministic"] = self.deterministic
            self.payload["unlimited_time"] = self.unlimited_time
            self.payload["max_steps"] = self.max_steps
            self.payload["num_envs"] = self.num_envs
            self.payload["config_rev"] = self.config_rev
            self.payload["reward_weights"] = dict(self.reward_weights)
            self.payload["sensor_toggles"] = dict(self.sensor_toggles)
            self.payload["env_vars"] = dict(self.env_vars)

    def snapshot_json(self) -> str:
        with self.lock:
            d = dict(self.payload)
            d["frame_b64"] = self.frame_b64
            d["watched_envs"] = sorted(self.watched_envs)
            d["extra_frames"] = {k: v for k, v in self.extra_frames.items() if int(k) in self.watched_envs}
        return json.dumps(d, ensure_ascii=False)


def start_dashboard_server(state: DashboardState, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(STATIC_DIR, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send(200, state.snapshot_json().encode("utf-8"), "application/json; charset=utf-8")
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    while True:
                        msg = f"data: {state.snapshot_json()}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                        time.sleep(0.08)
                except Exception:
                    pass
            else:
                self._send(404, b"Not Found", "text/plain")

        def do_POST(self):
            if self.path == "/api/control":
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                cmd = json.loads(raw.decode("utf-8"))
                cfg_changed = False
                with state.lock:
                    if "paused" in cmd:
                        state.paused = bool(cmd["paused"])
                    if "deterministic" in cmd:
                        state.deterministic = bool(cmd["deterministic"])
                    if "save" in cmd and cmd["save"]:
                        state.save_requested = True
                    if "restart_best" in cmd and cmd["restart_best"]:
                        state.restart_best_requested = True
                        state.restart_showcase = True
                    if "unlimited_time" in cmd:
                        state.unlimited_time = bool(cmd["unlimited_time"])
                        cfg_changed = True
                    if "resize_layer" in cmd:
                        rl = cmd["resize_layer"]
                        state.resize_queue.append(("resize", str(rl.get("layer", "")), int(rl.get("delta", 0))))
                    if "depth_delta" in cmd:
                        state.resize_queue.append(("depth", "", int(cmd["depth_delta"])))
                    if "pin_env" in cmd:
                        state.follow_best = False
                        state.pinned_env = int(cmd["pin_env"])
                    if "follow_best" in cmd and cmd["follow_best"]:
                        state.follow_best = True
                    if "max_steps" in cmd:
                        state.max_steps = max(20, min(10000, int(cmd["max_steps"])))
                        state.unlimited_time = False
                        cfg_changed = True
                    if "num_envs" in cmd:
                        state.num_envs = max(1, min(12, int(cmd["num_envs"])))
                        cfg_changed = True
                    if "thought_cycles" in cmd:
                        state.thought_cycles = max(1, min(4, int(cmd["thought_cycles"])))
                        cfg_changed = True
                    if "trace_k" in cmd:
                        state.trace_k = max(0, int(cmd["trace_k"]))
                        cfg_changed = True
                    if "action_hist_k" in cmd:
                        state.action_hist_k = max(0, int(cmd["action_hist_k"]))
                        cfg_changed = True
                    if "mem_k" in cmd:
                        state.mem_k = max(0, min(256, int(cmd["mem_k"])))
                        cfg_changed = True
                    if "env_vars" in cmd and isinstance(cmd["env_vars"], dict):
                        ev = cmd["env_vars"]
                        if "use_transformer" in ev:
                            state.env_vars["use_transformer"] = bool(ev["use_transformer"])
                        if "use_action_masking" in ev:
                            state.env_vars["use_action_masking"] = bool(ev["use_action_masking"])
                        if "use_symlog" in ev:
                            state.env_vars["use_symlog"] = bool(ev["use_symlog"])
                        if "use_hybrid" in ev:
                            state.env_vars["use_hybrid"] = bool(ev["use_hybrid"])
                        if "use_go_explore" in ev:
                            state.env_vars["use_go_explore"] = bool(ev["use_go_explore"])
                        for fk, lo, hi in (("hybrid_assist", 0.0, 1.0), ("rnd_coef", 0.0, 1.0), ("sil_coef", 0.0, 1.0), ("attn_strength", 0.0, 4.0), ("lr", 1e-6, 1e-2), ("ent_coef", 0.0, 0.5), ("gamma", 0.5, 0.9999), ("clip_eps", 0.02, 0.5)):
                            if fk in ev:
                                try:
                                    state.env_vars[fk] = max(lo, min(hi, float(ev[fk])))
                                except (TypeError, ValueError):
                                    pass
                        if "frameskip" in ev:
                            try:
                                state.env_vars["frameskip"] = max(1, min(120, int(ev["frameskip"])))
                            except (TypeError, ValueError):
                                pass
                        if "stage_pass_streak" in ev:
                            try:
                                state.env_vars["stage_pass_streak"] = max(0, min(100, int(ev["stage_pass_streak"])))
                            except (TypeError, ValueError):
                                pass
                        cfg_changed = True
                    if "watch_env" in cmd:
                        we = cmd["watch_env"]
                        eid = int(we.get("id", 0))
                        if we.get("on", True):
                            state.watched_envs.add(eid)
                        else:
                            state.watched_envs.discard(eid)
                            state.extra_frames.pop(str(eid), None)
                    if "reward_weights" in cmd and isinstance(cmd["reward_weights"], dict):
                        for k, v in cmd["reward_weights"].items():
                            try:
                                state.reward_weights[str(k)] = float(v)
                            except (TypeError, ValueError):
                                pass
                        cfg_changed = True
                    if "sensor_toggles" in cmd and isinstance(cmd["sensor_toggles"], dict):
                        for k, v in cmd["sensor_toggles"].items():
                            if str(k) in state.sensor_toggles:
                                state.sensor_toggles[str(k)] = bool(v)
                        cfg_changed = True
                    if cfg_changed:
                        state.config_dirty = True
                        state.config_rev += 1
                        state.payload["max_steps"] = state.max_steps
                        state.payload["num_envs"] = state.num_envs
                        state.payload["config_rev"] = state.config_rev
                        state.payload["reward_weights"] = dict(state.reward_weights)
                        state.payload["sensor_toggles"] = dict(state.sensor_toggles)
                if cfg_changed and state.on_config_change is not None:
                    try:
                        state.on_config_change()
                    except Exception:
                        pass
                self._send(200, b'{"ok":true}', "application/json")
            else:
                self._send(404, b"Not Found", "text/plain")

    srv = ThreadingHTTPServer((host, port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv
