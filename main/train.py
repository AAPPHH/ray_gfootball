import os
import sys
import json
import copy
import time
from pathlib import Path
from collections import deque
import numpy as np
import torch
import ray
import deep_rl_architectures
from agents import DREAMER_POLICY_KEYS, VTRACE, BCWarmstart, DreamerPretrain, ExpertAccuracy, make_agent
from football_env import ExpertFixer, FeatureEngineer, ExpertSplit, GameLake, generate_expert, is_ref, read_table, split_ref
from league import TS_ENV, CheckpointEvaluator, EvalRunner, PureLeague, SelfPlayWorker, StickyDispatcher

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GIB = 1024 ** 3
CONFIG = {
    "agent": "impala",
    "mode": "train",
    "preset": "default",
    "run_id": None,
    "lake": os.environ.get("GF_LAKE", "lake"),
    "paths": {"warmstart": "lake:bc", "expert": "lake:expert"},
    "min_free_cpus": 8,
    "env": {"rewards": "scoring", "features": "v1"},
    "ray": {"address": "auto", "namespace": None, "worker": {"num_cpus": 1, "num_gpus": 0, "memory": 2 * GIB}, "env_vars": {"OMP_NUM_THREADS": "1"}},
    "learner": dict(
        num_workers=28, rollout_len=512, batch_size=64, goal_traj_len=128, driver_threads=4,
        max_snapshots=15, snapshot_on_rating_gain=2.0, snapshot_on_champion_wins=5,
        bot_floor=0.25, latest_snapshot_prob=0.5, min_skill_spacing=3.0, min_policy_distance=0.02,
    ),
    "impala": dict(
        device="cpu", lr=0.0001, gamma=0.999, entropy_coeff=0.01, value_coeff=0.2, sil_coeff=0.5,
        d_model=512, lstm_hidden=512, expert_threshold=0.7, expert_min_games=20,
        golden_capacity=2048, golden_max_uses=5, vtrace=dict(VTRACE),
    ),
    "dreamer": dict(
        batch=16, T=64, replay_cap=1_000_000, prefill=20_000, train_ratio=16, max_updates=None, seed=0, device="cpu", expert_frac=0.0, bc_lr=0.0,
        log_keys=["dyn", "rep", "recon", "rew", "con", "policy", "value", "repval", "actor_entropy", "ret_mean", "v_ev", "adv_std"],
        model={
            "deter": 512, "hidden": 512, "units": 512, "stoch": 16, "discrete": 16, "layers": 2, "head_layers": 1, "unimix": 0.01,
            "bins": 255, "bin_lim": 20.0, "min_std": 0.1, "max_std": 1.0, "log_sigma_lim": (-5.0, 2.0), "repval_detach": True,
            "free": 1.0, "horizon": 15, "lam": 0.95, "disc_horizon": 333, "ent": 3e-4, "act_unimix": 0.01,
            "lr": 1e-4, "agc": 0.3, "pmin": 1e-3, "eps": 1e-20, "b1": 0.9, "b2": 0.999, "warmup": 1000, "slow_frac": 0.02,
            "ret_decay": 0.99, "ret_lo": 0.05, "ret_hi": 0.95, "max_nonfinite": 1000,
            "scales": {"dyn": 0.5, "rep": 0.1, "recon": 1.0, "rew": 1.0, "con": 1.0, "priv": 1.0, "policy": 1.0, "value": 1.0, "repval": 0.3},
            "critic_priv": "none", "priv_stop_grad": False, "head_action": False, "priv_norm": "symlog", "fast": False, "graph": False, "graph_ac": False,
            "graph_strict": False, "amp": None, "actor_in": "latent", "gru_hidden": 128, "bc_into_wm": False, "bc_wm_scale": 1.0, "priv_aux": False,
            "priv_aux_scale": 5.0, "action_repeat": 1, "reward_ensemble": 0, "dyn_ensemble": 0, "pess_coef": 1.0, "dyn_pess_coef": 1.0, "trunc_pct": 0.0,
            "trunc_decay": 0.99, "ens_boot": 0.8, "ens_graph": False,
        },
    ),
    "dreamer_pretrain": {"wm_steps": 20000, "ac_steps": 5000, "ac_mode": "bc", "val_batches": 8, "bc_lr": 1e-3, "log_every": 100, "ckpt_every": 1000, "seed": 0},
    "eval": {"every": 50, "greedy": False, "games": 50, "bots": ["bot_easy", "bot_medium", "bot_hard"], "torch_threads": 1,
             "actor": {"num_cpus": 1, "num_gpus": 0, "memory": 2 * GIB}},
    "expert_gen": {
        "games": 80, "opponents": ["bot_easy"], "keep": "win", "max_steps": 3000, "workers": 0, "dataset": "expert",
        "ray_worker": {"num_cpus": 1, "num_gpus": 0, "memory": 2 * GIB},
        "teacher": {"deadzone": 0.01, "own_ball_dist": 0.03, "shot_dist": 0.3, "shot_x": 0.7, "shot_y": 0.2, "press_dist": 0.1, "pass_dist": 0.4, "slide_dist": 0.05, "slide_cooldown": 60, "sprint_dist": 0.25},
    },
    "fix_expert": {"input": "lake:expert@2", "dataset": "expert"},
    "eval_ckpt": {"ckpt": None, "bots": ["bot_easy", "bot_medium", "bot_hard"], "games": 30, "greedy": False, "workers": 12, "model": None},
    "expert_split": {"val_episodes": 6, "seed": 0},
    "expert_acc": {"ckpt": None, "dataset": "lake:expert", "model": None},
    "bc": {"epochs": 20, "batch_size": 512, "lr": 1e-3},
    "train_seconds": 24 * 3600,
    "log_every": 10,
    "checkpoint_every": 100,
    "ranking_every": 500,
    "resume": None,
}

CPU_TRY = {
    "agent": "dreamer", "preset": "CPU_TRY", "train_seconds": 1800, "min_free_cpus": 8,
    "paths": {"warmstart": None, "expert": None},
    "ray": {"worker": {"num_cpus": 1, "num_gpus": 0, "memory": 2 * GIB}, "env_vars": {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}},
    "learner": {"num_workers": 6, "rollout_len": 512, "batch_size": 6, "goal_traj_len": 64, "driver_threads": 2},
    "dreamer": {"device": "cpu", "replay_cap": 150_000, "prefill": 6000, "train_ratio": 16, "max_updates": None,
                "model": {"deter": 128, "hidden": 128, "units": 128}},
    "eval": {"every": 0}, "log_every": 5, "checkpoint_every": 25,
}

GFB = {"num_cpus": 1, "num_gpus": 0, "memory": 2 * GIB, "resources": {"gfootball": 1}}
GPU_COMMON = {
    "paths": {"warmstart": None, "expert": None},
    "env": {"rewards": "scoring,checkpoints"},
    "ray": {"address": os.environ.get("RAY_ADDRESS", "auto"), "worker": dict(GFB, resources=dict(GFB["resources"])), "env_vars": {"OMP_NUM_THREADS": "1"}},
    "eval": {"every": 50, "games": 30, "bots": ["bot_easy", "bot_medium", "bot_hard"], "actor": dict(GFB, resources=dict(GFB["resources"]))},
    "expert_gen": {"ray_worker": dict(GFB, resources=dict(GFB["resources"]))},
    "checkpoint_every": 50, "log_every": 10,
}
GPU_E0 = copy.deepcopy(GPU_COMMON)
GPU_E0.update({"agent": "impala", "preset": "GPU_E0", "learner": {"num_workers": 16}, "impala": {"device": "cuda"}})
GPU_D0 = copy.deepcopy(GPU_COMMON)
GPU_D0.update({"agent": "dreamer", "preset": "GPU_D0", "learner": {"num_workers": 12},
               "dreamer": {"device": "cuda", "train_ratio": 32, "replay_cap": 1_000_000, "prefill": 20_000, "model": {"units": 512, "deter": 512, "hidden": 512}}})
DGX_CPU = {"num_cpus": 1, "num_gpus": 0, "memory": 2 * GIB}
DGX_EXPERT = {"mode": "gen_expert", "preset": "DGX_EXPERT", "expert_gen": {"games": 320, "opponents": ["bot_easy", "bot_medium"], "workers": 16, "ray_worker": dict(DGX_CPU)}}
DGX_BC = {"mode": "bc", "preset": "DGX_BC", "paths": {"expert": "lake:expert"}, "impala": {"device": "cuda"}}
DGX_E1 = {"agent": "impala", "preset": "DGX_E1", "train_seconds": 2 * 3600, "paths": {"warmstart": "lake:bc", "expert": "lake:expert"},
          "env": {"rewards": "scoring"}, "ray": {"worker": dict(DGX_CPU)}, "learner": {"num_workers": 16},
          "impala": {"device": "cuda", "lr": 3.5e-4, "gamma": 0.997, "value_coeff": 0.5},
          "eval": {"every": 50, "games": 30, "actor": dict(DGX_CPU)}, "checkpoint_every": 50, "log_every": 10}
DGX_D1 = {"agent": "dreamer", "preset": "DGX_D1", "train_seconds": 24 * 3600, "env": {"rewards": "scoring,checkpoints"},
          "ray": {"worker": dict(DGX_CPU)}, "learner": {"num_workers": 20},
          "dreamer": {"device": "cuda", "train_ratio": 32, "replay_cap": 1_000_000, "prefill": 20_000, "model": {"units": 512, "deter": 512, "hidden": 512}},
          "eval": {"every": 50, "games": 30, "actor": dict(DGX_CPU)}, "checkpoint_every": 50, "log_every": 10}
DGX_D2 = copy.deepcopy(DGX_D1)
DGX_D2.update({"preset": "DGX_D2", "dreamer": {**DGX_D1["dreamer"], "model": {"units": 1024, "deter": 1024, "hidden": 1024, "stoch": 32, "discrete": 32}}})
FAST = {"amp": "bf16", "fast": True, "graph": True, "graph_ac": True, "graph_strict": False}
DGX_D3 = copy.deepcopy(DGX_D1)
DGX_D3.update({"preset": "DGX_D3", "dreamer": {**DGX_D1["dreamer"], "batch": 64, "model": {**DGX_D1["dreamer"]["model"], **FAST}}})
DGX_D4 = copy.deepcopy(DGX_D2)
DGX_D4.update({"preset": "DGX_D4", "dreamer": {**DGX_D2["dreamer"], "batch": 64, "model": {**DGX_D2["dreamer"]["model"], **FAST}}})
# D5 uses the dataset rewards when meta marks them verified (v3+), else recomputes from obs (+1 goal, -1 conceded)
DGX_D5 = copy.deepcopy(DGX_D3)
DGX_D5.update({"preset": "DGX_D5", "paths": {"warmstart": None, "expert": "lake:expert@4"},
               "dreamer": {**DGX_D3["dreamer"], "expert_frac": 0.25, "bc_lr": 1e-4, "log_keys": CONFIG["dreamer"]["log_keys"] + ["bc_loss", "bc_acc"]}})
DGX_EVAL = {"mode": "eval_ckpt", "preset": "DGX_EVAL", "ray": {"worker": dict(DGX_CPU)}, "eval": {"actor": dict(DGX_CPU)},
            "eval_ckpt": {"bots": ["bot_easy", "bot_medium", "bot_hard"], "games": 30, "greedy": False, "workers": 12}}
DGX_EXPACC = {"mode": "expert_acc", "preset": "DGX_EXPACC", "expert_acc": {"dataset": "lake:expert"}}
DGX_DP = copy.deepcopy(DGX_D3)
DGX_DP.update({"preset": "DGX_DP", "mode": "dreamer_pretrain", "paths": {"warmstart": None, "expert": "lake:expert@4"},
               "dreamer_pretrain": {"wm_steps": 20000, "ac_steps": 5000, "ac_mode": "bc+ac"}})
DGX_D6 = copy.deepcopy(DGX_D5)
DGX_D6.update({"preset": "DGX_D6", "env": {**DGX_D5["env"], "rewards": "scoring"}, "paths": {"warmstart": "lake:dreamer_pretrain", "expert": "lake:expert@4"}})
D3_CKPT = str(ROOT / "lake" / "runs" / "dreamer_DGX_D3_20261121_104734" / "checkpoints" / "ckpt_450.pt")
DGX_D7 = copy.deepcopy(DGX_D6)
DGX_D7.update({"preset": "DGX_D7", "paths": {"warmstart": "lake:dreamer_pretrain@dreamer_pretrain_DGX_DP_20261121_124538", "expert": "lake:expert@4"}})
DGX_D8 = copy.deepcopy(DGX_D3)
DGX_D8.update({"preset": "DGX_D8", "paths": {"warmstart": D3_CKPT, "expert": None}})
D8_CKPT = str(ROOT / "lake" / "runs" / "dreamer_DGX_D8_20261121_161407" / "checkpoints" / "ckpt_150.pt")
DGX_D9 = copy.deepcopy(DGX_D8)
DGX_D9.update({"preset": "DGX_D9", "paths": {"warmstart": D8_CKPT, "expert": None}, "learner": {**DGX_D8["learner"], "bot_floor": 0.5, "latest_snapshot_prob": 0.3}})
D8_CKPT2 = str(ROOT / "lake" / "runs" / "dreamer_DGX_D8_20261121_161407" / "checkpoints" / "ckpt_350.pt")
DGX_D10 = copy.deepcopy(DGX_D8)
DGX_D10.update({"preset": "DGX_D10", "paths": {"warmstart": D8_CKPT2, "expert": None}, "dreamer": {**DGX_D8["dreamer"], "train_ratio": 64}})
D8_CKPT3 = str(ROOT / "lake" / "runs" / "dreamer_DGX_D8_20261121_161407" / "checkpoints" / "ckpt_450.pt")
DGX_D11 = copy.deepcopy(DGX_D8)
DGX_D11.update({"preset": "DGX_D11", "paths": {"warmstart": D8_CKPT3, "expert": None}, "env": {**DGX_D8["env"], "rewards": "scoring"}})
DGX_D12 = copy.deepcopy(DGX_D5)
DGX_D12.update({"preset": "DGX_D12", "train_seconds": 22 * 3600, "env": {**DGX_D5["env"], "rewards": "scoring"}, "learner": {**DGX_D5["learner"], "num_workers": 9},
                "paths": {"warmstart": "lake:dreamer_pretrain@dreamer_pretrain_DP_GRU_20261124_104414", "expert": "lake:expert@4"}})
DGX_DP13 = copy.deepcopy(DGX_DP)
DGX_DP13.update({"preset": "DGX_DP13", "dreamer": {**DGX_DP["dreamer"], "model": {**DGX_D4["dreamer"]["model"]}}})
DGX_D13 = copy.deepcopy(DGX_D12)
DGX_D13.update({"preset": "DGX_D13", "train_seconds": 20 * 3600, "paths": {"warmstart": "lake:dreamer_pretrain", "expert": "lake:expert@4"},
                "dreamer": {**DGX_D12["dreamer"], "model": {**DGX_D4["dreamer"]["model"]}}})
D13_FINAL = str(ROOT / "lake" / "runs" / "dreamer_DGX_D13_20261129_084721" / "checkpoints" / "final.pt")
DGX_DP14 = copy.deepcopy(DGX_DP13)
DGX_DP14.update({"preset": "DGX_DP14", "dreamer": {**DGX_DP13["dreamer"], "seed": 1}, "dreamer_pretrain": {**DGX_DP13["dreamer_pretrain"], "seed": 1}, "expert_split": {"val_episodes": 6, "seed": 0}})
DGX_D14 = copy.deepcopy(DGX_D13)
DGX_D14.update({"preset": "DGX_D14", "dreamer": {**DGX_D13["dreamer"], "seed": 1}})
DGX_D15 = copy.deepcopy(DGX_D13)
DGX_D15.update({"preset": "DGX_D15", "train_seconds": 22 * 3600, "paths": {"warmstart": D13_FINAL, "expert": "lake:expert@4"}})
RUNS = {"CPU_TRY": CPU_TRY, "GPU_E0": GPU_E0, "GPU_D0": GPU_D0, "DGX_EXPERT": DGX_EXPERT, "DGX_BC": DGX_BC, "DGX_E1": DGX_E1, "DGX_D1": DGX_D1, "DGX_D2": DGX_D2,
        "DGX_D3": DGX_D3, "DGX_D4": DGX_D4, "DGX_D5": DGX_D5, "DGX_EVAL": DGX_EVAL, "DGX_EXPACC": DGX_EXPACC, "DGX_DP": DGX_DP, "DGX_D6": DGX_D6, "DGX_D7": DGX_D7, "DGX_D8": DGX_D8, "DGX_D9": DGX_D9, "DGX_D10": DGX_D10, "DGX_D11": DGX_D11, "DGX_D12": DGX_D12, "DGX_DP13": DGX_DP13, "DGX_D13": DGX_D13, "DGX_DP14": DGX_DP14, "DGX_D14": DGX_D14, "DGX_D15": DGX_D15}

def deep_merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = deep_merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base

def agent_spec(cfg: dict, resolve: bool = True, resumed: bool = False, pinned: dict = None) -> dict:
    kind, l = cfg["agent"], cfg["learner"]
    if cfg["env"]["features"] not in FeatureEngineer.VERSIONS:
        raise ValueError(f"env.features must be one of {sorted(FeatureEngineer.VERSIONS)}, got {cfg['env']['features']!r}")
    spec = {"agent": kind, "features": cfg["env"]["features"], **copy.deepcopy(cfg[kind]), **{k: l[k] for k in ("rollout_len", "batch_size", "goal_traj_len", "num_workers")}}
    warm = cfg["paths"]["warmstart"]
    if kind == "dreamer" and resolve and warm and is_ref(warm) and split_ref(warm)[0] != "dreamer_pretrain":
        raise ValueError(f"dreamer warmstart must be 'lake:dreamer_pretrain[@run_id]' or a checkpoint file (got {warm!r})")
    if kind == "dreamer" and resolve and (warm or cfg["paths"]["expert"]):
        src = GameLake(cfg["lake"]).sources(cfg, resumed, pinned)
        if cfg["paths"]["expert"] and not src["expert"]:
            raise FileNotFoundError(f"expert data {cfg['paths']['expert']} is not pinned in the resumed run")
        spec.update(sources=src, expert=src["expert"] and src["expert"]["path"], warmstart=src["warmstart"] and src["warmstart"]["path"])
    if kind == "impala" and resolve:
        src = GameLake(cfg["lake"]).sources(cfg, resumed, pinned)
        spec.update(sources=src, **{k: v["path"] if v else None for k, v in src.items()})
    return spec

class CheckpointSource:
    def __init__(self, store: GameLake, ref):
        if not ref:
            raise ValueError("checkpoint missing, set ckpt to a file path, 'lake:<run_id>' or 'lake:<run_id>@<file>'")
        self.ref, self.run_id = ref, None
        if is_ref(ref):
            self.run_id, file = split_ref(ref)
            if not (store.lake.run_dir(self.run_id) / "run_meta.json").is_file():
                raise FileNotFoundError(f"checkpoint {ref}: run {self.run_id} not found in {store.root}")
            self.path = store.lake.run_dir(self.run_id) / "checkpoints" / (file or "final.pt")
        else:
            self.path = Path(ref)
            if (self.path.parent.parent / "run_meta.json").is_file():
                self.run_id = self.path.parent.parent.name
        if not self.path.is_file():
            raise FileNotFoundError(f"checkpoint {ref}: {self.path} not found")
        self.state = torch.load(self.path, map_location="cpu", weights_only=False)
        self.kind = self.state.get("agent", "impala")
        meta_path = self.path.parent.parent / "run_meta.json"
        self.meta = json.loads(meta_path.read_text()) if self.run_id and meta_path.is_file() else {}

    def spec(self, cfg: dict, model: dict = None) -> dict:
        base = deep_merge(copy.deepcopy(CONFIG), {"lake": cfg["lake"], **copy.deepcopy(self.meta.get("config") or {}), "agent": self.kind})
        base["env"]["features"] = self.state.get("features", "v1")
        if model:
            base[self.kind] = deep_merge(base[self.kind], {"model": model} if self.kind == "dreamer" else model)
        return agent_spec(base, resolve=False)

    def agent(self, cfg: dict, model: dict = None):
        agent = make_agent(self.spec(cfg, model))
        weights = {k: v for k, v in self.state["model"].items() if self.kind != "dreamer" or k.split(".")[0] in DREAMER_POLICY_KEYS}
        agent.set_weights({k: v.cpu().numpy() for k, v in weights.items()})
        return agent

    def info(self) -> dict:
        return {"ref": self.ref, "path": str(self.path), "run_id": self.run_id, "agent": self.kind, "update": self.state.get("updates"), "total_steps": self.state.get("total_steps")}

def ray_init(cfg: dict):
    r = cfg["ray"]
    ray.init(address=r["address"], namespace=r["namespace"], ignore_reinit_error=True, logging_level="WARNING",
             runtime_env={"py_modules": [str(Path(deep_rl_architectures.__file__).resolve().parent)], "working_dir": str(HERE),
                          "excludes": ["__pycache__", "*.pt", "*.parquet", "lake"], "py_executable": sys.executable,
                          "env_vars": {"RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL": "minor", **r["env_vars"]}})

def free_cpu_error(cfg: dict, need: int = None):
    worker = cfg["ray"]["worker"]
    key = next(iter(worker.get("resources") or {}), "CPU")
    unit = worker["resources"][key] if key != "CPU" else worker["num_cpus"]
    evals = len(cfg["eval"]["bots"]) * cfg["eval"]["actor"].get("resources", {}).get(key, 1) if cfg["eval"]["every"] > 0 and key != "CPU" else 0
    need = need or max(cfg["min_free_cpus"], cfg["learner"]["num_workers"] * unit + evals)
    free = ray.available_resources().get(key, 0)
    return f"insufficient {key} on the shared Ray cluster: {free} available, {need} needed; not started" if free < need else None

class LeagueTrainer:
    def __init__(self, cfg: dict):
        l = cfg["learner"]
        self.cfg, self.num_workers, self.rollout_len, self.batch_size = cfg, l["num_workers"], l["rollout_len"], l["batch_size"]
        self.store = GameLake(cfg["lake"])
        run_id, ckpt, source = self.store.plan_resume(cfg)
        prior = self.store.meta(run_id) if run_id else {}
        self.spec = agent_spec(cfg, resumed=bool(ckpt), pinned=prior.get("sources"))
        self.agent = make_agent(self.spec, learner=True)
        league_file = None
        if ckpt:
            league_file = next((f for f in (Path(ckpt).parent.parent / "league.pkl", Path(ckpt).parent / "league.pkl") if f.exists()), None)
            self.store.check_league(league_file, cfg["agent"])
            self.resume_state = self.agent.load(ckpt)
        run_id = run_id or cfg.get("run_id") or self.store.new_run_id(cfg["agent"], cfg.get("preset") or "default")
        self.run = self.store.open(cfg, "train", run_id=run_id, resume_source=source)
        if not prior:
            src = self.spec.get("sources") or {}
            self.run.update_meta(sources=src, **({"expert_split": {"used": "all", "note": "online expert mixing, holdout not excluded"}} if src.get("expert") else {}))
        self.checkpoint_dir = self.run.run_dir
        self.current_rating = TS_ENV.create_rating(mu=25.0, sigma=8.333)
        self.league = PureLeague(
            checkpoint_dir=self.checkpoint_dir, spec=self.spec,
            **{k: l[k] for k in ("max_snapshots", "snapshot_on_rating_gain", "snapshot_on_champion_wins", "bot_floor", "latest_snapshot_prob", "min_skill_spacing", "min_policy_distance")}
        )
        self.agent.attach(self.league)
        if league_file:
            self.league.load(league_file)
            self.league.adopt_snapshots(self.checkpoint_dir)
        if self.agent.warmstarted:
            snap_path = self.checkpoint_dir / "snapshot_warmstart.pt"
            if not snap_path.exists():
                self.agent.save_snapshot(snap_path)
            if "warmstart" not in self.league.members:
                self.league.add_snapshot("warmstart", str(snap_path), self.agent.weights(), TS_ENV.create_rating(mu=25.0, sigma=8.0))
        self.total_steps = self.total_matches = self.updates = 0
        self.wall_offset = 0.0
        self._resume(ckpt)
        self.workers = [SelfPlayWorker.options(**cfg["ray"]["worker"]).remote(i, self.spec, self.rollout_len, l["goal_traj_len"]) for i in range(self.num_workers)]
        self.start = None
        self.ep_wins, self.ep_draws, self.ep_losses, self.returns, self.lengths, self.returns_vs_hard, self.goal_diffs = (deque(maxlen=100) for _ in range(7))
        self.pending, self.queue = {}, []
        self._weights_at = (None, None)
        self.evaluator = EvalRunner(cfg["eval"], self.spec, self.rollout_len, lambda rows: self.run.log("eval", rows))
        self.dispatcher = StickyDispatcher(self.league, ["random", "lazy", "bot_easy", "bot_medium", "bot_hard"])
        print(f"{cfg['agent']} + PFSP League | rewards={cfg['env']['rewards']} | {self.num_workers}W | batch {self.batch_size} x {self.rollout_len} | mu={self.current_rating.mu:.1f}")

    def _resume(self, path):
        if not path:
            return
        ck = self.resume_state
        self.wall_offset = ck.get('wall_s', 0.0)
        self.updates, self.total_steps, self.total_matches = ck['updates'], ck['total_steps'], ck['total_matches']
        self.current_rating = TS_ENV.create_rating(ck['rating_mu'], ck['rating_sigma'])
        print(f"Resumed from {path} at update {self.updates}")

    def _weights(self) -> dict:
        if self._weights_at[0] != self.updates:
            self._weights_at = (self.updates, self.agent.weights())
        return self._weights_at[1]

    def _dispatch(self, w, game_over: bool = True):
        opponent, env_config, opp_type, opp_weights = self.dispatcher.assign(self.workers.index(w), game_over, self.current_rating)
        self.pending[w.collect.remote(env_config, opp_type, opp_weights, self.cfg["env"]["rewards"])] = (w, opponent)

    def _update(self, batch: list) -> dict:
        return self.agent.update(batch)

    def _maybe_snapshot(self):
        weights = self._weights()
        if self.league.should_snapshot(self.current_rating, weights):
            name = f"snap_u{self.updates}_r{self.current_rating.mu:.0f}"
            path = self.checkpoint_dir / f"{name}.pt"
            self.agent.save_snapshot(path)
            self.league.add_snapshot(name, str(path), weights, self.current_rating)

    @staticmethod
    def _opp_col(tag: str, s: dict) -> str:
        if not s.get('games'):
            return f"{tag}:-(0)"
        return f"{tag}:{s['wr']*100:.0f}/{s['dr']*100:.0f}/{s['lr']*100:.0f}({s['games']})"

    def _log_progress(self, stats: dict):
        elapsed = time.time() - self.start
        sps = self.total_steps / elapsed
        mpm = self.total_matches / (elapsed / 60) if elapsed > 0 else 0
        n_eps = max(len(self.ep_wins), 1)
        win_rate, draw_rate, loss_rate = (sum(d) / n_eps * 100 for d in (self.ep_wins, self.ep_draws, self.ep_losses))
        ret = np.mean(list(self.returns)) if self.returns else 0
        gd = np.mean(list(self.goal_diffs)) if self.goal_diffs else 0.0
        ret_max = np.max(list(self.returns)) if self.returns else 0
        avg_vs_hard = np.mean(list(self.returns_vs_hard)) if len(self.returns_vs_hard) >= 10 else 0
        league_stats = self.league.get_stats()
        bot_stats = league_stats['bots']
        games_str = "/".join(f"{n.replace('bot_', '')[0]}{g}" for n, g in league_stats['games_by_opp'].items()) + f"/s{league_stats['snap_games']}"
        opp_str = " ".join(self._opp_col(tag, bot_stats.get(name, {})) for tag, name in (("E", "bot_easy"), ("M", "bot_medium"), ("H", "bot_hard")))
        champ = league_stats['champion'] or "none"
        self.run.log("metrics", {"update": self.updates, "frames": self.total_steps, "wall_s": self.wall_offset + elapsed, "matches": self.total_matches, "rating_mu": self.current_rating.mu, "rating_sigma": self.current_rating.sigma,
                                 "win_rate": win_rate, "draw_rate": draw_rate, "loss_rate": loss_rate, "return_mean": float(ret), "goal_diff": float(gd), **{k: float(v) for k, v in stats.items()}})
        self.run.flush()
        print(f"[{self.updates:4d}] {self.total_steps/1e6:.1f}M {sps/1e3:.0f}k/s {mpm:.0f}m/min {elapsed/60:.0f}m | W/D/L:{win_rate:.0f}/{draw_rate:.0f}/{loss_rate:.0f}% R:{ret:+.1f}({ret_max:+.0f}) GD:{gd:+.2f} | mu={self.current_rating.mu:.1f} sigma={self.current_rating.sigma:.2f} | {opp_str} N:{games_str} RvH:{avg_vs_hard:+.1f} | {self.agent.fmt(stats)} | {league_stats['num_snapshots']}snap champ:{champ}")

    def _ingest(self, ref):
        w, opponent_name = self.pending.pop(ref)
        rollout = ray.get(ref)
        self.queue.append(rollout)
        self.total_steps += rollout['obs'].shape[0]
        for ep in rollout['episodes']:
            self.total_matches += 1
            self.returns.append(ep['return'])
            self.lengths.append(ep['length'])
            self.goal_diffs.append(ep['goals_scored'] - ep['goals_conceded'])
            for d, hit in ((self.ep_wins, ep['won']), (self.ep_draws, ep['drawn'] and not ep['won']), (self.ep_losses, not ep['won'] and not ep['drawn'])):
                d.append(int(hit))
            if opponent_name == "bot_hard":
                self.returns_vs_hard.append(ep['return'])
            self.current_rating = self.league.report_game(opponent_name, self.current_rating, won=ep['won'], drawn=ep['drawn'])
            self.run.log("games", {"update": self.updates, "frames": self.total_steps, "worker": rollout.get('wid'), "player": self.run.run_id, "opponent": opponent_name,
                                   "goals_for": ep['goals_scored'], "goals_against": ep['goals_conceded'], "score": f"{ep['goals_scored']}:{ep['goals_conceded']}",
                                   "result": "win" if ep['won'] else "draw" if ep['drawn'] else "loss", "return": float(ep['return']), "length": ep['length']})
        opp_mu = self.league.members[opponent_name].rating.mu if opponent_name in self.league.members else 25.0
        self.agent.observe(rollout, opp_mu)
        w.set_weights.remote(self._weights())
        self._dispatch(w, rollout['game_over'])

    def train(self, max_time: int = 3600):
        c = self.cfg
        print(f"Training for {max_time}s...")
        self.start = time.time()
        ray.get([w.set_weights.remote(self._weights()) for w in self.workers])
        for w in self.workers:
            self._dispatch(w)
        while time.time() - self.start < max_time:
            while len(self.queue) < self.batch_size:
                done_refs, _ = ray.wait(list(self.pending.keys()), num_returns=1)
                for ref in done_refs:
                    self._ingest(ref)
            batch = self.queue[:self.batch_size]
            self.queue = self.queue[self.batch_size:]
            stats = self._update(batch)
            self.updates += 1
            self._maybe_snapshot()
            self.evaluator.poll()
            if self.evaluator.due(self.updates):
                self.evaluator.start(self.updates, self.total_steps, self._weights())
            if self.updates % c["log_every"] == 0:
                self._log_progress(stats)
            if self.updates % c["checkpoint_every"] == 0:
                self._save_checkpoint()
            if self.updates % c["ranking_every"] == 0:
                self.league.print_ranking()
        print("\nTime limit reached.")
        self._save_checkpoint("final")
        self.league.print_ranking()

    def _save_checkpoint(self, name: str = None):
        path = self.run.ckpt_path(name or self.updates)
        self.agent.save(path, {'updates': self.updates, 'total_steps': self.total_steps, 'total_matches': self.total_matches,
                               'wall_s': self.wall_offset + (time.time() - self.start if self.start is not None else 0.0), 'rating_mu': self.current_rating.mu, 'rating_sigma': self.current_rating.sigma})
        self.league.save()
        self.run.flush()
        print(f"  Saved {path}")

    def close(self):
        for ref in self.pending:
            try:
                ray.cancel(ref)
            except Exception:
                pass
        try:
            self.evaluator.close()
        except Exception as e:
            print(f"  evaluator close failed: {type(e).__name__}")
        try:
            self.run.close()
        except Exception as e:
            print(f"  run close failed: {type(e).__name__}: {e}")
        for w in self.workers:
            try:
                ray.get(w.close.remote(), timeout=2)
            except Exception:
                pass
            ray.kill(w)

def run(overrides: dict = None):
    base, overrides = copy.deepcopy(CONFIG), dict(overrides or {})
    if overrides.get("mode") == "dreamer_pretrain":
        overrides = {"agent": "dreamer", **overrides}
    if overrides.get("agent", base["agent"]) == "dreamer":
        base["paths"] = {"warmstart": None, "expert": None}
    cfg = deep_merge(base, overrides)
    torch.set_num_threads(cfg["learner"]["driver_threads"])
    store = GameLake(cfg["lake"])
    if cfg["mode"] == "bc":
        data = store.resolve_dataset(cfg["paths"]["expert"])
        if data is None:
            raise ValueError("bc mode needs paths.expert (e.g. 'lake:expert')")
        split = ExpertSplit(**cfg["expert_split"])
        info = split.info(read_table(data["path"])["episode_id"].to_pylist())
        with store.open({**cfg, "agent": "impala"}, "bc", streams=("metrics",)) as run:
            run.update_meta(dataset={k: data.get(k) for k in ("ref", "name", "version", "path")}, expert_split=info)
            BCWarmstart(agent_spec({**cfg, "agent": "impala"}, resolve=False), data["path"], run.ckpt_path("final"), log=lambda row: run.log("metrics", row), split=split, **cfg["bc"]).run()
            run.flush()
        return
    if cfg["mode"] == "fix_expert":
        fx = cfg["fix_expert"]
        src = store.resolve_dataset(fx["input"])
        table, info = ExpertFixer.fix(read_table(src["path"]))
        goals = info["goals"].values()
        stats = {"episodes": len(info["goals"]), "rows": table.num_rows, "goals_for": sum(g[0] for g in goals), "goals_against": sum(g[1] for g in goals),
                 "num_changed": len(info["changed"]), "num_reward_disagreed": len(info["disagree"])}
        out = store.write_dataset(fx["dataset"], table, {
            "source": f"fix_expert from {src['ref']} (v{src.get('version')})", "source_ref": src["ref"], "source_version": src.get("version"), "source_sha256": ExpertFixer.sha256(src["path"]),
            "rewards_verified": True, "reward_convention": "row t holds the reward of the action at row t; kickoff obs on row t+1",
            "method": "goal = kickoff-centre ball transition (obs[88:90] near 0, not half-time, 30-step dedupe); +1 if ball in goal mouth (|y|<0.1) with x>0.95 in prior 10 rows else -1 if x<-0.95; reward on the last row before the kickoff; score = cumulative goals for minus against through that row",
            "goals_per_episode": info["goals"], "episodes_reward_disagreed": info["disagree"], "episodes_changed": info["changed"], **stats})
        print(json.dumps({**stats, "dataset": {k: out[k] for k in ("name", "version")}}))
        return stats
    if cfg["mode"] == "expert_acc":
        c = cfg["expert_acc"]
        source = CheckpointSource(store, c["ckpt"])
        data = store.resolve_dataset(c["dataset"])
        if data is None:
            raise ValueError("expert_acc needs expert_acc.dataset (e.g. 'lake:expert')")
        split = ExpertSplit(**cfg["expert_split"])
        info = split.info(read_table(data["path"])["episode_id"].to_pylist())
        with store.open({**cfg, "agent": source.kind}, "expert_acc", streams=("metrics",)) as run:
            run.update_meta(source=source.info(), dataset={k: data.get(k) for k in ("ref", "name", "version", "path")}, expert_split=info)
            row = ExpertAccuracy(source.agent(cfg, c["model"]), data["path"], split).run()
            run.log("metrics", {"update": source.state.get("updates"), **row})
            run.flush()
        print(f"expert_acc {source.ref} {row['agent']} top1={row['top1']:.1f}% ce={row['ce']:.4f} n={row['n']} episodes={row['episodes']}")
        return row
    if cfg["mode"] == "eval_ckpt":
        c = cfg["eval_ckpt"]
        source = CheckpointSource(store, c["ckpt"])
        agent = source.agent(cfg, c["model"])
        spec = source.spec(cfg, c["model"])
        ray_init(cfg)
        error = free_cpu_error(cfg, c["workers"])
        if error:
            ray.shutdown()
            raise SystemExit(error)
        start = time.time()
        try:
            results = CheckpointEvaluator(spec, c, cfg["eval"]["actor"], cfg["learner"]["rollout_len"], cfg["eval"]["torch_threads"]).run(agent.weights())
        finally:
            ray.shutdown()
        wall = round(time.time() - start, 1)
        with store.open({**cfg, "agent": source.kind}, "eval", streams=("eval",)) as run:
            run.update_meta(source=source.info())
            run.log("eval", [{"update": source.state.get("updates"), "steps": source.state.get("total_steps"), "wall_s": wall, "bot": bot, **r} for bot, r in results.items()])
            run.flush()
        for bot, r in results.items():
            print(f"eval {source.ref} {bot} n={r['n']} {r['win']}/{r['draw']}/{r['loss']} wr={r['win_rate']*100:.0f}% [{r['ci_lo']*100:.0f},{r['ci_hi']*100:.0f}] gd={r['goal_diff']:+.2f}")
        return results
    if cfg["mode"] == "dreamer_pretrain":
        pre = cfg["dreamer_pretrain"]
        if cfg["paths"]["expert"] is None:
            raise ValueError("dreamer_pretrain mode needs paths.expert (e.g. 'lake:expert@4')")
        cfg["dreamer"].update(bc_lr=pre["bc_lr"], expert_frac=0.0)
        cfg["learner"]["num_workers"], cfg["dreamer"]["replay_cap"] = 1, 1
        spec = agent_spec(cfg)
        agent, split = make_agent(spec, learner=True), ExpertSplit(**cfg["expert_split"])
        info = split.info(agent.expert.all_ids)
        with store.open(cfg, "dreamer_pretrain", streams=("metrics",)) as run:
            run.update_meta(dataset=spec["sources"]["expert"], expert_split=info)
            DreamerPretrain(agent, pre, run.ckpt_path("final"), split, {"dataset": spec["sources"]["expert"], "expert_split": info}, log=lambda row: run.log("metrics", row)).run()
            run.flush()
        return
    if cfg["mode"] == "gen_expert":
        gen = cfg["expert_gen"]
        if gen["workers"] > 0:
            ray_init(cfg)
            error = free_cpu_error(cfg, gen["workers"] + 1)
            if error:
                ray.shutdown()
                raise SystemExit(error)
        table, report = generate_expert(gen)
        out = store.write_dataset(gen["dataset"], table, {"source": "gen_expert", "teacher": gen["teacher"], "opponents": gen["opponents"], "games": gen["games"], "keep": gen["keep"], "max_steps": gen["max_steps"], "report": report})
        print(json.dumps({**report, "dataset": {k: out[k] for k in ("name", "version")}}))
        return report
    ray_init(cfg)
    error = free_cpu_error(cfg)
    if error:
        ray.shutdown()
        raise SystemExit(error)
    trainer = LeagueTrainer(cfg)
    try:
        trainer.train(max_time=cfg["train_seconds"])
    except KeyboardInterrupt:
        print("\nStopped!")
    finally:
        trainer.close()

if __name__ == "__main__":
    over = copy.deepcopy(RUNS[os.environ["GF_RUN"]]) if os.environ.get("GF_RUN") else {}
    if os.environ.get("GF_TRAIN_SECONDS"):
        over["train_seconds"] = int(os.environ["GF_TRAIN_SECONDS"])
    run(deep_merge(over, json.loads(sys.argv[1])) if len(sys.argv) > 1 else over)
