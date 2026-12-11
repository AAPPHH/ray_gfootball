import copy
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
import numpy as np
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main"))
import agents as ag
import football_env as fe
import train as tr
from football_env import ExpertGenerator, GameLake

MODEL = {"deter": 16, "hidden": 16, "units": 16, "stoch": 4, "discrete": 4, "horizon": 3, "bins": 31, "warmup": 1, "lr": 1e-3, "amp": None, "fast": False, "graph": False, "graph_ac": False}
TINY = {"paths": {"expert": "lake:expert"}, "learner": {"num_workers": 1}, "dreamer": {"batch": 8, "T": 8, "prefill": 0, "train_ratio": 1, "device": "cpu", "model": MODEL},
        "dreamer_pretrain": {"wm_steps": 400, "ac_steps": 300, "ac_mode": "bc", "val_batches": 4, "bc_lr": 3e-3, "log_every": 20}, "expert_split": {"val_episodes": 3, "seed": 0}}
EPISODES = (40,) * 16


def synthetic_table():
    rng = np.random.default_rng(0)
    protos = rng.random((3, fe.OBS_DIM)).astype(np.float32)
    rows = {k: [] for k in ExpertGenerator.COLUMNS}
    for ep, n in enumerate(EPISODES):
        for i in range(n):
            act = int(rng.integers(3))
            obs = (protos[act] + 0.05 * rng.standard_normal(fe.OBS_DIM)).astype(np.float32)
            for k, v in zip(ExpertGenerator.COLUMNS, (obs.tobytes(), act, float(i == n - 1), int(np.argmax(obs[97:108])), ep, i, 1)):
                rows[k].append(v)
    return ExpertGenerator.table([{"rows": list(zip(*[rows[k] for k in ExpertGenerator.COLUMNS[:6]])), "goals_for": 1}])


def base_cfg(lake, over=None):
    root = {**tr.CONFIG, "paths": {"warmstart": None, "expert": None}}
    cfg = tr.deep_merge(copy.deepcopy(root), copy.deepcopy(tr.RUNS["DGX_DP"]))
    return tr.deep_merge(tr.deep_merge(cfg, {**copy.deepcopy(TINY), "lake": lake}), over or {})


class DreamerPretrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.lake = tempfile.mkdtemp()
        GameLake(cls.lake).write_dataset("expert", synthetic_table(), {"source": "test"})
        tr.run(tr.deep_merge(copy.deepcopy(tr.RUNS["DGX_DP"]), {**copy.deepcopy(TINY), "lake": cls.lake}))
        cls.store = GameLake(cls.lake)
        cls.rid = cls.store.metas()[-1]["run_id"]

    def test_run_writes_final_meta_and_metrics(self):
        meta = self.store.meta(self.rid)
        self.assertEqual((meta["kind"], meta["agent"]), ("dreamer_pretrain", "dreamer"))
        self.assertEqual((meta["dataset"]["ref"], meta["dataset"]["name"], meta["dataset"]["version"]), ("lake:expert", "expert", 1))
        final = self.store.lake.run_dir(self.rid) / "checkpoints" / "final.pt"
        self.assertTrue(final.is_file())
        ck = torch.load(final, map_location="cpu", weights_only=False)
        self.assertEqual(ck["agent"], "dreamer")
        self.assertIn("optimizer", ck)
        rows = self.rows()
        self.assertEqual(rows[0]["phase"], "init")
        self.assertEqual([r["phase"] for r in rows].count("wm"), TINY["dreamer_pretrain"]["wm_steps"] // TINY["dreamer_pretrain"]["log_every"])
        for k in ("dyn", "rep", "recon", "rew", "con"):
            self.assertTrue(np.isfinite(rows[1][f"train_{k}"]) and np.isfinite(rows[0][f"val_{k}"]))
        self.assertIn("val_bc_acc", rows[-1])

    def rows(self):
        return self.store.lake.read(self.rid, "metrics").to_dict("records")

    def test_val_accuracy_above_chance(self):
        rows = self.rows()
        self.assertGreater(rows[-1]["val_bc_acc"], 0.5)
        self.assertGreater(rows[-1]["val_bc_acc"], rows[0]["val_bc_acc"])

    def test_expert_replay_pointer_and_holdout(self):
        spec = tr.agent_spec(self.cfg_dp())
        a = ag.make_agent(spec, learner=True)
        tr_set, va = a.expert.holdout(fe.ExpertSplit(3, 0))
        self.assertEqual((tr_set.episodes, va.episodes), (13, 3))
        b = va.sample(4, 8, np.random.default_rng(0))
        self.assertTrue((b["obs"].reshape(-1, a.O) != 0).any(-1).all())

    def cfg_dp(self, **over):
        cfg = base_cfg(self.lake, over)
        cfg["dreamer"].update(bc_lr=3e-3, replay_cap=1)
        return cfg

    def test_bc_plus_ac_runs_and_inits_value(self):
        cfg = self.cfg_dp()
        a = ag.make_agent(tr.agent_spec(cfg), learner=True)
        pre = {**cfg["dreamer_pretrain"], "wm_steps": 3, "ac_steps": 3, "ac_mode": "bc+ac", "log_every": 3}
        with tempfile.TemporaryDirectory() as d:
            out = ag.DreamerPretrain(a, pre, Path(d) / "f.pt", fe.ExpertSplit(3, 0)).run()
            self.assertTrue(np.isfinite(out["val_bc_loss"]))
            self.assertTrue((Path(d) / "f.pt").is_file())

    def test_warmstart_resolution_and_strict_load(self):
        cfg = self.cfg_dp()
        for ref, expect in (("lake:dreamer_pretrain", self.rid), (f"lake:dreamer_pretrain@{self.rid}", self.rid)):
            cfg["paths"]["warmstart"] = ref
            spec = tr.agent_spec(cfg)
            self.assertTrue(spec["warmstart"].endswith(f"{expect}/checkpoints/final.pt"))
        cfg["paths"]["warmstart"] = "lake:dreamer_pretrain@nope"
        with self.assertRaises(FileNotFoundError):
            tr.agent_spec(cfg)
        cfg["paths"]["warmstart"] = "lake:bc"
        with self.assertRaises(ValueError):
            tr.agent_spec(cfg)
        cfg["paths"]["warmstart"] = "lake:dreamer_pretrain"
        spec = tr.agent_spec(cfg)
        w = ag.make_agent(spec, learner=True)
        ref = torch.load(spec["warmstart"], map_location="cpu", weights_only=False)["model"]
        for k, v in w.model.state_dict().items():
            self.assertTrue(torch.equal(v, ref[k]))
        self.assertFalse(w.opt.state_dict()["state"])
        bad = copy.deepcopy(cfg)
        bad["dreamer"]["model"]["deter"] = 32
        bad["dreamer"]["model"]["hidden"] = 32
        with self.assertRaisesRegex(ValueError, "does not match"):
            ag.make_agent(tr.agent_spec(bad), learner=True)

    def test_defaults_unchanged(self):
        self.assertEqual(tr.CONFIG["paths"], {"warmstart": "lake:bc", "expert": "lake:expert"})
        self.assertEqual(tr.CONFIG["mode"], "train")
        d6, d5, d3 = (tr.RUNS[k] for k in ("DGX_D6", "DGX_D5", "DGX_D3"))
        self.assertEqual(d6["paths"], {"warmstart": "lake:dreamer_pretrain", "expert": "lake:expert@4"})
        self.assertEqual(tr.RUNS["DGX_DP"]["paths"]["expert"], "lake:expert@4")
        self.assertEqual({k: v for k, v in d6.items() if k not in ("paths", "preset", "env")}, {k: v for k, v in d5.items() if k not in ("paths", "preset", "env")})
        self.assertEqual(d5["paths"], {"warmstart": None, "expert": "lake:expert@4"})
        self.assertEqual((d6["env"]["rewards"], d5["env"]["rewards"]), ("scoring", "scoring,checkpoints"))
        self.assertNotIn("mode", d3)
        dp = tr.RUNS["DGX_DP"]
        self.assertEqual((dp["mode"], dp["dreamer"]["model"], tr.CONFIG["expert_split"]), ("dreamer_pretrain", d3["dreamer"]["model"], {"val_episodes": 6, "seed": 0}))

    def test_cpu_smoke_from_dgx_dp(self):
        lake = tempfile.mkdtemp()
        GameLake(lake).write_dataset("expert", synthetic_table(), {"source": "test"})
        over = {**copy.deepcopy(TINY), "lake": lake, "dreamer_pretrain": {**TINY["dreamer_pretrain"], "wm_steps": 20, "ac_steps": 10, "ac_mode": "bc+ac", "log_every": 10, "ckpt_every": 10}}
        tr.run(tr.deep_merge(copy.deepcopy(tr.RUNS["DGX_DP"]), over))
        store = GameLake(lake)
        rid = store.metas()[-1]["run_id"]
        df = store.lake.read(rid, "metrics")
        self.assertEqual(df["phase"].tolist(), ["init", "wm", "wm", "ac"])
        self.assertTrue(np.isfinite(df.iloc[1:].filter(regex="^val_|^train_(dyn|rep|recon|rew|con)").to_numpy()).all())
        self.assertTrue((store.lake.run_dir(rid) / "checkpoints" / "final.pt").is_file())
        self.assertEqual(sorted(p.name for p in (store.lake.run_dir(rid) / "checkpoints").glob("ckpt_*.pt")), ["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"])

    def test_missing_expert_fails_before_run_dir(self):
        lake = tempfile.mkdtemp()
        with self.assertRaisesRegex(ValueError, "paths.expert"):
            tr.run({"mode": "dreamer_pretrain", "lake": lake, "dreamer": {"device": "cpu"}})
        self.assertEqual(GameLake(lake).metas(), [])

    def test_bad_ac_mode(self):
        cfg = self.cfg_dp()
        a = ag.make_agent(tr.agent_spec(cfg), learner=True)
        with self.assertRaises(ValueError):
            ag.DreamerPretrain(a, {**cfg["dreamer_pretrain"], "ac_mode": "x"}, "f.pt", fe.ExpertSplit(3, 0))


if __name__ == "__main__":
    unittest.main()
