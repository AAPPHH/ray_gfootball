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

TINY = {"learner": {"num_workers": 1, "rollout_len": 40, "batch_size": 1, "goal_traj_len": 8},
        "dreamer": {"batch": 4, "T": 8, "replay_cap": 2000, "prefill": 0, "train_ratio": 1, "max_updates": 2, "device": "cpu",
                    "model": {"deter": 16, "hidden": 16, "units": 16, "stoch": 4, "discrete": 4, "horizon": 3, "bins": 31, "warmup": 1, "amp": None, "fast": False, "graph": False, "graph_ac": False}}}
EPISODES = (30, 20, 5)


def synthetic_table():
    rng = np.random.default_rng(0)
    rows = {k: [] for k in ExpertGenerator.COLUMNS}
    for ep, n in enumerate(EPISODES):
        for i in range(n):
            obs = rng.random(fe.OBS_DIM).astype(np.float32)
            if ep == 0 and 5 <= i <= 14:
                obs[88:90] = [0.97, 0.0]
            if ep == 0 and i == 15:
                obs[88:90] = 0.0
            if ep == 1 and 2 <= i <= 11:
                obs[88:90] = [-0.97, 0.0]
            if ep == 1 and i == 12:
                obs[88:90] = 0.0
            for k, v in zip(ExpertGenerator.COLUMNS, (obs.tobytes(), int(rng.integers(fe.NUM_ACTIONS)), float(i == n - 1), int(np.argmax(obs[97:108])), ep, i, 1)):
                rows[k].append(v)
    return ExpertGenerator.table([{"rows": list(zip(*[rows[k] for k in ExpertGenerator.COLUMNS[:6]])), "goals_for": 1}])


def make_cfg(lake, **dreamer):
    cfg = tr.deep_merge(copy.deepcopy(tr.CONFIG), {**copy.deepcopy(TINY), "agent": "dreamer", "lake": lake, "paths": {"warmstart": None, "expert": None}})
    cfg["dreamer"].update(dreamer)
    return cfg


class DreamerExpert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lake = tempfile.mkdtemp()
        GameLake(cls.lake).write_dataset("expert", synthetic_table(), {"source": "test"})

    def agent(self, expert=True, **dreamer):
        cfg = make_cfg(self.lake, **dreamer)
        if expert:
            cfg["paths"]["expert"] = "lake:expert"
        return ag.make_agent(tr.agent_spec(cfg), learner=True)

    def fill(self, agent, n=40):
        for i in range(n):
            agent.replay.add(0, {"obs": np.random.randn(agent.O).astype(np.float32), "priv": np.zeros(1), "act": np.eye(agent.A)[i % agent.A], "rew": 0.0, "first": float(i == 0), "term": 0.0})

    def test_expert_replay_layout(self):
        a = self.agent(expert_frac=0.25)
        e = a.expert
        self.assertEqual((e.episodes, e.steps), (2, 50))
        self.assertEqual(e.n.tolist(), [31, 21])
        d = e.data
        self.assertEqual(d["obs"].shape[-1], fe.OBS_DIM + fe.FEATURE_DIM)
        self.assertTrue(np.allclose(d["act"][0, :30].sum(-1), 1.0) and d["act"][0, 30].sum() == 0)
        self.assertEqual((d["first"][0, 0, 0], d["first"][0, 1, 0], d["term"][0, 30, 0], d["term"][0, 29, 0]), (1.0, 0.0, 1.0, 0.0))
        self.assertEqual(np.flatnonzero(d["rew"][0, :, 0]).tolist(), [15])
        self.assertEqual(d["rew"][0, 15, 0], 1.0)
        self.assertEqual(np.flatnonzero(d["rew"][1, :, 0]).tolist(), [12])
        self.assertEqual(d["rew"][1, 12, 0], -1.0)
        self.assertEqual(e.ptr.tolist(), [31 % e.cap, 21 % e.cap])
        self.assertTrue(np.allclose(d["obs"][0, 30], d["obs"][0, 29]))
        raw = np.frombuffer(synthetic_table().column("obs")[0].as_py(), dtype=np.float32)
        self.assertTrue(np.allclose(d["obs"][0, 0, :fe.OBS_DIM], raw))
        self.assertTrue(np.allclose(d["obs"][0, 0, fe.OBS_DIM:], fe.FeatureEngineer.extract(raw, int(np.argmax(raw[97:108])))))

    def test_batch_mix_keeps_shape_and_fraction(self):
        a = self.agent(expert_frac=0.25)
        self.fill(a)
        b = a.sample()
        self.assertEqual(b["obs"].shape, (4, 8, fe.OBS_DIM + fe.FEATURE_DIM))
        self.assertEqual(a.n_expert, 1)
        self.assertEqual(b["act"].shape, (4, 8, fe.NUM_ACTIONS))
        env_only = self.agent(expert=False)
        self.assertFalse(env_only.mix)
        self.fill(env_only)
        self.assertEqual(env_only.sample()["obs"].shape, b["obs"].shape)
        a2 = self.agent(expert_frac=0.5)
        self.fill(a2)
        pool = np.concatenate([a2.expert.data["obs"][i, :a2.expert.n[i]] for i in range(2)])
        for _ in range(5):
            tail = a2.sample()["obs"][-2:, 0]
            self.assertTrue(all((np.abs(pool - t).max(1) < 1e-6).any() for t in tail))
        self.assertEqual(a2.n_expert, 2)

    def test_short_episode_never_samples_padding(self):
        e = self.agent(expert_frac=0.25).expert
        for _ in range(20):
            b = e.sample(32, 8, np.random.default_rng(_))
            self.assertTrue((np.abs(b["obs"]).sum(-1) > 0).all())

    def test_updates_with_mix_and_bc_are_finite(self):
        a = self.agent(expert_frac=0.25, bc_lr=1e-3)
        self.fill(a)
        a.credit = 4 * 8 * 3
        before = [p.detach().clone() for p in a.model.actor.parameters()]
        a.update([{"act": [0]}])
        self.assertTrue(np.isfinite(a.last["bc_loss"]) and 0.0 <= a.last["bc_acc"] <= 1.0)
        self.assertTrue(any(not torch.equal(x, p) for x, p in zip(before, a.model.actor.parameters())))
        self.assertTrue(np.isfinite(a.last["policy"]))

    def test_bc_only_uses_separate_expert_rows(self):
        a = self.agent(bc_lr=1e-3)
        self.fill(a)
        self.assertFalse(a.mix)
        a.credit = 4 * 8
        a.update([{"act": [0]}])
        self.assertTrue(np.isfinite(a.last["bc_loss"]))

    def test_bc_reduces_loss_on_expert(self):
        a = self.agent(bc_lr=3e-3)
        batch = {k: torch.as_tensor(v) for k, v in a.expert.sample(4, 8, a.rng).items()}
        a.n_expert = 4
        first = a.bc_step(batch)["bc_loss"]
        for _ in range(30):
            last = a.bc_step(batch)["bc_loss"]
        self.assertLess(last, first)

    def test_fail_fast(self):
        cfg = make_cfg(self.lake, expert_frac=0.25)
        cfg["paths"]["expert"] = "lake:missing"
        with self.assertRaises(FileNotFoundError):
            tr.agent_spec(cfg)
        cfg["paths"]["expert"] = "/nonexistent/expert.parquet"
        with self.assertRaises(FileNotFoundError):
            tr.agent_spec(cfg)
        cfg = make_cfg(self.lake, expert_frac=0.25)
        with self.assertRaisesRegex(ValueError, "need paths.expert"):
            ag.make_agent(tr.agent_spec(cfg), learner=True)
        cfg["paths"]["warmstart"] = "lake:bc"
        with self.assertRaisesRegex(ValueError, "dreamer_pretrain"):
            tr.agent_spec(cfg)
        cfg = make_cfg(self.lake)
        cfg["paths"]["expert"] = "lake:expert"
        with self.assertRaisesRegex(ValueError, "both 0"):
            ag.make_agent(tr.agent_spec(cfg), learner=True)
        with self.assertRaisesRegex(ValueError, "expert_frac"):
            self.agent(expert_frac=1.0)

    def test_default_update_path_is_unchanged(self):
        torch.manual_seed(0)
        a = self.agent(expert=False)
        torch.manual_seed(0)
        b = self.agent(expert=False)
        self.assertIsNone(a.expert)
        self.assertEqual((a.n_expert, a.mix, a.bc_opt), (0, False, None))
        self.fill(a)
        for k in a.replay.data:
            b.replay.data[k][:] = a.replay.data[k]
        b.replay.n[:], b.replay.ptr[:] = a.replay.n, a.replay.ptr
        a.credit = 4 * 8
        torch.manual_seed(1)
        a.update([{"act": [0]}])
        torch.manual_seed(1)
        batch = {k: torch.as_tensor(v) for k, v in b.replay.sample(4, 8, b.rng).items()}
        b.model.update(batch)
        self.assertNotIn("bc_loss", a.last)
        for x, y in zip(a.model.parameters(), b.model.parameters()):
            self.assertTrue(torch.allclose(x, y, atol=1e-6))

    def test_dgx_d5_preset(self):
        cfg = tr.deep_merge(copy.deepcopy({**tr.CONFIG, "paths": {"warmstart": None, "expert": None}}), copy.deepcopy(tr.RUNS["DGX_D5"]))
        d3 = tr.deep_merge(copy.deepcopy({**tr.CONFIG, "paths": {"warmstart": None, "expert": None}}), copy.deepcopy(tr.RUNS["DGX_D3"]))
        self.assertEqual((cfg["paths"]["expert"], cfg["dreamer"]["expert_frac"], cfg["env"]["rewards"]), ("lake:expert@4", 0.25, "scoring,checkpoints"))
        self.assertEqual((d3["dreamer"]["expert_frac"], d3["dreamer"]["bc_lr"], d3["paths"]["expert"]), (0.0, 0.0, None))
        self.assertEqual(cfg["dreamer"]["model"], d3["dreamer"]["model"])
        self.assertEqual(cfg["dreamer"]["batch"], 64)

    def test_cpu_smoke_from_dgx_d5(self):
        cfg = tr.deep_merge(copy.deepcopy({**tr.CONFIG, "paths": {"warmstart": None, "expert": None}}), copy.deepcopy(tr.RUNS["DGX_D5"]))
        cfg = tr.deep_merge(cfg, {**copy.deepcopy(TINY), "lake": self.lake, "dreamer": {"device": "cpu", "T": 8, "batch": 8, "prefill": 0, "train_ratio": 1, "max_updates": 3}})
        cfg = tr.deep_merge(cfg, {"paths": {"expert": "lake:expert"}})
        a = ag.make_agent(tr.agent_spec(cfg), learner=True)
        self.assertEqual(a.n_expert, 2)
        self.fill(a, 60)
        a.credit = 8 * 8 * 3
        stats = a.update([{"act": [0] * 60}])
        self.assertEqual(stats["model_updates"], 3.0)
        self.assertTrue(all(np.isfinite(v) for v in stats.values()))


if __name__ == "__main__":
    unittest.main()
