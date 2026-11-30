import copy
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
import numpy as np
import pyarrow as pa
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main"))
import agents as ag
import football_env as fe
import train as tr
from football_env import ExpertGenerator, ExpertSplit, GameLake
from test_dreamer_pretrain import TINY, base_cfg

LENS = [40, 25, 40, 33, 40, 40, 40, 40, 40, 40]
SPLIT = {"val_episodes": 3, "seed": 5}


def v4_table():
    rng = np.random.default_rng(1)
    rows = {k: [] for k in ExpertGenerator.COLUMNS}
    for ep, n in enumerate(LENS):
        for i in range(n):
            obs = rng.random(fe.OBS_DIM).astype(np.float32)
            rew = 1 if (ep == 0 and i == 10) else -1 if (ep == 2 and i == 20) else 0
            for k, v in zip(ExpertGenerator.COLUMNS, (obs.tobytes(), int(rng.integers(3)), rew, int(np.argmax(obs[97:108])), ep, i, 0)):
                rows[k].append(v)
    types = {"obs": pa.binary(), "action": pa.int64(), "reward": pa.int64(), "active": pa.int64(), "episode_id": pa.int64(), "step": pa.int64(), "score": pa.int64()}
    return pa.table({k: pa.array(v, type=types[k]) for k, v in rows.items()})


class Helper(unittest.TestCase):
    def test_deterministic_disjoint_order_independent(self):
        ids = list(range(10, 30))
        a, b = ExpertSplit(6, 0), ExpertSplit(6, 0)
        tr1, ho1 = a.ids(ids)
        tr2, ho2 = b.ids(ids[::-1] + ids)
        self.assertEqual((tr1, ho1), (tr2, ho2))
        self.assertEqual((len(ho1), len(tr1)), (6, 14))
        self.assertFalse(set(tr1) & set(ho1))
        self.assertEqual(sorted(tr1 + ho1), ids)
        self.assertNotEqual(ho1, ExpertSplit(6, 1).ids(ids)[1])

    def test_table_split_and_bounds(self):
        t = v4_table()
        train, hold = ExpertSplit(**SPLIT).table(t)
        self.assertEqual(len(set(hold["episode_id"].to_pylist())), 3)
        self.assertEqual(train.num_rows + hold.num_rows, t.num_rows)
        with self.assertRaises(ValueError):
            ExpertSplit(10, 0).ids(range(10))


class Shared(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.lake = tempfile.mkdtemp()
        cls.store = GameLake(cls.lake)
        cls.store.write_dataset("expert", v4_table(), {"source": "test", "rewards_verified": True})
        over = {**copy.deepcopy(TINY), "lake": cls.lake, "expert_split": SPLIT}
        over["dreamer_pretrain"].update(wm_steps=20, ac_steps=10, ac_mode="bc+ac", log_every=10)
        tr.run(tr.deep_merge(copy.deepcopy(tr.RUNS["DGX_DP"]), over))
        cls.rid = cls.store.metas()[-1]["run_id"]
        tr.run({"mode": "expert_acc", "lake": cls.lake, "preset": "T", "expert_acc": {"ckpt": f"lake:{cls.rid}"}, "expert_split": SPLIT, **{k: over[k] for k in ("dreamer", "learner")}})
        tr.run({"mode": "bc", "lake": cls.lake, "preset": "T", "paths": {"expert": "lake:expert", "warmstart": None}, "bc": {"epochs": 1, "batch_size": 16}, "expert_split": SPLIT,
                "impala": {"device": "cpu"}})

    def meta(self, kind):
        return [m for m in self.store.metas() if m["kind"] == kind][-1]

    def test_same_holdout_recorded_everywhere(self):
        expect = ExpertSplit(**SPLIT).ids(range(len(LENS)))[1]
        for kind in ("dreamer_pretrain", "expert_acc", "bc"):
            m = self.meta(kind)["expert_split"]
            self.assertEqual((m["holdout_ids"], m["seed"], m["val_episodes"]), (expect, 5, 3))
        ck = torch.load(self.store.lake.run_dir(self.rid) / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
        self.assertEqual(ck["pretrain"]["expert_split"]["holdout_ids"], expect)

    def test_pretrain_val_replay_and_expert_acc_use_holdout(self):
        expect = ExpertSplit(**SPLIT).ids(range(len(LENS)))[1]
        a = ag.make_agent(tr.agent_spec(base_cfg(self.lake, {"dreamer": {"bc_lr": 3e-3, "replay_cap": 1}})), learner=True)
        train, val = a.expert.holdout(ExpertSplit(**SPLIT))
        self.assertEqual(val.ids, expect)
        self.assertFalse(set(train.ids) & set(val.ids))
        self.assertEqual(len(train.ids) + len(val.ids), len(LENS))
        row = [r for r in self.store.lake.read(self.meta("expert_acc")["run_id"], "metrics").to_dict("records")][0]
        self.assertEqual((row["episodes"], row["n"]), (3, sum(LENS[i] for i in expect)))

    def test_bc_excludes_holdout(self):
        seen = []
        orig = ag.ExpertDataset.__init__
        ag.ExpertDataset.__init__ = lambda self, source, *a: (orig(self, source, *a), seen.append(sorted(set(fe.read_table(source)["episode_id"].to_pylist()))))[0]
        try:
            ag.BCWarmstart({"device": "cpu", **tr.agent_spec({**tr.CONFIG, "agent": "impala", "lake": self.lake}, resolve=False)}, self.store.resolve_dataset("lake:expert")["path"], os.path.join(self.lake, "x.pt"), epochs=1, split=ExpertSplit(**SPLIT)).run()
        finally:
            ag.ExpertDataset.__init__ = orig
        hold = ExpertSplit(**SPLIT).ids(range(len(LENS)))[1]
        self.assertEqual(seen, [[i for i in range(len(LENS)) if i not in hold]])


class NoOrphanRuns(unittest.TestCase):
    def test_invalid_split_opens_no_run(self):
        lake = tempfile.mkdtemp()
        GameLake(lake).write_dataset("expert", v4_table(), {"source": "test", "rewards_verified": True})
        bad = {"val_episodes": len(LENS), "seed": 0}
        cfgs = [tr.deep_merge(copy.deepcopy(tr.RUNS["DGX_DP"]), {**copy.deepcopy(TINY), "lake": lake, "expert_split": bad}),
                {"mode": "bc", "lake": lake, "preset": "T", "paths": {"expert": "lake:expert", "warmstart": None}, "bc": {"epochs": 1, "batch_size": 16}, "expert_split": bad, "impala": {"device": "cpu"}}]
        for cfg in cfgs:
            with self.assertRaises(ValueError):
                tr.run(cfg)
        self.assertEqual(GameLake(lake).metas(), [])


class MergedRewardPath(unittest.TestCase):
    def test_verified_dataset_rewards_reach_pretrain_replay(self):
        lake = tempfile.mkdtemp()
        GameLake(lake).write_dataset("expert", v4_table(), {"source": "test", "rewards_verified": True})
        a = ag.make_agent(tr.agent_spec(base_cfg(lake, {"dreamer": {"bc_lr": 3e-3, "replay_cap": 1}})), learner=True)
        r = a.expert.data["rew"][..., 0]
        e0, e2 = a.expert.ids.index(0), a.expert.ids.index(2)
        self.assertEqual((r[e0, 11], r[e2, 21]), (1.0, -1.0))
        self.assertEqual(float(np.abs(r).sum()), 2.0)
        self.assertEqual(int(a.expert.n[a.expert.ids.index(1)]), LENS[1] + 1)
        self.assertEqual(int(a.expert.ptr[a.expert.ids.index(1)]), (LENS[1] + 1) % a.expert.cap)
        pre = {**base_cfg(lake)["dreamer_pretrain"], "wm_steps": 4, "ac_steps": 2, "ac_mode": "bc+ac", "log_every": 2}
        with tempfile.TemporaryDirectory() as d:
            out = ag.DreamerPretrain(a, pre, Path(d) / "f.pt", ExpertSplit(**SPLIT)).run()
        self.assertTrue(np.isfinite(out["val_rew"]))


if __name__ == "__main__":
    unittest.main()
