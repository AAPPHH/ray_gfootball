import json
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main"))
import agents as ag
import football_env as fe
import train as tr
from deep_rl_architectures.sil import sil_mc_returns
from football_env import ExpertRewards, ExpertFixer, ExpertGenerator, GameLake, read_table

KICK = {0: [(15, 1), (50, -1)], 1: [(12, -1)], 2: []}
LENS = {0: 80, 1: 30, 2: 20}


def episode(ep):
    rng = np.random.default_rng(ep)
    obs = rng.random((LENS[ep], fe.OBS_DIM)).astype(np.float32) * 0.5 + 0.3
    for k, sign in KICK[ep]:
        obs[k - 10:k, 88] = 0.97 * sign
        obs[k - 10:k, 89] = 0.0
        obs[k, 88:90] = 0.0
    return obs


def table(convention, wrong=False):
    rows = {k: [] for k in ExpertGenerator.COLUMNS}
    for ep in LENS:
        obs = episode(ep)
        rew = np.zeros(len(obs), np.float32)
        for k, sign in KICK[ep]:
            if convention == "v1":
                rew[k - 1] = 1.0 if sign > 0 else 0.0
            elif convention == "v3":
                rew[k - 1] = sign
            elif convention == "v2":
                rew[k] = 1.0
        if wrong:
            rew = np.roll(rew, 1) if ep == 1 else rew
            rew[0] = 1.0 if ep == 1 else rew[0]
        for i, o in enumerate(obs):
            for k, v in zip(ExpertGenerator.COLUMNS, (o.tobytes(), i % fe.NUM_ACTIONS, float(rew[i]), int(np.argmax(o[97:108])), ep, i, 0)):
                rows[k].append(v)
    types = {"obs": pa.binary(), "action": pa.int64(), "reward": pa.int64(), "active": pa.int64(), "episode_id": pa.int64(), "step": pa.int64(), "score": pa.int64()}
    return pa.table({k: pa.array([int(x) if types[k] == pa.int64() else x for x in v], type=types[k]) for k, v in rows.items()})


class FixExpert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lake = tempfile.mkdtemp()
        cls.store = GameLake(cls.lake)
        cls.store.write_dataset("expert", table("v2", wrong=True), {"source": "test"})
        cls.report = tr.run({"mode": "fix_expert", "lake": cls.lake, "fix_expert": {"input": "lake:expert@1", "dataset": "expert"}})
        cls.v3 = cls.store.resolve_dataset("lake:expert")

    def test_rewards_recomputed_on_generator_rows(self):
        self.assertEqual(self.v3["version"], 2)
        t = read_table(self.v3["path"]).to_pandas()
        for ep in LENS:
            r = t[t.episode_id == ep].sort_values("step")["reward"].values
            want = np.zeros(LENS[ep])
            for k, sign in KICK[ep]:
                want[k - 1] = sign
            self.assertTrue(np.array_equal(r, want), ep)
        s = t[t.episode_id == 0].sort_values("step")["score"].values
        self.assertEqual((s[13], s[14], s[48], s[49], s[-1]), (0, 1, 1, 0, 0))

    def test_meta_and_stats(self):
        meta = self.store.lake.dataset("expert", 2)["meta"]
        src = self.store.resolve_dataset("lake:expert@1")["path"]
        self.assertEqual((meta["rewards_verified"], meta["source_version"], meta["source_sha256"]), (True, 1, ExpertFixer.sha256(src)))
        self.assertEqual(meta["goals_per_episode"], {"0": [1, 1], "1": [0, 1], "2": [0, 0]})
        self.assertEqual(meta["episodes_reward_disagreed"], [0, 1])
        self.assertEqual((self.report["goals_for"], self.report["goals_against"], self.report["episodes"]), (1, 2, 3))
        a, b = read_table(src), read_table(self.v3["path"])
        self.assertTrue(all(a.column(n).equals(b.column(n)) for n in ("obs", "action", "active", "episode_id", "step")))


class HalfTime(unittest.TestCase):
    def test_delayed_halftime_reset_is_not_a_goal(self):
        obs = np.full((1600, fe.OBS_DIM), 0.3, np.float32)
        obs[1490:1509, 88:90] = [0.93, 0.0]
        obs[1509:, 88:90] = 0.0
        self.assertEqual(ExpertRewards.rows(obs).sum(), 0)
        obs[1200:1209, 88:90] = [1.0, 0.0]
        obs[1209:, 88:90] = 0.0
        self.assertEqual(ExpertRewards.rows(obs)[1208], 1.0)


class Consumers(unittest.TestCase):
    def v(self, convention):
        d = tempfile.mkdtemp()
        store = GameLake(d)
        store.write_dataset("expert", table(convention), {"source": "test", "rewards_verified": convention == "v3"})
        return store.resolve_dataset("lake:expert")["path"]

    def test_impala_mc_returns_sign_on_v3(self):
        buf = ag.ExpertBufferGPU(self.v("v3"), torch.device("cpu"), 100)
        a, b, c = buf.episode_slices
        mc = sil_mc_returns(buf.rew[a[0]:a[1]][None], buf.done[a[0]:a[1]][None], 0.99)[0]
        self.assertTrue((mc[:15] > 0).all() and (mc[15:50] < 0).all() and (mc[50:] == 0).all())
        self.assertAlmostEqual(mc[14].item(), 1.0 - 0.99 ** 35, places=5)
        mc1 = sil_mc_returns(buf.rew[b[0]:b[1]][None], buf.done[b[0]:b[1]][None], 0.99)[0]
        self.assertTrue((mc1[:12] < 0).all() and (mc1[12:] == 0).all())

    def test_dreamer_rewards_land_on_kickoff_row(self):
        want = {0: {15: 1.0, 50: -1.0}, 1: {12: -1.0}}
        for conv in ("v1", "v3"):
            e = ag.DreamerExpertReplay(self.v(conv), 8)
            for i in (0, 1):
                self.assertEqual({int(t): float(e.data["rew"][i, t, 0]) for t in np.flatnonzero(e.data["rew"][i, :, 0])}, want[i], conv)

    def test_dreamer_verified_uses_dataset_reward(self):
        d = tempfile.mkdtemp()
        t = table("v3").to_pandas()
        t.loc[(t.episode_id == 0) & (t.step == 5), "reward"] = 1
        GameLake(d).write_dataset("expert", pa.Table.from_pandas(t, preserve_index=False), {"rewards_verified": True})
        e = ag.DreamerExpertReplay(GameLake(d).resolve_dataset("lake:expert")["path"], 8)
        self.assertEqual(np.flatnonzero(e.data["rew"][0, :, 0]).tolist(), [6, 15, 50])


if __name__ == "__main__":
    unittest.main()
