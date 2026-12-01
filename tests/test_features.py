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
import league as lg
import train as tr
from football_env import FEATURE_DIM, FeatureEngineer
import pyarrow.parquet as pq
from test_agents import small_cfg
from test_dreamer_expert import synthetic_table

class OriginalFeatureEngineer:
    GOAL = np.array([1.0, 0.0], dtype=np.float32)
    OWN_GOAL = np.array([-1.0, 0.0], dtype=np.float32)

    @staticmethod
    def extract(obs: np.ndarray, active_idx: int = None) -> np.ndarray:
        squeeze = obs.ndim == 1
        if squeeze:
            obs = obs.reshape(1, -1)
        B = obs.shape[0]
        obs = obs[:, :115] if obs.shape[1] >= 115 else np.pad(obs, ((0, 0), (0, 115 - obs.shape[1])))
        feat = np.zeros((B, FEATURE_DIM), dtype=np.float32)
        left_pos = obs[:, 0:22].reshape(B, 11, 2)
        left_dir = obs[:, 22:44].reshape(B, 11, 2)
        right_pos = obs[:, 44:66].reshape(B, 11, 2)
        right_dir = obs[:, 66:88].reshape(B, 11, 2)
        ball_pos, ball_z, ball_dir = obs[:, 88:90], obs[:, 90:91], obs[:, 91:94]
        ball_owned_team = np.argmax(obs[:, 94:97], axis=1) - 1
        game_mode, sticky = obs[:, 98:105], obs[:, 105:115]
        if active_idx is None:
            active_idx = np.argmax(obs[:, 97:108], axis=1)
        elif isinstance(active_idx, int):
            active_idx = np.full(B, active_idx)
        bi = np.arange(B)
        active_pos = left_pos[bi, active_idx]
        feat[:, 0:2] = ball_pos
        feat[:, 2] = np.clip(ball_z[:, 0], 0, 1)
        feat[:, 3] = np.clip(np.linalg.norm(ball_dir[:, :2], axis=1), 0, 2)
        feat[:, 4:6] = ball_dir[:, :2]
        feat[:, 6] = ball_owned_team / 2.0
        rel_ball = ball_pos - active_pos
        feat[:, 7:9] = rel_ball
        feat[:, 9] = np.clip(np.linalg.norm(rel_ball, axis=1), 0, 2)
        feat[:, 10] = np.arctan2(rel_ball[:, 1], rel_ball[:, 0]) / np.pi
        goal_vec = OriginalFeatureEngineer.GOAL - ball_pos
        dist_goal = np.linalg.norm(goal_vec, axis=1)
        feat[:, 11] = np.clip(dist_goal, 0, 2)
        feat[:, 12] = np.abs(np.arctan2(goal_vec[:, 1], goal_vec[:, 0])) / np.pi
        feat[:, 13] = np.clip(0.088 / (dist_goal + 0.01), 0, 1)
        feat[:, 14] = (dist_goal < 0.35).astype(np.float32)
        feat[:, 15] = np.clip(np.linalg.norm(OriginalFeatureEngineer.OWN_GOAL - ball_pos, axis=1), 0, 2)
        right_x = right_pos[:, :, 0]
        keeper_idx = np.argmax(right_x, axis=1)
        keeper_pos = right_pos[bi, keeper_idx]
        keeper_dist = np.linalg.norm(ball_pos - keeper_pos, axis=1)
        feat[:, 16] = np.clip(keeper_dist, 0, 2)
        feat[:, 17] = np.arctan2((ball_pos - keeper_pos)[:, 1], (ball_pos - keeper_pos)[:, 0]) / np.pi
        left_active = np.abs(left_pos[:, :, 0]) > 0.01
        tm_dist = np.linalg.norm(left_pos - active_pos[:, None, :], axis=2)
        tm_dist[bi, active_idx] = 999.0
        tm_dist = np.where(left_active, tm_dist, 999.0)
        tm_idx = np.argsort(tm_dist, axis=1)
        for i in range(5):
            idx = tm_idx[:, i]
            valid = tm_dist[bi, idx] < 100
            feat[:, 18+i*4:20+i*4] = np.where(valid[:, None], left_pos[bi, idx] - active_pos, 0)
            feat[:, 20+i*4:22+i*4] = np.where(valid[:, None], left_dir[bi, idx], 0)
        right_active = np.abs(right_pos[:, :, 0]) > 0.01
        op_dist = np.where(right_active, np.linalg.norm(right_pos - active_pos[:, None, :], axis=2), 999.0)
        op_idx = np.argsort(op_dist, axis=1)
        for i in range(5):
            idx = op_idx[:, i]
            valid = op_dist[bi, idx] < 100
            feat[:, 38+i*4:40+i*4] = np.where(valid[:, None], right_pos[bi, idx] - active_pos, 0)
            feat[:, 40+i*4:42+i*4] = np.where(valid[:, None], right_dir[bi, idx], 0)
        ball_x = ball_pos[:, 0]
        left_x = left_pos[:, :, 0]
        feat[:, 58] = np.sum((left_x > ball_x[:, None]) & left_active, axis=1) / 11.0
        feat[:, 59] = np.sum((right_x > ball_x[:, None]) & right_active, axis=1) / 11.0
        feat[:, 60] = np.clip((feat[:, 58] - feat[:, 59]) * 2, -1, 1)
        opp_dist_active = np.where(right_active, np.linalg.norm(right_pos - active_pos[:, None, :], axis=2), 10.0)
        feat[:, 63] = np.clip(np.min(opp_dist_active, axis=1), 0, 1)
        offside_line = np.maximum(ball_x, np.sort(right_x, axis=1)[:, 1])
        feat[:, 67] = offside_line
        feat[:, 68] = ((active_pos[:, 0] > offside_line) & (ball_owned_team == 0)).astype(np.float32)
        feat[:, 69:72] = np.column_stack([(ball_x > 0.33), ((ball_x >= -0.33) & (ball_x <= 0.33)), (ball_x < -0.33)])
        feat[:, 72:74] = np.column_stack([(ball_pos[:, 1] > 0.2), (ball_pos[:, 1] < -0.2)])
        feat[:, 74:76] = sticky[:, 8:10]
        sticky_dir = sticky[:, :8]
        sticky_active = np.any(sticky_dir > 0, axis=1)
        angle = np.argmax(sticky_dir, axis=1) * (2 * np.pi / 8)
        feat[:, 76:78] = np.column_stack([np.where(sticky_active, np.cos(angle), 0), np.where(sticky_active, np.sin(angle), 0)])
        feat[:, 78:85] = game_mode
        feat[:, 85:93] = 0
        return feat[0] if squeeze else feat


def real_obs(n, seed, mode=None):
    rng = np.random.default_rng(seed)
    obs = np.zeros((n, 115), dtype=np.float32)
    obs[:, :88] = rng.uniform(-1, 1, (n, 88))
    obs[:, 88:91] = rng.uniform(-1, 1, (n, 3))
    obs[:, 91:94] = rng.uniform(-0.05, 0.05, (n, 3))
    obs[np.arange(n), 94 + rng.integers(0, 3, n)] = 1
    obs[np.arange(n), 97 + rng.integers(0, 11, n)] = 1
    obs[np.arange(n), 108 + (rng.integers(0, 7, n) if mode is None else mode)] = 1
    return obs


class FeatureVersions(unittest.TestCase):
    def test_v1_identical_to_original_on_random_obs(self):
        rng = np.random.default_rng(1)
        for obs in (rng.random((64, 115)).astype(np.float32), rng.normal(size=(64, 115)).astype(np.float32), rng.random(115).astype(np.float32), rng.random((8, 100)).astype(np.float32)):
            ref = OriginalFeatureEngineer.extract(obs)
            for out in (FeatureEngineer.extract(obs), FeatureEngineer.extract(obs, None, "v1")):
                self.assertEqual(out.tobytes(), ref.tobytes())

    def test_v1_identical_to_original_on_real_looking_obs_with_active_idx(self):
        obs = real_obs(128, 2)
        act = np.argmax(obs[:, 97:108], axis=1)
        for a in (None, act, 3):
            self.assertEqual(FeatureEngineer.extract(obs, a).tobytes(), OriginalFeatureEngineer.extract(obs, a).tobytes())
        self.assertEqual(FeatureEngineer.extract(obs[0], 4, "v1").tobytes(), OriginalFeatureEngineer.extract(obs[0], 4).tobytes())

    def test_v2_game_mode_is_obs_108_115(self):
        for mode in range(7):
            obs = real_obs(16, mode, mode)
            feat = FeatureEngineer.extract(obs, None, "v2")
            self.assertTrue(np.array_equal(feat[:, 78:85], obs[:, 108:115]))
            self.assertTrue(np.all(feat[:, 78 + mode] == 1))

    def test_v2_zeroes_missing_sticky_and_keeps_rest(self):
        obs = real_obs(32, 5)
        v1, v2 = FeatureEngineer.extract(obs, None, "v1"), FeatureEngineer.extract(obs, None, "v2")
        self.assertEqual(v2.shape, (32, FEATURE_DIM))
        self.assertTrue(np.all(v2[:, 74:78] == 0) and np.all(v2[:, 85:] == 0))
        keep = np.r_[0:74, 85:FEATURE_DIM]
        self.assertTrue(np.array_equal(v1[:, keep], v2[:, keep]))
        self.assertFalse(np.array_equal(v1[:, 78:85], v2[:, 78:85]))

    def test_unknown_version_fails(self):
        with self.assertRaises(ValueError):
            FeatureEngineer.extract(real_obs(1, 0), None, "v3")


class FeatureThreading(unittest.TestCase):
    def cfg(self, kind, features):
        return tr.deep_merge(small_cfg(kind), {"env": {"features": features}})

    def test_config_default_and_spec(self):
        self.assertEqual(tr.CONFIG["env"]["features"], "v1")
        for kind in ("impala", "dreamer"):
            self.assertEqual(tr.agent_spec(small_cfg(kind))["features"], "v1")
            self.assertEqual(tr.agent_spec(self.cfg(kind, "v2"))["features"], "v2")

    def test_expert_loaders_use_version(self):
        path = Path(tempfile.mkdtemp()) / "e.parquet"
        pq.write_table(synthetic_table(), path)
        for version in ("v1", "v2"):
            ds = ag.ExpertDataset(path, version)
            self.assertEqual(ds.feat.tobytes(), np.array([FeatureEngineer.extract(o, a, version) for o, a in zip(ds.obs, ds.active)]).tobytes())
            buf = ag.ExpertBufferGPU(path, torch.device("cpu"), 16, version)
            self.assertEqual(buf.features, version)
            rep = ag.DreamerExpertReplay(path, 8, version)
            raw = ds.obs[0]
            self.assertTrue(np.allclose(rep.data["obs"][0, 0, fe.OBS_DIM:], FeatureEngineer.extract(raw, int(ds.active[0]), version)))
        self.assertFalse(np.array_equal(ag.ExpertDataset(path, "v1").feat, ag.ExpertDataset(path, "v2").feat))
        self.assertTrue(np.array_equal(ag.ExpertDataset(path).feat, ag.ExpertDataset(path, "v1").feat))

    def test_env_and_selfplay_core_use_version(self):
        for version in ("v1", "v2"):
            env = fe.FootballEnv(fe.SELFPLAY_ENV, 1, 1, features=version)
            try:
                own, feat, opp, opp_feat = env.reset()
            finally:
                env.close()
            self.assertTrue(np.array_equal(feat, FeatureEngineer.extract(own, None, version)))
            self.assertTrue(np.array_equal(opp_feat, FeatureEngineer.extract(opp, None, version)))
        spec = {**tr.agent_spec(self.cfg("impala", "v2")), "rollout_len": 8}
        core = lg.SelfPlayCore(0, spec, 8, 4)
        core._create_env(fe.SELFPLAY_ENV, 1, 1)
        try:
            self.assertEqual(core.env.features, "v2")
        finally:
            core.env.close()

    def test_expert_generator_has_no_version_key_and_env_default(self):
        self.assertNotIn("features", tr.CONFIG["expert_gen"])
        gen = fe.ExpertGenerator({**tr.CONFIG["expert_gen"], "max_steps": 3})
        try:
            game = gen.play(0, "bot_easy")
            self.assertEqual(gen.envs["bot_easy"].features, "v1")
            self.assertEqual(len(game["rows"]), 3)
        finally:
            gen.close()

    def test_unknown_env_features_fails_in_agent_spec(self):
        for kind in ("impala", "dreamer"):
            with self.assertRaises(ValueError):
                tr.agent_spec(self.cfg(kind, "v3"))

    def test_bc_warmstart_threads_version_and_stores_it(self):
        d = Path(tempfile.mkdtemp())
        path = d / "e.parquet"
        pq.write_table(synthetic_table(), path)
        seen = []
        orig = ag.ExpertDataset
        class Spy(orig):
            def __init__(self, source, features="v1"):
                seen.append(features)
                super().__init__(source, features)
        ag.ExpertDataset = Spy
        try:
            for version in ("v1", "v2"):
                spec = {"device": "cpu", **tr.agent_spec(self.cfg("impala", version), resolve=False)}
                ag.BCWarmstart(spec, path, d / f"{version}.pt", epochs=1, batch_size=16).run()
                self.assertEqual(torch.load(d / f"{version}.pt", weights_only=False)["features"], version)
        finally:
            ag.ExpertDataset = orig
        self.assertEqual(seen, ["v1", "v2"])

    def test_expert_accuracy_uses_agent_version(self):
        path = Path(tempfile.mkdtemp()) / "e.parquet"
        pq.write_table(synthetic_table(), path)
        seen = []
        origs = ag.ExpertDataset, ag.DreamerExpertReplay
        class SpyData(origs[0]):
            def __init__(self, source, features="v1"):
                seen.append(features)
                super().__init__(source, features)
        class SpyReplay(origs[1]):
            def __init__(self, source, T, features="v1"):
                seen.append(features)
                super().__init__(source, T, features)
        ag.ExpertDataset, ag.DreamerExpertReplay = SpyData, SpyReplay
        try:
            for kind in ("impala", "dreamer"):
                agent = ag.make_agent(tr.agent_spec(self.cfg(kind, "v2"), resolve=False), learner=True)
                ag.ExpertAccuracy(agent, path, fe.ExpertSplit(val_episodes=1, seed=0)).run()
        finally:
            ag.ExpertDataset, ag.DreamerExpertReplay = origs
        self.assertEqual(seen, ["v2", "v2"])

    def test_league_member_weights_check_features(self):
        d = Path(tempfile.mkdtemp())
        spec = tr.agent_spec(self.cfg("impala", "v1"), resolve=False)
        agent = ag.make_agent(spec)
        path = d / "snap.pt"
        agent.save_snapshot(path)
        league = lg.PureLeague(d, spec)
        league.add_snapshot("snap", str(path), agent.weights(), lg.TS_ENV.create_rating())
        self.assertEqual(set(league.get_member_weights("snap")), set(agent.weights()))
        league.spec = {**spec, "features": "v2"}
        with self.assertRaises(ValueError):
            league.get_member_weights("snap")


class FeatureCheckpoints(unittest.TestCase):
    def agent(self, kind, features):
        return ag.make_agent(tr.agent_spec(tr.deep_merge(small_cfg(kind), {"env": {"features": features}})), learner=True)

    def test_save_records_version_and_old_checkpoint_defaults_to_v1(self):
        for kind in ("impala", "dreamer"):
            d = Path(tempfile.mkdtemp())
            a = self.agent(kind, "v2")
            a.save(d / "c.pt", {})
            a.save_snapshot(d / "s.pt")
            self.assertEqual(torch.load(d / "c.pt", weights_only=False)["features"], "v2")
            self.assertEqual(torch.load(d / "s.pt", weights_only=False)["features"], "v2")
            old = torch.load(d / "c.pt", weights_only=False)
            del old["features"]
            torch.save(old, d / "old.pt")
            self.agent(kind, "v1").load(d / "old.pt")
            with self.assertRaises(ValueError):
                self.agent(kind, "v2").load(d / "old.pt")

    def test_resume_and_warmstart_mismatch_fail(self):
        d = Path(tempfile.mkdtemp())
        for kind in ("impala", "dreamer"):
            self.agent(kind, "v1").save(d / f"{kind}.pt", {})
            with self.assertRaises(ValueError):
                self.agent(kind, "v2").load(d / f"{kind}.pt")
            spec = tr.agent_spec(tr.deep_merge(small_cfg(kind), {"env": {"features": "v2"}}))
            with self.assertRaises(ValueError):
                ag.make_agent({**spec, "warmstart": str(d / f"{kind}.pt")}, learner=True)
            ag.make_agent({**spec, "features": "v1", "warmstart": str(d / f"{kind}.pt")}, learner=True)

    def test_checkpoint_source_spec_uses_checkpoint_version(self):
        d = Path(tempfile.mkdtemp())
        self.agent("impala", "v2").save(d / "new.pt", {})
        self.agent("impala", "v1").save(d / "v1.pt", {})
        old = torch.load(d / "v1.pt", weights_only=False)
        del old["features"]
        torch.save(old, d / "old.pt")
        store = fe.GameLake(tempfile.mkdtemp())
        cfg = tr.deep_merge(copy.deepcopy(tr.CONFIG), {"lake": str(store.root)})
        self.assertEqual(tr.CheckpointSource(store, str(d / "new.pt")).spec(cfg)["features"], "v2")
        self.assertEqual(tr.CheckpointSource(store, str(d / "old.pt")).spec(cfg)["features"], "v1")

    def test_checkpoint_source_spec_resolves_dreamer_version(self):
        d = Path(tempfile.mkdtemp())
        self.agent("dreamer", "v2").save(d / "dr.pt", {})
        store = fe.GameLake(tempfile.mkdtemp())
        cfg = tr.deep_merge(copy.deepcopy(tr.CONFIG), {"lake": str(store.root)})
        src = tr.CheckpointSource(store, str(d / "dr.pt"))
        self.assertEqual(src.kind, "dreamer")
        self.assertEqual(src.spec(cfg)["features"], "v2")


if __name__ == "__main__":
    unittest.main()
