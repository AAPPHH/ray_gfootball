import contextlib
import io
import os
import sys
import unittest
import warnings
from pathlib import Path
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents as ag
import league as lg
import train as tr
from football_env import GameLake
from test_agents import small_cfg
from test_lake import fake_game, fe


class EvalRay:
    def __init__(self):
        self.killed, self.inits = 0, 0

    def init(self, **kw):
        self.inits += 1

    def shutdown(self):
        pass

    def available_resources(self):
        return {"CPU": 100}

    def put(self, x):
        return x

    def get(self, refs):
        return refs

    def kill(self, actor):
        self.killed += 1


class StubActor:
    def __init__(self, log, args):
        self.log, self.args, self.evaluate = log, args, self

    def remote(self, weights, bot, games):
        self.log.append((bot, games, self.args))
        return [{"won": bot == "bot_easy", "drawn": False, "goals_scored": 2, "goals_conceded": 1}] * games


class StubEvaluator:
    def __init__(self):
        self.log, self.opts = [], []

    def options(self, **kw):
        self.opts.append(kw)
        return self

    def remote(self, spec, rollout_len, threads, greedy):
        return StubActor(self.log, (spec["agent"], greedy))


def make_run(kind, lake, updates=7, ckpt_agent=None):
    store = GameLake(lake)
    cfg = small_cfg(kind)
    cfg["lake"] = lake
    run = store.open(cfg, "train")
    agent = ag.make_agent(tr.agent_spec(cfg))
    d = run.run_dir / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"model": agent.model.state_dict(), "agent": ckpt_agent or kind, "updates": updates, "total_steps": 123}, d / "final.pt")
    torch.save({"model": agent.model.state_dict(), "agent": kind, "updates": 3, "total_steps": 9}, d / "ckpt_3.pt")
    run.close()
    return store, run.run_id, cfg


def eval_cfg(lake, **over):
    return {"mode": "eval_ckpt", "lake": lake, "preset": "T", "learner": {"num_workers": 2, "batch_size": 2}, **over}


class Resolution(unittest.TestCase):
    def test_lake_refs_and_paths(self):
        lake = os.path.join(small_cfg("impala")["lake"])
        store, run_id, _ = make_run("impala", lake)
        a = tr.CheckpointSource(store, f"lake:{run_id}")
        self.assertEqual((a.run_id, a.path.name, a.state["updates"], a.kind), (run_id, "final.pt", 7, "impala"))
        b = tr.CheckpointSource(store, f"lake:{run_id}@ckpt_3.pt")
        self.assertEqual(b.state["updates"], 3)
        c = tr.CheckpointSource(store, str(a.path))
        self.assertEqual(c.run_id, run_id)
        self.assertEqual(c.info()["update"], 7)

    def test_plain_path_reads_meta_beside_checkpoint(self):
        lake = small_cfg("impala")["lake"]
        store, run_id, cfg = make_run("impala", lake)
        other = GameLake(os.path.join(lake, "other_root"))
        src = tr.CheckpointSource(other, str(store.lake.run_dir(run_id) / "checkpoints" / "final.pt"))
        self.assertEqual(src.meta["config"]["agent"], cfg["agent"])

    def test_unknown_checkpoints_fail(self):
        lake = small_cfg("impala")["lake"]
        store, run_id, _ = make_run("impala", lake)
        for ref in ("lake:nope", f"lake:{run_id}@missing.pt", "/no/such.pt", None):
            with self.subTest(ref), self.assertRaises((FileNotFoundError, ValueError)):
                tr.CheckpointSource(store, ref)


class Modes(unittest.TestCase):
    def setUp(self):
        self.old = tr.ray, lg.ray, lg.Evaluator
        tr.ray = lg.ray = EvalRay()
        lg.Evaluator = StubEvaluator()

    def tearDown(self):
        tr.ray, lg.ray, lg.Evaluator = self.old

    def test_eval_ckpt_writes_eval_stream_for_both_kinds(self):
        for kind in ("impala", "dreamer"):
            with self.subTest(kind):
                lake = small_cfg(kind)["lake"]
                store, run_id, _ = make_run(kind, lake)
                lg.Evaluator.log.clear()
                bots = ["bot_easy", "bot_hard"]
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    res = tr.run(eval_cfg(lake, eval_ckpt={"ckpt": f"lake:{run_id}", "bots": bots, "games": 5, "workers": 4}))
                self.assertEqual(len(out.getvalue().strip().splitlines()), 2)
                self.assertEqual(sum(g for b, g, _ in lg.Evaluator.log if b == "bot_easy"), 5)
                self.assertEqual({a for _, _, (a, _) in lg.Evaluator.log}, {kind})
                runs = [m for m in store.metas() if m.get("kind") == "eval"]
                self.assertEqual(len(runs), 1)
                self.assertEqual(runs[0]["source"]["run_id"], run_id)
                self.assertEqual(runs[0]["source"]["update"], 7)
                df = store.lake.read(runs[0]["run_id"], "eval").set_index("bot")
                self.assertTrue({"n", "win", "draw", "loss", "win_rate", "ci_lo", "ci_hi", "goal_diff"} <= set(df.columns))
                self.assertEqual((df.loc["bot_easy", "n"], df.loc["bot_easy", "win"], df.loc["bot_hard", "win"]), (5, 5, 0))
                self.assertEqual(res["bot_easy"]["goal_diff"], 1.0)

    def test_eval_ckpt_failures(self):
        lake = small_cfg("impala")["lake"]
        with self.assertRaises(FileNotFoundError):
            tr.run(eval_cfg(lake, eval_ckpt={"ckpt": "lake:unknown"}))
        store, run_id, _ = make_run("impala", lake)
        with self.assertRaises(ValueError):
            tr.run(eval_cfg(lake, eval_ckpt={"ckpt": f"lake:{run_id}", "bots": ["nobot"]}))
        self.assertEqual([m for m in store.metas() if m.get("kind") == "eval"], [])

    def test_expert_acc_both_kinds(self):
        for kind in ("impala", "dreamer"):
            with self.subTest(kind):
                lake = small_cfg(kind)["lake"]
                store, run_id, _ = make_run(kind, lake)
                store.write_dataset("expert", fe.ExpertGenerator.table([fake_game(i, 70) for i in range(4)]), {"source": "test"})
                with contextlib.redirect_stdout(io.StringIO()):
                    row = tr.run({"mode": "expert_acc", "lake": lake, "preset": "T", "expert_acc": {"ckpt": f"lake:{run_id}"}, "expert_split": {"val_episodes": 2, "seed": 0}})
                self.assertEqual(row["episodes"], 2)
                self.assertEqual(row["n"], 140)
                self.assertTrue(0.0 <= row["top1"] <= 100.0 and row["ce"] > 0.0)
                runs = [m for m in store.metas() if m.get("kind") == "expert_acc"]
                df = store.lake.read(runs[0]["run_id"], "metrics")
                self.assertTrue({"top1", "ce", "n", "episodes", "update"} <= set(df.columns))
                self.assertEqual(df["update"][0], 7)

    def test_expert_acc_unknown_checkpoint(self):
        lake = small_cfg("impala")["lake"]
        with self.assertRaises(FileNotFoundError):
            tr.run({"mode": "expert_acc", "lake": lake, "expert_acc": {"ckpt": "lake:unknown"}})


class Presets(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(tr.RUNS["DGX_EVAL"]["eval_ckpt"]["workers"], 12)
        self.assertEqual(tr.RUNS["DGX_EXPACC"]["mode"], "expert_acc")


if __name__ == "__main__":
    unittest.main()
