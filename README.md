# GFootball League — IMPALA and DreamerV3 with TrueSkill Self-Play

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)](https://pytorch.org/)
[![Google Research Football](https://img.shields.io/badge/Env-GFootball-0a9d57)](https://github.com/google-research/football)

> Trains an 11v11 Google Research Football agent with **TrueSkill-based League Play**.
> The IMPALA baseline (`legacy/`) uses **V-trace**, **Self-Imitation Learning** and a
> **Behavioral Cloning Warmstart**; the modular pipeline (`main/`) adds **DreamerV3 with
> expert pretraining**, which reaches 86 % points against the Hard Bot (see below).

---

## Demo

[![GFootball Agent Demo](https://img.youtube.com/vi/_oVHxy5FDkQ/maxresdefault.jpg)](https://www.youtube.com/watch?v=_oVHxy5FDkQ)

> Click on the image to watch the video on YouTube.

---

## Features

- **IMPALA with V-trace** off-policy correction and mixed-precision training
- **TrueSkill League** with automatic matchmaking (champion, skill-matched, and exploration selection)
- **Self-Imitation Learning (SIL)** from golden memory of the best episodes
- **Behavioral Cloning Warmstart** from expert demonstrations (Parquet)
- **PopArt Value Normalization** for stable value estimates under non-stationary targets
- **Automatic Snapshotting** on rating gains or champion victories
- **Distributed Rollout Collection** via Ray with 32+ parallel workers

---

## Project Structure

```
legacy/                   # IMPALA baseline from the demo video
├── feature_engineer.py   # 93-dim feature extraction from 115-dim observations
├── net.py                # Encoder-LSTM-Policy/Value network with PopArt
├── bc_train.py           # Behavioral Cloning trainer (warmstart)
└── league_learner.py     # IMPALA League training orchestrator
main/                     # modular pipeline (IMPALA and Dreamer)
├── football_env.py       # Env, bots, features (v1/v2), lake runs, datasets, lake: references
├── league.py             # TrueSkill league, workers, evaluator
├── agents.py             # Agent interface, IMPALA, Dreamer, BC warmstart, Dreamer pretrain
├── train.py              # CONFIG, presets (RUNS), LeagueTrainer
└── smoke.py              # Short run of either agent
tools/janitor.py          # Cleans up orphaned processes of registered jobs every 30 min
videos/render_vs_hard.py  # 3D match render vs a bot and 3x3 grid video
tests/                    # python -m unittest discover -s tests
```

---

## Architecture

### Network (`legacy/net.py`)

```
[obs(115) | feat(93) | action_emb(16)] → 2-Layer MLP → LSTM → Policy + PopArt Value
```

- **Encoder:** 2-layer MLP with LayerNorm + ReLU
- **Sequence Model:** LSTM (512 hidden) for temporal dependencies
- **Policy Head:** Linear → ReLU → Linear (19 actions)
- **Value Head:** PopArt-normalized with adaptive weight correction
- **Init:** Orthogonal initialization (gain=sqrt(2), policy gain=0.01)

### Feature Engineering (`legacy/feature_engineer.py`)

93 handcrafted features from the `simple115v2` representation:

| Feature Group          | Dim  | Description                               |
|------------------------|:----:|-------------------------------------------|
| Ball State             | 7    | Position, height, speed, direction, possession |
| Relative Ball Position | 4    | Distance and angle to active player        |
| Goal Geometry          | 5    | Distance, angle, shooting zone, own goal   |
| Keeper Tracking        | 2    | Distance and angle to opposing keeper      |
| 5 Nearest Teammates    | 20   | Relative position + direction              |
| 5 Nearest Opponents    | 20   | Relative position + direction              |
| Formation              | 3    | Players ahead/behind ball, balance         |
| Offside                | 2    | Offside line, offside flag                 |
| Zones                  | 5    | Attack/midfield/defense, lateral           |
| Sticky Actions         | 4    | Sprint, dribble, direction vector          |
| Closest Opponent       | 1    | Distance to the closest opponent           |
| Game Mode              | 7    | Meant as game mode; reads `obs[98:105]`, which is part of the active-player one-hot (fixed as `v2` in `main/`) |
| Unused                 | 13   | Zeros                                      |

### League System (`legacy/league_learner.py`)

```
                    ┌─────────────┐
                    │  Champion   │ ← 50% selection
                    └──────┬──────┘
                           │
    ┌──────────────────────┼──────────────────────┐
    │                      │                      │
┌───▼───┐           ┌─────▼─────┐          ┌─────▼─────┐
│ Bots  │           │ Snapshots │          │ Agent     │
│ E/M/H │           │ (Top-15)  │          │ (Learner) │
└───────┘           └───────────┘          └───────────┘
  random              skill_matched           V-trace
  lazy                35% selection           + SIL
  easy/med/hard       15% exploration         + Expert BC
```

**Opponent Pool:**
- **Built-in Bots:** random, lazy, easy, medium, hard (fixed TrueSkill ratings)
- **Snapshots:** Past agent versions (max 15, automatically pruned)
- **Selection:** 50% champion, 35% skill-matched, 15% exploration

---

## Installation

```bash
# Environment
conda create -n gfootball python=3.12 -y
conda activate gfootball

# PyTorch (adjust CUDA version as needed)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# gfootball (prebuilt wheel in the repo) and dependencies incl. deep-rl-architectures
pip install gfootball-2.10.2-cp312-cp312-linux_x86_64.whl
pip install -r requirements.txt
```

---

## Quick Start (IMPALA baseline, `legacy/`)

The legacy scripts are kept as they produced the demo video. Their `__main__` blocks still hold Windows paths (`warmstart_path`, `expert_parquet` in `legacy/league_learner.py`, the default parquet in `legacy/bc_train.py`); edit them before running. `legacy/league_learner.py` calls `ray.init` itself; on a machine with a shared Ray cluster use the `main/` pipeline instead.

### 1) Behavioral Cloning Warmstart

```bash
python legacy/bc_train.py <path>/expert.parquet bc_warmstart.pt
```

Trains a policy network supervised on expert data (20 epochs, ~45% val accuracy).

### 2) League Training

```bash
python legacy/league_learner.py
```

Starts the full league training with:
- 32 Ray workers for parallel rollout collection
- V-trace IMPALA updates every 128 rollouts
- SIL from golden memory + expert buffer
- Automatic snapshotting on rating gains

### Configuration

Hyperparameters are directly configurable in the `__main__` block of `legacy/league_learner.py`:

| Parameter          | Default | Description                            |
|--------------------|:-------:|----------------------------------------|
| `num_workers`      | 32      | Number of Ray rollout workers          |
| `rollout_len`      | 512     | Steps per rollout                      |
| `batch_size`       | 128     | Rollouts per update                    |
| `lr`               | 5e-4    | Learning rate (Adam)                   |
| `d_model`          | 512     | Encoder hidden dimension               |
| `lstm_hidden`      | 512     | LSTM hidden dimension                  |
| `gamma`            | 0.997   | Discount factor                        |
| `entropy_coeff`    | 0.01    | Entropy bonus                          |
| `max_snapshots`    | 15      | Max league snapshots                   |
| `expert_threshold` | 0.7     | Win rate vs Hard Bot to disable expert |

---

## Training Progress

Typical log output:

```
[  10] 0.7M 1k/s 8m | W: 78% R:+3.1(+11) | μ=41.8 σ=1.55 | E:50%(0) M:50%(0) H:62%(17)
```

| Field      | Meaning                                          |
|------------|--------------------------------------------------|
| `[  10]`   | Update number                                    |
| `0.7M`     | Total environment steps                          |
| `W: 78%`   | Win rate (last 100 games)                        |
| `R:+3.1`   | Average return                                   |
| `μ=41.8`   | TrueSkill rating                                 |
| `E/M/H`    | Win rate vs Easy/Medium/Hard Bot                 |
| `VT`       | V-trace loss metrics                             |
| `EXP/SIL`  | Expert and self-imitation metrics                |
| `GM`       | Golden memory size (fresh entries)               |

---

## Results

The agent achieves after approximately 100 updates:
- **100%** win rate vs Easy Bot
- **60%+** win rate vs Medium Bot
- **62%+** win rate vs Hard Bot
- **TrueSkill μ > 40** (conservative skill > 35)

---

## Modular Pipeline: IMPALA and Dreamer (`main/train.py`)

### Training from Scratch
```bash
python main/train.py '{"agent": "impala", "paths": {"warmstart": null, "expert": null}}'
python main/train.py '{"agent": "dreamer"}'
GF_RUN=GPU_D0 python main/train.py
```
Hyperparameters live in `CONFIG` in `main/train.py` (sections `learner`, `impala`, `dreamer`, `eval`, `paths`); overrides are a JSON dict. Every run is a lake run (see Lake layout).

### Workflow: gen_expert -> bc -> train
```bash
python main/train.py '{"mode": "gen_expert"}'
python main/train.py '{"mode": "bc"}'
python main/train.py '{"agent": "impala"}'
```
`gen_expert` writes the lake dataset `expert` (new version per call). `bc` trains on `paths.expert` and writes a run of kind `bc` whose `checkpoints/final.pt` is the warmstart; the run records the dataset name and version. `train` reads `paths.warmstart` and `paths.expert` (IMPALA; the expert gate `impala.expert_threshold` closes at >= 70 % win rate after at least 20 games vs the hard bot). Dreamer defaults to `None` for both; `paths.warmstart` takes `lake:dreamer_pretrain[@<run_id>]` or a checkpoint file, and `paths.expert` is required when `dreamer.expert_frac` or `bc_lr` is above 0.
`paths` entries accept `lake:expert` (latest), `lake:expert@3` (pinned version), `lake:bc` (newest bc run), `lake:bc@<run_id>`, `lake:dreamer_pretrain`, `lake:dreamer_pretrain@<run_id>`, a plain file path, or `None` (off). A configured source that cannot be resolved or does not fit the network aborts the start with an error. Resume: `"resume": "<run_id>"` or `"latest"` continues that run, `"resume": "<checkpoint path>"` starts a new run, copies the source run's league snapshots into it and records `resume_source`. Resuming a run keeps its original pinned sources; `final.pt` wins over an older `ckpt_<n>.pt`; `wall_s` continues.

### Lake layout
One lake root per project: `CONFIG["lake"]` (default `lake/` in the repo, `GF_LAKE` overrides).
```
lake/
├── runs/<agent>_<preset>_<ts>/    # or bc_<preset>_<ts>, run_id can be set via "run_id"
│   ├── run_meta.json              # full effective CONFIG, git hash, resolved sources, resume_source
│   ├── checkpoints/               # ckpt_<update>.pt, final.pt
│   ├── league.pkl, snap_u<N>_r<mu>.pt, snapshot_warmstart.pt
│   └── metrics / games / eval     # streams (live arrow, rolled to parquet)
└── datasets/expert/v<n>/          # versioned, meta.json has teacher, opponents, games, quality report
```
Streams: `metrics` (one row per log line), `games` (one row per finished game), `eval` (one row per bot and evaluation round: W/D/L, win rate, Wilson CI, goal diff). Query across runs: `GameLake().lake.query("select run_id, max(update) from metrics group by run_id")`.

### Dreamer with expert pretraining

The strongest setup is DreamerV3 (GRU 1024, discrete actor) pretrained on the Kaggle expert data (20k world-model steps plus 5k BC and actor-critic steps), then trained online for 20 h in the PFSP league with 25 % expert replay. Presets in `main/train.py`: `DGX_DP13` (pretrain) and `DGX_D13` (online); `DGX_DP14` then `DGX_D14` repeat it with seed 1 (D14 warm-starts from the newest pretrain, so run DP14 directly before it); `DGX_D15` continues from the D13 run id pinned in `train.py`. The expert data is the Kaggle expert upload imported as lake dataset `expert` (version 4 is pinned); run ids and the video `CONFIG` refer to the lake these runs were trained in.

```bash
GF_RUN=DGX_DP13 python main/train.py
GF_RUN=DGX_D13 python main/train.py
GF_RUN=DGX_EVAL python main/train.py '{"eval_ckpt": {"ckpt": "lake:<run_id>@ckpt_500.pt", "bots": ["bot_hard"], "games": 100}}'
```

Points vs the hard bot, `(wins + draws/2) / games`, 100 games each:

| Checkpoint | Points |
|---|---|
| D13 `ckpt_500` | 86 % |
| D15 `ckpt_550` | 85.5 % |
| D15 `ckpt_400` | 85 % |
| D13 `final` | 83 % |
| D14 `final` (seed 1) | 71.5 % |

Checkpoints of one run differ by up to 20 points and seeds by about 10, so pick checkpoints by a 100-game evaluation.

Features: `CONFIG["env"]["features"]` is `"v1"` (default, layout of all existing checkpoints) or `"v2"` (fixed game_mode slice). Checkpoints store their version and refuse to load into the other one.

### Match video

`videos/render_vs_hard.py` plays 9 games of a checkpoint against a bot with the real 3D gfootball renderer (headless, software GL) and tiles them into a 3840x2160 3x3 grid. Settings are the `CONFIG` dict at the top of the file; `"replay": False` rebuilds the grid from existing games.

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libglapi.so.0 python videos/render_vs_hard.py
```

### Tests

```bash
python -m unittest discover -s tests
```

---

## License

MIT, see [LICENSE](LICENSE).