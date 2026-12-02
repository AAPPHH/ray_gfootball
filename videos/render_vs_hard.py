import sys
import copy
import subprocess
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "main"))

CONFIG = {
    "ckpt": "lake:dreamer_DGX_D15_20261130_091132@ckpt_550.pt",
    "bot": "bot_hard",
    "games": 9,
    "seed": 0,
    "greedy": False,
    "mode": "3d",
    "resolution": 1280,
    "font": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "workers": 9,
    "out_dir": ROOT / "lake" / "videos",
    "name": "dreamer_D15_ckpt550_vs_hard",
    "ffmpeg": "/home/john/miniforge/envs/football/bin/ffmpeg",
    "fps": 30,
    "hold_seconds": 4,
    "cell": (1280, 720),
    "grid": (3, 3),
    "final": (3840, 2160),
    "encode": ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
    "grid_threads": 9,
    "labels": False,
    "replay": True,
}

COLORS = {"bg": (34, 90, 40), "line": (230, 230, 230), "own": (255, 140, 40), "opp": (50, 50, 230), "ball": (40, 220, 250), "text": (255, 255, 255), "bar": (20, 20, 20)}


class Pitch:
    def __init__(self, cell, margin=40, bar=100):
        self.w, self.h = cell
        self.scale = (self.w - 2 * margin) / 2
        self.cx, self.cy = self.w / 2, bar + (self.h - bar) / 2
        self.base = self.background(bar)

    def point(self, x, y):
        return int(self.cx + x * self.scale), int(self.cy + y * self.scale)

    def background(self, bar):
        img = np.full((self.h, self.w, 3), COLORS["bg"], np.uint8)
        img[:bar] = COLORS["bar"]
        l, t = self.point(-1, -0.42)
        r, b = self.point(1, 0.42)
        cv2.rectangle(img, (l, t), (r, b), COLORS["line"], 2)
        cv2.line(img, self.point(0, -0.42), self.point(0, 0.42), COLORS["line"], 2)
        cv2.circle(img, self.point(0, 0), int(0.15 * self.scale), COLORS["line"], 2)
        for s in (-1, 1):
            cv2.rectangle(img, self.point(s, -0.24), self.point(s * 0.84, 0.24), COLORS["line"], 2)
            cv2.rectangle(img, self.point(s, -0.11), self.point(s * 0.95, 0.11), COLORS["line"], 2)
        return img

    def draw(self, obs, header, footer):
        img = self.base.copy()
        for team, color in ((slice(0, 22), COLORS["own"]), (slice(44, 66), COLORS["opp"])):
            for x, y in obs[team].reshape(11, 2):
                cv2.circle(img, self.point(x, y), 9, color, -1, cv2.LINE_AA)
        active = int(np.argmax(obs[97:108]))
        x, y = obs[2 * active:2 * active + 2]
        cv2.circle(img, self.point(x, y), 14, COLORS["text"], 2, cv2.LINE_AA)
        cv2.circle(img, self.point(*obs[88:90]), 7, COLORS["ball"], -1, cv2.LINE_AA)
        cv2.circle(img, self.point(*obs[88:90]), 7, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, header, (30, 66), cv2.FONT_HERSHEY_DUPLEX, 1.6, COLORS["text"], 2, cv2.LINE_AA)
        if footer:
            cv2.putText(img, footer, (self.w - 560, 66), cv2.FONT_HERSHEY_DUPLEX, 1.6, COLORS["ball"], 2, cv2.LINE_AA)
        return img


class FfmpegWriter:
    def __init__(self, cfg, path, size):
        w, h = size
        cmd = [cfg["ffmpeg"], "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(cfg["fps"]), "-i", "-", *cfg["encode"], "-threads", "1", str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, img):
        self.proc.stdin.write(img.tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("ffmpeg writer failed")


class GameRecorder:
    def __init__(self, cfg):
        import train
        from football_env import BOT_ENVS, GAME_STEPS, FootballEnv, goal_event
        self.cfg, self.steps, self.goal_event = cfg, GAME_STEPS, goal_event
        torch.set_num_threads(1)
        run = copy.deepcopy(train.CONFIG)
        source = train.CheckpointSource(train.GameLake(run["lake"]), cfg["ckpt"])
        self.agent = source.agent(run)
        self.make_env = lambda logdir: FootballEnv(BOT_ENVS[cfg["bot"]], 1, 0, "scoring", source.state.get("features", "v1"), **self.options(logdir))
        self.pitch = Pitch(cfg["cell"])

    def options(self, logdir):
        if self.cfg["mode"] != "3d":
            return {}
        return {"render": True, "write_video": True, "write_full_episode_dumps": True, "logdir": str(logdir), "dump_frequency": 1,
                "other_config_options": {"video_quality_level": 1, "render_resolution_x": self.cfg["resolution"]}}

    def play(self, index, path):
        np.random.seed(self.cfg["seed"] + index)
        torch.manual_seed(self.cfg["seed"] + index)
        flat = self.cfg["mode"] != "3d"
        logdir = Path(path).with_suffix("")
        self.env = self.make_env(logdir)
        obs, feat, _, _ = self.env.reset()
        act, state, first, score = 19, None, True, [0, 0]
        writer = FfmpegWriter(self.cfg, path, self.cfg["cell"]) if flat else None
        name = f"GAME {index + 1}"
        for t in range(self.steps + 5):
            minute = min(90, t * 90 // self.steps)
            if flat:
                writer.write(self.pitch.draw(obs, f"{name}   DREAMER {score[0]} - {score[1]} {self.cfg['bot'].upper()}   {minute:02d}'", ""))
            act, _, _, state = self.agent.act(obs, feat, act, first, state, self.cfg["greedy"])
            first = False
            obs, feat, _, _, rew, done = self.env.step([act])
            event = self.goal_event(rew)
            score[0] += event > 0
            score[1] += event < 0
            if done:
                break
        self.env.close()
        if not flat:
            return score
        verdict = "WIN" if score[0] > score[1] else "DRAW" if score[0] == score[1] else "LOSS"
        final = self.pitch.draw(obs, f"{name}   DREAMER {score[0]} - {score[1]} {self.cfg['bot'].upper()}   FT", verdict)
        for _ in range(self.cfg["hold_seconds"] * self.cfg["fps"]):
            writer.write(final)
        writer.close()
        return score


def render_game(args):
    cfg, index, path = args
    return index, GameRecorder(cfg).play(index, path)


class Grid:
    def __init__(self, cfg):
        self.cfg = cfg

    def build(self, videos, labels, output):
        c = self.cfg
        cols, rows = c["grid"]
        cw, ch = c["cell"]
        layout = "|".join(f"{(i % cols) * cw}_{(i // cols) * ch}" for i in range(len(videos)))
        inputs = [a for v in videos for a in ("-i", str(v))]
        text = lambda t: f",drawtext=fontfile={c['font']}:text='{t}':x=(w-text_w)/2:y=h-60:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10" if t else ""
        cells = ";".join(f"[{i}:v]scale={cw}:{ch},setsar=1{text(t)}[c{i}]" for i, t in enumerate(labels))
        stack = "".join(f"[c{i}]" for i in range(len(videos)))
        fc = f"{cells};{stack}xstack=inputs={len(videos)}:layout={layout}[g];[g]scale={c['final'][0]}:{c['final'][1]}:flags=lanczos[out]"
        cmd = [c["ffmpeg"], "-y", "-loglevel", "error", *inputs, "-filter_complex", fc, "-map", "[out]", *c["encode"], "-threads", str(c["grid_threads"]), "-movflags", "+faststart", str(output)]
        subprocess.run(cmd, check=True)


def main(cfg=CONFIG):
    out = Path(cfg["out_dir"])
    parts = out / f"{cfg['name']}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, i, parts / f"game_{i + 1}.mp4") for i in range(cfg["games"])]
    if cfg["replay"]:
        with get_context("spawn").Pool(cfg["workers"], maxtasksperchild=1) as pool:
            scores = dict(pool.imap_unordered(render_game, jobs))
        for i in range(cfg["games"]):
            print(f"GAME {i + 1}   {scores[i][0]} - {scores[i][1]}")
    videos = [j[2] if cfg["mode"] != "3d" else next(j[2].with_suffix("").glob("*.avi")) for j in jobs]
    labels = [f"GAME {i + 1}   {scores[i][0]} - {scores[i][1]}" if cfg["labels"] and cfg["replay"] else "" for i in range(cfg["games"])]
    Grid(cfg).build(videos, labels, out / f"{cfg['name']}_grid.mp4")


if __name__ == "__main__":
    main(CONFIG if len(sys.argv) < 2 else {**CONFIG, "games": int(sys.argv[1]), "workers": 1, "name": "smoke", "grid": (1, 1)})
