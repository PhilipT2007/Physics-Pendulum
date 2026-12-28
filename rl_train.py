"""
Train an agent for the pendulum on a rail with SAC (Soft Actor-Critic, from
Stable-Baselines3), then save its network for rail_controls.py. It needs
the .venv, see the README:

    .venv/bin/python rl_train.py balance        stage 1: keep it upright (~10 min)
    .venv/bin/python rl_train.py swingup        stage 2: swing it up, keep it up (~25 min)

      --steps N    how many decisions to train for (default: the stage's BUDGET)
      --seed S     the random seed (default 1): another seed, another agent
      --out PATH   where to save the network (default: policies/<stage>.json)
      --episode T  episodes of T seconds (default: the stage's, see rl_env.STAGES)

The environment is rl_env.py: the exact physics of rail_pendulum.py, with
random starts, random pushes and settings varied by ±20%.

Every EVAL_EVERY decisions the agent is tried without its exploration noise
from EVAL_STARTS fixed starts (the same starts, pushes and settings each
time). Its scores go to runs/<stage>-seed<S>/eval.csv, and the best agent so
far is kept there as best.zip. At the end, the best agent's network is
written as JSON, which rl_policy.Policy runs in plain Python. A check then
compares the two on 10,000 random states.
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from rl_env import STAGES, RailPendulumEnv
from rl_policy import (A_MAX, CONTROL_DT, FILE_FORMAT, OBSERVATION, OBSERVATION_VERSION,
                       POLICIES, Policy)

BUDGET = {"balance": 150_000, "swingup": 300_000}  # decisions of 20 ms to train for
EVAL_EVERY = 10_000         # try the agent every this many decisions ...
EVAL_STARTS = 20            # ... from this many fixed starts ...
EVAL_SECONDS = {"balance": 10.0, "swingup": 15.0}   # ... for this long each
EVAL_SEED = 10_000          # the starts are those of seeds EVAL_SEED, EVAL_SEED + 1, ...
UPRIGHT = math.radians(10)  # a success ends upright within 10° ...
HOLD = 3.0                  # ... for the last 3 s, without touching a bumper
RUNS = Path(__file__).resolve().parent / "runs"


def try_agent(act, stage, starts=EVAL_STARTS, seconds=None, seed=EVAL_SEED):
    """Run act(observation) -> u from `starts` fixed starts of the stage, with
    pushes and varied settings. Returns the mean return, the fraction of
    successes, the mean time to upright of the successes [s] and the
    fraction of runs that touched a bumper."""
    env = RailPendulumEnv(stage, episode=seconds or EVAL_SECONDS[stage])
    hold = round(HOLD / CONTROL_DT)
    returns, wins, times, bumps = [], 0, [], 0
    for k in range(starts):
        obs, _ = env.reset(seed=seed + k)
        total, up, done = 0.0, [], False
        while not done:
            obs, r, ended, out_of_time, info = env.step(act(obs))
            total += r
            up.append(abs(info["tilt"]) < UPRIGHT)
            done = ended or out_of_time
        returns.append(total)
        bumps += info["bumped"]
        if not ended and all(up[-hold:]):
            wins += 1
            since = len(up)                 # the decision from which it stayed upright
            while since > 0 and up[since - 1]:
                since -= 1
            times.append(since * CONTROL_DT)
    return (float(np.mean(returns)), wins / starts, float(np.mean(times)) if times else math.nan,
            bumps / starts)


class Progress(BaseCallback):
    """Every EVAL_EVERY decisions: try the agent, log it, keep the best."""

    FIELDS = ("decisions", "minutes", "eval_return", "success", "time_to_upright",
              "bumper", "train_return", "entropy_weight")

    def __init__(self, stage, folder):
        super().__init__()
        self.stage, self.folder = stage, folder
        self.best = None
        self.start = time.perf_counter()
        self.file = open(folder / "eval.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.writer(self.file)
        self.csv.writerow(self.FIELDS)

    def _on_step(self):
        if self.num_timesteps % EVAL_EVERY:
            return True
        act = lambda obs: self.model.predict(obs, deterministic=True)[0]
        ret, success, t_up, bumper = try_agent(act, self.stage)
        episodes = [ep["r"] for ep in self.model.ep_info_buffer]
        train_ret = float(np.mean(episodes)) if episodes else math.nan
        weight = float(self.model.log_ent_coef.exp().item())
        minutes = (time.perf_counter() - self.start) / 60
        row = (self.num_timesteps, round(minutes, 2), round(ret, 2), success, round(t_up, 3),
               bumper, round(train_ret, 2), round(weight, 5))
        self.csv.writerow(row)
        self.file.flush()
        better = self.best is None or (success, ret) > (self.best["success"], self.best["eval_return"])
        if better:
            self.best = dict(zip(self.FIELDS, row))
            self.model.save(self.folder / "best")
        print(f"{self.num_timesteps:>8,} decisions  {minutes:5.1f} min   return {ret:6.1f}   "
              f"success {success:4.0%}   upright after {t_up:5.2f} s   bumper {bumper:4.0%}"
              + ("   <- best so far" if better else ""), flush=True)
        return True

    def _on_training_end(self):
        self.file.close()


def as_floats(tensor):
    """A weight tensor as nested lists of the shortest decimals that give
    back the same float32 values."""
    return np.vectorize(lambda w: float(str(np.float32(w))), otypes=[object])(
        tensor.detach().cpu().numpy()).tolist()


def export(model, path, meta):
    """Write the actor network of a SAC model as a policy file. The actor
    computes u = tanh(mu(relu(...relu(observation)))) when it acts
    without noise, layer by layer as listed here."""
    actor = model.actor
    linears = [m for m in actor.latent_pi if isinstance(m, torch.nn.Linear)]
    assert all(isinstance(m, (torch.nn.Linear, torch.nn.ReLU)) for m in actor.latent_pi)
    layers = [dict(activation="relu", weights=as_floats(m.weight), bias=as_floats(m.bias))
              for m in linears]
    layers.append(dict(activation="tanh", weights=as_floats(actor.mu.weight),
                       bias=as_floats(actor.mu.bias)))
    data = {"format": FILE_FORMAT, "version": 1, **meta,
            "observation": list(OBSERVATION), "observation_version": OBSERVATION_VERSION,
            "a_max": A_MAX, "control_dt": CONTROL_DT, "layers": layers}
    path.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps({k: v for k, v in data.items() if k != "layers"}, indent=2,
                      ensure_ascii=False)[:-2]
    body = ",\n".join("    " + json.dumps(layer) for layer in layers)
    path.write_text(f'{head},\n  "layers": [\n{body}\n  ]\n}}\n', encoding="utf-8")


def check_export(model, path, n=10_000, seed=0):
    """The largest difference [m/s²] between the trained model and the
    exported file, run by rl_policy.Policy, over n random states."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-math.pi, math.pi, n)
    obs = np.stack([rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), np.cos(theta), np.sin(theta),
                    rng.uniform(-1, 1, n)], axis=1).astype(np.float32)
    ours = model.predict(obs, deterministic=True)[0][:, 0]
    policy = Policy(path)
    theirs = np.array([policy.act([float(v) for v in row]) for row in obs])
    return float(A_MAX * np.max(np.abs(ours - theirs)))


def main():
    parser = argparse.ArgumentParser(description="Train an agent with SAC (see the top of this file).")
    parser.add_argument("stage", choices=sorted(BUDGET))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--episode", type=float, default=None)
    args = parser.parse_args()
    stage, seed = args.stage, args.seed
    steps = args.steps or BUDGET[stage]
    out = args.out or POLICIES / f"{stage}.json"
    episode = args.episode or STAGES[stage]["episode"]
    folder = RUNS / (f"{stage}-seed{seed}" + (f"-{episode:g}s" if args.episode else ""))
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)         # fastest for networks this small

    print(f"Training {stage!r} with SAC for {steps:,} decisions ({steps * CONTROL_DT / 60:.0f} min "
          f"of simulated time), seed {seed}, episodes of {episode:g} s. Log: {folder.relative_to(RUNS.parent)}/eval.csv",
          flush=True)
    model = SAC("MlpPolicy", RailPendulumEnv(stage, episode=episode), learning_rate=3e-4, buffer_size=1_000_000,
                learning_starts=10_000, batch_size=256, tau=0.005, gamma=0.99, train_freq=1,
                gradient_steps=1, ent_coef="auto",
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], qf=[256, 256])),
                seed=seed, device="cpu", verbose=0)
    progress = Progress(stage, folder)
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=progress)
    minutes = (time.perf_counter() - start) / 60
    if progress.best is None:
        sys.exit(f"Trained for only {steps} decisions: no agent was tried (every {EVAL_EVERY:,}).")

    best = SAC.load(folder / "best", device="cpu")
    meta = {"name": stage, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "trained": {"algorithm": "SAC", "stable_baselines3": stable_baselines3.__version__,
                        "torch": torch.__version__, "gymnasium": gymnasium.__version__,
                        "decisions": steps, "seed": seed, "episode_seconds": episode,
                        "minutes": round(minutes, 1),
                        "best_at": progress.best["decisions"],
                        "network": "5 -> 64 -> 64 -> 1, relu, tanh"},
            "evaluation": {"starts": EVAL_STARTS, "seconds": EVAL_SECONDS[stage],
                           "success": progress.best["success"],
                           "return": progress.best["eval_return"],
                           "time_to_upright": progress.best["time_to_upright"],
                           "bumper": progress.best["bumper"]}}
    export(best, out, meta)
    gap = check_export(best, out)
    print(f"Done in {minutes:.1f} min. The best agent (after {progress.best['decisions']:,} decisions, "
          f"success {progress.best['success']:.0%}) is saved as {out}.\n"
          f"Check: the file and the trained model differ by at most {gap:.2e} m/s² "
          f"over 10,000 random states.", flush=True)


if __name__ == "__main__":
    main()
