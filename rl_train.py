"""
Train an agent for the pendulum on a rail with SAC (Soft Actor-Critic, from
Stable-Baselines3), then save its network for rail_controls.py. It needs
the .venv, see the README:

    .venv/bin/python rl_train.py balance        stage 1: keep it upright (~10 min)
    .venv/bin/python rl_train.py swingup        stage 2: swing it up, keep it up (~25 min)
    .venv/bin/python rl_train.py anyrod         the same for any rod, a larger network (~2-3 h)

      --steps N    how many decisions to train for (default: the stage's BUDGET)
      --seed S     the random seed (default 1): another seed, another agent
      --gamma G    the discount: how far ahead the agent looks (default 0.99,
                   about 100 decisions = 2 s)
      --out PATH   where to save the network (default: policies/<stage>.json)
      --episode T  episodes of T seconds (default: the stage's, see rl_env.STAGES)

The environment is rl_env.py: the exact physics of rail_pendulum.py, with
random starts, random pushes and settings varied by ±20% (anyrod: rods from
0.5 to 3 m, with any split of the mass between bob and rod).

Every EVAL_EVERY decisions the agent is tried without its exploration noise
from EVAL_STARTS fixed starts (the same starts, pushes and settings each
time; for anyrod, rods from short to long, see anyrod_start). Its scores go
to runs/<stage>-seed<S>/eval.csv, and the best agent so far is kept there as
best.zip. At the end, the best agent's network is written as JSON, which
rl_policy.Policy runs in plain Python. A check then compares the two on
10,000 random states.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from rail_pendulum import Params
from rl_env import (MAX_DAMPING, MIN_BOB, PENDULUM_MASS, ROD_LENGTHS, SPREAD, STAGES,
                    RailPendulumEnv, rod_rate)
from rl_policy import A_MAX, CONTROL_DT, FILE_FORMAT, OBSERVATIONS, POLICIES, Policy

BUDGET = {"balance": 150_000, "swingup": 300_000, "anyrod": 1_500_000}  # decisions of 20 ms
NETWORK = {"balance": [64, 64], "swingup": [64, 64], "anyrod": [256, 256]}  # the actor's layers
CRITIC = [256, 256]         # the critics' layers (only for training)
EVAL_EVERY = {"balance": 10_000, "swingup": 10_000, "anyrod": 25_000}  # try the agent this often ...
EVAL_STARTS = {"balance": 20, "swingup": 20, "anyrod": 30}             # ... from this many starts ...
EVAL_SECONDS = {"balance": 10.0, "swingup": 15.0, "anyrod": 20.0}      # ... for this long each
EVAL_SEED = 10_000          # the starts are those of seeds EVAL_SEED, EVAL_SEED + 1, ...
UPRIGHT = math.radians(10)  # a success ends upright within 10° ...
HOLD = 3.0                  # ... for the last 3 s, without touching a bumper
THIRDS = ("short", "middle", "long")    # anyrod: success also for each third of its starts
RUNS = Path(__file__).resolve().parent / "runs"


def anyrod_start(k, n):
    """Fixed start k of n for trying the anyrod agent: (settings, state).
    The rods run from the shortest to the longest it trains on (L spaced
    evenly on a log scale), the 1.5 kg of the pendulum all in the bob, half
    in the rod or all in the rod, in turn; the starts are hanging near rest
    and anywhere, in turn, and the pivot damping is random."""
    rng = random.Random(f"anyrod-eval/{k}")
    lo, hi = ROD_LENGTHS
    p = Params(L=lo * (hi / lo) ** (k / max(1, n - 1)))
    share = (k % 3) / 2                       # of the mass in the rod: 0, 1/2 or 1
    p.m = max(MIN_BOB, (1 - share) * PENDULUM_MASS)
    p.M = PENDULUM_MASS - p.m
    p.gamma = rng.uniform(0.0, MAX_DAMPING)
    if k % 2 == 0:                            # hanging near rest
        state = (rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2),
                 rng.uniform(-math.radians(10), math.radians(10)), rng.uniform(-0.3, 0.3))
    else:                                     # anywhere
        w = 1.1 * rod_rate(p)
        state = (rng.uniform(-1.5, 1.5), rng.uniform(-1, 1), rng.uniform(-math.pi, math.pi),
                 rng.uniform(-w, w))
    return p, state


def try_agent(act, stage, starts=None, seconds=None, seed=EVAL_SEED):
    """Run act(observation) -> u from `starts` fixed starts of the stage, with
    pushes and varied settings. Returns a dict: the mean return, the
    fraction of successes, the mean time to upright of the successes [s],
    the fraction of runs that touched a bumper and, for anyrod, the
    fraction of successes in each third of the starts (short, middle and
    long rods)."""
    starts = starts or EVAL_STARTS[stage]
    env = RailPendulumEnv(stage, episode=seconds or EVAL_SECONDS[stage])
    hold = round(HOLD / CONTROL_DT)
    returns, wins, times, bumps = [], [], [], 0
    for k in range(starts):
        options = None
        if stage == "anyrod":
            p, state = anyrod_start(k, starts)
            options = {"params": p, "state": state}
        obs, _ = env.reset(seed=seed + k, options=options)
        total, up, done = 0.0, [], False
        while not done:
            obs, r, ended, out_of_time, info = env.step(act(obs))
            total += r
            up.append(abs(info["tilt"]) < UPRIGHT)
            done = ended or out_of_time
        returns.append(total)
        bumps += info["bumped"]
        won = not ended and all(up[-hold:])
        wins.append(won)
        if won:
            since = len(up)                 # the decision from which it stayed upright
            while since > 0 and up[since - 1]:
                since -= 1
            times.append(since * CONTROL_DT)
    out = {"eval_return": float(np.mean(returns)), "success": sum(wins) / starts,
           "time_to_upright": float(np.mean(times)) if times else math.nan,
           "bumper": bumps / starts}
    if stage == "anyrod":
        for j, name in enumerate(THIRDS):
            part = wins[j * starts // 3:(j + 1) * starts // 3]
            out[f"success_{name}"] = sum(part) / len(part)
    return out


class Progress(BaseCallback):
    """Every EVAL_EVERY decisions: try the agent, log it, keep the best."""

    def __init__(self, stage, folder):
        super().__init__()
        self.stage, self.folder = stage, folder
        self.fields = (("decisions", "minutes", "eval_return", "success", "time_to_upright",
                        "bumper", "train_return", "entropy_weight")
                       + (tuple(f"success_{name}" for name in THIRDS) if stage == "anyrod" else ()))
        self.best = None
        self.start = time.perf_counter()
        self.file = open(folder / "eval.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.writer(self.file)
        self.csv.writerow(self.fields)

    def _on_step(self):
        if self.num_timesteps % EVAL_EVERY[self.stage]:
            return True
        act = lambda obs: self.model.predict(obs, deterministic=True)[0]
        score = try_agent(act, self.stage)
        episodes = [ep["r"] for ep in self.model.ep_info_buffer]
        minutes = (time.perf_counter() - self.start) / 60
        score.update(decisions=self.num_timesteps, minutes=round(minutes, 2),
                     eval_return=round(score["eval_return"], 2),
                     time_to_upright=round(score["time_to_upright"], 3),
                     train_return=round(float(np.mean(episodes)) if episodes else math.nan, 2),
                     entropy_weight=round(float(self.model.log_ent_coef.exp().item()), 5))
        row = tuple(score[name] for name in self.fields)
        self.csv.writerow(row)
        self.file.flush()
        ret, success = score["eval_return"], score["success"]
        better = self.best is None or (success, ret) > (self.best["success"], self.best["eval_return"])
        if better:
            self.best = dict(zip(self.fields, row))
            self.model.save(self.folder / "best")
        thirds = ("   by length " + " ".join(f"{score[f'success_{name}']:4.0%}" for name in THIRDS)
                  if self.stage == "anyrod" else "")
        print(f"{self.num_timesteps:>9,} decisions  {minutes:6.1f} min   return {ret:6.1f}   "
              f"success {success:4.0%}{thirds}   upright after {score['time_to_upright']:5.2f} s   "
              f"bumper {score['bumper']:4.0%}" + ("   <- best so far" if better else ""), flush=True)
        return True

    def _on_training_end(self):
        self.file.close()


def as_floats(tensor):
    """A weight tensor as nested lists of the shortest decimals that give
    back the same float32 values."""
    return np.vectorize(lambda w: float(str(np.float32(w))), otypes=[object])(
        tensor.detach().cpu().numpy()).tolist()


def export(model, path, meta, version):
    """Write the actor network of a SAC model as a policy file, for
    observation version `version` (rl_policy.OBSERVATIONS). The actor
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
            "observation": list(OBSERVATIONS[version][0]), "observation_version": version,
            "a_max": A_MAX, "control_dt": CONTROL_DT, "layers": layers}
    path.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps({k: v for k, v in data.items() if k != "layers"}, indent=2,
                      ensure_ascii=False)[:-2]
    body = ",\n".join("    " + json.dumps(layer) for layer in layers)
    path.write_text(f'{head},\n  "layers": [\n{body}\n  ]\n}}\n', encoding="utf-8")


def check_export(model, path, version, n=10_000, seed=0):
    """The largest difference [m/s²] between the trained model and the
    exported file, run by rl_policy.Policy, over n random states."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-math.pi, math.pi, n)
    columns = [rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), np.cos(theta), np.sin(theta)]
    if version == 1:
        columns.append(rng.uniform(-1, 1, n))                   # omega/10
    else:
        columns += [rng.uniform(-2, 2, n), rng.uniform(-1.1, 1.2, n)]   # spin, ln l
    obs = np.stack(columns, axis=1).astype(np.float32)
    ours = model.predict(obs, deterministic=True)[0][:, 0]
    policy = Policy(path)
    theirs = np.array([policy.act([float(v) for v in row]) for row in obs])
    return float(A_MAX * np.max(np.abs(ours - theirs)))


def main():
    parser = argparse.ArgumentParser(description="Train an agent with SAC (see the top of this file).")
    parser.add_argument("stage", choices=sorted(BUDGET))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--episode", type=float, default=None)
    args = parser.parse_args()
    stage, seed, gamma = args.stage, args.seed, args.gamma
    if not 0 < gamma < 1:
        sys.exit(f"--gamma must lie between 0 and 1, not {gamma:g}")
    steps = args.steps or BUDGET[stage]
    out = args.out or POLICIES / f"{stage}.json"
    episode = args.episode or STAGES[stage]["episode"]
    version = STAGES[stage]["observation"]
    folder = RUNS / (f"{stage}-seed{seed}" + (f"-{episode:g}s" if args.episode else "")
                     + (f"-gamma{gamma:g}" if gamma != 0.99 else ""))
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)         # fastest for networks this small
    hidden = NETWORK[stage]
    network = " -> ".join(map(str, [len(OBSERVATIONS[version][0]), *hidden, 1])) + ", relu, tanh"

    print(f"Training {stage!r} with SAC for {steps:,} decisions ({steps * CONTROL_DT / 60:.0f} min "
          f"of simulated time), seed {seed}, gamma {gamma:g}, episodes of {episode:g} s, "
          f"network {network}. Log: {folder.relative_to(RUNS.parent)}/eval.csv", flush=True)
    model = SAC("MlpPolicy", RailPendulumEnv(stage, episode=episode), learning_rate=3e-4, buffer_size=1_000_000,
                learning_starts=10_000, batch_size=256, tau=0.005, gamma=gamma, train_freq=1,
                gradient_steps=1, ent_coef="auto",
                policy_kwargs=dict(net_arch=dict(pi=hidden, qf=CRITIC)),
                seed=seed, device="cpu", verbose=0)
    progress = Progress(stage, folder)
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=progress)
    minutes = (time.perf_counter() - start) / 60
    if progress.best is None:
        sys.exit(f"Trained for only {steps} decisions: no agent was tried "
                 f"(every {EVAL_EVERY[stage]:,}).")

    best = SAC.load(folder / "best", device="cpu")
    trained = {"algorithm": "SAC", "stable_baselines3": stable_baselines3.__version__,
               "torch": torch.__version__, "gymnasium": gymnasium.__version__,
               "decisions": steps, "seed": seed, "gamma": gamma, "episode_seconds": episode,
               "minutes": round(minutes, 1), "best_at": progress.best["decisions"],
               "network": network}
    if stage == "anyrod":
        trained["rods"] = {"L": list(ROD_LENGTHS), "pendulum_mass": PENDULUM_MASS,
                           "spread": SPREAD, "min_bob": MIN_BOB, "g": Params().g}
    best_row = progress.best
    evaluation = {"starts": EVAL_STARTS[stage], "seconds": EVAL_SECONDS[stage],
                  "success": best_row["success"], "return": best_row["eval_return"],
                  "time_to_upright": best_row["time_to_upright"], "bumper": best_row["bumper"],
                  **{name: best_row[name] for name in progress.fields if name.startswith("success_")}}
    meta = {"name": stage, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "trained": trained, "evaluation": evaluation}
    export(best, out, meta, version)
    gap = check_export(best, out, version)
    print(f"Done in {minutes:.1f} min. The best agent (after {progress.best['decisions']:,} decisions, "
          f"success {progress.best['success']:.0%}) is saved as {out}.\n"
          f"Check: the file and the trained model differ by at most {gap:.2e} m/s² "
          f"over 10,000 random states.", flush=True)


if __name__ == "__main__":
    main()
