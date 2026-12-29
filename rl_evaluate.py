"""
How well do ideas from rail_controls.py swing the pendulum up and keep it
upright? Made for the trained agents (swingup, balance, anyrod) and their
yardstick (classic), but it takes any idea:

    python3.13 rl_evaluate.py swingup classic           100 runs per test
    python3.13 rl_evaluate.py balance --runs 200
    python3.13 rl_evaluate.py swingup classic --json results.json
    python3.13 rl_evaluate.py swingup classic --show hanging pushed 17
    python3.13 rl_evaluate.py anyrod swingup classic --rods
    python3.13 rl_evaluate.py anyrod --rod 2.5 bob --show hanging pushed 3

--show evaluates nothing: it replays run 17 of the test "hanging, pushed" in
the replay window, first for swingup and then, when you close that window,
for classic. The table of results lists which runs failed.

Every idea gets the same seeded random starts, of three kinds:

  hanging    hanging near rest: within 10° of straight down, |omega| <= 0.3
             rad/s, the cart within 0.5 m of the middle
  anywhere   any angle, |omega| <= 3 rad/s, the cart within 1.5 m of the middle
  near top   within 30° of upright, |omega| <= 0.5 rad/s, the cart within 1 m

and each start is run twice:

  calm       the default settings, and nobody touches the cart
  pushed     the masses and the rod length changed by up to ±20%, pivot
             damping up to 0.1 1/s, and random pushes like the arrow keys of
             the live window: about one every 3 s, lasting 0.1 to 0.4 s

A run lasts 15 s and is simulated just as the replay window would simulate it
(DrivenRailPendulum, read_control and run_steps from rail_pendulum.py). It
succeeds if the rod is within 10° of upright for the last 3 s and the cart
never touched a bumper.

--rods runs the same starts on other rods instead: every rod length in
ROD_LENGTHS (0.5 to 3 m), each with the pendulum's 1.5 kg split three ways
(SPLITS: all in the bob, the default third in the rod, all in the rod but
0.1 kg), 10 runs per start kind, 25 s each (long rods swing up more slowly).
Here "pushed" means the pushes and the damping, with the rod exactly as
listed. --rod L SPLIT runs only the rod of length L [m] with that split; with
--show it replays a run of it.

Only the standard library is needed.
"""

import argparse
import json
import math
import multiprocessing
import os
import random
import statistics
import sys
import time
from dataclasses import replace

from rail_pendulum import (DrivenRailPendulum, Params, RAIL_HALF, Recording, State, as_control,
                           read_control, run_steps)
from rl_policy import rod_length

DURATION = 15.0                 # each run [s]
UPRIGHT = math.radians(10)      # a success ends within 10° of upright ...
HOLD = 3.0                      # ... for the last 3 s, and never touches a bumper
SPREAD, MAX_DAMPING = 0.2, 0.1  # the "pushed" settings: ±20%, damping 0 to 0.1 1/s
PUSH_EVERY, PUSH_LENGTH = 3.0, (0.1, 0.4)   # the "pushed" pushes [s]
STARTS = ("hanging", "anywhere", "near top")
CONDITIONS = ("calm", "pushed")
SEED = 20_260_000               # run k of every test starts from seed SEED + k

ROD_LENGTHS = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)   # --rods: these rod lengths [m] ...
SPLITS = {"bob": 0.0, "default": 1 / 3, "rod": 1.0}  # ... the share of the mass in the rod ...
SPLIT_WORDS = {"bob": "the mass in the bob", "default": "the default split",
               "rod": "the mass in the rod"}
PENDULUM_MASS, MIN_BOB = 1.5, 0.1   # ... of a 1.5 kg pendulum, with at least 0.1 kg in the bob
ROD_DURATION = 25.0             # each run of --rods [s]
ROD_RUNS = 10                   # runs per start kind, condition and rod


def start_state(kind, rng):
    """(x, v, theta, omega) for a start of the given kind."""
    if kind == "hanging":
        return (rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2),
                rng.uniform(-math.radians(10), math.radians(10)), rng.uniform(-0.3, 0.3))
    if kind == "anywhere":
        return (rng.uniform(-1.5, 1.5), rng.uniform(-1, 1), rng.uniform(-math.pi, math.pi),
                rng.uniform(-3, 3))
    lean = rng.uniform(-math.radians(30), math.radians(30))
    return (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), math.pi + lean, rng.uniform(-0.5, 0.5))


def rod_params(L, split):
    """The settings of a rod of the --rods test: length L [m], the 1.5 kg of
    the pendulum split as SPLITS[split] says, everything else the default."""
    p = Params(L=L)
    p.m = max(MIN_BOB, (1 - SPLITS[split]) * PENDULUM_MASS)
    p.M = PENDULUM_MASS - p.m
    return p


def rod_name(rod):
    """'L = 2.5 m, the mass in the bob' for the rod (2.5, "bob")."""
    return f"L = {rod[0]:g} m, {SPLIT_WORDS[rod[1]]}"


def pushes(rng, n, dt):
    """A list of (timestep, push) changes: random arrow-key pushes."""
    changes, i = [], 0
    while True:
        i += max(1, round(rng.expovariate(1 / PUSH_EVERY) / dt))
        if i >= n:
            return changes
        way = 1 if rng.random() < 0.5 else -1
        changes.append((i, way))
        i += round(rng.uniform(*PUSH_LENGTH) / dt)
        changes.append((i, 0))


def run_one(job):
    """One run of one idea: (idea, start kind, condition, k, rod) -> results."""
    return run_test(*job)[0]


def run_test(name, kind, condition, k, rod=None, keep=False):
    """Run k of a test of one idea: (results, Recording). rod: None for the
    default rod, or (L, split) for a rod of the --rods test. The Recording
    has only the first and last states, or with keep every timestep, to
    replay."""
    import rail_controls        # here, so that every worker process has its own controls
    rng = random.Random(f"{SEED + k}/{kind}")       # the same start for every idea ...
    state = start_state(kind, rng)
    p = Params() if rod is None else rod_params(*rod)
    duration = DURATION if rod is None else ROD_DURATION
    plan = []
    if condition == "pushed" and rod is None:
        world = random.Random(f"{SEED + k}/{kind}/pushed")   # ... and the same pushes
        for attr in ("mc", "m", "M", "L"):
            setattr(p, attr, getattr(p, attr) * world.uniform(1 - SPREAD, 1 + SPREAD))
        p.gamma = world.uniform(0.0, MAX_DAMPING)
        plan = pushes(world, round(duration / p.dt), p.dt)
    elif condition == "pushed":
        world = random.Random(f"{SEED + k}/{kind}/rods")     # the rod stays as it is
        p.gamma = world.uniform(0.0, MAX_DAMPING)
        plan = pushes(world, round(duration / p.dt), p.dt)
    control = as_control(rail_controls.IDEAS[name]["control"])
    sim = DrivenRailPendulum(p)
    sim.set_state(*state)
    n = round(duration / p.dt)
    every = 1 if keep else n
    where = "" if rod is None else rod_name(rod) + ", "
    rec = Recording(f"{name}, {where}{kind}, {condition}, run {k}" if keep else name,
                    replace(p), p.dt * every)
    track = {"far": 0.0, "bumped": False, "last_down": -1}
    nxt = 0

    def drive(i):
        nonlocal nxt
        far = abs(sim.x)
        track["far"] = max(track["far"], far)
        if far > RAIL_HALF:
            track["bumped"] = True
        if abs(math.remainder(sim.theta - math.pi, 2 * math.pi)) >= UPRIGHT:
            track["last_down"] = i
        while nxt < len(plan) and plan[nxt][0] <= i:
            sim.push = plan[nxt][1]
            nxt += 1
        t = i * p.dt
        sim.cart_accel = read_control(control, t, State(t, sim.x, sim.v, sim.theta, sim.omega, p))

    run_steps(sim, n, every, drive, rec)
    up_from = (track["last_down"] + 1) * p.dt        # upright from then to the end
    success = not track["bumped"] and duration - up_from >= HOLD - 1e-9
    return dict(idea=name, start=kind, condition=condition, k=k, rod=rod, success=success,
                upright_after=up_from if success else None, far=track["far"],
                bumped=track["bumped"]), rec


def describe(r):
    """One run's results, in words."""
    if r["success"]:
        how = f"succeeded, upright from {r['upright_after']:.2f} s on"
    else:
        how = "failed: " + ("the cart hit a bumper" if r["bumped"] else "not upright for the last 3 s")
    return f"{how}; the cart went out to {r['far']:.2f} m"


def show_runs(ideas, kind, condition, k, rod=None):
    """Replay run k of one test, for each idea in turn."""
    from rail_pendulum import Replay, cancel_pending, make_root
    for name in ideas:
        result, rec = run_test(name, kind, condition, k, rod, keep=True)
        print(f"{rec.name}: {describe(result)}.")
        print(rec.summary())
        import rail_controls
        root = make_root()
        Replay(root, rec, map_control=rail_controls.IDEAS[name]["control"])
        root.mainloop()
        cancel_pending(root)


def summarise(results):
    """The results of the runs of one test, in a few numbers."""
    wins = [r for r in results if r["success"]]
    times = [r["upright_after"] for r in wins]
    return dict(runs=len(results), success=len(wins) / len(results),
                upright_after_median=statistics.median(times) if times else None,
                upright_after_p90=sorted(times)[int(0.9 * (len(times) - 1))] if times else None,
                far_median=statistics.median(r["far"] for r in results),
                far_max=max(r["far"] for r in results),
                bumped=sum(r["bumped"] for r in results) / len(results))


def run_all(jobs):
    """Run the jobs on all but one of the processor cores."""
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    print(f"{len(jobs)} runs on {workers} processes ...", flush=True)
    start = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_one, jobs, chunksize=4)
    print(f"done in {time.perf_counter() - start:.0f} s.\n")
    return results


def list_failed(failed, how):
    """Print the failed runs: (label, run numbers) for each test."""
    failed = [f for f in failed if f[1]]
    if not failed:
        return
    print(f"Failed runs (replay one with {how}):")
    for label, ks in failed:
        more = f" ... ({len(ks)} in all)" if len(ks) > 12 else ""
        print(f"  {label} " + " ".join(map(str, ks[:12])) + more)
    print()


def default_test(args):
    """The test on the default rod: a table by start kind and condition."""
    jobs = [(name, kind, condition, k, None) for name in args.ideas for kind in args.starts
            for condition in CONDITIONS for k in range(args.runs)]
    print(f"Runs of {DURATION:g} s.", end=" ")
    results = run_all(jobs)
    summary = {}
    head = (f"{'idea':<9} {'start':<9} {'condition':<9} {'success':>7}  {'upright after':>13}  "
            f"{'cart max |x|':>12}  {'bumper':>6}")
    print(head + "\n" + "-" * len(head))
    for name in args.ideas:
        for kind in args.starts:
            for condition in CONDITIONS:
                s = summarise([r for r in results if (r["idea"], r["start"], r["condition"])
                               == (name, kind, condition)])
                summary.setdefault(name, {}).setdefault(kind, {})[condition] = s
                after = "—" if s["upright_after_median"] is None else f"{s['upright_after_median']:.2f} s"
                print(f"{name:<9} {kind:<9} {condition:<9} {s['success']:>7.0%}  {after:>13}  "
                      f"{s['far_median']:>10.2f} m  {s['bumped']:>6.0%}")
        print()
    list_failed([(f"{name:<9} {kind:<9} {condition:<7}",
                  [r["k"] for r in results if not r["success"] and
                   (r["idea"], r["start"], r["condition"]) == (name, kind, condition)])
                 for name in args.ideas for kind in args.starts for condition in CONDITIONS],
                "--show KIND CONDITION RUN, near top as near-top")
    print(f"success: within {math.degrees(UPRIGHT):.0f}° of upright for the last {HOLD:g} s, "
          f"no bumper. Upright after: the median of the successes. Cart max |x|: the median "
          f"of the largest |x| in each run.")
    return {"duration": DURATION, "runs": args.runs, "summary": summary}


def rods_test(args, rods):
    """The test on other rods: a table by rod length and split for each idea."""
    jobs = [(name, kind, condition, k, rod) for name in args.ideas for rod in rods
            for kind in args.starts for condition in CONDITIONS for k in range(args.runs)]
    print(f"Runs of {ROD_DURATION:g} s on {len(rods)} rods.", end=" ")
    results = run_all(jobs)
    summary = {}
    splits = [s for s in SPLITS if any(rod[1] == s for rod in rods)]
    lengths = sorted({rod[0] for rod in rods})
    per_cell = len(args.starts) * args.runs
    for name in args.ideas:
        mine = [r for r in results if r["idea"] == name]
        print(f"{name}: success in {per_cell} runs per cell ({args.runs} per start kind)")
        head = f"{'L [m]':>6}  " + "  ".join(f"{split + ' (l [m])':>19}" for split in splits)
        sub = f"{'':>6}  " + "  ".join(f"{'calm':>12} {'pushed':>6}" for _ in splits)
        print(head + "\n" + sub + "\n" + "-" * len(head))
        for L in lengths:
            cells = []
            for split in splits:
                if (L, split) not in rods:
                    cells.append(" " * 19)
                    continue
                ell = rod_length(rod_params(L, split))
                entry = summary.setdefault(name, {}).setdefault(f"{L:g}/{split}", {
                    "L": L, "split": split, "rod_share": SPLITS[split], "l": round(ell, 4)})
                shown = []
                for condition in CONDITIONS:
                    s = summarise([r for r in mine if r["rod"] == (L, split)
                                   and r["condition"] == condition])
                    entry[condition] = s
                    shown.append(f"{s['success']:>4.0%}")
                cells.append(f"({ell:4.2f}) {shown[0]:>5} {shown[1]:>6}")
            print(f"{L:>6g}  " + "  ".join(f"{c:>19}" for c in cells))
        overall = {condition: summarise([r for r in mine if r["condition"] == condition])
                   for condition in CONDITIONS}
        summary[name]["all"] = overall
        times = [r["upright_after"] for r in mine if r["success"]]
        after = f"upright after {statistics.median(times):.2f} s (median)" if times else "no success"
        print(f"all rods: calm {overall['calm']['success']:.0%}, pushed "
              f"{overall['pushed']['success']:.0%}, {after}, bumper "
              f"{sum(r['bumped'] for r in mine) / len(mine):.0%}\n")
    lines = []
    for name in args.ideas:
        for rod in rods:
            parts = []
            for kind in args.starts:
                for condition in CONDITIONS:
                    ks = [r["k"] for r in results if not r["success"] and
                          (r["idea"], r["rod"], r["start"], r["condition"]) == (name, rod, kind, condition)]
                    if ks:
                        more = " ..." if len(ks) > 6 else ""
                        parts.append(f"{kind.replace(' ', '-')} {condition} "
                                     + " ".join(map(str, ks[:6])) + more)
            if parts:
                lines.append(f"  {name:<8} --rod {rod[0]:<4g} {rod[1]:<8} " + "; ".join(parts))
    if lines:
        print("Failed runs (replay one with --rod L SPLIT --show KIND CONDITION RUN):")
        print("\n".join(lines) + "\n")
    print(f"success: within {math.degrees(UPRIGHT):.0f}° of upright for the last {HOLD:g} s of "
          f"{ROD_DURATION:g}, no bumper. l: the rod's equivalent length I/S. Pushed: random "
          f"pushes and pivot damping up to {MAX_DAMPING:g} 1/s, the rod as listed.")
    return {"duration": ROD_DURATION, "runs": args.runs, "starts": args.starts, "rods": summary}


def main():
    parser = argparse.ArgumentParser(description="Test ideas from rail_controls.py (see the top of this file).")
    parser.add_argument("ideas", nargs="+", help="idea names, e.g. swingup classic")
    parser.add_argument("--runs", type=int, default=None,
                        help=f"runs per start kind and condition (default 100, with --rods {ROD_RUNS})")
    parser.add_argument("--starts", nargs="+", default=list(STARTS), choices=STARTS, metavar="KIND",
                        help="which kinds of start: hanging, anywhere, near top")
    parser.add_argument("--rods", action="store_true",
                        help="test on rods from 0.5 to 3 m with three splits of the mass")
    parser.add_argument("--rod", nargs=2, metavar=("L", "SPLIT"),
                        help="test (or with --show replay) only the rod of length L [m] with "
                             "SPLIT (bob, default or rod) of the mass in the rod")
    parser.add_argument("--json", help="also write the summaries to this file")
    parser.add_argument("--show", nargs=3, metavar=("KIND", "CONDITION", "RUN"),
                        help="replay one run instead, e.g. --show hanging pushed 17 "
                             "(KIND: hanging, anywhere or near-top; CONDITION: calm or pushed)")
    args = parser.parse_args()
    import rail_controls
    unknown = [name for name in args.ideas if name not in rail_controls.IDEAS]
    if unknown:
        sys.exit(f"No idea called {', '.join(map(repr, unknown))}. The ideas are: "
                 f"{', '.join(rail_controls.IDEAS)}")
    rods = None
    if args.rod:
        try:
            L, split = float(args.rod[0]), args.rod[1]
        except ValueError:
            L, split = None, None
        if L is None or not 0 < L <= 10 or split not in SPLITS:
            sys.exit(f"--rod takes a length in metres and a split ({', '.join(SPLITS)}), "
                     "e.g. --rod 2.5 bob")
        rods = [(L, split)]
    elif args.rods:
        rods = [(L, split) for L in ROD_LENGTHS for split in SPLITS]
    for name in args.ideas:      # a missing policy file: say so now, not in every worker
        control = rail_controls.IDEAS[name]["control"]
        if hasattr(control, "load"):
            try:
                control.load()
            except (OSError, ValueError) as err:
                sys.exit(f"{name}: {err}")
    if args.show and args.rods and not args.rod:
        sys.exit("--show replays one run of one rod: give the rod with --rod L SPLIT, "
                 "e.g. --rod 2.5 bob --show hanging pushed 3")
    if args.show:
        kind, condition, k = args.show
        kind = kind.replace("-", " ").replace("_", " ")
        if kind not in STARTS or condition not in CONDITIONS or not k.isdigit():
            sys.exit("--show takes a start kind (hanging, anywhere or near-top), a condition "
                     "(calm or pushed) and a run number (0, 1, 2, ...), e.g. --show hanging pushed 17")
        show_runs(args.ideas, kind, condition, int(k), rods[0] if rods else None)
        return

    if args.runs is None:
        args.runs = ROD_RUNS if rods else 100
    out = rods_test(args, rods) if rods else default_test(args)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"Saved the summaries as {args.json}.")


if __name__ == "__main__":
    main()
