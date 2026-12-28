"""
How well do ideas from rail_controls.py swing the pendulum up and keep it
upright? Made for the trained agents (swingup, balance) and their yardstick
(classic), but it takes any idea:

    python3.13 rl_evaluate.py swingup classic           100 runs per test
    python3.13 rl_evaluate.py balance --runs 200
    python3.13 rl_evaluate.py swingup classic --json results.json
    python3.13 rl_evaluate.py swingup classic --show hanging pushed 17

The last one evaluates nothing: it replays run 17 of the test "hanging,
pushed" in the replay window, first for swingup and then, when you close that
window, for classic. The table of results lists which runs failed.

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
never touched a bumper. Only the standard library is needed.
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

DURATION = 15.0                 # each run [s]
UPRIGHT = math.radians(10)      # a success ends within 10° of upright ...
HOLD = 3.0                      # ... for the last 3 s, and never touches a bumper
SPREAD, MAX_DAMPING = 0.2, 0.1  # the "pushed" settings: ±20%, damping 0 to 0.1 1/s
PUSH_EVERY, PUSH_LENGTH = 3.0, (0.1, 0.4)   # the "pushed" pushes [s]
STARTS = ("hanging", "anywhere", "near top")
CONDITIONS = ("calm", "pushed")
SEED = 20_260_000               # run k of every test starts from seed SEED + k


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
    """One run of one idea: (idea, start kind, condition, k) -> results."""
    return run_test(*job)[0]


def run_test(name, kind, condition, k, keep=False):
    """Run k of a test of one idea: (results, Recording). The Recording has
    only the first and last states, or with keep every timestep, to replay."""
    import rail_controls        # here, so that every worker process has its own controls
    rng = random.Random(f"{SEED + k}/{kind}")       # the same start for every idea ...
    state = start_state(kind, rng)
    p = Params()
    plan = []
    if condition == "pushed":
        world = random.Random(f"{SEED + k}/{kind}/pushed")   # ... and the same pushes
        for attr in ("mc", "m", "M", "L"):
            setattr(p, attr, getattr(p, attr) * world.uniform(1 - SPREAD, 1 + SPREAD))
        p.gamma = world.uniform(0.0, MAX_DAMPING)
        plan = pushes(world, round(DURATION / p.dt), p.dt)
    control = as_control(rail_controls.IDEAS[name]["control"])
    sim = DrivenRailPendulum(p)
    sim.set_state(*state)
    n = round(DURATION / p.dt)
    every = 1 if keep else n
    rec = Recording(f"{name}, {kind}, {condition}, run {k}" if keep else name, replace(p), p.dt * every)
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
    success = not track["bumped"] and DURATION - up_from >= HOLD - 1e-9
    return dict(idea=name, start=kind, condition=condition, k=k, success=success,
                upright_after=up_from if success else None, far=track["far"],
                bumped=track["bumped"]), rec


def describe(r):
    """One run's results, in words."""
    if r["success"]:
        how = f"succeeded, upright from {r['upright_after']:.2f} s on"
    else:
        how = "failed: " + ("the cart hit a bumper" if r["bumped"] else "not upright for the last 3 s")
    return f"{how}; the cart went out to {r['far']:.2f} m"


def show_runs(ideas, kind, condition, k):
    """Replay run k of one test, for each idea in turn."""
    from rail_pendulum import Replay, cancel_pending, make_root
    for name in ideas:
        result, rec = run_test(name, kind, condition, k, keep=True)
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


def main():
    parser = argparse.ArgumentParser(description="Test ideas from rail_controls.py (see the top of this file).")
    parser.add_argument("ideas", nargs="+", help="idea names, e.g. swingup classic")
    parser.add_argument("--runs", type=int, default=100, help="runs per start kind and condition")
    parser.add_argument("--starts", nargs="+", default=list(STARTS), choices=STARTS, metavar="KIND",
                        help="which kinds of start: hanging, anywhere, near top")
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
    for name in args.ideas:      # a missing policy file: say so now, not in every worker
        control = rail_controls.IDEAS[name]["control"]
        if hasattr(control, "load"):
            try:
                control.load()
            except (OSError, ValueError) as err:
                sys.exit(f"{name}: {err}")
    if args.show:
        kind, condition, k = args.show
        kind = kind.replace("-", " ").replace("_", " ")
        if kind not in STARTS or condition not in CONDITIONS or not k.isdigit():
            sys.exit("--show takes a start kind (hanging, anywhere or near-top), a condition "
                     "(calm or pushed) and a run number (0, 1, 2, ...), e.g. --show hanging pushed 17")
        show_runs(args.ideas, kind, condition, int(k))
        return

    jobs = [(name, kind, condition, k) for name in args.ideas for kind in args.starts
            for condition in CONDITIONS for k in range(args.runs)]
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    print(f"{len(jobs)} runs of {DURATION:g} s on {workers} processes ...", flush=True)
    start = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        results = pool.map(run_one, jobs, chunksize=8)
    print(f"done in {time.perf_counter() - start:.0f} s.\n")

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
    failed = [(name, kind, condition, [r["k"] for r in results if not r["success"] and
                                       (r["idea"], r["start"], r["condition"]) == (name, kind, condition)])
              for name in args.ideas for kind in args.starts for condition in CONDITIONS]
    failed = [f for f in failed if f[3]]
    if failed:
        print("Failed runs (replay one with --show KIND CONDITION RUN, near top as near-top):")
        for name, kind, condition, ks in failed:
            more = f" ... ({len(ks)} in all)" if len(ks) > 12 else ""
            print(f"  {name:<9} {kind:<9} {condition:<7} " + " ".join(map(str, ks[:12])) + more)
        print()
    print(f"success: within {math.degrees(UPRIGHT):.0f}° of upright for the last {HOLD:g} s, "
          f"no bumper. Upright after: the median of the successes. Cart max |x|: the median "
          f"of the largest |x| in each run.")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"duration": DURATION, "runs": args.runs, "summary": summary}, f, indent=1)
        print(f"Saved the summaries as {args.json}.")


if __name__ == "__main__":
    main()
