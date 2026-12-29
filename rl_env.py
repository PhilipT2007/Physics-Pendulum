"""
The pendulum on a rail as a reinforcement-learning environment (Gymnasium),
for rl_train.py. It needs the .venv (numpy and gymnasium), see the README.

The agent sees observe(s) or observe_rod(s) from rl_policy.py (five or six
numbers) and answers with u between -1 and 1. The motor then accelerates the
cart at A_MAX * u for CONTROL_DT (20 physics steps of 1 ms), exactly as
rail_controls.py runs a control: the same DrivenRailPendulum, stepped the
same way as run_steps in rail_pendulum.py. Then the agent is paid reward(),
and looks again.

Three stages (STAGES):
  balance   starts within 30° of upright
  swingup   starts hanging near rest, or anywhere at all
  anyrod    as swingup, or spinning fast, on any rod: L from 0.5 to 3 m
            and any split of the mass between bob and rod. The agent is
            told the rod: it sees observe_rod(s), six numbers
An episode lasts 10 s (anyrod: 15 s) and ends early only when the cart
touches a bumper. (Ending it also when the rod tipped past 45° taught the
agent to race the cart into a bumper rather than let the rod fall, because
that ended the episode a little later.)

In balance and swingup every episode gets its own settings (the masses and
the rod length vary by ±20%, the pivot damping lies between 0 and 0.1 1/s);
in anyrod see random_rod(). In all three, random pushes like the arrow keys
of the live window disturb the cart.
"""

import math
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rail_pendulum import DrivenRailPendulum, Params, RAIL_HALF
from rl_policy import A_MAX, CONTROL_DT, MIN_G, OBSERVATIONS, rod_length
from pendulum import wrap_angle

STAGES = {
    # episode: how long an episode lasts [s]; observation: the version the agent sees
    "balance": dict(episode=10.0, observation=1),
    "swingup": dict(episode=10.0, observation=1),
    "anyrod": dict(episode=15.0, observation=2),
}
SPREAD = 0.2                 # the masses and the rod length vary by ±20% ...
MAX_DAMPING = 0.1            # ... and the pivot damping between 0 and this [1/s]
PUSH_EVERY = 3.0             # a push comes about this often, at random [s] ...
PUSH_LENGTH = (0.1, 0.4)     # ... and lasts between these [s]
ROD_LENGTHS = (0.5, 3.0)     # anyrod: the rod length L, log-uniform between these [m] ...
PENDULUM_MASS = 1.5          # ... the pendulum's mass m + M, ±20% [kg] ...
MIN_BOB = 0.1                # ... split at random between rod and bob, at least this in the bob [kg]
CALM = 0.7                   # anyrod's calm term: exp(-CALM (omega/omega0)^2), today's for the default rod


def reward(x, theta, omega, u, omega0=None):
    """What the agent is paid after each decision, between 0 and 1: upright,
    centred on the rail, calm (not spinning) and gentle (little effort).
    With omega0 (anyrod) the spin counts in the rod's own unit
    sqrt(g/l), so that calm means the same for every rod; for the default
    rod that is the same as without."""
    upright = 0.5 * (1 - math.cos(theta))           # 1 at the top, 0 hanging down
    centred = 1 - 0.5 * (x / RAIL_HALF) ** 2        # 1 in the middle, 1/2 at a bumper
    if omega0 is None:
        calm = 0.5 * (1 + math.exp(-omega * omega / 10))    # 1 at rest, -> 1/2 spinning fast
    else:
        calm = 0.5 * (1 + math.exp(-CALM * (omega / omega0) ** 2))
    gentle = 1 - 0.2 * u * u                        # 1 for u = 0, 0.8 at full acceleration
    return upright * centred * calm * gentle


def rod_rate(p):
    """omega0 = sqrt(g / l) [rad/s]: how fast the rod falls from upright, and
    (on a fixed pivot) the angular frequency of its small swings."""
    return math.sqrt(max(p.g, MIN_G) / rod_length(p))


def tilt(theta):
    """The angle from upright [rad], between -pi and pi."""
    return wrap_angle(theta - math.pi)


class RailPendulumEnv(gym.Env):
    """Swing up and balance the pendulum on a rail, by moving the cart.

    stage      "balance", "swingup" or "anyrod" (see STAGES)
    pushes     disturb the cart with random arrow-key pushes
    randomize  vary the settings from episode to episode
    episode    how long an episode lasts [s]; the stage's length by default

    reset(options={"state": (x, v, theta, omega), "params": Params(...)})
    starts from a given state and settings instead of random ones.
    """

    metadata = {"render_modes": []}

    def __init__(self, stage="swingup", pushes=True, randomize=True, episode=None):
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}: one of {', '.join(STAGES)}")
        self.stage = stage
        self.pushes = pushes
        self.randomize = randomize
        self.episode = STAGES[stage]["episode"] if episode is None else episode
        names, self.observe = OBSERVATIONS[STAGES[stage]["observation"]]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(names),),
                                            dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.sim = None

    # ---- episodes -------------------------------------------------------

    def random_params(self):
        rng, p = self.np_random, Params()
        if self.randomize and self.stage == "anyrod":
            return self.random_rod()
        if self.randomize:
            for name in ("mc", "m", "M", "L"):
                setattr(p, name, getattr(p, name) * rng.uniform(1 - SPREAD, 1 + SPREAD))
            p.gamma = rng.uniform(0.0, MAX_DAMPING)
        return p

    def random_rod(self):
        """anyrod's settings: a rod of any length L between ROD_LENGTHS (more
        short ones than long ones: log-uniform), a pendulum of 1.5 kg ±20%
        whose mass is split at random between rod and bob, the cart 1 kg
        ±20% and the pivot damping between 0 and MAX_DAMPING."""
        rng, p = self.np_random, Params()
        lo, hi = ROD_LENGTHS
        p.L = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        mass = PENDULUM_MASS * rng.uniform(1 - SPREAD, 1 + SPREAD)
        p.m = max(MIN_BOB, (1 - rng.uniform(0.0, 1.0)) * mass)
        p.M = mass - p.m
        p.mc *= rng.uniform(1 - SPREAD, 1 + SPREAD)
        p.gamma = rng.uniform(0.0, MAX_DAMPING)
        return p

    def random_start(self, p):
        """(x, v, theta, omega) to start from, for the stage and the settings p."""
        rng = self.np_random
        if self.stage == "anyrod":
            w0, kind = rod_rate(p), rng.random()
            if kind < 0.4:              # hanging near rest
                return (rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2),
                        rng.uniform(-math.radians(15), math.radians(15)), rng.uniform(-0.3, 0.3))
            spin = 1.1 if kind < 0.8 else 3.0     # anywhere, or spinning like a throw
            return (rng.uniform(-1.5, 1.5), rng.uniform(-1, 1), rng.uniform(-math.pi, math.pi),
                    rng.uniform(-spin * w0, spin * w0))
        if self.stage == "balance":
            lean = rng.uniform(-math.radians(30), math.radians(30))
            return (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), math.pi + lean,
                    rng.uniform(-0.5, 0.5))
        if rng.random() < 0.5:          # hanging near rest
            return (rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2),
                    rng.uniform(-math.radians(15), math.radians(15)), rng.uniform(-0.3, 0.3))
        return (rng.uniform(-1.5, 1.5), rng.uniform(-1, 1), rng.uniform(-math.pi, math.pi),
                rng.uniform(-3, 3))     # anywhere

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        p = replace(options["params"]) if options.get("params") else self.random_params()
        self.sim = sim = DrivenRailPendulum(p)
        sim.set_state(*(options.get("state") or self.random_start(p)))
        self.omega0 = rod_rate(p) if self.stage == "anyrod" else None
        sim.cart_accel = 0.0
        self.every = max(1, round(CONTROL_DT / p.dt))   # physics steps per decision
        self.n = round(self.episode / p.dt)             # physics steps per episode
        self.i = 0                                      # physics steps so far
        self.push_on = self.push_off = None
        if self.pushes:
            self.plan_push()
        return self.observation(), {}

    def plan_push(self):
        """When the next random push starts and stops (in physics steps),
        and which way it goes."""
        rng, dt = self.np_random, self.sim.p.dt
        self.push_on = self.i + max(1, round(rng.exponential(PUSH_EVERY) / dt))
        self.push_off = self.push_on + round(rng.uniform(*PUSH_LENGTH) / dt)
        self.push_dir = 1 if rng.random() < 0.5 else -1

    def observation(self):
        return np.array(self.observe(self.sim), dtype=np.float32)

    # ---- one decision ---------------------------------------------------

    def step(self, action):
        u = float(np.clip(action[0], -1.0, 1.0))
        sim, dt = self.sim, self.sim.p.dt
        sim.cart_accel = A_MAX * u
        bumped = False
        for _ in range(self.every):
            if self.i == self.push_on:
                sim.push = self.push_dir
            elif self.i == self.push_off:
                sim.push = 0
                self.plan_push()
            sim.t = self.i * dt        # as run_steps: i * dt, not a running sum
            sim.step(dt)
            self.i += 1
            if abs(sim.x) > RAIL_HALF:
                bumped = True          # the cart touched a bumper: the episode ends
                break
        r = reward(sim.x, sim.theta, sim.omega, u, self.omega0)
        info = {"bumped": bumped, "tilt": tilt(sim.theta), "x": sim.x}
        return self.observation(), r, bumped, self.i >= self.n, info
