"""
A trained policy as a control for the pendulum on a rail (rail_controls.py).

A reinforcement-learning agent (trained by rl_train.py) looks at the state
every CONTROL_DT seconds and picks the cart's acceleration, which the motor
holds until it looks again. This file holds what training and the running
controller share, so that the two can never disagree:

  observe(s)      the five numbers the agents for one rod see (balance, swingup)
  observe_rod(s)  the six numbers the agent for any rod sees (anyrod): the
                  same, with the spin in the rod's own unit, and the rod
  A_MAX           the largest acceleration it may ask for [m/s²]
  CONTROL_DT      how often it decides [s]
  Policy          a trained network, saved in policies/, as a control(t, s)

It uses only the standard library: running a policy needs nothing
installed. Training (rl_env.py, rl_train.py) needs the .venv with
Stable-Baselines3, see the README.
"""

import json
import math
from pathlib import Path

A_MAX = 10.0          # the largest cart acceleration the agent may ask for [m/s²], about 1 g
CONTROL_DT = 0.02     # the agent decides every 20 ms; the motor holds its choice in between
X_SCALE = 2.5         # the inputs are scaled to about ±1: x by the rail's half-length [m],
V_SCALE = 5.0         # ... v [m/s]
OMEGA_SCALE = 10.0    # ... and omega [rad/s]
MIN_G = 0.01          # observe_rod treats a weaker gravity as this [m/s²], so g = 0 is no error

POLICIES = Path(__file__).resolve().parent / "policies"
FILE_FORMAT = "rail_pendulum policy"


def observe(s):
    """The five numbers the agents for one rod see, from a State (or a
    simulation: any object with x, v, theta and omega). The angle goes in as
    cos and sin, because theta itself jumps from +pi to -pi exactly at
    upright."""
    return (s.x / X_SCALE, s.v / V_SCALE, math.cos(s.theta), math.sin(s.theta),
            s.omega / OMEGA_SCALE)


def rod_length(p):
    """The rod's equivalent length l = I/S [m], from Params: the length of a
    simple pendulum (all its mass in the bob) that swings just like it.
    While the motor moves the cart, the swing obeys
        theta'' = -(g sin theta + a cos theta) / l - gamma omega,
    so the rod length L and the masses m and M only matter through l. It
    lies between 2/3 L (all the mass in the rod) and L (all in the bob)."""
    S = (p.m + p.M / 2) * p.L                   # as RailPendulum.mass_moment
    I = p.m * p.L ** 2 + p.M * p.L ** 2 / 3     # as RailPendulum.inertia
    return I / S


def observe_rod(s):
    """The six numbers the agent for any rod sees, from a State (its params
    are the settings) or a simulation (its p): x, v and the angle as in
    observe(), then

      omega / (2 omega0)   the spin in the rod's own unit, omega0 =
                           sqrt(g / l): for every rod, 1 at the bottom of a
                           swing that just reaches the top
      ln(l / 1 m)          which rod: -1.0 for the shortest it was trained
                           on (L = 0.5 m, the mass in the rod), +1.1 for the
                           longest (L = 3 m, the mass in the bob)"""
    p = s.params if hasattr(s, "params") else s.p
    ell = rod_length(p)
    omega0 = math.sqrt(max(p.g, MIN_G) / ell)
    return (s.x / X_SCALE, s.v / V_SCALE, math.cos(s.theta), math.sin(s.theta),
            s.omega / (2 * omega0), math.log(ell))


# What each observation version is, and the function that makes it. A policy
# file says which version it was trained on; a file for an unknown one is
# refused. Change a function only together with its version number.
OBSERVATIONS = {
    1: (("x/2.5", "v/5", "cos theta", "sin theta", "omega/10"), observe),
    2: (("x/2.5", "v/5", "cos theta", "sin theta", "omega/(2 sqrt(g/l))", "ln(l / 1 m)"),
        observe_rod),
}


ACTIVATIONS = {
    "relu": lambda h: [z if z > 0.0 else 0.0 for z in h],
    "tanh": lambda h: [math.tanh(z) for z in h],
    "linear": lambda h: h,
}


class Network:
    """A small fully connected network, evaluated in plain Python.

    Each layer is (weights, biases, activation): weights holds one row per
    output. A row is summed one product at a time, starting from its bias,
    so the result does not depend on the Python version (sum() rounds
    differently since Python 3.12)."""

    def __init__(self, layers):
        self.layers = [(tuple(map(tuple, w)), tuple(b), ACTIVATIONS[act]) for w, b, act in layers]

    def __call__(self, inputs):
        h = list(inputs)
        for weights, biases, activation in self.layers:
            out = []
            for row, total in zip(weights, biases):
                for w, z in zip(row, h):
                    total += w * z
                out.append(total)
            h = activation(out)
        return h

    def quick(self, inputs):
        """The same, about 3 times faster with math.sumprod (Python 3.12 and
        later), but rounded differently in the last digits: for pictures such
        as the phase map, not for controlling."""
        if not hasattr(math, "sumprod"):
            return self(inputs)
        h = list(inputs)
        for weights, biases, activation in self.layers:
            h = activation([math.sumprod(row, h) + bias for row, bias in zip(weights, biases)])
        return h


def load_policy_file(path):
    """Read a policy file (see rl_train.export). Returns its JSON data.
    Raises ValueError, saying what is wrong, if it is not one."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{path} is not a policy file ({err})") from None
    if not isinstance(data, dict) or data.get("format") != FILE_FORMAT:
        raise ValueError(f"{path} is not a policy file of the pendulum on a rail")
    if data.get("version") != 1:
        raise ValueError(f"{path} is version {data.get('version')!r} of the format, "
                         "but this program reads version 1")
    version = data.get("observation_version")
    if version not in OBSERVATIONS:
        raise ValueError(f"{path} was trained on observation version {version!r}, but this "
                         f"program knows only versions {', '.join(map(str, OBSERVATIONS))}: "
                         "train it again")
    inputs = len(OBSERVATIONS[version][0])
    try:
        width = len(data["layers"][0]["weights"][0])
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"{path} has no network in it") from None
    if width != inputs:
        raise ValueError(f"the network in {path} takes {width} inputs, but observation "
                         f"version {version} has {inputs}")
    return data


class Policy:
    """A trained network as a control(t, s) for rail_controls.py.

    Every control_dt seconds (CONTROL_DT, unless its file says otherwise)
    it looks at the state and asks for the acceleration a_max * u, where u
    = network(observation) lies between -1 and 1. In between it holds that
    value, just as the motor did in training. It works out which 20 ms
    period a timestep falls in from t, so it is right in simulate(), in the
    replay window and in the live window, and it starts afresh when the
    time goes back (a reset). The observation is the one its file was
    trained on (OBSERVATIONS): observe(s) for an agent for one rod,
    observe_rod(s), which also reads the settings, for the agent for any rod.

    The file is read on first use, so rail_controls.py can list a policy
    that has not been trained yet."""

    def __init__(self, path):
        path = Path(path)
        self.path = path if path.is_absolute() else Path(__file__).resolve().parent / path
        self.data = None
        self.net = None
        self.observe = None     # the observation function of its file
        self.period = None      # the decision period of the action held now
        self.step = None        # the last timestep it was asked at
        self.accel = 0.0

    def load(self):
        if not self.path.is_file():
            raise FileNotFoundError(
                f"{self.path.name} is missing from {self.path.parent.name}/: train it first "
                f"with  .venv/bin/python rl_train.py {self.path.stem}  (see the README)")
        self.data = load_policy_file(self.path)
        self.net = Network([(layer["weights"], layer["bias"], layer["activation"])
                            for layer in self.data["layers"]])
        self.a_max = float(self.data["a_max"])
        self.control_dt = float(self.data["control_dt"])
        self.observe = OBSERVATIONS[self.data["observation_version"]][1]

    @property
    def reads_settings(self) -> bool:
        """Does it look at the settings (the rod), so that its answers change
        when a slider moves? False if its file cannot be read."""
        try:
            if self.net is None:
                self.load()
        except (OSError, ValueError):
            return False
        return self.observe is not observe

    def act(self, obs) -> float:
        """u, between -1 and 1, for one observation (the numbers its
        observation function makes)."""
        if self.net is None:
            self.load()
        return self.net(obs)[0]

    def accel_at(self, s) -> float:
        """The acceleration it would ask for in state s [m/s²], without
        holding anything: for the phase map (rail_map.py), which asks
        thousands of states while the policy drives the cart."""
        if self.net is None:
            self.load()
        return self.a_max * self.net.quick(self.observe(s))[0]

    def __call__(self, t, s):
        if self.net is None:
            self.load()
        dt = s.params.dt
        i = round(t / dt)                               # the timestep: t = i * dt
        k = i // max(1, round(self.control_dt / dt))    # the decision period it falls in
        if k != self.period or self.step is None or i < self.step:
            self.accel = self.a_max * self.net(self.observe(s))[0]
            self.period = k
        self.step = i
        return self.accel
