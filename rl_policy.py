"""
A trained policy as a control for the pendulum on a rail (rail_controls.py).

A reinforcement-learning agent (trained by rl_train.py) looks at the state
every CONTROL_DT seconds and picks the cart's acceleration, which the motor
holds until it looks again. This file holds what training and the running
controller share, so that the two can never disagree:

  observe(s)   the five numbers the agent sees
  A_MAX        the largest acceleration it may ask for [m/s²]
  CONTROL_DT   how often it decides [s]
  Policy       a trained network, saved in policies/, as a control(t, s)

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
OBSERVATION = ("x/2.5", "v/5", "cos theta", "sin theta", "omega/10")
OBSERVATION_VERSION = 1   # change it with observe(): a policy file for another one is refused

POLICIES = Path(__file__).resolve().parent / "policies"
FILE_FORMAT = "rail_pendulum policy"


def observe(s):
    """The five numbers the agent sees, from a State (or a simulation: any
    object with x, v, theta and omega). The angle goes in as cos and sin,
    because theta itself jumps from +pi to -pi exactly at upright."""
    return (s.x / X_SCALE, s.v / V_SCALE, math.cos(s.theta), math.sin(s.theta),
            s.omega / OMEGA_SCALE)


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
    if data.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError(f"{path} was trained on observation version "
                         f"{data.get('observation_version')!r}, but observe() is version "
                         f"{OBSERVATION_VERSION}: train it again")
    return data


class Policy:
    """A trained network as a control(t, s) for rail_controls.py.

    Every control_dt seconds (CONTROL_DT, unless its file says otherwise)
    it looks at the state and asks for the acceleration a_max * u, where u
    = network(observe(s)) lies between -1 and 1. In between it holds that
    value, just as the motor did in training. It works out which 20 ms
    period a timestep falls in from t, so it is right in simulate(), in the
    replay window and in the live window, and it starts afresh when the
    time goes back (a reset).

    The file is read on first use, so rail_controls.py can list a policy
    that has not been trained yet."""

    def __init__(self, path):
        path = Path(path)
        self.path = path if path.is_absolute() else Path(__file__).resolve().parent / path
        self.data = None
        self.net = None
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

    def act(self, obs) -> float:
        """u, between -1 and 1, for one observation (five numbers)."""
        if self.net is None:
            self.load()
        return self.net(obs)[0]

    def accel_at(self, s) -> float:
        """The acceleration it would ask for in state s [m/s²], without
        holding anything: for the phase map (rail_map.py), which asks
        thousands of states while the policy drives the cart."""
        if self.net is None:
            self.load()
        return self.a_max * self.net.quick(observe(s))[0]

    def __call__(self, t, s):
        if self.net is None:
            self.load()
        dt = s.params.dt
        i = round(t / dt)                               # the timestep: t = i * dt
        k = i // max(1, round(self.control_dt / dt))    # the decision period it falls in
        if k != self.period or self.step is None or i < self.step:
            self.accel = self.a_max * self.net(observe(s))[0]
            self.period = k
        self.step = i
        return self.accel
