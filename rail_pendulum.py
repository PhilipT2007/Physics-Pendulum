"""
Pendulum on a rail.

The pendulum from pendulum.py (a bob on a rigid rod that has its own mass),
but its pivot is a cart that slides without friction along a horizontal
rail. When the pendulum swings one way the cart moves the other way, so the
centre of mass (CM) of the whole system never moves sideways unless
something pushes it. Stiff springs at both ends of the rail bounce the cart
back.

Display: tkinter (standard library, no extra installs).
  - Left:  rail, bumpers, cart, pendulum, trail and the centre of mass.
  - Right: angle theta(t), cart position x(t), energy, horizontal momentum.
  - Below: sliders for every parameter.

Controls:
  Drag the cart       pull it along the rail (through a stiff invisible spring)
  Drag elsewhere      grab the bob; release to let go. Release while still
                      moving the mouse to throw it: it keeps spinning as fast
                      as you turned it (up to 15 rad/s)
  Left / Right        push the cart while the key is held
  M                   the phase map in place of the graphs (also the Map
                      button, see rail_map.py); click or drag on it to put
                      the pendulum there, with the cart at rest in the middle
  Space               pause / resume
  R                   reset (also the Reset button); the centre of mass starts
                      in the middle of the rail
  S                   save the run as a replay file (also the Save button)
  Esc                 quit

Replay files: everything you do in a run is recorded (a run starts at a
reset, or when you let go of the bob). Save writes the run so far to a
replay file, recordings/run-1.json (then run-2, ...); the Replay button
shows it in a replay window, with graphs of the whole run, play/pause and
a time slider. To replay a saved run later:

    python3 rail_pendulum.py run-1          (or: python3 rail_controls.py run-1)

The replay is simulated again from what you did, timestep by timestep, so it
is exactly the run you saw.

Programming the cart: rail_controls.py holds "ideas", each with a control
that sets the cart's acceleration (a list of steps, or a function of the
state). This file simulates an idea and replays it (the Replay window), or
runs it live in the window above, where you can still disturb it (and save
that run too).

How it is simulated is explained in docs/rail_pendulum_explainer.html.
"""

import bisect
import inspect
import json
import math
import os
import re
import shlex
import sys
import time
import tkinter as tk
import traceback
from array import array
from collections import namedtuple
from dataclasses import dataclass, field, replace
from pathlib import Path

from widgets import ClickButton
from falling_particle import BG, FG, DIM, GRID, PARTICLE, Y_COLOR, V_COLOR
from pendulum import Plot, SEGMENT_POOL, nice_step, wrap_angle
from rail_map import TRAIL_S as MAP_TRAIL_S, PhaseMap


# --------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------

RAIL_HALF = 2.5        # the cart touches a bumper when its centre is at x = ±2.5 m
BUMPER_K = 4000.0      # bumper spring stiffness [N/m]
BUMPER_SUBSTEPS = 10   # smaller timesteps at a bumper, where the force jumps on
GRAB_OMEGA = 12.0      # stiffness of the mouse spring, as a frequency [rad/s]
GRAB_REACH = 0.4       # how far past a bumper the mouse may pull [m]
PUSH_ACCEL = 4.0       # arrow-key force per kg of total mass [m/s^2]


@dataclass
class Params:
    mc: float = 1.0              # cart mass [kg]
    m: float = 1.0               # bob mass [kg]
    M: float = 0.5               # rod mass [kg] (uniform rod)
    L: float = 1.5               # rod length [m]
    g: float = 9.81              # gravitational acceleration [m/s^2]
    gamma: float = 0.0           # pivot damping [1/s]
    theta0: float = math.radians(60)   # start angle [rad], 0 = hanging down
    v0: float = 0.0              # start velocity of the whole system [m/s]
    dt: float = 0.001            # physics timestep [s]


class RailPendulum:
    """Cart of mass mc on a frictionless rail, carrying a pendulum: a uniform
    rod of mass M and length L with a point mass m at its end.

    Coordinates: x = cart position [m], theta = angle from straight down
    [rad], positive when the bob is to the right of the cart.
    """

    def __init__(self, p: Params):
        self.p = p
        self.grab_target = None    # x the mouse pulls the cart towards, or None
        self.push = 0              # -1, 0 or +1 from the arrow keys
        self.reset()

    def reset(self):
        """Start from theta0 with the centre of mass in the middle of the rail,
        everything moving together at v0 (so the pendulum starts at rest
        relative to the cart)."""
        x0 = -self.mass_moment * math.sin(self.p.theta0) / self.total_mass
        self.set_state(x0, self.p.v0, self.p.theta0, 0.0)

    def set_state(self, x, v, theta, omega):
        self.t = 0.0
        self.x, self.v = x, v
        self.theta, self.omega = wrap_angle(theta), omega

    # ---- mass properties ---------------------------------------------------

    @property
    def total_mass(self) -> float:
        """Mt: everything that moves sideways with the cart."""
        return self.p.mc + self.p.M + self.p.m

    @property
    def mass_moment(self) -> float:
        """S = (m + M/2) L: mass times distance below the pivot, summed."""
        return (self.p.m + self.p.M / 2) * self.p.L

    @property
    def inertia(self) -> float:
        """I = m L^2 + M L^2 / 3: moment of inertia about the pivot."""
        return self.p.m * self.p.L ** 2 + self.p.M * self.p.L ** 2 / 3

    # ---- forces ------------------------------------------------------------

    @staticmethod
    def bumper_force(x: float) -> float:
        """A stiff spring pushes back once the cart passes x = ±RAIL_HALF."""
        over = abs(x) - RAIL_HALF
        if over <= 0:
            return 0.0
        return -math.copysign(BUMPER_K * over, x)

    def external_force(self, x: float, v: float) -> float:
        """Every horizontal force on the cart from outside the system."""
        F = self.bumper_force(x)
        Mt = self.total_mass
        if self.grab_target is not None:
            # The mouse pulls through a spring with damping. It is scaled by
            # the total mass so the cart feels equally stiff whatever it weighs.
            w = GRAB_OMEGA
            F += Mt * w * w * (self.grab_target - x) - 2 * Mt * w * v
        F += self.push * PUSH_ACCEL * Mt
        return F

    # ---- equations of motion ----------------------------------------------

    def accelerations(self, x, v, theta, omega):
        """Solve the two coupled equations of motion for (x'', theta''):

            [ Mt        S cos(th) ] [x'' ]   [ S sin(th) omega^2 + F          ]
            [ S cos(th) I         ] [th''] = [ -S g sin(th) - gamma I omega   ]

        The 2x2 system is solved with Cramer's rule. Its determinant
        Mt*I - (S cos th)^2 is at least mc*I, so it is never zero.
        """
        p = self.p
        Mt, S, I = self.total_mass, self.mass_moment, self.inertia
        s, c = math.sin(theta), math.cos(theta)
        r1 = S * s * omega ** 2 + self.external_force(x, v)
        r2 = -S * p.g * s - p.gamma * I * omega
        det = Mt * I - (S * c) ** 2
        a_x = (I * r1 - S * c * r2) / det
        a_th = (Mt * r2 - S * c * r1) / det
        return a_x, a_th

    def derivative(self, state):
        x, v, theta, omega = state
        a_x, a_th = self.accelerations(x, v, theta, omega)
        return (v, a_x, omega, a_th)

    def step(self, dt: float):
        """Advance one timestep. The bumper force switches on abruptly, which
        RK4 (built for smooth forces) handles poorly, so at or near a bumper
        the step is split into BUMPER_SUBSTEPS smaller ones."""
        if abs(self.x) + 2 * abs(self.v) * dt > RAIL_HALF:
            h = dt / BUMPER_SUBSTEPS
            for _ in range(BUMPER_SUBSTEPS):
                self.rk4(h)
        else:
            self.rk4(dt)

    def rk4(self, dt: float):
        """One RK4 step on the state (x, v, theta, omega)."""
        s0 = (self.x, self.v, self.theta, self.omega)
        k1 = self.derivative(s0)
        k2 = self.derivative(tuple(a + 0.5 * dt * b for a, b in zip(s0, k1)))
        k3 = self.derivative(tuple(a + 0.5 * dt * b for a, b in zip(s0, k2)))
        k4 = self.derivative(tuple(a + dt * b for a, b in zip(s0, k3)))
        x, v, theta, omega = (a + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
                              for a, b1, b2, b3, b4 in zip(s0, k1, k2, k3, k4))
        self.x, self.v = x, v
        self.theta, self.omega = wrap_angle(theta), omega
        self.t += dt

    # ---- measured quantities -----------------------------------------------

    @property
    def kinetic(self) -> float:
        Mt, S, I = self.total_mass, self.mass_moment, self.inertia
        return (0.5 * Mt * self.v ** 2 + S * math.cos(self.theta) * self.v * self.omega
                + 0.5 * I * self.omega ** 2)

    @property
    def potential(self) -> float:
        """Gravity (zero when hanging straight down) plus bumper springs."""
        grav = self.mass_moment * self.p.g * (1 - math.cos(self.theta))
        over = max(0.0, abs(self.x) - RAIL_HALF)
        return grav + 0.5 * BUMPER_K * over ** 2

    @property
    def energy(self) -> float:
        return self.kinetic + self.potential

    @property
    def momentum(self) -> float:
        """Total horizontal momentum. Only an outside force can change it."""
        return self.total_mass * self.v + self.mass_moment * math.cos(self.theta) * self.omega

    def centre_of_mass(self):
        """(x, y) of the whole system's centre of mass; y = 0 at the rail, up +."""
        S, Mt = self.mass_moment, self.total_mass
        return (self.x + S * math.sin(self.theta) / Mt, -S * math.cos(self.theta) / Mt)

    def bob_position(self):
        L = self.p.L
        return (self.x + L * math.sin(self.theta), -L * math.cos(self.theta))

    @property
    def small_angle_period(self) -> float:
        """Period of small swings with no outside forces:
        T = 2 pi sqrt((I - S^2/Mt) / (S g))."""
        if self.p.g <= 0:
            return math.inf
        S, I, Mt = self.mass_moment, self.inertia, self.total_mass
        return 2 * math.pi * math.sqrt((I - S * S / Mt) / (S * self.p.g))


# --------------------------------------------------------------------------
# Programmed control: a motor moves the cart
# --------------------------------------------------------------------------

class DrivenRailPendulum(RailPendulum):
    """RailPendulum whose cart can be moved by a motor.

    cart_accel is the acceleration the motor gives the cart [m/s^2], or None
    when the motor is off: then the cart runs free, exactly as in
    RailPendulum. The motor pushes with whatever force that takes, however
    the pendulum swings. Bumpers, the mouse and the arrow keys push on top of
    it, so at the rail ends (or when you disturb it) the cart stops following
    cart_accel exactly.
    """

    def __init__(self, p: Params):
        self.cart_accel = None
        super().__init__(p)

    def swing_acceleration(self, theta, omega, a):
        """theta'' while the cart accelerates at exactly a: the second
        equation of motion with x'' = a, i.e. a pendulum whose pivot is
        being accelerated."""
        p = self.p
        S, I = self.mass_moment, self.inertia
        return (-S * p.g * math.sin(theta) - p.gamma * I * omega
                - S * math.cos(theta) * a) / I

    def accelerations(self, x, v, theta, omega):
        a = self.cart_accel
        if a is None:
            return super().accelerations(x, v, theta, omega)
        a_th = self.swing_acceleration(theta, omega, a)
        # Other outside forces F (bumpers, mouse, keys) add to both
        # accelerations just as they do for the free cart: the equations are
        # linear, and F on its own gives (I F, -S cos(theta) F) / det.
        Mt, S, I = self.total_mass, self.mass_moment, self.inertia
        c = math.cos(theta)
        det = Mt * I - (S * c) ** 2
        F = self.external_force(x, v)
        return a + I * F / det, a_th - S * c * F / det

    def motor_force(self) -> float:
        """How hard the motor pushes the cart right now [N]. This is the first
        equation of motion, Mt x'' + S cos(th) th'' = S sin(th) omega^2 + F,
        with x'' = cart_accel and th'' from swing_acceleration."""
        a = self.cart_accel
        if a is None:
            return 0.0
        theta, omega = self.theta, self.omega
        a_th = self.swing_acceleration(theta, omega, a)
        S = self.mass_moment
        return (self.total_mass * a + S * math.cos(theta) * a_th
                - S * math.sin(theta) * omega ** 2)

    def hand_force(self) -> float:
        """How hard you push the cart right now [N]: the mouse spring and the
        arrow keys (external_force without the bumpers)."""
        if self.grab_target is None and not self.push:
            return 0.0
        return self.external_force(self.x, self.v) - self.bumper_force(self.x)

    @property
    def driven_period(self) -> float:
        """Period of small swings while the motor drives the cart. The cart
        then moves as told whatever the pendulum does, like a fixed pivot:
        T = 2 pi sqrt(I / (S g)). (A free cart swings faster, see
        small_angle_period.)"""
        if self.p.g <= 0:
            return math.inf
        return 2 * math.pi * math.sqrt(self.inertia / (self.mass_moment * self.p.g))


class State(namedtuple("State", "t x v theta omega params")):
    """What a control function sees: the system at time t (read-only).

    t [s]; x, v cart position [m] and velocity [m/s]; theta the rod angle
    [rad] (0 = hanging straight down, + = bob to the right of the cart);
    omega its rate of change [rad/s]; params the run's Params. The
    properties below are worked out from those.
    """
    __slots__ = ()

    @property
    def theta_deg(self) -> float:
        """The rod angle in degrees."""
        return math.degrees(self.theta)

    @property
    def height(self) -> float:
        """How high the bob is above its lowest point [m]."""
        return self.params.L * (1 - math.cos(self.theta))

    @property
    def swing_height(self) -> float:
        """How high the bob would swing up (above its lowest point) if the
        cart moved at a steady speed from now on [m]: the energy of the swing,
        as seen from the cart, turned into a height."""
        p = self.params
        if p.g <= 0:
            return math.inf
        S = (p.m + p.M / 2) * p.L              # as RailPendulum.mass_moment
        I = p.m * p.L ** 2 + p.M * p.L ** 2 / 3     # as RailPendulum.inertia
        energy = 0.5 * I * self.omega ** 2 + S * p.g * (1 - math.cos(self.theta))
        return energy * p.L / (S * p.g)

    @property
    def bob_x(self) -> float:
        """Bob position along the rail [m]."""
        return self.x + self.params.L * math.sin(self.theta)

    @property
    def bob_y(self) -> float:
        """Bob height relative to the rail [m] (negative below it)."""
        return -self.params.L * math.cos(self.theta)

    @property
    def bob_vx(self) -> float:
        """Bob velocity along the rail [m/s]."""
        return self.v + self.params.L * math.cos(self.theta) * self.omega

    @property
    def bob_vy(self) -> float:
        """Bob velocity upwards [m/s]."""
        return self.params.L * math.sin(self.theta) * self.omega

    @property
    def swing_period(self) -> float:
        """Period of small swings while the motor drives the cart [s]. The
        motor moves the cart as told whatever the pendulum does, so the
        pendulum swings as on a fixed pivot: 2 pi sqrt(I / (S g)). (On a free
        cart it swings faster, see RailPendulum.small_angle_period.)"""
        p = self.params
        if p.g <= 0:
            return math.inf
        S = (p.m + p.M / 2) * p.L
        I = p.m * p.L ** 2 + p.M * p.L ** 2 / 3
        return 2 * math.pi * math.sqrt(I / (S * p.g))


class ControlError(Exception):
    """A control function failed, or returned something that is not an
    acceleration."""


def as_control(control):
    """Make anything an idea may give as its control callable as control(t, s):
    a function of (t, s), a function of t alone, a list of steps (see
    steps()), a constant acceleration, or None (motor always off)."""
    if control is None or isinstance(control, (int, float)):
        value = control
        return lambda t, s: value
    if isinstance(control, (list, tuple)):
        return steps(control)
    if not callable(control):
        raise TypeError(f"a control must be a function or a list of steps, not {control!r}")
    try:
        params = list(inspect.signature(control).parameters.values())
    except (TypeError, ValueError):
        return control
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(positional) == 1 and not any(p.kind == p.VAR_POSITIONAL for p in params):
        return lambda t, s: control(t)
    return control


def read_control(control, t, state):
    """Ask the control for the cart's acceleration at time t: a number
    [m/s^2], or None for motor off."""
    try:
        a = control(t, state)
    except Exception as err:
        raise ControlError(f"the control failed at t = {t:.3f} s with "
                           f"{type(err).__name__}: {err}") from err
    if a is None:
        return None
    try:
        a = float(a)
    except (TypeError, ValueError):
        raise ControlError(f"the control returned {a!r} at t = {t:.3f} s, but it must "
                           "return an acceleration in m/s² (or None)") from None
    if not math.isfinite(a):
        raise ControlError(f"the control returned {a} at t = {t:.3f} s")
    return a


def map_answer(control, params):
    """For the phase map (rail_map.py): answer(theta, omega), the cart
    acceleration control asks for in that state with the cart at rest in the
    middle, or None if there is no control. A Policy answers without holding
    anything (Policy.accel_at); any other control is asked as at t = 0."""
    if control is None:
        return None
    if hasattr(control, "accel_at"):
        return lambda theta, omega: control.accel_at(State(0.0, 0.0, 0.0, theta, omega, params))
    control = as_control(control)
    return lambda theta, omega: read_control(control, 0.0,
                                             State(0.0, 0.0, 0.0, theta, omega, params))


def steps(table, repeat=False):
    """Make a control from a list of steps (duration [s], acceleration
    [m/s^2]). Each acceleration is held for its duration, one after the
    other; an acceleration of None switches the motor off for that step.
    After the last step the motor switches off, unless repeat=True, which
    starts the list again."""
    ends, values = [], []
    end = 0.0
    for duration, accel in table:
        if duration < 0:
            raise ValueError(f"a step cannot last a negative time: {duration}")
        end += duration
        ends.append(end)
        values.append(None if accel is None else float(accel))
    if repeat and end <= 0:
        raise ValueError("steps(..., repeat=True) needs steps that take some time")

    def control(t, s=None):
        if repeat:
            t -= end * math.floor((t + 1e-9) / end)
        # The step t falls in. The 1e-9 s of slack makes a step that ends at
        # 1.0 s give way to the next one at t = 1.0 s despite rounding.
        i = bisect.bisect_right(ends, t + 1e-9)
        if i < len(values):
            return values[i]
        return values[0] if repeat else None

    return control


@dataclass
class Idea:
    """One programmed run: a control, how long to simulate it [s] and the
    settings. See rail_controls.py."""
    name: str
    control: object
    duration: float = 10.0
    params: Params = field(default_factory=Params)

    def __post_init__(self):
        if self.params is None:
            self.params = Params()


MAX_SAMPLES = 100_000     # a Recording keeps every timestep up to this many


class Recording:
    """Everything that happened in a simulated run, sampled every dt seconds
    (and at its end)."""

    def __init__(self, name, params, dt, fourth="motor"):
        self.name = name
        self.params = params      # the settings at the start
        self.dt = dt
        self.fourth = fourth      # the replay's 4th graph: "motor" (acceleration) or "momentum"
        self.t, self.x, self.v, self.theta, self.omega = [], [], [], [], []
        self.accel = []           # cart acceleration asked for [m/s^2], None = motor off
        self.force = []           # force of the motor on the cart [N]
        self.work = []            # work done by the motor so far [J]
        self.grab = []            # where the mouse pulled the cart to [m], None = it did not
        self.push = []            # the arrow keys: -1 (left), 0 or +1 (right)
        self.hand = []            # your force on the cart, by mouse and arrow keys [N]
        self.hand_work = []       # work done by it so far [J]
        self.ke, self.pe = [], []  # kinetic and potential energy [J]
        self.momentum = []        # horizontal momentum [kg·m/s]
        self.setting_from = []    # from these samples on, a slider had changed ...
        self.setting_params = []  # ... the settings to these
        self.grabs = 0            # how often the bob was grabbed and let go
        self.jumps = 0.0          # energy that grabbing the bob and the sliders added [J]
        self.recorded = False     # simulated again from a live run (simulate_take)
        self.end_exact = None     # ... and then: did it end exactly where the live run did?
        self.wall_time = 0.0      # how long the computer took [s]

    def add(self, sim, force, work, hand, hand_work):
        self.t.append(sim.t)
        self.x.append(sim.x)
        self.v.append(sim.v)
        self.theta.append(sim.theta)
        self.omega.append(sim.omega)
        self.accel.append(sim.cart_accel)
        self.force.append(force)
        self.work.append(work)
        self.grab.append(sim.grab_target)
        self.push.append(sim.push)
        self.hand.append(hand)
        self.hand_work.append(hand_work)
        self.ke.append(sim.kinetic)
        self.pe.append(sim.potential)
        self.momentum.append(sim.momentum)

    def __len__(self):
        return len(self.t)

    @property
    def duration(self) -> float:
        return self.t[-1]

    def index(self, t) -> int:
        """The sample nearest to time t."""
        return max(0, min(len(self.t) - 1, int(round(t / self.dt))))

    def params_at(self, i) -> Params:
        """The settings at sample i (the sliders may have changed them)."""
        k = bisect.bisect_right(self.setting_from, i)
        return self.setting_params[k - 1] if k else self.params

    def summary(self) -> str:
        """A few lines about the run, for the terminal."""
        n = len(self.t)
        hits = sum(1 for k in range(1, n) if abs(self.x[k]) > RAIL_HALF >= abs(self.x[k - 1]))
        flips = sum(1 for k in range(1, n) if abs(self.theta[k] - self.theta[k - 1]) > math.pi)
        swing = math.degrees(max(abs(th) for th in self.theta))
        on = [abs(a) for a in self.accel if a is not None]
        e0, e1 = self.ke[0] + self.pe[0], self.ke[-1] + self.pe[-1]
        work, hand_work = self.work[-1], self.hand_work[-1]
        dragged = sum(1 for x in self.grab if x is not None) * self.dt
        pushed = sum(1 for k in self.push if k) * self.dt
        changed = [words for name, words in LIVE_SETTINGS.items()
                   if any(getattr(q, name) != getattr(self.params, name)
                          for q in self.setting_params)]

        def times(k):
            return f"{k} time" + ("" if k == 1 else "s")

        def metres(v):
            return f"{round(v, 2) + 0.0:+.2f} m"      # + 0.0 turns -0.00 into +0.00

        bumps = f"hit a bumper {times(hits)}" if hits else "never reached a bumper"
        over = f", went over the top {times(flips)}" if flips else ""
        again = "again " if self.recorded else ""
        lines = [f'"{self.name}": {self.duration:g} s simulated {again}in {self.wall_time:.2f} s',
                 f"  cart    x between {metres(min(self.x))} and {metres(max(self.x))}, {bumps}",
                 f"  swing   largest angle {swing:.1f}°{over}"]
        if self.fourth == "motor":
            if on:
                lines.append(f"  motor   on for {len(on) * self.dt:.2f} s, largest acceleration "
                             f"{max(on):.2f} m/s², largest force {max(map(abs, self.force)):.2f} N")
            else:
                lines.append("  motor   always off")
        you = []
        if dragged:
            you.append(f"pulled the cart with the mouse for {dragged:.2f} s")
        if pushed:
            you.append(f"pushed it with the arrow keys for {pushed:.2f} s")
        if you:
            you[-1] += f" (largest force {max(map(abs, self.hand)):.1f} N)"
        if self.grabs:
            you.append(f"grabbed the bob {times(self.grabs)}")
        if changed:
            you.append("changed the " + ", the ".join(changed))
        for k, text in enumerate(you):
            lines.append(("  you     " if k == 0 else "          ") + text)
        energy = f"  energy  {e0:.3f} J at the start, {e1:.3f} J at the end"
        doers = [("the motor", work)] if self.fourth == "motor" else []
        if dragged or pushed:
            doers.append(("you", hand_work))
        if doers:
            energy += "; " + " and ".join(f"{who} did {w:+.3f} J" for who, w in doers) + " of work"
        lines.append(energy)
        # Moving a slider changes the energy at once, except for the damping.
        jolted = any(getattr(q, name) != getattr(self.params, name)
                     for q in self.setting_params for name in LIVE_SETTINGS if name != "gamma")
        if self.grabs or jolted:
            what = " and ".join((["grabbing the bob"] if self.grabs else [])
                                + (["the sliders"] if jolted else []))
            lines.append(f"          {what} changed it by {self.jumps:+.3f} J")
        if max([self.params.gamma] + [q.gamma for q in self.setting_params]) > 0:
            heat = e0 + work + hand_work + self.jumps - e1
            lines.append(f"          pivot damping turned {heat:.3f} J into heat")
        if self.end_exact is not None:
            lines.append("  check   the replay ends exactly where the live run ended"
                         if self.end_exact else
                         "  check   the replay does NOT end where the live run ended"
                         " (was the file edited, or the program changed?)")
        return "\n".join(lines)


def simulate(control, duration=10.0, params=None, name="run") -> Recording:
    """Simulate `duration` seconds with the cart driven by `control` (see
    rail_controls.py) and return the Recording. The control is read at the
    start of every timestep and held during it, like a digital controller."""
    p = replace(params) if params is not None else Params()
    control = as_control(control)
    sim = DrivenRailPendulum(p)
    n = max(1, int(round(duration / p.dt)))
    every = math.ceil(n / MAX_SAMPLES)       # 1: every timestep is kept
    n = every * math.ceil(n / every)
    rec = Recording(name, p, p.dt * every)

    def drive(_):
        t = sim.t
        sim.cart_accel = read_control(control, t, State(t, sim.x, sim.v, sim.theta,
                                                        sim.omega, p))

    run_steps(sim, n, every, drive, rec)
    return rec


def run_steps(sim, n, every, drive, rec):
    """Take n timesteps of sim (a DrivenRailPendulum). Before timestep i,
    drive(i) sets what pushes the cart during it: the motor, the mouse, the
    arrow keys. Every every-th state, and the last, goes into the Recording
    rec."""
    dt = sim.p.dt
    work = hand_work = 0.0
    start = time.perf_counter()
    for i in range(n + 1):
        sim.t = i * dt      # i * dt, not a running sum: step ends land exactly
        drive(i)
        force, hand = sim.motor_force(), sim.hand_force()
        if i % every == 0 or i == n:
            rec.add(sim, force, work, hand, hand_work)
        if i == n:
            break
        touched = sim.grab_target is not None or sim.push
        v_before, omega_before = sim.v, sim.omega
        energy_before = sim.energy if touched else 0.0
        sim.step(dt)
        # Work done by the motor during the step (trapezoidal rule).
        motor_work = 0.5 * dt * (force * v_before + sim.motor_force() * sim.v)
        work += motor_work
        if touched:
            # Your work: whatever changed the energy apart from the motor and
            # the pivot damping (the bumper springs are part of the energy).
            # Exact even when you yank the cart, unlike the trapezoidal rule.
            w0, w1 = omega_before, sim.omega
            heat = sim.p.gamma * sim.inertia * dt * (w0 * w0 + w0 * w1 + w1 * w1) / 3
            hand_work += sim.energy - energy_before - motor_work + heat
    rec.wall_time = time.perf_counter() - start


# --------------------------------------------------------------------------
# Replay files: live runs, recorded
# --------------------------------------------------------------------------

RECORDINGS = Path(__file__).resolve().parent / "recordings"   # where Save puts replay files
FILE_FORMAT = "rail_pendulum replay file"
LIVE_SETTINGS = {"mc": "cart mass", "m": "bob mass", "M": "rod mass", "L": "rod length",
                 "g": "gravity", "gamma": "pivot damping"}  # what sliders change during a run
STATE_NAMES = ("x", "v", "theta", "omega")
MAX_TAKE_STEPS = 3_600_000    # a run is recorded for an hour at most (with dt = 1 ms)


class Take:
    """What drove one live run, timestep by timestep: the settings and the
    state it started from, what you did with the mouse, the arrow keys and
    the sliders, and (in a live idea) the motor's acceleration. That is all
    it takes to simulate the run again, exactly (simulate_take). A replay
    file holds one Take, see save().

    While the run goes on, the live window calls before_step(sim) and
    after_step(sim) around every timestep; before_step notes whatever
    changed since the timestep before.
    """

    def __init__(self, params, start, idea=None):
        self.params = replace(params)    # the settings at the start
        self.start = tuple(start)        # (x, v, theta, omega) at the start
        self.idea = idea                 # the live idea's name; None: no motor
        self.steps = 0                   # timesteps so far
        self.events = []                 # (timestep, kind, values...), see save()
        self.motor_steps = array("q")    # before these timesteps the motor changed ...
        self.motor_values = array("d")   # ... to these accelerations (nan: off)
        self.end = self.start            # the state after the last timestep
        self.full = False                # MAX_TAKE_STEPS reached: no longer recording
        self.path = None                 # the file it was saved to (or read from)
        # What the last timestep saw, to notice changes.
        self.seen = replace(params)
        self.grab, self.push, self.accel = None, 0, None

    @classmethod
    def begin(cls, sim, idea=None):
        """Start recording a run of sim from its present state and settings."""
        return cls(sim.p, (sim.x, sim.v, sim.theta, sim.omega), idea)

    @property
    def duration(self) -> float:
        return self.steps * self.params.dt

    @property
    def has_motor(self) -> bool:
        return self.idea is not None or len(self.motor_steps) > 0

    def before_step(self, sim):
        """Note what will drive the coming timestep, where it changed."""
        if self.steps >= MAX_TAKE_STEPS:
            self.full = True
            return
        k, events = self.steps, self.events
        state = (sim.x, sim.v, sim.theta, sim.omega)
        if state != self.end and all(map(math.isfinite, state)):
            events.append((k, "state") + state)        # the bob was grabbed and let go
        if sim.p != self.seen:
            for name in LIVE_SETTINGS:
                value = getattr(sim.p, name)
                if value != getattr(self.seen, name):
                    events.append((k, "set", name, value))
            self.seen = replace(sim.p)
        if sim.grab_target != self.grab:
            self.grab = sim.grab_target
            events.append((k, "drag", self.grab))
        if sim.push != self.push:
            self.push = sim.push
            events.append((k, "push", self.push))
        accel = getattr(sim, "cart_accel", None)        # only a live idea has a motor
        if accel != self.accel:
            self.accel = accel
            self.motor_steps.append(k)
            self.motor_values.append(math.nan if accel is None else accel)

    def after_step(self, sim):
        if not self.full:
            self.steps += 1
            self.end = (sim.x, sim.v, sim.theta, sim.omega)

    def save(self, path):
        """Write the replay file: JSON, with times in seconds from the start.

          "settings"  cart mass mc, bob mass m, rod mass M [kg], rod length
                      L [m], gravity g [m/s²], pivot damping gamma [1/s]
          "start"     the state at the start: cart position x [m] and
                      velocity v [m/s], rod angle theta [rad] (0 = straight
                      down) and its rate of change omega [rad/s]
          "events"    what you did, in time order, one per line:
                        [t, "drag", x]    from time t on, the mouse pulls the
                                          cart towards x [m]; null: let go
                        [t, "push", k]    the arrow keys push: -1 left,
                                          +1 right, 0 not at all
                        [t, "set", name, value]   a slider changed a setting
                        [t, "state", x, v, theta, omega]   the state was set
                                          (the bob was grabbed and let go)
          "motor"     only from a live idea: [t, a] from time t on, the motor
                      accelerates the cart at a [m/s²]; null: motor off
          "end"       the state at the end, to check a replay against
        """
        path = Path(path)
        dt = self.params.dt

        def at(k):
            return round(k * dt, 9)

        def block(key, rows):
            body = "".join(("\n    " if k == 0 else ",\n    ") + row for k, row in enumerate(rows))
            return f'  "{key}": [{body}\n  ],' if rows else f'  "{key}": [],'

        head = {"format": FILE_FORMAT, "version": 1,
                "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "idea": self.idea,
                "dt": dt, "duration": at(self.steps),
                "settings": {name: getattr(self.params, name) for name in LIVE_SETTINGS},
                "start": dict(zip(STATE_NAMES, self.start))}
        lines = ["{"] + [f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)},"
                         for key, value in head.items()]
        lines.append(block("events", [json.dumps([at(e[0])] + list(e[1:])) for e in self.events]))
        if self.has_motor:
            lines.append(block("motor", [json.dumps([at(k), None if math.isnan(a) else a])
                                         for k, a in zip(self.motor_steps, self.motor_values)]))
        end = None if self.end is None else dict(zip(STATE_NAMES, self.end))
        lines += [f'  "end": {json.dumps(end)}', "}"]
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")     # write it all, then rename
        part.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(part, path)
        self.path = path

    @classmethod
    def load(cls, path):
        """Read a replay file. Raises ValueError, saying what is wrong, if it
        is not one."""
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            raise ValueError(f"it is not a replay file ({err})") from None
        if not isinstance(data, dict) or data.get("format") != FILE_FORMAT:
            raise ValueError("it is not a replay file of the pendulum on a rail")
        if data.get("version") != 1:
            raise ValueError(f"it is version {data.get('version')!r} of the format, but "
                             "this program reads version 1")
        try:
            take = cls.from_data(data)
        except KeyError as err:
            raise ValueError(f"{err.args[0]!r} is missing") from None
        except (TypeError, AttributeError) as err:
            raise ValueError(f"it is damaged ({err})") from None
        take.path = path
        return take

    @classmethod
    def from_data(cls, data):
        """The Take that a replay file's JSON describes (see save)."""
        def number(value, what):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f"{what} is {json.dumps(value)}, which is not a number")
            return float(value)

        def check(params, where):
            if min(params.mc, params.m, params.L) <= 0 or params.M < 0:
                raise ValueError(f"{where}: the cart mass mc, the bob mass m and the rod "
                                 "length L must be more than 0, the rod mass M at least 0")

        dt = number(data["dt"], "dt")
        if dt <= 0:
            raise ValueError("dt must be more than 0")

        def step(t, what):
            k = round(number(t, what) / dt)
            if k < 0:
                raise ValueError(f"{what} is before the start")
            return k

        settings = data["settings"]
        params = Params(dt=dt, **{name: number(settings[name], name) for name in LIVE_SETTINGS})
        check(params, "the settings")
        start = tuple(number(data["start"][name], "start " + name) for name in STATE_NAMES)
        params.theta0, params.v0 = start[2], start[1]
        idea = data.get("idea")
        take = cls(params, start, None if idea is None else str(idea))
        take.steps = step(data["duration"], "the duration")
        if take.steps < 1:
            raise ValueError("the run lasts no time at all")
        p = replace(params)
        for item in data.get("events", []):
            where = f"the event {json.dumps(item)}"
            if not (isinstance(item, list) and len(item) >= 2 and isinstance(item[1], str)):
                raise ValueError(f"{where} is not [time, kind, ...]")
            k, kind, values = step(item[0], "the time of " + where), item[1], item[2:]
            if kind == "drag" and len(values) == 1:
                x = values[0]
                take.events.append((k, kind, None if x is None else number(x, where)))
            elif (kind == "push" and len(values) == 1 and not isinstance(values[0], bool)
                  and values[0] in (-1, 0, 1)):
                take.events.append((k, kind, int(values[0])))
            elif kind == "set" and len(values) == 2 and values[0] in LIVE_SETTINGS:
                value = number(values[1], where)
                setattr(p, values[0], value)
                check(p, where)
                take.events.append((k, kind, values[0], value))
            elif kind == "state" and len(values) == 4:
                take.events.append((k, kind) + tuple(number(v, where) for v in values))
            else:
                raise ValueError(f"{where} is not one this program knows")
        take.events.sort(key=lambda e: e[0])     # stable: events at one time keep their order
        changes = []
        for item in data.get("motor", []):
            where = f"the motor change {json.dumps(item)}"
            if not (isinstance(item, list) and len(item) == 2):
                raise ValueError(f"{where} is not [time, acceleration]")
            a = math.nan if item[1] is None else number(item[1], where)
            changes.append((step(item[0], "the time of " + where), a))
        for k, a in sorted(changes, key=lambda change: change[0]):
            take.motor_steps.append(k)
            take.motor_values.append(a)
        end = data.get("end")
        take.end = None if end is None else tuple(number(end[name], "end " + name)
                                                  for name in STATE_NAMES)
        return take


def simulate_take(take, name="run") -> Recording:
    """Simulate a recorded live run again from its Take: the same start, and
    the same pushes, slider moves and motor at the same timesteps. That
    gives exactly the motion of the live run."""
    p = replace(take.params)
    sim = DrivenRailPendulum(p)
    # The state exactly as recorded (set_state would round theta once more).
    sim.x, sim.v, sim.theta, sim.omega = take.start
    n = take.steps
    every = max(1, math.ceil(n / MAX_SAMPLES))
    rec = Recording(name, replace(p), p.dt * every, "motor" if take.has_motor else "momentum")
    rec.recorded = True
    events = take.events
    motor = list(zip(take.motor_steps, take.motor_values))
    e = m = 0           # the next event and the next motor change

    def drive(i):
        nonlocal e, m
        if e < len(events) and events[e][0] <= i:
            energy, slid = sim.energy, False
            while e < len(events) and events[e][0] <= i:
                kind, values = events[e][1], events[e][2:]
                if kind == "drag":
                    sim.grab_target = values[0]
                elif kind == "push":
                    sim.push = values[0]
                elif kind == "set":
                    setattr(p, values[0], values[1])
                    slid = True
                else:                                    # "state": the bob was let go
                    sim.x, sim.v, sim.theta, sim.omega = values
                    rec.grabs += 1
                e += 1
            if slid:
                rec.setting_from.append(len(rec.t))      # the next sample is the first with them
                rec.setting_params.append(replace(p))
            rec.jumps += sim.energy - energy
        while m < len(motor) and motor[m][0] <= i:
            a = motor[m][1]
            sim.cart_accel = None if math.isnan(a) else a
            m += 1

    run_steps(sim, n, every, drive, rec)
    if take.end is not None:
        rec.end_exact = (sim.x, sim.v, sim.theta, sim.omega) == tuple(take.end)
    return rec


def next_recording(base) -> Path:
    """A new replay file in recordings/: base-1.json, or the number after the
    highest one there already."""
    base = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in base).strip("_") or "run"
    numbers = [0]
    for path in RECORDINGS.glob(base + "-*.json"):
        tail = path.stem[len(base) + 1:]
        if tail.isdigit():
            numbers.append(int(tail))
    return RECORDINGS / f"{base}-{max(numbers) + 1}.json"


def list_recordings():
    """The names of the replay files in recordings/, in order (run-2 before
    run-10)."""
    def order(path):
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.stem)]

    if not RECORDINGS.is_dir():
        return []
    return [path.stem for path in sorted(RECORDINGS.glob("*.json"), key=order)]


def find_recording(name):
    """The replay file a name stands for: a path, or the name of a file in
    recordings/ (".json" may be left out). None if there is no such file."""
    if not name:
        return None
    for path in (Path(name), RECORDINGS / name):
        for candidate in (path, path.with_name(path.name + ".json")):
            if candidate.is_file():
                return candidate
    return None


def shown(path, room=None) -> str:
    """A path as it is best shown: relative to the current folder if it lies
    in it. If that is longer than room characters: only its folder and name."""
    try:
        text = str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        text = str(path)
    if room is not None and len(text) > room:
        text = "…/" + "/".join(Path(path).parts[-2:])
    return text


def clip(text, room) -> str:
    """text, cut short (ending in …) if it is longer than room characters."""
    return text if len(text) <= room else text[:room - 1] + "…"


def replay_command(path) -> str:
    """The terminal command that replays a saved run."""
    script = sys.argv[0] if sys.argv and sys.argv[0].endswith(".py") else __file__
    path = Path(path)
    name = path.stem if path.resolve().parent == RECORDINGS.resolve() else shown(path)
    return " ".join(shlex.quote(word) for word in
                    (Path(sys.executable).name or "python3", shown(script), name))


def save_take(take) -> str:
    """Save a live run: into the file it was saved to before, or else into a
    new one in recordings/ (run-1.json; pump-1.json for the live idea pump).
    Returns a short message to show in the window."""
    try:
        take.save(take.path or next_recording(take.idea or "run"))
    except OSError as err:
        traceback.print_exc()
        return f"could not save the run: {err.strerror or err} (see the terminal)"
    print(f"Saved {take.duration:.2f} s of the run as {shown(take.path)}. Replay it with\n"
          f"    {replay_command(take.path)}")
    return f"saved {take.duration:.1f} s as {shown(take.path, 40)}"


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

WIDTH, HEIGHT = 1180, 600
VIEW_W = 660                  # width of the rail view (left panel)
VIEW_CX = VIEW_W / 2          # x = 0 on screen
RAIL_Y = 300                  # rail height on screen
MAX_PX_PER_M = 95             # screen scale, unless the rod would not fit
MAX_ROD_PX = 190              # longest the rod may be on screen
CART_HW = 34                  # cart half-width [px]
SPRING_PX = 26                # bumper spring length when not pressed [px]
BLOCK_W = 14                  # bumper end block width [px]
FPS = 60
TRAIL_LEN = 80
MIN_TIME_AXIS = 10.0          # time axis starts as 0..10 s, then grows to 0..t
MAX_POINTS = 3000             # history is thinned out above this many points
X_PLOT = RAIL_HALF + 0.7      # y-range of the cart-position plot [m]
KEY_DEBOUNCE_MS = 60          # a key counts as released after this long
THROW_WINDOW = 0.08           # a thrown bob spins as fast as the mouse turned it over this long [s]
MAX_THROW = 15.0              # ... but at most this fast [rad/s]


def throw_rate(samples, now):
    """How fast the mouse was turning the bob when it let go [rad/s].

    samples: (time [s], theta) of the mouse while holding the bob, oldest
    first, the last one where it let go at time now. The rate is the turn over
    the last THROW_WINDOW seconds; 0 if the mouse stood still for that long,
    and capped at MAX_THROW."""
    recent = [(t, th) for t, th in samples if now - t <= THROW_WINDOW]
    if len(recent) < 2 or recent[-1][0] - recent[0][0] < 0.01:
        return 0.0
    turn = sum(math.remainder(b - a, 2 * math.pi) for (_, a), (_, b) in zip(recent, recent[1:]))
    rate = turn / (recent[-1][0] - recent[0][0])
    return max(-MAX_THROW, min(MAX_THROW, rate))
PLOT_L, PLOT_R = 750, WIDTH - 15                         # graphs' left and right edges
PLOT_ROWS = [(75, 181), (209, 315), (343, 449), (477, 583)]   # graphs' top and bottom
MAP_BOX = (VIEW_W + 1, 66, WIDTH, HEIGHT)                # the phase map, over the graphs
MAP_TRAIL = round(MAP_TRAIL_S * FPS)                     # frames in the map's trail
GAP_POOL = 60                 # line pieces for a graph with gaps (motor off)
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)                 # replay speeds
PLOT_POINTS = 2000            # points per curve in the replay graphs
NOTICE_S = 6.0                # how long a message such as "saved ..." stays in the HUD [s]
HUD3_CHARS = 142              # the HUD's third line is cut short after this many characters

ROD = "#9aa0ad"
RAIL = "#3b3f4c"
CART_FILL = "#455a64"
CART_EDGE = "#90a4ae"
CM_COLOR = "#b388ff"
X_COLOR = "#4dd0e1"
TOTAL_E = FG


class RailView:
    """The left panel: rail, bumpers, cart, pendulum, trail and centre of
    mass, drawn for the state of a RailPendulum.

    Items are created once and moved each frame (recreating them every
    frame is slow enough in Tk to make clicks drop).
    """

    def __init__(self, canvas):
        self.c = c = canvas
        self.rail_scale = None        # px per metre the rail was drawn at

        # Bumper springs: a zigzag and the plate the cart presses on.
        self.springs = [(c.create_line(0, 0, 0, 0, fill=ROD, width=2),
                         c.create_line(0, 0, 0, 0, fill=FG, width=3)) for _ in (1, -1)]

        # Scale bar.
        self.scale_bar = c.create_line(0, 0, 0, 0, fill=DIM, width=2)
        self.scale_text = c.create_text(0, 0, anchor="s", fill=DIM, font=("Menlo", 10))

        # Trail of the bob in the lab frame.
        self.trail_items = []
        for i in range(TRAIL_LEN):
            frac = (i + 1) / TRAIL_LEN
            shade = int(30 + 110 * frac)
            color = f"#{shade:02x}{int(shade * 0.62):02x}{int(shade * 0.26):02x}"
            self.trail_items.append((c.create_oval(0, 0, 0, 0, fill=color, outline="",
                                                   state="hidden"), 1 + 3 * frac))

        # Centre-of-mass drop line (drawn under the cart).
        self.cm_line = c.create_line(0, 0, 0, 0, fill=CM_COLOR, dash=(3, 4))

        # The invisible mouse spring, shown while dragging the cart.
        self.band = c.create_line(0, 0, 0, 0, fill=FG, dash=(4, 3), state="hidden")
        self.band_dot = c.create_oval(0, 0, 0, 0, outline=FG, width=2, state="hidden")

        # Cart, rod, angle arc, bob, pivot.
        self.cart = c.create_rectangle(0, 0, 0, 0, fill=CART_FILL, outline=CART_EDGE, width=2)
        self.cart_text = c.create_text(0, 0, fill=FG, font=("Menlo", 9))
        self.rod = c.create_line(0, 0, 0, 0, fill=ROD, width=3, capstyle="round")
        self.arc = c.create_arc(0, 0, 0, 0, start=270, extent=0, style="arc",
                                outline=Y_COLOR, width=2)
        self.arc_text = c.create_text(0, 0, fill=Y_COLOR, font=("Menlo", 10))
        self.bob = c.create_oval(0, 0, 0, 0, fill=PARTICLE, outline="#ffd29a", width=2)
        self.pivot = c.create_oval(0, 0, 0, 0, fill=FG, outline="")

        # Centre-of-mass marker.
        self.cm_ring = c.create_oval(0, 0, 0, 0, outline=CM_COLOR, width=2)
        self.cm_h = c.create_line(0, 0, 0, 0, fill=CM_COLOR)
        self.cm_v = c.create_line(0, 0, 0, 0, fill=CM_COLOR)
        self.cm_text = c.create_text(0, 0, text="CM", anchor="w", fill=CM_COLOR,
                                     font=("Menlo", 10))

        # Cart velocity arrow, arrow-key push arrow, motor acceleration arrow.
        self.v_arrow = c.create_line(0, 0, 0, 0, fill=V_COLOR, width=3, arrow=tk.LAST,
                                     state="hidden")
        self.push_arrow = c.create_line(0, 0, 0, 0, fill=PARTICLE, width=5, arrow=tk.LAST,
                                        arrowshape=(12, 14, 6), state="hidden")
        self.a_arrow = c.create_line(0, 0, 0, 0, fill=PARTICLE, width=3, arrow=tk.LAST,
                                     state="hidden")

    @staticmethod
    def px_per_m(L) -> float:
        return min(MAX_PX_PER_M, MAX_ROD_PX / L)

    @staticmethod
    def cart_half_height(mc) -> float:
        return 9 + 4 * math.sqrt(mc)    # heavier cart, taller box

    def build_rail(self, s):
        """Rail, distance ticks and end blocks. Only redrawn when the screen
        scale changes (a longer rod zooms the view out)."""
        c = self.c
        c.delete("rail")
        end = RAIL_HALF * s + CART_HW + SPRING_PX
        c.create_line(VIEW_CX - end - BLOCK_W, RAIL_Y, VIEW_CX + end + BLOCK_W, RAIL_Y,
                      fill=RAIL, width=5, tags="rail")
        k = -RAIL_HALF
        while k <= RAIL_HALF + 1e-9:
            tx = VIEW_CX + k * s
            c.create_line(tx, RAIL_Y + 7, tx, RAIL_Y + 13, fill=DIM, tags="rail")
            if abs(k - round(k)) < 1e-9:
                c.create_text(tx, RAIL_Y + 15, text=f"{k:+.0f} m" if k else "0 m", anchor="n",
                              fill=DIM, font=("Menlo", 9), tags="rail")
            k += 0.5
        for side in (1, -1):
            x0 = VIEW_CX + side * end
            c.create_rectangle(x0, RAIL_Y - 20, x0 + side * BLOCK_W, RAIL_Y + 20,
                               fill="#2b2f3a", outline=DIM, tags="rail")
        c.tag_lower("rail")
        self.rail_scale = s

    def draw(self, sim, trail, grab_target=None, push=0, accel=None):
        """Show sim's current state.

        trail: recent bob positions [m], oldest first. grab_target: where the
        mouse pulls the cart, or None. push: -1, 0 or +1 from the arrow keys.
        accel: the motor's acceleration as a fraction (-1..1) of the largest
        one, or None when the motor is off.
        """
        c = self.c
        prm = sim.p
        s = self.px_per_m(prm.L)
        if s != self.rail_scale:
            self.build_rail(s)

        def screen(wx, wy):
            return VIEW_CX + wx * s, RAIL_Y - wy * s

        cx = VIEW_CX + sim.x * s
        h = self.cart_half_height(prm.mc)

        # Bumper springs: the free end follows the cart once it presses in.
        for side, (zig, plate) in zip((1, -1), self.springs):
            face = VIEW_CX + side * (RAIL_HALF * s + CART_HW + SPRING_PX)
            pressed = max(0.0, side * sim.x - RAIL_HALF) * s
            free = VIEW_CX + side * (RAIL_HALF * s + CART_HW + min(pressed, SPRING_PX - 4))
            pts = []
            for i in range(9):
                pts.append(face + (free - face) * i / 8)
                pts.append(RAIL_Y + (0 if i in (0, 8) else (6 if i % 2 else -6)))
            c.coords(zig, pts)
            c.coords(plate, free, RAIL_Y - 12, free, RAIL_Y + 12)

        # Scale bar.
        bar_m = nice_step(60 / s, 1)
        bx, by = 24, HEIGHT - 16
        c.coords(self.scale_bar, bx, by, bx + bar_m * s, by)
        c.coords(self.scale_text, bx + bar_m * s / 2, by - 4)
        c.itemconfig(self.scale_text, text=f"{bar_m:g} m")

        # Trail.
        offset = TRAIL_LEN - len(trail)
        for i, (item, r) in enumerate(self.trail_items):
            j = i - offset
            if j < 0:
                c.itemconfig(item, state="hidden")
                continue
            tx, ty = screen(*trail[j])
            c.coords(item, tx - r, ty - r, tx + r, ty + r)
            c.itemconfig(item, state="normal")

        # Mouse spring.
        if grab_target is not None:
            tx = VIEW_CX + grab_target * s
            c.coords(self.band, cx, RAIL_Y - h - 16, tx, RAIL_Y - h - 16)
            c.coords(self.band_dot, tx - 5, RAIL_Y - h - 21, tx + 5, RAIL_Y - h - 11)
            c.itemconfig(self.band, state="normal")
            c.itemconfig(self.band_dot, state="normal")
        else:
            c.itemconfig(self.band, state="hidden")
            c.itemconfig(self.band_dot, state="hidden")

        # Cart.
        c.coords(self.cart, cx - CART_HW, RAIL_Y - h, cx + CART_HW, RAIL_Y + h)
        c.coords(self.cart_text, cx, RAIL_Y + h - 7)
        c.itemconfig(self.cart_text, text=f"{prm.mc:g} kg")

        # Rod (thicker for a heavier rod), bob (bigger for a heavier bob), pivot.
        bx, by = screen(*sim.bob_position())
        c.coords(self.rod, cx, RAIL_Y, bx, by)
        c.itemconfig(self.rod, width=2 + 1.6 * prm.M)
        r = 8 + 6 * math.sqrt(prm.m)
        c.coords(self.bob, bx - r, by - r, bx + r, by + r)
        c.coords(self.pivot, cx - 4, RAIL_Y - 4, cx + 4, RAIL_Y + 4)

        # Angle arc (tk angles: 0 = east, counter-clockwise; 270 = straight down).
        deg = math.degrees(sim.theta)
        c.coords(self.arc, cx - 42, RAIL_Y - 42, cx + 42, RAIL_Y + 42)
        c.itemconfig(self.arc, extent=deg)
        mid = math.radians(deg / 2)
        c.coords(self.arc_text, cx + 58 * math.sin(mid), RAIL_Y + 58 * math.cos(mid))
        c.itemconfig(self.arc_text, text=f"{deg:.0f}°")

        # Centre of mass, with a line straight up to the rail.
        mx, my = screen(*sim.centre_of_mass())
        c.coords(self.cm_line, mx, my, mx, RAIL_Y)
        c.coords(self.cm_ring, mx - 6, my - 6, mx + 6, my + 6)
        c.coords(self.cm_h, mx - 10, my, mx + 10, my)
        c.coords(self.cm_v, mx, my - 10, mx, my + 10)
        c.coords(self.cm_text, mx + 12, my)

        # Cart velocity, push and motor arrows.
        ay = RAIL_Y - h - 8
        if abs(sim.v) > 0.02:
            length = max(-120, min(120, sim.v * 45))
            c.coords(self.v_arrow, cx, ay, cx + length, ay)
            c.itemconfig(self.v_arrow, state="normal")
        else:
            c.itemconfig(self.v_arrow, state="hidden")
        if push:
            start = cx - push * (CART_HW + 34)
            c.coords(self.push_arrow, start, RAIL_Y, cx - push * (CART_HW + 3), RAIL_Y)
            c.itemconfig(self.push_arrow, state="normal")
        else:
            c.itemconfig(self.push_arrow, state="hidden")
        if accel:
            length = math.copysign(12 + 60 * min(1.0, abs(accel)), accel)
            c.coords(self.a_arrow, cx, ay - 16, cx + length, ay - 16)
            c.itemconfig(self.a_arrow, state="normal")
        else:
            c.itemconfig(self.a_arrow, state="hidden")


class GapPlot(Plot):
    """A Plot whose values may be None (the motor was off): the line has a
    gap there."""

    def draw_gappy(self, i, xs, ys):
        segs, cur = [], []
        for x, y in zip(xs, ys):
            if y is None:
                if len(cur) >= 4:
                    segs.append(cur)
                cur = []
            else:
                cur += (self.sx(x), self.sy(y))
        if len(cur) >= 4:
            segs.append(cur)
        items = self.series[i]
        if len(segs) > len(items):
            # More pieces than line items: join the oldest pieces together.
            extra = len(segs) - len(items) + 1
            segs = [[v for seg in segs[:extra] for v in seg]] + segs[extra:]
        # Only touch items whose visibility actually changes.
        c, shown = self.c, self.shown[i]
        for k, seg in enumerate(segs):
            c.coords(items[k], seg)
            if k >= shown:
                c.itemconfig(items[k], state="normal")
        for item in items[len(segs):shown]:
            c.itemconfig(item, state="hidden")
        self.shown[i] = len(segs)


def on_edge(c, items):
    """Give these canvas items (in the order they were made), which sit on a
    plot's top edge, a patch of background: the edge and everything drawn
    before them pass behind instead of through them. The patches are tagged
    "label"."""
    boxes = [c.bbox(item) for item in items]
    patch = c.create_rectangle(min(b[0] for b in boxes) - 4, min(b[1] for b in boxes),
                               max(b[2] for b in boxes) + 4, max(b[3] for b in boxes),
                               fill=BG, outline="", tags="label")
    c.tag_lower(patch, items[0])


def build_plots(c, fourth):
    """The four graphs on the right: angle, cart position, energy, and either
    the momentum (fourth = "momentum") or the motor's acceleration
    (fourth = "motor")."""
    L, R = PLOT_L, PLOT_R
    rows = PLOT_ROWS
    if fourth == "momentum":
        last = (Plot, "horizontal momentum p(t) [kg·m/s]", CM_COLOR, [(CM_COLOR, 1)])
    else:
        last = (GapPlot, "motor: cart acceleration a(t) [m/s²]", PARTICLE,
                [(PARTICLE, GAP_POOL)])
    specs = [(Plot, "angle θ(t) [°]", Y_COLOR, [(Y_COLOR, SEGMENT_POOL)]),
             (Plot, "cart position x(t) [m]", X_COLOR, [(X_COLOR, 1)]),
             (Plot, "energy [J]", FG, [(PARTICLE, 1), (Y_COLOR, 1), (TOTAL_E, 1)]),
             last]
    # Each plot's own title is left empty: the titles go on the top edges
    # (below), out of the curves' way.
    plots = tuple(cls(c, (L, top, R, bottom), "", color, series)
                  for (cls, _, color, series), (top, bottom) in zip(specs, rows))
    p_x = plots[1]
    # The position plot's range is fixed; mark where the bumpers start.
    p_x.set_y_range(-X_PLOT, X_PLOT, " m")
    for xb in (-RAIL_HALF, RAIL_HALF):
        yb = p_x.sy(xb)
        c.create_line(L, yb, R, yb, fill=DIM, dash=(2, 3))

    # Titles at the left of each top edge, legends at the right.
    def words(x, y, text, color, size, anchor):
        return c.create_text(x, y, text=text, anchor=anchor, fill=color, font=("Menlo", size))

    for (_, title, color, _), (top, _) in zip(specs, rows):
        on_edge(c, [words(L + 10, top, title, color, 11, "w")])
    x, legend = R - 10, []
    for name, color in (("total", TOTAL_E), ("PE", Y_COLOR), ("KE", PARTICLE)):
        legend.append(words(x, rows[2][0], name, color, 10, "e"))
        x = c.bbox(legend[-1])[0] - 12
    on_edge(c, legend)
    top = rows[1][0]
    name = words(R - 10, top, "bumpers", DIM, 9, "e")
    left = c.bbox(name)[0]
    on_edge(c, [name, c.create_line(left - 26, top, left - 4, top, fill=DIM, dash=(2, 3))])
    return plots


# --------------------------------------------------------------------------
# Interactive window (and live mode for an idea)
# --------------------------------------------------------------------------

class App:
    """The interactive window. Given an idea (see rail_controls.py), the
    idea's control drives the cart live, and the mouse and keys can still
    disturb it."""

    def __init__(self, root: tk.Tk, idea=None):
        self.root = root
        self.idea = idea
        self.next_mode = None         # "replay" when the Replay button closed the window
        if idea is None:
            self.params = Params()
            self.sim = RailPendulum(self.params)
        else:
            self.params = replace(idea.params)     # the sliders change this copy only
            self.sim = DrivenRailPendulum(self.params)
        self.control = None           # the live idea's control, while it works
        self.control_error = None     # what went wrong, if it failed
        self.step_count = 0           # timesteps since the run started
        self.take = None              # the run's recording (see Take), from its first step
        self.popup = None             # the replay window the Replay button opened, if open
        self.notice, self.notice_until = "", 0.0   # a message for the HUD, and until when
        self.paused = False
        self.holding_bob = False
        self.bob_track = []           # (time, theta) of the mouse while holding the bob
        self.placing = False          # holding the pendulum at a point of the phase map
        self.phase_map = None         # made the first time it is shown (toggle_map)
        self.map_depends = False      # do the map's colours depend on the settings?
        self.map_trail = []           # (tilt, tilt rate) of the last MAP_TRAIL frames
        self.dragging_cart = False
        self.grab_offset = 0.0        # mouse x minus cart x when the drag began
        self.keys = {"Left": False, "Right": False}
        self.key_time = {"Left": 0.0, "Right": 0.0}
        self.ready = False            # ignore slider callbacks during setup
        self.history = []             # (t, theta_deg, x, KE, PE, 4th graph's value)
        self.record_every = 1
        self.frame_count = 0
        self.trail = []               # recent bob positions in metres
        self.q4_min = 0.5 if idea is None else 0.2   # smallest range of the 4th graph

        root.title("Pendulum on a rail" if idea is None
                   else f"Pendulum on a rail: {idea.name} (live)")
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Motion>", self.on_hover)

        self.build_controls()

        root.bind("<space>", lambda e: self.toggle_pause())
        root.bind("<r>", lambda e: self.reset_from_sliders())
        root.bind("<R>", lambda e: self.reset_from_sliders())
        root.bind("<s>", lambda e: self.save_run())
        root.bind("<S>", lambda e: self.save_run())
        root.bind("<m>", lambda e: self.toggle_map())
        root.bind("<M>", lambda e: self.toggle_map())
        root.bind("<Escape>", lambda e: root.destroy())
        self.canvas.bind("<Leave>", lambda e: self.phase_map and self.phase_map.hover())
        for key in ("Left", "Right"):
            root.bind(f"<KeyPress-{key}>", lambda e, k=key: self.on_key(k, True))
            root.bind(f"<KeyRelease-{key}>", lambda e, k=key: self.on_key(k, False))

        self.build_scene()
        self.reset_from_sliders()
        self.ready = True

        self.frame_ms = int(1000 / FPS)
        self.last_time = time.perf_counter()
        self.sim_debt = 0.0
        self.tick()

    # ---- controls ----------------------------------------------------------

    def build_controls(self):
        panel = tk.Frame(self.root, bg=BG)
        panel.pack(fill="x", padx=12, pady=(4, 10))

        buttons = tk.Frame(panel, bg=BG)
        buttons.grid(row=0, column=0, rowspan=2, sticky="nw", padx=(0, 16))
        actions = [("Reset", self.reset_from_sliders), ("Pause", self.toggle_pause),
                   ("Save", self.save_run), ("Replay", self.replay_run), ("Map", self.toggle_map)]
        if self.idea is not None:
            actions.append(("Replay idea", self.switch_to_replay))
        for text, command in actions:
            button = ClickButton(buttons, text=text, width=9, command=command)
            button.pack(pady=2)
            if text == "Pause":
                self.pause_btn = button
            elif text == "Map":
                self.map_btn = button

        p = self.params
        # (attribute, label, from, to, resolution, initial value, live?)
        specs = [
            ("mc", "cart mass [kg]", 0.1, 10.0, 0.1, p.mc, True),
            ("m", "bob mass [kg]", 0.1, 5.0, 0.1, p.m, True),
            ("M", "rod mass [kg]", 0.0, 5.0, 0.1, p.M, True),
            ("L", "rod length [m]", 0.5, 5.0, 0.1, p.L, True),
            ("g", "gravity [m/s²]", 0.0, 25.0, 0.01, p.g, True),
            ("gamma", "pivot damping [1/s]", 0.0, 1.0, 0.01, p.gamma, True),
            ("theta0", "start angle [°]", -179, 179, 1, math.degrees(p.theta0), False),
            ("v0", "start speed [m/s]", -3.0, 3.0, 0.1, p.v0, False),
        ]
        self.vars = {}
        self.slider_shows = {}        # the value each slider showed when last read
        for k, (attr, label, lo, hi, res, val, live) in enumerate(specs):
            var = tk.DoubleVar(master=self.root, value=val)
            self.vars[attr] = var
            # An idea's settings may lie outside the usual slider range.
            scale = tk.Scale(panel, label=label + ("" if live else "  (on reset)"),
                             variable=var, from_=min(lo, val), to=max(hi, val),
                             resolution=res, orient="horizontal", length=230,
                             bg=BG, fg=FG, troughcolor=GRID, highlightthickness=0,
                             font=("Menlo", 10),
                             command=(lambda _v, a=attr: self.on_param_change(a))
                             if live else None)
            scale.grid(row=k // 4, column=1 + k % 4, padx=6, sticky="w")
            self.slider_shows[attr] = var.get()

    def on_param_change(self, attr):
        """Live sliders: update the physics immediately, keep the motion."""
        if not self.ready:
            return
        value = self.vars[attr].get()
        if value == self.slider_shows[attr]:
            return       # the slider only reported the value it already showed
        self.slider_shows[attr] = value
        setattr(self.params, attr, value)
        self.e_ref = self.sim.energy       # new energy baseline for the % readout
        self.update_ranges(force=False)
        if self.phase_map is not None and self.map_depends:
            self.phase_map.restart()        # the control reads the settings: new colours

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")

    def toggle_map(self):
        """Show the phase map (rail_map.py) in place of the graphs, or the
        graphs again."""
        if self.phase_map is None:
            control = None if self.idea is None else self.idea.control
            title = ("the rod's state: tilt and tilt rate" if control is None else
                     f"what {clip(self.idea.name, 24)} asks for: cart acceleration [m/s²]")
            self.phase_map = PhaseMap(
                self.canvas, MAP_BOX, title, map_answer(control, self.params),
                hint="click or drag on the map to put the pendulum there, cart at rest "
                     "in the middle")
            # Does the control read the settings? A Policy knows (reads_settings);
            # anything else might.
            self.map_depends = control is not None and getattr(control, "reads_settings", True)
        if self.phase_map.shown:
            self.phase_map.hide()
            self.update_plots()
        else:
            self.phase_map.show()
        self.map_btn.config(text="Graphs" if self.phase_map.shown else "Map")

    def reset_from_sliders(self):
        """Restart from the start angle and speed. A live idea keeps its own
        exact start values unless those sliders were moved."""
        for attr, to_param in (("theta0", math.radians), ("v0", float)):
            value = self.vars[attr].get()
            if self.idea is None or value != self.slider_shows[attr]:
                setattr(self.params, attr, to_param(value))
        self.step_count = 0
        self.take = None                   # a new run: recorded from its first timestep
        self.sim.reset()
        if self.idea is not None:
            self.control = as_control(self.idea.control)    # on again after a failure
            self.control_error = None
            self.apply_control()
        self.clear_history()

    def clear_history(self):
        self.history.clear()
        self.trail.clear()
        self.map_trail.clear()
        self.record_every = 1
        self.frame_count = 0
        self.e_ref = self.sim.energy
        self.update_ranges(force=True)

    def switch_to_replay(self):
        self.next_mode = "replay"
        self.root.destroy()

    # ---- recording: Save and Replay -----------------------------------------

    def say(self, text):
        """Show a short message in the HUD for a few seconds."""
        self.notice, self.notice_until = text, time.perf_counter() + NOTICE_S

    def save_run(self):
        """Save the run so far as a replay file (into the same file again if
        it was saved before)."""
        if self.take is None or self.take.steps == 0:
            self.say("nothing to save yet: the run has not started")
            return
        self.say(save_take(self.take))

    def replay_run(self):
        """Replay the run so far in a second window, simulated again from
        its recording. The live window pauses meanwhile."""
        take = self.take
        if take is None or take.steps == 0:
            self.say("nothing to replay yet: the run has not started")
            return
        if self.popup is not None:
            self.popup.close()
        resume = not self.paused
        if resume:
            self.toggle_pause()
        rec = simulate_take(take, take.path.stem if take.path else "this run")
        print(rec.summary())
        self.popup = Replay(make_popup(self.root), rec, on_save=lambda: save_take(take),
                            on_close=lambda: self.replay_closed(resume),
                            map_control=None if self.idea is None else self.idea.control)

    def replay_closed(self, resume):
        """The Replay window was closed: carry on if it was running before."""
        self.popup = None
        try:
            if resume and self.paused:
                self.toggle_pause()
        except tk.TclError:
            pass                # the live window has closed too

    def apply_control(self):
        """Live idea: read the control at the start of each timestep, as
        simulate() does, so an undisturbed live run matches its replay."""
        sim = self.sim
        t = self.step_count * self.params.dt
        sim.t = t
        try:
            sim.cart_accel = read_control(self.control, t, State(t, sim.x, sim.v, sim.theta,
                                                                 sim.omega, self.params))
        except ControlError as err:
            traceback.print_exc()
            self.control = None
            self.control_error = str(err)
            sim.cart_accel = None

    def on_key(self, key, down):
        now = time.perf_counter()
        if down:
            self.keys[key] = True
            self.key_time[key] = now
        else:
            # A held key is repeated by the OS, which can arrive as release +
            # press pairs. Only stop pushing if no new press follows soon.
            self.root.after(KEY_DEBOUNCE_MS, lambda: self.key_up_check(key, now))

    def key_up_check(self, key, released_at):
        if self.keys[key] and self.key_time[key] <= released_at:
            self.keys[key] = False
            self.e_ref = self.sim.energy   # pushing changed the energy

    # ---- mouse ---------------------------------------------------------------

    def px_per_m(self) -> float:
        return RailView.px_per_m(self.params.L)

    def cart_half_height(self) -> float:
        return RailView.cart_half_height(self.params.mc)

    def cart_screen_x(self) -> float:
        return VIEW_CX + self.sim.x * self.px_per_m()

    def in_view(self, x) -> bool:
        return x < VIEW_W

    def on_cart(self, ex, ey) -> bool:
        return (abs(ex - self.cart_screen_x()) <= CART_HW + 8
                and abs(ey - RAIL_Y) <= self.cart_half_height() + 8)

    def mouse_world_x(self, ex) -> float:
        return (ex - VIEW_CX) / self.px_per_m()

    def set_cart_target(self, event):
        reach = RAIL_HALF + GRAB_REACH
        target = self.mouse_world_x(event.x) - self.grab_offset
        self.sim.grab_target = max(-reach, min(reach, target))

    def set_angle_from_mouse(self, event, release=False):
        """Point the rod at the mouse; the cart stays where it is, at rest.
        The bob is at rest too while held; on release it keeps spinning as
        fast as the mouse was turning it (see throw_rate)."""
        dx, dy = event.x - self.cart_screen_x(), event.y - RAIL_Y
        now = time.perf_counter()
        if dx == 0 and dy == 0:
            theta = self.sim.theta
        else:
            theta = math.atan2(dx, dy)   # 0 = straight down, + = to the right
        self.bob_track.append((now, theta))
        del self.bob_track[:-50]
        omega = throw_rate(self.bob_track, now) if release else 0.0
        self.place(self.sim.x, theta, omega)

    def place_from_map(self, event):
        """Put the pendulum at the state under the mouse on the phase map,
        with the cart at rest in the middle."""
        self.phase_map.hover(event.x, event.y)
        theta, omega = self.phase_map.state_at(event.x, event.y)
        self.place(0.0, theta, omega)

    def place(self, x, theta, omega):
        """Put the cart at rest at x and the rod at theta, turning at omega.
        In a live idea that is a disturbance, so the clock and the graphs
        carry on; otherwise a new run starts from there."""
        if self.idea is not None:
            t = self.sim.t
            self.sim.set_state(x, 0.0, theta, omega)
            self.sim.t = t
            self.trail.clear()
            self.map_trail.clear()
            self.e_ref = self.sim.energy
            return
        self.sim.set_state(x, 0.0, theta, omega)
        self.vars["theta0"].set(round(math.degrees(theta)))
        self.vars["v0"].set(0.0)
        self.step_count = 0
        self.take = None                   # a new run, from where the bob is let go
        self.clear_history()

    def on_press(self, event):
        if self.phase_map is not None and self.phase_map.inside(event.x, event.y):
            self.placing = True
            self.place_from_map(event)
            return
        if not self.in_view(event.x):
            return
        if self.on_cart(event.x, event.y):
            self.dragging_cart = True
            self.grab_offset = self.mouse_world_x(event.x) - self.sim.x
            self.set_cart_target(event)
        else:
            self.holding_bob = True
            self.bob_track = []
            self.set_angle_from_mouse(event)

    def on_drag(self, event):
        if self.placing:
            self.place_from_map(event)
        elif self.dragging_cart:
            self.set_cart_target(event)
        elif self.holding_bob:
            self.set_angle_from_mouse(event)

    def on_release(self, event):
        if self.placing:
            self.placing = False
            self.place_from_map(event)
            self.last_time = time.perf_counter()
        elif self.dragging_cart:
            self.dragging_cart = False
            self.sim.grab_target = None
            self.e_ref = self.sim.energy   # dragging changed the energy
        elif self.holding_bob:
            self.holding_bob = False
            self.set_angle_from_mouse(event, release=True)
            self.last_time = time.perf_counter()

    def on_hover(self, event):
        if self.phase_map is not None:
            self.phase_map.hover(event.x, event.y)
        if self.phase_map is not None and self.phase_map.inside(event.x, event.y):
            cursor = "crosshair"
        elif not self.in_view(event.x):
            cursor = ""
        elif self.on_cart(event.x, event.y):
            cursor = "sb_h_double_arrow"
        else:
            cursor = "hand2"
        if self.canvas.cget("cursor") != cursor:
            self.canvas.config(cursor=cursor)

    # ---- plot ranges -------------------------------------------------------

    def fourth_value(self):
        """What the 4th graph shows: the momentum, or in a live idea the
        motor's acceleration (None while the motor is off)."""
        if self.idea is None:
            return self.sim.momentum
        return self.sim.cart_accel

    def update_ranges(self, force: bool):
        """On reset (force) the y-ranges are recomputed; otherwise they only
        grow, so the plots don't jump around."""
        sim = self.sim
        th = min(180.0, max(10.0, abs(math.degrees(sim.theta)) * 1.15))
        en = max(0.1, 1.1 * sim.energy)
        q4 = max(self.q4_min, 1.3 * abs(self.fourth_value() or 0.0))
        if force:
            self.th_range, self.en_range, self.q4_range = th, en, q4
        else:
            self.th_range = max(self.th_range, th)
            self.en_range = max(self.en_range, en)
            self.q4_range = max(self.q4_range, q4)
        self.apply_ranges()

    def grow_ranges(self, theta_deg, energy, q4):
        changed = False
        if abs(theta_deg) > self.th_range:
            self.th_range = min(180.0, abs(theta_deg) * 1.15)
            changed = True
        if energy > self.en_range:
            self.en_range = energy * 1.15
            changed = True
        if abs(q4) > self.q4_range:
            self.q4_range = abs(q4) * 1.15
            changed = True
        if changed:
            self.apply_ranges()

    def apply_ranges(self):
        self.p_theta.set_y_range(-self.th_range, self.th_range, "°")
        self.p_energy.set_y_range(0, self.en_range)
        self.p_fourth.set_y_range(-self.q4_range, self.q4_range)

    # ---- main loop ---------------------------------------------------------

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now - self.last_time, 0.1)   # don't jump after a stall
        self.last_time = now
        sim = self.sim
        sim.push = int(self.keys["Right"]) - int(self.keys["Left"])

        if not self.paused and not self.holding_bob and not self.placing:
            self.sim_debt += elapsed
            dt = self.params.dt
            while self.sim_debt >= dt:
                if self.control is not None:
                    self.apply_control()
                if self.take is None:          # the run's first timestep: record from here
                    self.take = Take.begin(sim, None if self.idea is None else self.idea.name)
                self.take.before_step(sim)
                sim.step(dt)
                self.take.after_step(sim)
                self.step_count += 1
                self.sim_debt -= dt
            self.frame_count += 1
            if self.frame_count % self.record_every == 0:
                self.history.append((sim.t, math.degrees(sim.theta), sim.x,
                                     sim.kinetic, sim.potential, self.fourth_value()))
            if len(self.history) > MAX_POINTS:
                self.history = self.history[::2]
                self.record_every *= 2
            self.trail.append(sim.bob_position())
            del self.trail[:-TRAIL_LEN]
            self.map_trail.append(PhaseMap.tilt_rate(sim.theta, sim.omega))
            del self.map_trail[:-MAP_TRAIL]

        try:
            self.update_scene()
        except tk.TclError:
            return              # the window was closed while a frame was due
        self.root.after(self.frame_ms, self.tick)

    # ---- drawing -----------------------------------------------------------

    def build_scene(self):
        c = self.canvas
        # HUD.
        self.hud1 = c.create_text(16, 16, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud2 = c.create_text(16, 36, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud3 = c.create_text(16, 56, anchor="w", fill=DIM, font=("Menlo", 10))
        self.view = RailView(c)
        self.p_theta, self.p_x, self.p_energy, self.p_fourth = build_plots(
            c, "momentum" if self.idea is None else "motor")

    def update_scene(self):
        sim = self.sim
        self.update_hud()
        a = getattr(sim, "cart_accel", None)
        self.view.draw(sim, self.trail,
                       grab_target=sim.grab_target if self.dragging_cart else None,
                       push=sim.push,
                       accel=None if a is None else max(-1.0, min(1.0, a / self.q4_range)))
        if self.phase_map is not None and self.phase_map.shown:
            self.phase_map.work()
            self.phase_map.update(sim.theta, sim.omega, self.map_trail, self.params)
        else:
            self.update_plots()

    def update_hud(self):
        c, sim = self.canvas, self.sim
        if getattr(sim, "cart_accel", None) is None:
            T, which = sim.small_angle_period, "small-swing period"
        else:
            T, which = sim.driven_period, "period (motor on)"
        t_text = "∞" if math.isinf(T) else f"{T:.3f} s"
        E = sim.energy
        pct = f"{100 * E / self.e_ref:6.1f}%" if self.e_ref > 1e-9 else "   —  "
        c.itemconfig(self.hud1, text=(
            f"t = {sim.t:7.2f} s   cart x = {sim.x:+5.2f} m  v = {sim.v:+6.2f} m/s   "
            f"θ = {math.degrees(sim.theta):+6.1f}°  ω = {sim.omega:+6.2f} rad/s   "
            f"{which} = {t_text}"))
        # The second line starts with the momentum, or in a live idea with the
        # motor (whose push changes the momentum all the time).
        if self.idea is None:
            first = f"momentum p = {sim.momentum:+7.3f} kg·m/s"
        elif self.control_error:
            first = "control failed, see the terminal"
        elif sim.cart_accel is None:
            first = "motor off"
        else:
            first = f"motor a = {sim.cart_accel:+.2f} m/s² ({sim.motor_force():+.1f} N)"
        c.itemconfig(self.hud2, text=(
            f"{first}    KE = {sim.kinetic:7.2f} J    "
            f"PE = {sim.potential:7.2f} J    E = {E:7.2f} J  ({pct} of baseline)"))
        if self.holding_bob:
            state = "HOLDING BOB  "
        elif self.placing:
            state = "PLACING  "
        elif self.dragging_cart:
            state = "DRAGGING CART  "
        elif sim.push:
            state = "PUSHING  "
        elif self.paused:
            state = "PAUSED  "
        else:
            state = ""
        if self.take is not None and self.take.full:
            state += "RECORDING FULL  "
        live = "" if self.idea is None else f"LIVE “{clip(self.idea.name, 18)}”  "
        if time.perf_counter() < self.notice_until:
            text = self.notice
        else:
            text = ("[drag cart] pull it  [drag elsewhere] grab bob  [←/→] push  [m] map  "
                    "[space] pause  [r] reset  [s] save  [esc] quit")
        c.itemconfig(self.hud3, text=clip(f"{live}{state}{text}", HUD3_CHARS))

    def update_plots(self):
        hist = self.history
        if hist:
            recent = hist[-5:]
            self.grow_ranges(max(abs(rec[1]) for rec in recent),
                             max(rec[3] + rec[4] for rec in recent),
                             max(abs(rec[5] or 0.0) for rec in recent))
        t_max = max(MIN_TIME_AXIS, self.sim.t)
        for plot in (self.p_theta, self.p_x, self.p_energy, self.p_fourth):
            plot.set_x_range(0, t_max, " s")
        ts = [rec[0] for rec in hist]
        ke = [rec[3] for rec in hist]
        pe = [rec[4] for rec in hist]
        self.p_theta.draw_series(0, ts, [rec[1] for rec in hist], wrap="y")
        self.p_x.draw_series(0, ts, [rec[2] for rec in hist])
        self.p_energy.draw_series(0, ts, ke)
        self.p_energy.draw_series(1, ts, pe)
        self.p_energy.draw_series(2, ts, [a + b for a, b in zip(ke, pe)])
        fourth = [rec[5] for rec in hist]
        if self.idea is None:
            self.p_fourth.draw_series(0, ts, fourth)
        else:
            self.p_fourth.draw_gappy(0, ts, fourth)


# --------------------------------------------------------------------------
# Replay window
# --------------------------------------------------------------------------

class Replay:
    """Plays back a Recording, from simulate() (an idea) or simulate_take()
    (a recorded live run): the rail as it was at the chosen moment, graphs
    of the whole run with a cursor, and buttons to play, pause and scrub.

    root is the window: the main one, or a second one (make_popup). If
    on_save is given, a Save button calls it; it returns a message to show.
    on_close, if given, is called when the window closes. map_control (or
    else the idea's control) colours the phase map (the Map button).
    """

    def __init__(self, root, rec: Recording, idea=None, on_save=None, on_close=None,
                 map_control=None):
        self.root, self.rec, self.idea = root, rec, idea
        self.map_control = map_control if map_control is not None or idea is None else idea.control
        self.phase_map = None         # made the first time it is shown (toggle_map)
        self.map_params = replace(rec.params)   # the settings the map's colours are for
        self.on_save, self.on_close = on_save, on_close
        self.next_mode = None         # "live" when the Run live button closed the window
        self.time = 0.0               # the moment being shown [s]
        self.playing = True
        self.speed = 1.0
        self.scrubbing = False        # dragging along a graph
        self.slider_value = 0.0       # where this code last put the time slider
        self.notice, self.notice_until = "", 0.0   # a message for the HUD, and until when
        self.puppet = DrivenRailPendulum(replace(rec.params))   # set to each recorded state
        on = [abs(a) for a in rec.accel if a is not None]
        self.a_max = max(on) if on else 0.0
        self.p_max = max(abs(p) for p in rec.momentum)
        self.hands = any(rec.hand)    # did someone push the cart (a recorded live run)?

        root.title(f"Pendulum on a rail: {rec.name} (replay)")
        c = self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg=BG,
                                    highlightthickness=0)
        c.pack()
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<Motion>", self.on_hover)
        self.build_controls()

        root.bind("<space>", lambda e: self.toggle_play())
        root.bind("<Left>", lambda e: self.nudge(-0.01))
        root.bind("<Right>", lambda e: self.nudge(0.01))
        root.bind("<Shift-Left>", lambda e: self.nudge(-1.0))
        root.bind("<Shift-Right>", lambda e: self.nudge(1.0))
        root.bind("<Home>", lambda e: self.jump(0.0))
        root.bind("<End>", lambda e: self.jump(rec.duration))
        for key in ("minus", "KP_Subtract"):
            root.bind(f"<{key}>", lambda e: self.change_speed(-1))
        for key in ("plus", "equal", "KP_Add"):
            root.bind(f"<{key}>", lambda e: self.change_speed(+1))
        root.bind("<r>", lambda e: self.restart())
        root.bind("<R>", lambda e: self.restart())
        root.bind("<m>", lambda e: self.toggle_map())
        root.bind("<M>", lambda e: self.toggle_map())
        c.bind("<Leave>", lambda e: self.phase_map and self.phase_map.hover())
        root.bind("<Escape>", lambda e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.hud1 = c.create_text(16, 16, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud2 = c.create_text(16, 36, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud3 = c.create_text(16, 56, anchor="w", fill=DIM, font=("Menlo", 10))
        self.view = RailView(c)
        self.plots = build_plots(c, rec.fourth)
        self.draw_curves()
        self.cursor_lines = [c.create_line(0, 0, 0, 0, fill=FG, dash=(2, 3))
                             for _ in self.plots]
        for line in self.cursor_lines:
            c.tag_lower(line, "label")      # above the curves, below the titles
        fourth = PARTICLE if rec.fourth == "motor" else CM_COLOR
        self.cursor_dots = [c.create_oval(0, 0, 0, 0, fill=color, outline=BG)
                            for color in (Y_COLOR, X_COLOR, TOTAL_E, fourth)]

        self.frame_ms = int(1000 / FPS)
        self.last_time = time.perf_counter()
        self.next_frame = None        # the scheduled call of tick
        self.tick()

    def build_controls(self):
        panel = tk.Frame(self.root, bg=BG)
        panel.pack(fill="x", padx=12, pady=(4, 10))
        row = tk.Frame(panel, bg=BG)
        row.pack(fill="x")
        self.play_btn = ClickButton(row, text="Pause", width=9, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=(0, 6))
        ClickButton(row, text="Restart", width=9, command=self.restart).pack(side="left", padx=6)
        self.map_btn = ClickButton(row, text="Map", width=9, command=self.toggle_map)
        self.map_btn.pack(side="left", padx=6)
        if self.idea is not None:
            ClickButton(row, text="Run live", width=9,
                        command=self.switch_to_live).pack(side="left", padx=6)
        if self.on_save is not None:
            ClickButton(row, text="Save", width=9, command=self.save).pack(side="left", padx=6)
        tk.Label(row, text="speed", bg=BG, fg=DIM, font=("Menlo", 11)).pack(side="left",
                                                                            padx=(30, 6))
        self.speed_buttons = {}
        for sp in SPEEDS:
            btn = ClickButton(row, text=f"{sp:g}×", width=5,
                              command=lambda sp=sp: self.set_speed(sp))
            btn.pack(side="left", padx=2)
            self.speed_buttons[sp] = btn
        self.time_var = tk.DoubleVar(master=self.root, value=0.0)
        tk.Scale(panel, variable=self.time_var, from_=0.0, to=self.rec.duration,
                 resolution=self.rec.dt, orient="horizontal", length=WIDTH - 40,
                 showvalue=False, bg=BG, fg=FG, troughcolor=GRID, highlightthickness=0,
                 font=("Menlo", 10), label="time: drag to scrub, or click a graph",
                 command=self.on_slider).pack(anchor="w", pady=(8, 0))
        self.set_speed(1.0)

    def draw_curves(self):
        """The whole run, drawn once (at most PLOT_POINTS points per curve)."""
        rec = self.rec
        n = len(rec)
        step = max(1, n // PLOT_POINTS)
        idx = list(range(0, n, step))
        if idx[-1] != n - 1:
            idx.append(n - 1)
        ts = [rec.t[i] for i in idx]
        ke = [rec.ke[i] for i in idx]
        pe = [rec.pe[i] for i in idx]
        p_theta, p_x, p_energy, p_fourth = self.plots
        for plot in self.plots:
            plot.set_x_range(0, rec.duration, " s")
        swing = max(abs(math.degrees(th)) for th in rec.theta)
        th_range = min(180.0, max(10.0, 1.15 * swing))
        p_theta.set_y_range(-th_range, th_range, "°")
        e_max = max(k + p for k, p in zip(rec.ke, rec.pe))
        p_energy.set_y_range(0, max(0.1, 1.1 * e_max))
        if rec.fourth == "motor":
            a_range = max(0.1, 1.15 * self.a_max)
            p_fourth.set_y_range(-a_range, a_range)
        else:
            p_range = max(0.5, 1.15 * self.p_max)
            p_fourth.set_y_range(-p_range, p_range)
        p_theta.draw_series(0, ts, [math.degrees(rec.theta[i]) for i in idx], wrap="y")
        p_x.draw_series(0, ts, [rec.x[i] for i in idx])
        p_energy.draw_series(0, ts, ke)
        p_energy.draw_series(1, ts, pe)
        p_energy.draw_series(2, ts, [k + p for k, p in zip(ke, pe)])
        if rec.fourth == "motor":
            p_fourth.draw_gappy(0, ts, [rec.accel[i] for i in idx])
        else:
            p_fourth.draw_series(0, ts, [rec.momentum[i] for i in idx])

    # ---- playback controls -------------------------------------------------

    def toggle_play(self):
        if not self.playing and self.time >= self.rec.duration - 1e-9:
            self.time = 0.0             # at the end: play again from the start
        self.playing = not self.playing
        self.last_time = time.perf_counter()

    def restart(self):
        self.time = 0.0
        self.playing = True
        self.last_time = time.perf_counter()

    def jump(self, t):
        self.time = max(0.0, min(self.rec.duration, t))

    def nudge(self, dt):
        self.playing = False
        self.jump(self.time + dt)

    def set_speed(self, speed):
        self.speed = speed
        for sp, btn in self.speed_buttons.items():
            btn.config(fg=PARTICLE if sp == speed else ClickButton.FG)

    def change_speed(self, direction):
        k = SPEEDS.index(self.speed) + direction
        self.set_speed(SPEEDS[max(0, min(len(SPEEDS) - 1, k))])

    def on_slider(self, value):
        value = float(value)
        if abs(value - self.slider_value) < self.rec.dt / 2:
            return              # the slider is only reporting where this code put it
        self.slider_value = value
        self.playing = False
        self.jump(value)

    def switch_to_live(self):
        self.next_mode = "live"
        self.root.destroy()

    def toggle_map(self):
        """Show the phase map (rail_map.py) in place of the graphs, or the
        graphs again."""
        if self.phase_map is None:
            control = self.map_control
            who = "the control" if self.idea is None else clip(self.idea.name, 24)
            title = ("the rod's state: tilt and tilt rate" if control is None else
                     f"what {who} asks for: cart acceleration [m/s²]")
            self.phase_map = PhaseMap(self.canvas, MAP_BOX, title,
                                      map_answer(control, self.map_params))
        if self.phase_map.shown:
            self.phase_map.hide()
        else:
            self.phase_map.show()
        self.map_btn.config(text="Graphs" if self.phase_map.shown else "Map")

    def close(self):
        """Esc or the window's close button."""
        try:
            # Cancel the next frame first: closing a second window leaves the
            # main loop running, and the call would find its window gone.
            if self.next_frame is not None:
                self.root.after_cancel(self.next_frame)
            self.root.destroy()
        except tk.TclError:
            pass                # already closed
        if self.on_close is not None:
            self.on_close()

    def save(self):
        self.notice, self.notice_until = self.on_save(), time.perf_counter() + NOTICE_S

    def doing(self, i) -> str:
        """What you did to the cart at sample i, in a few words."""
        rec = self.rec
        if rec.grab[i] is not None:
            return "pulling the cart"
        if rec.push[i]:
            return "pushing right" if rec.push[i] > 0 else "pushing left"
        return "hands off"

    # ---- mouse: click or drag along a graph to jump there ------------------

    def over_plots(self, event) -> bool:
        if self.phase_map is not None and self.phase_map.shown:
            return False
        return (PLOT_L - 4 <= event.x <= PLOT_R + 4
                and PLOT_ROWS[0][0] <= event.y <= PLOT_ROWS[-1][1] + 14)

    def plot_time(self, ex) -> float:
        frac = (ex - PLOT_L) / (PLOT_R - PLOT_L)
        return max(0.0, min(1.0, frac)) * self.rec.duration

    def on_press(self, event):
        if self.over_plots(event):
            self.scrubbing = True
            self.playing = False
            self.jump(self.plot_time(event.x))

    def on_drag(self, event):
        if self.scrubbing:
            self.jump(self.plot_time(event.x))

    def on_release(self, event):
        self.scrubbing = False

    def on_hover(self, event):
        cursor = "sb_h_double_arrow" if self.over_plots(event) else ""
        if self.phase_map is not None:
            self.phase_map.hover(event.x, event.y)
            if self.phase_map.inside(event.x, event.y):
                cursor = "crosshair"
        if self.canvas.cget("cursor") != cursor:
            self.canvas.config(cursor=cursor)

    # ---- main loop ---------------------------------------------------------

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now - self.last_time, 0.1)
        self.last_time = now
        if self.playing:
            self.time += elapsed * self.speed
            if self.time >= self.rec.duration:
                self.time = self.rec.duration
                self.playing = False
        try:
            self.draw()
        except tk.TclError:
            return              # the window was closed while a frame was due
        self.next_frame = self.root.after(self.frame_ms, self.tick)

    def draw(self):
        rec, c = self.rec, self.canvas
        i = rec.index(self.time)
        sim = self.puppet
        sim.p = rec.params_at(i)
        sim.x, sim.v, sim.theta, sim.omega = rec.x[i], rec.v[i], rec.theta[i], rec.omega[i]
        sim.t = rec.t[i]
        sim.cart_accel = rec.accel[i]
        sim.grab_target, sim.push = rec.grab[i], rec.push[i]

        # The trail: where the bob was over the last TRAIL_LEN frames.
        trail = []
        for k in range(TRAIL_LEN - 1, -1, -1):
            tk_ = rec.t[i] - k / FPS
            if tk_ < 0:
                continue
            j = rec.index(tk_)
            L = rec.params_at(j).L
            trail.append((rec.x[j] + L * math.sin(rec.theta[j]), -L * math.cos(rec.theta[j])))
        a = rec.accel[i]
        frac = None if a is None or self.a_max == 0 else a / self.a_max
        self.view.draw(sim, trail, grab_target=sim.grab_target, push=sim.push, accel=frac)

        # HUD.
        E = rec.ke[i] + rec.pe[i]
        c.itemconfig(self.hud1, text=(
            f"t = {rec.t[i]:7.2f} s    cart x = {sim.x:+5.2f} m   v = {sim.v:+6.2f} m/s    "
            f"θ = {math.degrees(sim.theta):+6.1f}°   ω = {sim.omega:+6.2f} rad/s    "
            f"p = {rec.momentum[i]:+7.3f} kg·m/s"))
        energies = f"KE = {rec.ke[i]:6.2f} J  PE = {rec.pe[i]:6.2f} J  E = {E:6.2f} J"
        if rec.fourth == "motor":
            motor = ("motor off" if a is None
                     else f"motor a = {a:+6.2f} m/s² ({rec.force[i]:+.1f} N)")
            middle = (f"you {rec.hand[i]:+7.2f} N" if self.hands
                      else f"motor work = {rec.work[i]:+7.3f} J")
            line2 = f"{motor:<32}    {middle}    {energies}"
        else:
            line2 = (f"you: {self.doing(i):<16} {rec.hand[i]:+7.2f} N    "
                     f"your work = {rec.hand_work[i]:+7.3f} J    {energies}")
        c.itemconfig(self.hud2, text=line2)
        if self.playing:
            state = "PLAYING"
        elif self.time >= rec.duration - 1e-9:
            state = "END"
        else:
            state = "PAUSED"
        if time.perf_counter() < self.notice_until:
            help_ = self.notice
        else:
            help_ = ("[space] play/pause  [←/→] 0.01 s, with shift 1 s  [home/end]  "
                     "[−/+] speed  [m] map  " + ("[esc] close" if self.on_close else "[esc] quit"))
        c.itemconfig(self.hud3, text=clip(f"REPLAY “{clip(rec.name, 18)}”  {state} at "
                                          f"{self.speed:g}×    {help_}", HUD3_CHARS))

        # Cursor on every graph, with a dot on its curve.
        t = rec.t[i]
        values = (math.degrees(rec.theta[i]), rec.x[i], E,
                  a if rec.fourth == "motor" else rec.momentum[i])
        for plot, line, dot, value in zip(self.plots, self.cursor_lines, self.cursor_dots,
                                          values):
            x0, y0, x1, y1 = plot.box
            px = plot.sx(t)
            c.coords(line, px, y0, px, y1)
            if value is None:
                c.itemconfig(dot, state="hidden")
            else:
                py = plot.sy(value)
                c.coords(dot, px - 4, py - 4, px + 4, py + 4)
                c.itemconfig(dot, state="normal")

        # The phase map, if shown, with the last MAP_TRAIL frames as a trail.
        if self.phase_map is not None and self.phase_map.shown:
            trail = []
            for k in range(MAP_TRAIL - 1, -1, -1):
                tk_ = rec.t[i] - k / FPS
                if tk_ >= 0:
                    j = rec.index(tk_)
                    trail.append(PhaseMap.tilt_rate(rec.theta[j], rec.omega[j]))
            moved = [name for name in LIVE_SETTINGS
                     if getattr(sim.p, name) != getattr(self.map_params, name)]
            if moved:                             # a slider moved in the run: new colours
                for name in moved:
                    setattr(self.map_params, name, getattr(sim.p, name))
                if getattr(self.map_control, "reads_settings", True):
                    self.phase_map.restart()
            self.phase_map.work()
            self.phase_map.update(rec.theta[i], rec.omega[i], trail, sim.p)

        # Buttons and time slider (setting the slider's variable does not
        # call on_slider).
        text = "Pause" if self.playing else "Play"
        if self.play_btn.cget("text") != text:
            self.play_btn.config(text=text)
        if abs(self.slider_value - self.time) >= rec.dt / 2:
            self.slider_value = self.time
            self.time_var.set(self.time)


# --------------------------------------------------------------------------
# Running ideas
# --------------------------------------------------------------------------

def make_root() -> tk.Tk:
    root = tk.Tk()
    root.resizable(False, False)
    root.configure(bg=BG)
    return root


def make_popup(parent) -> tk.Toplevel:
    """A second window, next to the main one (for the Replay button)."""
    window = tk.Toplevel(parent)
    window.resizable(False, False)
    window.configure(bg=BG)
    window.lift()
    window.focus_force()
    return window


def cancel_pending(root: tk.Tk):
    """Cancel a closed window's scheduled callbacks (its next frame, key
    checks), so they cannot fire once the next window is open."""
    try:
        for after_id in root.tk.splitlist(root.tk.call("after", "info")):
            root.tk.call("after", "cancel", after_id)
    except tk.TclError:
        pass


def replay(rec: Recording):
    """Open a replay window for a Recording from simulate()."""
    root = make_root()
    Replay(root, rec)
    root.mainloop()


def show(idea: Idea, live=False):
    """Replay an idea, or run it live. The windows' Run live and Replay
    buttons switch between the two; each starts the idea again at t = 0."""
    mode, rec = ("live" if live else "replay"), None
    while mode:
        if mode == "replay" and rec is None:
            rec = simulate(idea.control, idea.duration, idea.params, idea.name)
            print(rec.summary())
        root = make_root()
        window = Replay(root, rec, idea) if mode == "replay" else App(root, idea)
        root.mainloop()
        cancel_pending(root)
        mode = window.next_mode


def run(control, duration=10.0, params=None, name="run", live=False):
    """Simulate one control and replay it (or run it live)."""
    show(Idea(name, control, duration, params), live)


def run_ideas(ideas, default, live=False):
    """The command line of rail_controls.py:

        python3 rail_controls.py [name] [--live]

    runs the idea called `name` (or `default`) and replays it, or with
    --live (or live=True) runs it live. `name` may also be a replay file (a
    saved live run, e.g. run-1), which is replayed."""
    args = sys.argv[1:]
    if "--live" in args:
        live = True
        args = [a for a in args if a != "--live"]
    name = args[0] if args else default
    if name in ideas:
        spec = ideas[name]
        if not isinstance(spec, dict):
            spec = {"control": spec}
        show(Idea(name=name, **spec), live)
        return
    if find_recording(name) is None:
        files = list_recordings()
        print(f"There is no idea or replay file called {name!r}. The ideas are: "
              f"{', '.join(ideas)}" + (f"; the replay files: {', '.join(files)}" if files else ""))
        sys.exit(2)
    if live:
        print("A replay file can only be replayed, not run live.")
    replay_file(name, ideas)


def replay_file(name, ideas=None):
    """Replay a saved run: a replay file, given by its name in recordings/
    (such as run-1) or by its path. For the command line, so a problem ends
    the program with a message. A run of an idea in ideas (as in
    rail_controls.py) gets its control's colours on the phase map."""
    path = find_recording(name)
    if path is None:
        files = list_recordings()
        print(f"There is no replay file called {name!r}. " + (
            f"The replay files are: {', '.join(files)}" if files
            else "Save a live run first (the Save button)."))
        sys.exit(2)
    try:
        take = Take.load(path)
    except (OSError, ValueError) as err:
        print(f"Cannot replay {shown(path)}: {err}")
        sys.exit(2)
    rec = simulate_take(take, path.stem)
    print(rec.summary())
    spec = (ideas or {}).get(take.idea)
    control = spec.get("control") if isinstance(spec, dict) else spec
    root = make_root()
    Replay(root, rec, map_control=control)
    root.mainloop()
    cancel_pending(root)


def main():
    """python3 rail_pendulum.py: the interactive window.
    python3 rail_pendulum.py run-1: replay the saved run run-1 (see Take)."""
    if len(sys.argv) > 1:
        replay_file(sys.argv[1])
        return
    root = make_root()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
