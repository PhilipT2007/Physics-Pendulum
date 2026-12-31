"""
Double pendulum on a rail.

The cart of rail_pendulum.py with a double pendulum hanging from it: an
upper link that swings about the pivot on the cart, and a lower link that
swings about the end of the upper one. Each link is a uniform rod with a
point mass (a "bob") at its end, like the pendulum in pendulum.py. The cart
slides without friction between spring bumpers, so it moves opposite to the
swing, and the centre of mass (CM) of the whole system stays put until
something pushes it. A double pendulum is chaotic: two releases a billionth
of a radian apart soon swing in entirely different ways.

The equations of motion come from the Lagrangian, as in rail_pendulum.py:
the kinetic and potential energy in the three coordinates x (the cart),
theta1 and theta2 (the links), then Lagrange's equations. They are linear
in the three accelerations, a 3x3 system solved every time the
accelerations are needed. RK4 advances the motion in steps of 1 ms. Every
force from outside the system (the bumpers, the mouse, the arrow keys) acts
in the equations as a generalized force.

Display: tkinter (standard library, no extra installs).
  - Left:  rail, bumpers, cart, both links, the lower bob's trail and the
           centre of mass.
  - Right: both angles theta1(t) and theta2(t), the cart position x(t), the
           energy and the horizontal momentum.
  - Below: sliders for every parameter.

Controls:
  Drag the cart       pull it along the rail (through a stiff invisible spring)
  Drag elsewhere      pull the nearer bob towards the mouse, through a spring:
                      a force, so the pendulum keeps moving while you pull.
                      Let go and it swings on as it was moving
  Left / Right        push the cart while the key is held
  Space               pause / resume
  R                   reset (also the Reset button); the centre of mass starts
                      in the middle of the rail
  S                   save the run as a replay file (also the Save button)
  Esc                 quit

Replay files: as in rail_pendulum.py, everything you do in a run is
recorded (a run starts at a reset). Save writes the run so far to
recordings/double-1.json (then double-2, ...), and the Replay button shows
it in a replay window, with graphs of the whole run, play/pause and a time
slider. To replay a saved run later:

    python3 double_pendulum.py double-1     (or: python3 double_controls.py double-1)

The replay is simulated again from what you did, timestep by timestep, so it
is exactly the run you saw, chaos or not.

Programming the cart: double_controls.py holds "ideas", each with a control
that sets the cart's acceleration, as rail_controls.py does for the single
pendulum. One of them balances both links upright.

How it is simulated is explained in docs/double_pendulum_explainer.html.
"""

import bisect
import json
import math
import os
import sys
import time
import tkinter as tk
import traceback
from array import array
from collections import namedtuple
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

from widgets import ClickButton
from falling_particle import BG, FG, GRID, PARTICLE, Y_COLOR, DIM
from pendulum import Plot, SEGMENT_POOL, wrap_angle
import rail_pendulum as rail
from rail_pendulum import (
    RAIL_HALF, BUMPER_K, BUMPER_SUBSTEPS, GRAB_OMEGA, GRAB_REACH, PUSH_ACCEL,
    RailPendulum, RailView, GapPlot, on_edge,
    ControlError, as_control, read_control, steps,
    find_recording, list_recordings, next_recording, shown, clip, replay_command,
    make_root, make_popup, cancel_pending,
    # The window's layout, as in the pendulum on a rail.
    WIDTH, HEIGHT, VIEW_W, VIEW_CX, RAIL_Y, CART_HW, FPS, TRAIL_LEN, MIN_TIME_AXIS,
    MAX_POINTS, X_PLOT, KEY_DEBOUNCE_MS, PLOT_L, PLOT_R, PLOT_ROWS, GAP_POOL, SPEEDS,
    PLOT_POINTS, NOTICE_S, HUD3_CHARS, ROD, CM_COLOR, X_COLOR, TOTAL_E,
)

__all__ = ["Params", "MassTerms", "mass_terms", "normal_periods", "DoublePendulum",
           "DrivenDoublePendulum", "State", "Idea", "steps", "simulate", "run", "show",
           "run_ideas", "replay_file", "ControlError"]


# --------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------

PULL_LIMIT = 60.0      # a mouse spring is never faster than this on the part it pulls [rad/s]


@dataclass
class Params:
    mc: float = 1.0              # cart mass [kg]
    m1: float = 0.5              # upper bob mass [kg]
    M1: float = 0.25             # upper rod mass [kg] (uniform rod)
    L1: float = 1.0              # upper rod length [m]
    m2: float = 0.5              # lower bob mass [kg]
    M2: float = 0.25             # lower rod mass [kg] (uniform rod)
    L2: float = 1.0              # lower rod length [m]
    g: float = 9.81              # gravitational acceleration [m/s^2]
    gamma: float = 0.0           # joint damping [1/s], at the pivot and the middle joint
    theta1_0: float = math.radians(90)   # start angle of the upper link [rad], 0 = hanging down
    theta2_0: float = math.radians(90)   # start angle of the lower link [rad], from the vertical
    v0: float = 0.0              # start velocity of the whole system [m/s]
    dt: float = 0.001            # physics timestep [s]


MassTerms = namedtuple("MassTerms", "Mt S1 S2 I1 I2 C")


def mass_terms(p) -> MassTerms:
    """The six combinations of the masses and lengths that the equations of
    motion need:

      Mt  everything that moves sideways with the cart: mc + m1 + M1 + m2 + M2
      S1  mass times distance below the pivot, summed, for what the upper
          link carries: (M1/2 + m1 + m2 + M2) L1. The lower link's mass all
          sits at the end of the upper link, as far as the upper link knows.
      S2  the same for the lower link, about the middle joint: (M2/2 + m2) L2
      I1  moment of inertia of the upper link about the pivot, with the
          lower link's mass at its end: (M1/3 + m1 + m2 + M2) L1^2
      I2  moment of inertia of the lower link about the middle joint:
          (M2/3 + m2) L2^2
      C   couples the two swings: (M2/2 + m2) L1 L2 = S2 L1
    """
    below = p.m2 + p.M2                # what hangs from the middle joint
    return MassTerms(p.mc + p.m1 + p.M1 + below,
                     (p.M1 / 2 + p.m1 + below) * p.L1,
                     (p.M2 / 2 + p.m2) * p.L2,
                     (p.M1 / 3 + p.m1 + below) * p.L1 ** 2,
                     (p.M2 / 3 + p.m2) * p.L2 ** 2,
                     (p.M2 / 2 + p.m2) * p.L1 * p.L2)


def solve3(a, b, c, d, e, f, r0, r1, r2):
    """Solve the symmetric 3x3 system

        [ a  b  c ] [q0]   [r0]
        [ b  d  e ] [q1] = [r1]
        [ c  e  f ] [q2]   [r2]

    with Cramer's rule: q = adj(A) r / det(A). The adjugate of a symmetric
    matrix is symmetric, so it takes six cofactors."""
    A00, A01, A02 = d * f - e * e, c * e - b * f, b * e - c * d
    A11, A12, A22 = a * f - c * c, b * c - a * e, a * d - b * b
    det = a * A00 + b * A01 + c * A02
    return ((A00 * r0 + A01 * r1 + A02 * r2) / det,
            (A01 * r0 + A11 * r1 + A12 * r2) / det,
            (A02 * r0 + A12 * r1 + A22 * r2) / det)


def normal_periods(p, free=True):
    """The periods of the two ways the pendulum swings when it swings only a
    little, its normal modes [s]: the slow one, where both links swing the
    same way, then the fast one, where they swing against each other.
    free=True: on the free cart. free=False: with the cart held still or
    moved by the motor, as on a fixed pivot.

    For small angles the equations of motion become A theta'' = -G theta,
    with G = diag(S1 g, S2 g) and A = [[I1, C], [C, I2]] for a fixed pivot.
    On the free cart the cart moves to keep the centre of mass still, which
    takes (S1, S2)^T (S1, S2) / Mt off A. A mode swings at the angular
    frequency w where det(G - w^2 A) = 0, a quadratic in w^2."""
    if p.g <= 0:
        return math.inf, math.inf
    Mt, S1, S2, I1, I2, C = mass_terms(p)
    a11, a12, a22 = I1, C, I2
    if free:
        a11, a12, a22 = a11 - S1 * S1 / Mt, a12 - S1 * S2 / Mt, a22 - S2 * S2 / Mt
    g1, g2 = S1 * p.g, S2 * p.g
    # (a11 a22 - a12^2) w^4 - (a11 g2 + a22 g1) w^2 + g1 g2 = 0
    A, B = a11 * a22 - a12 * a12, a11 * g2 + a22 * g1
    root = math.sqrt(max(0.0, B * B - 4 * A * g1 * g2))
    slow, fast = 2 * g1 * g2 / (B + root), (B + root) / (2 * A)     # w^2 of each mode
    return 2 * math.pi / math.sqrt(slow), 2 * math.pi / math.sqrt(fast)


def joint_heat(p, terms, dt, w1a, w1b, w2a, w2b):
    """The heat the joint damping makes in a timestep in which the angular
    velocities go from (w1a, w2a) to (w1b, w2b), taken as changing
    steadily [J]. The damping power is gamma (I1 w1^2 + I2 (w2 - w1)^2)."""
    if p.gamma == 0:
        return 0.0
    I1, I2 = terms.I1, terms.I2
    ba, bb = w2a - w1a, w2b - w1b
    return p.gamma * dt * (I1 * (w1a * w1a + w1a * w1b + w1b * w1b)
                           + I2 * (ba * ba + ba * bb + bb * bb)) / 3


class DoublePendulum:
    """Cart of mass mc on a frictionless rail, carrying a double pendulum.
    The upper link (a uniform rod of mass M1 and length L1, with a bob of
    mass m1 at its end) swings about the pivot on the cart. The lower link
    (M2, L2, m2) swings about the upper bob.

    Coordinates: x = cart position [m]; theta1, theta2 = the angles of the
    upper and the lower link from straight down [rad], each positive when
    its link points to the right. Both are measured from the vertical: the
    lower link's angle is not taken relative to the upper link.
    """

    def __init__(self, p: Params):
        self.p = p
        self.grab_target = None    # x the mouse pulls the cart towards, or None
        self.pull = None           # (bob, x, y): the mouse pulls bob 1 or 2 towards (x, y)
        self.push = 0              # -1, 0 or +1 from the arrow keys
        self.reset()

    def reset(self):
        """Start from theta1_0 and theta2_0 with the centre of mass in the
        middle of the rail, everything moving together at v0 (so the
        pendulum starts at rest relative to the cart)."""
        p = self.p
        Mt, S1, S2 = mass_terms(p)[:3]
        x0 = -(S1 * math.sin(p.theta1_0) + S2 * math.sin(p.theta2_0)) / Mt
        self.set_state(x0, p.v0, p.theta1_0, 0.0, p.theta2_0, 0.0)

    def set_state(self, x, v, theta1, omega1, theta2, omega2):
        self.t = 0.0
        self.x, self.v = x, v
        self.theta1, self.omega1 = wrap_angle(theta1), omega1
        self.theta2, self.omega2 = wrap_angle(theta2), omega2

    @property
    def state(self):
        """(x, v, theta1, omega1, theta2, omega2)."""
        return (self.x, self.v, self.theta1, self.omega1, self.theta2, self.omega2)

    @property
    def terms(self) -> MassTerms:
        return mass_terms(self.p)

    # ---- forces from outside ------------------------------------------------

    @staticmethod
    def spring(mass, Mt):
        """Stiffness [N/m] and damping [N·s/m] of a mouse spring that pulls
        on a part of the given mass. Like the cart spring of rail_pendulum.py
        they are scaled by the total mass Mt, so the pendulum feels equally
        stiff whatever it weighs. But on the part itself the spring is never
        faster than PULL_LIMIT: the mass felt at a point is never less than
        the point mass sitting there, so this keeps the spring well within
        what RK4 can follow, even for a light bob on a heavy pendulum."""
        w, top = GRAB_OMEGA, PULL_LIMIT
        return min(Mt * w * w, mass * top * top), min(2 * Mt * w, 2 * mass * top)

    def cart_force(self, x, v, Mt):
        """Every horizontal force on the cart from outside the system: the
        bumpers, the mouse and the arrow keys [N]."""
        F = RailPendulum.bumper_force(x)
        if self.grab_target is not None:
            k, c = self.spring(self.p.mc, Mt)
            F += k * (self.grab_target - x) - c * v
        return F + self.push * PUSH_ACCEL * Mt

    def pull_force(self, Mt, x, v, s1, c1, w1, s2, c2, w2):
        """The force (Fx, Fy) [N] of the mouse spring on the bob it pulls, a
        spring with damping between the bob and the mouse. s1 and c1 are the
        sine and cosine of theta1, s2 and c2 those of theta2."""
        bob, tx, ty = self.pull
        p = self.p
        bx, by = x + p.L1 * s1, -p.L1 * c1
        vx, vy = v + p.L1 * c1 * w1, p.L1 * s1 * w1
        mass = p.m1
        if bob == 2:
            bx, by = bx + p.L2 * s2, by - p.L2 * c2
            vx, vy = vx + p.L2 * c2 * w2, vy + p.L2 * s2 * w2
            mass = p.m2
        k, c = self.spring(mass, Mt)
        return k * (tx - bx) - c * vx, k * (ty - by) - c * vy

    def outside_forces(self, Mt, x, v, s1, c1, w1, s2, c2, w2):
        """Every force from outside the system, as generalized forces
        (Qx, Q1, Q2): what the force does per unit of x, theta1 and theta2.

        The force on the cart only moves x, so it goes into Qx alone. A force
        (Fx, Fy) on a bob does work F . dr, where r is the bob's position, so
        Q = J^T F with J = dr/d(x, theta1, theta2), the bob's Jacobian:
          upper bob, r = (x + L1 s1, -L1 c1):          Q = (Fx, L1 (c1 Fx + s1 Fy), 0)
          lower bob, r adds (L2 s2, -L2 c2) to that:   Q2 = L2 (c2 Fx + s2 Fy) as well.
        """
        Qx, Q1, Q2 = self.cart_force(x, v, Mt), 0.0, 0.0
        if self.pull is not None:
            p = self.p
            Fx, Fy = self.pull_force(Mt, x, v, s1, c1, w1, s2, c2, w2)
            Qx += Fx
            Q1 = p.L1 * (c1 * Fx + s1 * Fy)
            if self.pull[0] == 2:
                Q2 = p.L2 * (c2 * Fx + s2 * Fy)
        return Qx, Q1, Q2

    # ---- equations of motion ----------------------------------------------

    def accelerations(self, x, v, theta1, omega1, theta2, omega2):
        """Solve the three equations of motion for (x'', theta1'', theta2'').

        With the energies

          T = 1/2 Mt x'^2 + x' (S1 c1 th1' + S2 c2 th2') + 1/2 I1 th1'^2
              + 1/2 I2 th2'^2 + C c12 th1' th2'
          V = g (S1 (1 - c1) + S2 (1 - c2))      (+ the bumper springs)

        (c1 = cos th1, c2 = cos th2, c12 = cos(th1 - th2), s for sine, see
        mass_terms), Lagrange's equations d/dt dT/dq' - dT/dq = -dV/dq + Q for
        q = x, th1, th2 are

          [ Mt     S1 c1   S2 c2 ] [x''  ]   [ S1 s1 th1'^2 + S2 s2 th2'^2 + Qx ]
          [ S1 c1  I1      C c12 ] [th1''] = [ -C s12 th2'^2 - S1 g s1 + Q1     ]
          [ S2 c2  C c12   I2    ] [th2'']   [  C s12 th1'^2 - S2 g s2 + Q2     ]

        Q are the outside forces (see outside_forces) and the joint damping:
        a torque -gamma I1 th1' at the pivot, and -gamma I2 (th2' - th1') on
        the lower link at the middle joint (and its opposite on the upper
        link). The matrix is the kinetic energy's, so it is positive
        definite: its determinant is at least mc (m1 + M1/3)(m2 + M2/3)
        L1^2 L2^2, never zero. solve3 solves it with Cramer's rule.
        """
        p = self.p
        terms = mass_terms(p)
        Mt, S1, S2, I1, I2, C = terms
        s1, c1 = math.sin(theta1), math.cos(theta1)
        s2, c2 = math.sin(theta2), math.cos(theta2)
        s12, c12 = s1 * c2 - c1 * s2, c1 * c2 + s1 * s2     # sin and cos of theta1 - theta2
        Qx, Q1, Q2 = self.outside_forces(Mt, x, v, s1, c1, omega1, s2, c2, omega2)
        bend = p.gamma * I2 * (omega2 - omega1)          # damping torque at the middle joint
        r0 = S1 * s1 * omega1 * omega1 + S2 * s2 * omega2 * omega2 + Qx
        r1 = -C * s12 * omega2 * omega2 - S1 * p.g * s1 - p.gamma * I1 * omega1 + bend + Q1
        r2 = C * s12 * omega1 * omega1 - S2 * p.g * s2 - bend + Q2
        return solve3(Mt, S1 * c1, S2 * c2, I1, C * c12, I2, r0, r1, r2)

    def derivative(self, state):
        x, v, theta1, omega1, theta2, omega2 = state
        a_x, a_1, a_2 = self.accelerations(x, v, theta1, omega1, theta2, omega2)
        return (v, a_x, omega1, a_1, omega2, a_2)

    def step(self, dt: float):
        """Advance one timestep. The bumper force switches on abruptly, which
        RK4 (built for smooth forces) handles poorly, so at or near a bumper
        the step is split into BUMPER_SUBSTEPS smaller ones, as in
        rail_pendulum.py."""
        if abs(self.x) + 2 * abs(self.v) * dt > RAIL_HALF:
            h = dt / BUMPER_SUBSTEPS
            for _ in range(BUMPER_SUBSTEPS):
                self.rk4(h)
        else:
            self.rk4(dt)

    def rk4(self, dt: float):
        """One RK4 step on the state (x, v, theta1, omega1, theta2, omega2)."""
        s0 = self.state
        k1 = self.derivative(s0)
        k2 = self.derivative(tuple(a + 0.5 * dt * b for a, b in zip(s0, k1)))
        k3 = self.derivative(tuple(a + 0.5 * dt * b for a, b in zip(s0, k2)))
        k4 = self.derivative(tuple(a + dt * b for a, b in zip(s0, k3)))
        x, v, theta1, omega1, theta2, omega2 = (
            a + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            for a, b1, b2, b3, b4 in zip(s0, k1, k2, k3, k4))
        self.x, self.v = x, v
        self.theta1, self.omega1 = wrap_angle(theta1), omega1
        self.theta2, self.omega2 = wrap_angle(theta2), omega2
        self.t += dt

    # ---- measured quantities -----------------------------------------------

    @property
    def kinetic(self) -> float:
        Mt, S1, S2, I1, I2, C = mass_terms(self.p)
        v, w1, w2 = self.v, self.omega1, self.omega2
        c1, c2 = math.cos(self.theta1), math.cos(self.theta2)
        c12 = math.cos(self.theta1 - self.theta2)
        return (0.5 * Mt * v * v + v * (S1 * c1 * w1 + S2 * c2 * w2)
                + 0.5 * I1 * w1 * w1 + 0.5 * I2 * w2 * w2 + C * c12 * w1 * w2)

    @property
    def potential(self) -> float:
        """Gravity (zero when both links hang straight down) plus bumper springs."""
        S1, S2 = mass_terms(self.p)[1:3]
        grav = self.p.g * (S1 * (1 - math.cos(self.theta1)) + S2 * (1 - math.cos(self.theta2)))
        over = max(0.0, abs(self.x) - RAIL_HALF)
        return grav + 0.5 * BUMPER_K * over ** 2

    @property
    def energy(self) -> float:
        return self.kinetic + self.potential

    @property
    def momentum(self) -> float:
        """Total horizontal momentum, dT/dx'. Only an outside force can change it."""
        Mt, S1, S2 = mass_terms(self.p)[:3]
        return (Mt * self.v + S1 * math.cos(self.theta1) * self.omega1
                + S2 * math.cos(self.theta2) * self.omega2)

    def centre_of_mass(self):
        """(x, y) of the whole system's centre of mass; y = 0 at the rail, up +."""
        Mt, S1, S2 = mass_terms(self.p)[:3]
        return (self.x + (S1 * math.sin(self.theta1) + S2 * math.sin(self.theta2)) / Mt,
                -(S1 * math.cos(self.theta1) + S2 * math.cos(self.theta2)) / Mt)

    def bob_positions(self):
        """((x1, y1), (x2, y2)): where the upper and the lower bob are [m];
        y = 0 at the rail, up +."""
        p = self.p
        x1 = self.x + p.L1 * math.sin(self.theta1)
        y1 = -p.L1 * math.cos(self.theta1)
        return (x1, y1), (x1 + p.L2 * math.sin(self.theta2), y1 - p.L2 * math.cos(self.theta2))

    def pull_now(self):
        """The force (Fx, Fy) [N] the mouse pulls a bob with right now, or None."""
        if self.pull is None:
            return None
        s1, c1 = math.sin(self.theta1), math.cos(self.theta1)
        s2, c2 = math.sin(self.theta2), math.cos(self.theta2)
        return self.pull_force(mass_terms(self.p).Mt, self.x, self.v, s1, c1, self.omega1,
                               s2, c2, self.omega2)

    def pull_size(self) -> float:
        """How hard the mouse pulls a bob right now [N] (0 when it does not)."""
        force = self.pull_now()
        return 0.0 if force is None else math.hypot(*force)

    def hand_force(self) -> float:
        """How hard you push the cart right now [N]: the mouse spring and the
        arrow keys (cart_force without the bumpers)."""
        if self.grab_target is None and not self.push:
            return 0.0
        return self.cart_force(self.x, self.v, mass_terms(self.p).Mt) - RailPendulum.bumper_force(self.x)

    @property
    def small_angle_periods(self):
        """The periods of the two normal modes on the free cart [s], slow first."""
        return normal_periods(self.p, free=True)


# --------------------------------------------------------------------------
# Programmed control: a motor moves the cart
# --------------------------------------------------------------------------

class DrivenDoublePendulum(DoublePendulum):
    """DoublePendulum whose cart can be moved by a motor, as in
    rail_pendulum.DrivenRailPendulum.

    cart_accel is the acceleration the motor gives the cart [m/s^2], or None
    when the motor is off: then the cart runs free, exactly as in
    DoublePendulum. The motor pushes with whatever force that takes, however
    the pendulum swings. Bumpers, the mouse and the arrow keys push on top
    of it, so at the rail ends (or when you disturb it) the cart stops
    following cart_accel exactly.
    """

    def __init__(self, p: Params):
        self.cart_accel = None
        super().__init__(p)

    def swing_accelerations(self, terms, a, s1, c1, w1, s2, c2, w2):
        """(theta1'', theta2'') while the cart accelerates at exactly a: the
        last two equations of motion with x'' = a, a double pendulum whose
        pivot is being accelerated. A 2x2 system, solved with Cramer's rule;
        its determinant I1 I2 - (C c12)^2 is at least (m1 + M1/3)(m2 + M2/3)
        L1^2 L2^2."""
        p = self.p
        _, S1, S2, I1, I2, C = terms
        s12, c12 = s1 * c2 - c1 * s2, c1 * c2 + s1 * s2
        bend = p.gamma * I2 * (w2 - w1)
        r1 = -C * s12 * w2 * w2 - S1 * p.g * s1 - p.gamma * I1 * w1 + bend - S1 * c1 * a
        r2 = C * s12 * w1 * w1 - S2 * p.g * s2 - bend - S2 * c2 * a
        k = C * c12
        det = I1 * I2 - k * k
        return (I2 * r1 - k * r2) / det, (I1 * r2 - k * r1) / det

    def accelerations(self, x, v, theta1, omega1, theta2, omega2):
        a = self.cart_accel
        if a is None:
            return super().accelerations(x, v, theta1, omega1, theta2, omega2)
        terms = mass_terms(self.p)
        Mt, S1, S2, I1, I2, C = terms
        s1, c1 = math.sin(theta1), math.cos(theta1)
        s2, c2 = math.sin(theta2), math.cos(theta2)
        a1, a2 = self.swing_accelerations(terms, a, s1, c1, omega1, s2, c2, omega2)
        # Outside forces (bumpers, mouse, keys) add to all three accelerations
        # just as they do for the free cart: the equations are linear, so a
        # generalized force Q on its own gives M^-1 Q.
        Qx, Q1, Q2 = self.outside_forces(Mt, x, v, s1, c1, omega1, s2, c2, omega2)
        if Qx or Q1 or Q2:
            c12 = c1 * c2 + s1 * s2
            dx, d1, d2 = solve3(Mt, S1 * c1, S2 * c2, I1, C * c12, I2, Qx, Q1, Q2)
            return a + dx, a1 + d1, a2 + d2
        return a, a1, a2

    def motor_force(self) -> float:
        """How hard the motor pushes the cart right now [N]. This is the first
        equation of motion, Mt x'' + S1 c1 th1'' + S2 c2 th2'' =
        S1 s1 th1'^2 + S2 s2 th2'^2 + F, with x'' = cart_accel and th1'', th2''
        from swing_accelerations."""
        a = self.cart_accel
        if a is None:
            return 0.0
        terms = mass_terms(self.p)
        Mt, S1, S2 = terms[:3]
        w1, w2 = self.omega1, self.omega2
        s1, c1 = math.sin(self.theta1), math.cos(self.theta1)
        s2, c2 = math.sin(self.theta2), math.cos(self.theta2)
        a1, a2 = self.swing_accelerations(terms, a, s1, c1, w1, s2, c2, w2)
        return Mt * a + S1 * (c1 * a1 - s1 * w1 * w1) + S2 * (c2 * a2 - s2 * w2 * w2)

    @property
    def driven_periods(self):
        """The periods of the two normal modes while the motor drives the
        cart [s], slow first. The cart then moves as told whatever the
        pendulum does, like a fixed pivot. (A free cart swings faster, see
        small_angle_periods.)"""
        return normal_periods(self.p, free=False)


class State(namedtuple("State", "t x v theta1 omega1 theta2 omega2 params")):
    """What a control function sees: the system at time t (read-only).

    t [s]; x, v cart position [m] and velocity [m/s]; theta1, theta2 the
    angles of the upper and the lower link from straight down [rad] (+ =
    pointing to the right); omega1, omega2 their rates of change [rad/s];
    params the run's Params. The properties below are worked out from those.
    """
    __slots__ = ()

    @property
    def theta1_deg(self) -> float:
        """The upper link's angle in degrees."""
        return math.degrees(self.theta1)

    @property
    def theta2_deg(self) -> float:
        """The lower link's angle in degrees."""
        return math.degrees(self.theta2)

    @property
    def lean1(self) -> float:
        """The upper link's tilt from upright [rad]: 0 = straight up, + = its
        bob to the left of the pivot. Its rate of change is omega1."""
        return wrap_angle(self.theta1 - math.pi)

    @property
    def lean2(self) -> float:
        """The lower link's tilt from upright [rad]: 0 = straight up, + = its
        bob to the left of the middle joint. Its rate of change is omega2."""
        return wrap_angle(self.theta2 - math.pi)

    @property
    def terms(self) -> MassTerms:
        """Mt, S1, S2, I1, I2, C (see mass_terms)."""
        return mass_terms(self.params)

    @property
    def bob1_x(self) -> float:
        """Upper bob position along the rail [m]."""
        return self.x + self.params.L1 * math.sin(self.theta1)

    @property
    def bob1_y(self) -> float:
        """Upper bob height relative to the rail [m] (negative below it)."""
        return -self.params.L1 * math.cos(self.theta1)

    @property
    def bob2_x(self) -> float:
        """Lower bob position along the rail [m]."""
        return self.bob1_x + self.params.L2 * math.sin(self.theta2)

    @property
    def bob2_y(self) -> float:
        """Lower bob height relative to the rail [m] (negative below it)."""
        return self.bob1_y - self.params.L2 * math.cos(self.theta2)

    @property
    def swing_energy(self) -> float:
        """The energy of the swing as seen from the cart [J]: zero when both
        links hang still. The motor changes it at the rate -a *
        swing_momentum, the only way a control can."""
        p = self.params
        _, S1, S2, I1, I2, C = mass_terms(p)
        w1, w2 = self.omega1, self.omega2
        kinetic = (0.5 * I1 * w1 * w1 + 0.5 * I2 * w2 * w2
                   + C * math.cos(self.theta1 - self.theta2) * w1 * w2)
        return kinetic + p.g * (S1 * (1 - math.cos(self.theta1)) + S2 * (1 - math.cos(self.theta2)))

    @property
    def top_energy(self) -> float:
        """The swing energy it takes to stand both links upright, at rest [J]."""
        S1, S2 = mass_terms(self.params)[1:3]
        return 2 * self.params.g * (S1 + S2)

    @property
    def swing_momentum(self) -> float:
        """The pendulum's sideways momentum as seen from the cart [kg·m/s]:
        S1 cos(theta1) omega1 + S2 cos(theta2) omega2. Accelerating the cart
        at a changes the swing energy at the rate -a times this."""
        S1, S2 = mass_terms(self.params)[1:3]
        return S1 * math.cos(self.theta1) * self.omega1 + S2 * math.cos(self.theta2) * self.omega2

    @property
    def swing_periods(self):
        """The periods of the two normal modes while the motor drives the
        cart [s]: (slow, fast). In the slow one both links swing the same
        way, in the fast one against each other."""
        return normal_periods(self.params, free=False)


@dataclass
class Idea:
    """One programmed run: a control, how long to simulate it [s] and the
    settings. See double_controls.py."""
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
        self.t, self.x, self.v = [], [], []
        self.theta1, self.omega1, self.theta2, self.omega2 = [], [], [], []
        self.accel = []           # cart acceleration asked for [m/s^2], None = motor off
        self.force = []           # force of the motor on the cart [N]
        self.work = []            # work done by the motor so far [J]
        self.grab = []            # where the mouse pulled the cart to [m], None = it did not
        self.pull = []            # (bob, x, y) the mouse pulled a bob towards, None = it did not
        self.push = []            # the arrow keys: -1 (left), 0 or +1 (right)
        self.hand = []            # your force on the cart, by mouse and arrow keys [N]
        self.tug = []             # how hard you pulled a bob [N]
        self.hand_work = []       # work done by you so far [J]
        self.ke, self.pe = [], []  # kinetic and potential energy [J]
        self.momentum = []        # horizontal momentum [kg·m/s]
        self.setting_from = []    # from these samples on, a slider had changed ...
        self.setting_params = []  # ... the settings to these
        self.jumps = 0.0          # energy that moving the sliders added [J]
        self.recorded = False     # simulated again from a live run (simulate_take)
        self.end_exact = None     # ... and then: did it end exactly where the live run did?
        self.wall_time = 0.0      # how long the computer took [s]

    def add(self, sim, force, work, hand, tug, hand_work):
        self.t.append(sim.t)
        self.x.append(sim.x)
        self.v.append(sim.v)
        self.theta1.append(sim.theta1)
        self.omega1.append(sim.omega1)
        self.theta2.append(sim.theta2)
        self.omega2.append(sim.omega2)
        self.accel.append(sim.cart_accel)
        self.force.append(force)
        self.work.append(work)
        self.grab.append(sim.grab_target)
        self.pull.append(sim.pull)
        self.push.append(sim.push)
        self.hand.append(hand)
        self.tug.append(tug)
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

    def state_at(self, i):
        return (self.x[i], self.v[i], self.theta1[i], self.omega1[i], self.theta2[i], self.omega2[i])

    def summary(self) -> str:
        """A few lines about the run, for the terminal."""
        n = len(self.t)
        hits = sum(1 for k in range(1, n) if abs(self.x[k]) > RAIL_HALF >= abs(self.x[k - 1]))

        def flips(angles):
            """How often a link went over the top: from below the horizontal
            on one side, through upright, to below it on the other. Wobbling
            about upright, as while balancing, is no flip."""
            count, turned, low = 0, angles[0], None     # turned: the angle, unwrapped
            for k in range(n):
                if k:
                    turned += wrap_angle(angles[k] - angles[k - 1])
                if abs(wrap_angle(turned)) <= math.pi / 2:      # below the horizontal
                    turns = round(turned / (2 * math.pi))       # whole turns so far
                    if low is not None:
                        count += abs(turns - low)
                    low = turns
            return count

        def times(k):
            return f"{k} time" + ("" if k == 1 else "s")

        def metres(v):
            return f"{round(v, 2) + 0.0:+.2f} m"      # + 0.0 turns -0.00 into +0.00

        def link(name, angles):
            over = flips(angles)
            text = f"{name} link up to {math.degrees(max(abs(a) for a in angles)):.1f}°"
            return text + (f", over the top {times(over)}" if over else "")

        on = [abs(a) for a in self.accel if a is not None]
        e0, e1 = self.ke[0] + self.pe[0], self.ke[-1] + self.pe[-1]
        work, hand_work = self.work[-1], self.hand_work[-1]
        dragged = sum(1 for x in self.grab if x is not None) * self.dt
        pulled = [sum(1 for pull in self.pull if pull is not None and pull[0] == bob) * self.dt
                  for bob in (1, 2)]
        pushed = sum(1 for k in self.push if k) * self.dt
        changed = [words for name, words in LIVE_SETTINGS.items()
                   if any(getattr(q, name) != getattr(self.params, name)
                          for q in self.setting_params)]

        bumps = f"hit a bumper {times(hits)}" if hits else "never reached a bumper"
        again = "again " if self.recorded else ""
        lines = [f'"{self.name}": {self.duration:g} s simulated {again}in {self.wall_time:.2f} s',
                 f"  cart    x between {metres(min(self.x))} and {metres(max(self.x))}, {bumps}",
                 f"  swing   {link('upper', self.theta1)}; {link('lower', self.theta2)}"]
        if self.fourth == "motor":
            if on:
                lines.append(f"  motor   on for {len(on) * self.dt:.2f} s, largest acceleration "
                             f"{max(on):.2f} m/s², largest force {max(map(abs, self.force)):.2f} N")
            else:
                lines.append("  motor   always off")
        you = []
        for bob, seconds in zip(("upper", "lower"), pulled):
            if seconds:
                you.append(f"pulled the {bob} bob for {seconds:.2f} s")
        if any(pulled):
            you[-1] += f" (largest force {max(self.tug):.1f} N)"
        cart = []
        if dragged:
            cart.append(f"pulled the cart with the mouse for {dragged:.2f} s")
        if pushed:
            cart.append(f"pushed it with the arrow keys for {pushed:.2f} s")
        if cart:
            cart[-1] += f" (largest force {max(map(abs, self.hand)):.1f} N)"
        you += cart
        if changed:
            you.append("changed the " + ", the ".join(changed))
        for k, text in enumerate(you):
            lines.append(("  you     " if k == 0 else "          ") + text)
        energy = f"  energy  {e0:.3f} J at the start, {e1:.3f} J at the end"
        doers = [("the motor", work)] if self.fourth == "motor" else []
        if dragged or pushed or any(pulled):
            doers.append(("you", hand_work))
        if doers:
            energy += "; " + " and ".join(f"{who} did {w:+.3f} J" for who, w in doers) + " of work"
        lines.append(energy)
        # Moving a slider changes the energy at once, except for the damping.
        jolted = any(getattr(q, name) != getattr(self.params, name)
                     for q in self.setting_params for name in LIVE_SETTINGS if name != "gamma")
        if jolted:
            lines.append(f"          the sliders changed it by {self.jumps:+.3f} J")
        if max([self.params.gamma] + [q.gamma for q in self.setting_params]) > 0:
            heat = e0 + work + hand_work + self.jumps - e1
            lines.append(f"          joint damping turned {heat:.3f} J into heat")
        if self.end_exact is not None:
            lines.append("  check   the replay ends exactly where the live run ended"
                         if self.end_exact else
                         "  check   the replay does NOT end where the live run ended"
                         " (was the file edited, or the program changed?)")
        return "\n".join(lines)


def simulate(control, duration=10.0, params=None, name="run") -> Recording:
    """Simulate `duration` seconds with the cart driven by `control` (see
    double_controls.py) and return the Recording. The control is read at
    the start of every timestep and held during it, like a digital
    controller."""
    p = replace(params) if params is not None else Params()
    control = as_control(control)
    sim = DrivenDoublePendulum(p)
    n = max(1, int(round(duration / p.dt)))
    every = math.ceil(n / MAX_SAMPLES)       # 1: every timestep is kept
    n = every * math.ceil(n / every)
    rec = Recording(name, p, p.dt * every)

    def drive(_):
        t = sim.t
        sim.cart_accel = read_control(control, t, State(t, *sim.state, p))

    run_steps(sim, n, every, drive, rec)
    return rec


def run_steps(sim, n, every, drive, rec):
    """Take n timesteps of sim (a DrivenDoublePendulum). Before timestep i,
    drive(i) sets what pushes and pulls during it: the motor, the mouse, the
    arrow keys. Every every-th state, and the last, goes into the Recording
    rec."""
    dt = sim.p.dt
    work = hand_work = 0.0
    start = time.perf_counter()
    for i in range(n + 1):
        sim.t = i * dt      # i * dt, not a running sum: step ends land exactly
        drive(i)
        force, hand, tug = sim.motor_force(), sim.hand_force(), sim.pull_size()
        if i % every == 0 or i == n:
            rec.add(sim, force, work, hand, tug, hand_work)
        if i == n:
            break
        touched = sim.grab_target is not None or sim.push or sim.pull is not None
        v_before, w1_before, w2_before = sim.v, sim.omega1, sim.omega2
        energy_before = sim.energy if touched else 0.0
        sim.step(dt)
        # Work done by the motor during the step (trapezoidal rule).
        motor_work = 0.5 * dt * (force * v_before + sim.motor_force() * sim.v)
        work += motor_work
        if touched:
            # Your work: whatever changed the energy apart from the motor and
            # the joint damping (the bumper springs are part of the energy).
            heat = joint_heat(sim.p, sim.terms, dt, w1_before, sim.omega1, w2_before, sim.omega2)
            hand_work += sim.energy - energy_before - motor_work + heat
    rec.wall_time = time.perf_counter() - start


# --------------------------------------------------------------------------
# Replay files: live runs, recorded
# --------------------------------------------------------------------------

BASE_NAME = "double"          # replay files are double-1.json, or double-pump-1.json for an idea
FILE_FORMAT = "double_pendulum replay file"
LIVE_SETTINGS = {"mc": "cart mass", "m1": "upper bob mass", "M1": "upper rod mass",
                 "L1": "upper rod length", "m2": "lower bob mass", "M2": "lower rod mass",
                 "L2": "lower rod length", "g": "gravity",
                 "gamma": "joint damping"}         # what sliders change during a run
STATE_NAMES = ("x", "v", "theta1", "omega1", "theta2", "omega2")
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
        self.start = tuple(start)        # (x, v, theta1, omega1, theta2, omega2) at the start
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
        self.grab, self.pull, self.push, self.accel = None, None, 0, None

    @classmethod
    def begin(cls, sim, idea=None):
        """Start recording a run of sim from its present state and settings."""
        return cls(sim.p, sim.state, idea)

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
        state = sim.state
        if state != self.end and all(map(math.isfinite, state)):
            events.append((k, "state") + state)        # something set the state
        if sim.p != self.seen:
            for name in LIVE_SETTINGS:
                value = getattr(sim.p, name)
                if value != getattr(self.seen, name):
                    events.append((k, "set", name, value))
            self.seen = replace(sim.p)
        if sim.grab_target != self.grab:
            self.grab = sim.grab_target
            events.append((k, "drag", self.grab))
        if sim.pull != self.pull:
            self.pull = sim.pull
            events.append((k, "pull") + (self.pull if self.pull is not None else (None,)))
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
            self.end = sim.state

    def save(self, path):
        """Write the replay file: JSON, with times in seconds from the start.

          "settings"  cart mass mc; upper bob, rod and length m1, M1, L1;
                      lower bob, rod and length m2, M2, L2 [kg, m]; gravity
                      g [m/s²]; joint damping gamma [1/s]
          "start"     the state at the start: cart position x [m] and
                      velocity v [m/s], the links' angles theta1 and theta2
                      [rad] (0 = straight down) and their rates of change
                      omega1 and omega2 [rad/s]
          "events"    what you did, in time order, one per line:
                        [t, "drag", x]    from time t on, the mouse pulls the
                                          cart towards x [m]; null: let go
                        [t, "pull", b, x, y]   the mouse pulls bob b (1 =
                                          upper, 2 = lower) towards (x, y) [m]
                                          (y = 0 at the rail, up +)
                        [t, "pull", null]  ... and lets go
                        [t, "push", k]    the arrow keys push: -1 left,
                                          +1 right, 0 not at all
                        [t, "set", name, value]   a slider changed a setting
                        [t, "state", x, v, theta1, omega1, theta2, omega2]
                                          the state was set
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
        if isinstance(data, dict) and data.get("format") == rail.FILE_FORMAT:
            raise ValueError("it is a replay file of the single pendulum on a rail: replay it "
                             f"with python3 rail_pendulum.py {path.stem}")
        if not isinstance(data, dict) or data.get("format") != FILE_FORMAT:
            raise ValueError("it is not a replay file of the double pendulum on a rail")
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
            if min(params.mc, params.m1, params.m2, params.L1, params.L2) <= 0 \
                    or min(params.M1, params.M2) < 0:
                raise ValueError(f"{where}: the cart and bob masses mc, m1, m2 and the rod "
                                 "lengths L1, L2 must be more than 0, the rod masses M1, M2 "
                                 "at least 0")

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
        params.theta1_0, params.theta2_0, params.v0 = start[2], start[4], start[1]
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
            elif kind == "pull" and values == [None]:
                take.events.append((k, kind, None))
            elif (kind == "pull" and len(values) == 3 and not isinstance(values[0], bool)
                  and values[0] in (1, 2)):
                take.events.append((k, kind, int(values[0]), number(values[1], where),
                                    number(values[2], where)))
            elif (kind == "push" and len(values) == 1 and not isinstance(values[0], bool)
                  and values[0] in (-1, 0, 1)):
                take.events.append((k, kind, int(values[0])))
            elif kind == "set" and len(values) == 2 and values[0] in LIVE_SETTINGS:
                value = number(values[1], where)
                setattr(p, values[0], value)
                check(p, where)
                take.events.append((k, kind, values[0], value))
            elif kind == "state" and len(values) == len(STATE_NAMES):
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
    the same pulls, pushes, slider moves and motor at the same timesteps.
    That gives exactly the motion of the live run."""
    p = replace(take.params)
    sim = DrivenDoublePendulum(p)
    # The state exactly as recorded (set_state would wrap the angles once more).
    sim.x, sim.v, sim.theta1, sim.omega1, sim.theta2, sim.omega2 = take.start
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
                elif kind == "pull":
                    sim.pull = None if values[0] is None else tuple(values)
                elif kind == "push":
                    sim.push = values[0]
                elif kind == "set":
                    setattr(p, values[0], values[1])
                    slid = True
                else:                                    # "state"
                    sim.x, sim.v, sim.theta1, sim.omega1, sim.theta2, sim.omega2 = values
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
        rec.end_exact = sim.state == tuple(take.end)
    return rec


def list_replays():
    """The names of the double pendulum's replay files in recordings/."""
    return [name for name in list_recordings() if name.startswith(BASE_NAME)]


def save_take(take) -> str:
    """Save a live run: into the file it was saved to before, or else into a
    new one in recordings/ (double-1.json; double-pump-1.json for the live
    idea pump). Returns a short message to show in the window."""
    base = BASE_NAME if take.idea is None else f"{BASE_NAME}-{take.idea}"
    try:
        take.save(take.path or next_recording(base))
    except OSError as err:
        traceback.print_exc()
        return f"could not save the run: {err.strerror or err} (see the terminal)"
    print(f"Saved {take.duration:.2f} s of the run as {shown(take.path)}. Replay it with\n"
          f"    {replay_command(take.path)}")
    return f"saved {take.duration:.1f} s as {shown(take.path, 40)}"


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

THETA2_COLOR = "#9ccc65"      # the lower link's angle, in the graphs and the view


class _AsSingle:
    """A DoublePendulum as RailView sees a pendulum on a rail: the cart and
    the upper link, which RailView draws. RailView sizes the view by the
    rod length, so here that is the length of both links together."""

    def __init__(self, sim):
        p = sim.p
        self.p = SimpleNamespace(L=p.L1 + p.L2, mc=p.mc, M=p.M1, m=p.m1)
        self.x, self.v, self.theta = sim.x, sim.v, sim.theta1
        self._bob = sim.bob_positions()[0]
        self._cm = sim.centre_of_mass()

    def bob_position(self):
        return self._bob

    def centre_of_mass(self):
        return self._cm


class DoubleView(RailView):
    """The left panel for a DoublePendulum: the rail, bumpers, cart, upper
    link, centre of mass and arrows of RailView, plus the lower link with
    an angle arc at the middle joint, and the mouse spring on a bob.

    Items are created once and moved each frame, as in RailView.
    """

    def __init__(self, canvas):
        super().__init__(canvas)
        c = self.c
        self.rod2 = c.create_line(0, 0, 0, 0, fill=ROD, width=3, capstyle="round")
        self.arc2 = c.create_arc(0, 0, 0, 0, start=270, extent=0, style="arc",
                                 outline=THETA2_COLOR, width=2)
        self.arc2_text = c.create_text(0, 0, fill=THETA2_COLOR, font=("Menlo", 10))
        self.bob2 = c.create_oval(0, 0, 0, 0, fill=PARTICLE, outline="#ffd29a", width=2)
        self.pull_band = c.create_line(0, 0, 0, 0, fill=FG, dash=(4, 3), state="hidden")
        self.pull_ring = c.create_oval(0, 0, 0, 0, outline=FG, width=2, state="hidden")
        self.pull_shown = False
        # The upper bob above the lower rod; the centre of mass and the
        # arrows above everything.
        for item in (self.bob, self.cm_ring, self.cm_h, self.cm_v, self.cm_text,
                     self.v_arrow, self.push_arrow, self.a_arrow):
            c.tag_raise(item)

    def draw(self, sim, trail, grab_target=None, push=0, accel=None, pull=None):
        """Show sim's current state (see RailView.draw). trail: recent
        positions of the lower bob [m], oldest first. pull: (bob, x, y), the
        mouse pulling a bob towards (x, y), or None."""
        super().draw(_AsSingle(sim), trail, grab_target, push, accel)
        c, p = self.c, sim.p
        s = self.px_per_m(p.L1 + p.L2)

        def screen(wx, wy):
            return VIEW_CX + wx * s, RAIL_Y - wy * s

        (x1, y1), (x2, y2) = sim.bob_positions()
        jx, jy = screen(x1, y1)
        bx, by = screen(x2, y2)
        c.coords(self.rod2, jx, jy, bx, by)
        c.itemconfig(self.rod2, width=2 + 1.6 * p.M2)
        r = 8 + 6 * math.sqrt(p.m2)
        c.coords(self.bob2, bx - r, by - r, bx + r, by + r)

        # The lower link's angle, from the vertical, at the middle joint.
        deg = math.degrees(sim.theta2)
        c.coords(self.arc2, jx - 30, jy - 30, jx + 30, jy + 30)
        c.itemconfig(self.arc2, extent=deg)
        mid = math.radians(deg / 2)
        c.coords(self.arc2_text, jx + 44 * math.sin(mid), jy + 44 * math.cos(mid))
        c.itemconfig(self.arc2_text, text=f"{deg:.0f}°")

        # The mouse spring, from the bob it pulls to the mouse.
        if pull is not None:
            ax, ay = (jx, jy) if pull[0] == 1 else (bx, by)
            mx, my = screen(pull[1], pull[2])
            c.coords(self.pull_band, ax, ay, mx, my)
            c.coords(self.pull_ring, mx - 5, my - 5, mx + 5, my + 5)
        if (pull is not None) != self.pull_shown:
            self.pull_shown = pull is not None
            for item in (self.pull_band, self.pull_ring):
                c.itemconfig(item, state="normal" if self.pull_shown else "hidden")


def build_plots(c, fourth):
    """The four graphs on the right: both angles, the cart position, the
    energy, and either the momentum (fourth = "momentum") or the motor's
    acceleration (fourth = "motor"). As rail_pendulum.build_plots, with a
    second angle."""
    L, R = PLOT_L, PLOT_R
    rows = PLOT_ROWS
    if fourth == "momentum":
        last = (Plot, "horizontal momentum p(t) [kg·m/s]", CM_COLOR, [(CM_COLOR, 1)])
    else:
        last = (GapPlot, "motor: cart acceleration a(t) [m/s²]", PARTICLE,
                [(PARTICLE, GAP_POOL)])
    specs = [(Plot, "angles θ₁(t), θ₂(t) [°]", FG,
              [(Y_COLOR, SEGMENT_POOL), (THETA2_COLOR, SEGMENT_POOL)]),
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
    for row, entries in ((0, (("θ₂ lower", THETA2_COLOR), ("θ₁ upper", Y_COLOR))),
                         (2, (("total", TOTAL_E), ("PE", Y_COLOR), ("KE", PARTICLE)))):
        x, legend = R - 10, []
        for name, color in entries:
            legend.append(words(x, rows[row][0], name, color, 10, "e"))
            x = c.bbox(legend[-1])[0] - 12
        on_edge(c, legend)
    top = rows[1][0]
    name = words(R - 10, top, "bumpers", DIM, 9, "e")
    left = c.bbox(name)[0]
    on_edge(c, [name, c.create_line(left - 26, top, left - 4, top, fill=DIM, dash=(2, 3))])
    return plots


def bob_name(bob) -> str:
    return "upper" if bob == 1 else "lower"


# --------------------------------------------------------------------------
# Interactive window (and live mode for an idea)
# --------------------------------------------------------------------------

class App:
    """The interactive window. Given an idea (see double_controls.py), the
    idea's control drives the cart live, and the mouse and keys can still
    disturb it."""

    def __init__(self, root: tk.Tk, idea=None):
        self.root = root
        self.idea = idea
        self.next_mode = None         # "replay" when the Replay idea button closed the window
        if idea is None:
            self.params = Params()
            self.sim = DoublePendulum(self.params)
        else:
            self.params = replace(idea.params)     # the sliders change this copy only
            self.sim = DrivenDoublePendulum(self.params)
        self.control = None           # the live idea's control, while it works
        self.control_error = None     # what went wrong, if it failed
        self.step_count = 0           # timesteps since the run started
        self.take = None              # the run's recording (see Take), from its first step
        self.popup = None             # the replay window the Replay button opened, if open
        self.notice, self.notice_until = "", 0.0   # a message for the HUD, and until when
        self.paused = False
        self.dragging_cart = False
        self.grab_offset = 0.0        # mouse x minus cart x when the drag began
        self.pulling = None           # the bob the mouse pulls: 1 (upper), 2 (lower) or None
        self.keys = {"Left": False, "Right": False}
        self.key_time = {"Left": 0.0, "Right": 0.0}
        self.ready = False            # ignore slider callbacks during setup
        self.history = []             # (t, theta1_deg, theta2_deg, x, KE, PE, 4th graph's value)
        self.record_every = 1
        self.frame_count = 0
        self.trail = []               # recent positions of the lower bob in metres
        self.q4_min = 0.5 if idea is None else 0.2   # smallest range of the 4th graph

        root.title("Double pendulum on a rail" if idea is None
                   else f"Double pendulum on a rail: {idea.name} (live)")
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
        root.bind("<Escape>", lambda e: root.destroy())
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
        buttons.grid(row=0, column=0, rowspan=3, sticky="nw", padx=(0, 16))
        actions = [("Reset", self.reset_from_sliders), ("Pause", self.toggle_pause),
                   ("Save", self.save_run), ("Replay", self.replay_run)]
        if self.idea is not None:
            actions.append(("Replay idea", self.switch_to_replay))
        for text, command in actions:
            button = ClickButton(buttons, text=text, width=9, command=command)
            button.pack(pady=2)
            if text == "Pause":
                self.pause_btn = button

        p = self.params
        deg = math.degrees
        # (attribute, label, from, to, resolution, initial value, live?), a row per part
        specs = [
            ("mc", "cart mass [kg]", 0.1, 10.0, 0.1, p.mc, True),
            ("g", "gravity [m/s²]", 0.0, 25.0, 0.01, p.g, True),
            ("gamma", "joint damping [1/s]", 0.0, 1.0, 0.01, p.gamma, True),
            ("v0", "start speed [m/s]", -3.0, 3.0, 0.1, p.v0, False),
            ("m1", "upper bob mass [kg]", 0.1, 5.0, 0.1, p.m1, True),
            ("M1", "upper rod mass [kg]", 0.0, 5.0, 0.05, p.M1, True),
            ("L1", "upper rod length [m]", 0.25, 2.5, 0.05, p.L1, True),
            ("theta1_0", "upper start angle [°]", -179, 179, 1, deg(p.theta1_0), False),
            ("m2", "lower bob mass [kg]", 0.1, 5.0, 0.1, p.m2, True),
            ("M2", "lower rod mass [kg]", 0.0, 5.0, 0.05, p.M2, True),
            ("L2", "lower rod length [m]", 0.25, 2.5, 0.05, p.L2, True),
            ("theta2_0", "lower start angle [°]", -179, 179, 1, deg(p.theta2_0), False),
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

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")

    def reset_from_sliders(self):
        """Restart from the start angles and speed. A live idea keeps its own
        exact start values unless those sliders were moved."""
        for attr, to_param in (("theta1_0", math.radians), ("theta2_0", math.radians),
                               ("v0", float)):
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
                            on_close=lambda: self.replay_closed(resume))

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
            sim.cart_accel = read_control(self.control, t, State(t, *sim.state, self.params))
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
        return RailView.px_per_m(self.params.L1 + self.params.L2)

    def world(self, ex, ey):
        """The point (x, y) [m] under the canvas point (ex, ey)."""
        s = self.px_per_m()
        return (ex - VIEW_CX) / s, (RAIL_Y - ey) / s

    def in_view(self, x) -> bool:
        return x < VIEW_W

    def on_cart(self, ex, ey) -> bool:
        return (abs(ex - (VIEW_CX + self.sim.x * self.px_per_m())) <= CART_HW + 8
                and abs(ey - RAIL_Y) <= RailView.cart_half_height(self.params.mc) + 8)

    def nearer_bob(self, ex, ey) -> int:
        """1 or 2: the bob nearer to the canvas point (ex, ey)."""
        x, y = self.world(ex, ey)
        (x1, y1), (x2, y2) = self.sim.bob_positions()
        return 1 if math.hypot(x - x1, y - y1) <= math.hypot(x - x2, y - y2) else 2

    def set_cart_target(self, event):
        reach = RAIL_HALF + GRAB_REACH
        target = self.world(event.x, event.y)[0] - self.grab_offset
        self.sim.grab_target = max(-reach, min(reach, target))

    def set_pull_target(self, event):
        """The mouse spring pulls the bob towards the mouse, kept inside the view."""
        x, y = self.world(max(0, min(VIEW_W, event.x)), max(0, min(HEIGHT, event.y)))
        self.sim.pull = (self.pulling, x, y)

    def on_press(self, event):
        if not self.in_view(event.x):
            return
        if self.on_cart(event.x, event.y):
            self.dragging_cart = True
            self.grab_offset = self.world(event.x, event.y)[0] - self.sim.x
            self.set_cart_target(event)
        else:
            self.pulling = self.nearer_bob(event.x, event.y)
            self.set_pull_target(event)

    def on_drag(self, event):
        if self.dragging_cart:
            self.set_cart_target(event)
        elif self.pulling is not None:
            self.set_pull_target(event)

    def on_release(self, event):
        if self.dragging_cart:
            self.dragging_cart = False
            self.sim.grab_target = None
            self.e_ref = self.sim.energy   # dragging changed the energy
        elif self.pulling is not None:
            self.pulling = None
            self.sim.pull = None
            self.e_ref = self.sim.energy   # pulling changed the energy

    def on_hover(self, event):
        if not self.in_view(event.x):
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
        swing = max(abs(math.degrees(sim.theta1)), abs(math.degrees(sim.theta2)))
        th = min(180.0, max(10.0, swing * 1.15))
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
        self.p_angles.set_y_range(-self.th_range, self.th_range, "°")
        self.p_energy.set_y_range(0, self.en_range)
        self.p_fourth.set_y_range(-self.q4_range, self.q4_range)

    # ---- main loop ---------------------------------------------------------

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now - self.last_time, 0.1)   # don't jump after a stall
        self.last_time = now
        sim = self.sim
        sim.push = int(self.keys["Right"]) - int(self.keys["Left"])

        if not self.paused:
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
                self.history.append((sim.t, math.degrees(sim.theta1), math.degrees(sim.theta2),
                                     sim.x, sim.kinetic, sim.potential, self.fourth_value()))
            if len(self.history) > MAX_POINTS:
                self.history = self.history[::2]
                self.record_every *= 2
            self.trail.append(sim.bob_positions()[1])
            del self.trail[:-TRAIL_LEN]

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
        self.view = DoubleView(c)
        self.plots = build_plots(c, "momentum" if self.idea is None else "motor")
        self.p_angles, self.p_x, self.p_energy, self.p_fourth = self.plots

    def update_scene(self):
        sim = self.sim
        self.update_hud()
        a = getattr(sim, "cart_accel", None)
        self.view.draw(sim, self.trail,
                       grab_target=sim.grab_target if self.dragging_cart else None,
                       push=sim.push,
                       accel=None if a is None else max(-1.0, min(1.0, a / self.q4_range)),
                       pull=sim.pull)
        self.update_plots()

    def update_hud(self):
        c, sim = self.canvas, self.sim
        if getattr(sim, "cart_accel", None) is None:
            (slow, fast), which = sim.small_angle_periods, "modes"
        else:
            (slow, fast), which = sim.driven_periods, "modes (motor on)"

        def secs(T):
            return "∞" if math.isinf(T) else f"{T:.2f} s"

        E = sim.energy
        pct = f"{100 * E / self.e_ref:6.1f}%" if self.e_ref > 1e-9 else "   —  "
        c.itemconfig(self.hud1, text=(
            f"t = {sim.t:7.2f} s   cart x = {sim.x:+5.2f} m  v = {sim.v:+6.2f} m/s   "
            f"θ₁ = {math.degrees(sim.theta1):+6.1f}°  ω₁ = {sim.omega1:+6.2f}   "
            f"θ₂ = {math.degrees(sim.theta2):+6.1f}°  ω₂ = {sim.omega2:+6.2f} rad/s   "
            f"{which} {secs(slow)}, {secs(fast)}"))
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
        pulling = ("" if sim.pull is None else
                   f"    pulling the {bob_name(sim.pull[0])} bob with {sim.pull_size():.1f} N")
        c.itemconfig(self.hud2, text=(
            f"{first}    KE = {sim.kinetic:7.2f} J    PE = {sim.potential:7.2f} J    "
            f"E = {E:7.2f} J  ({pct} of baseline){pulling}"))
        if self.pulling is not None:
            state = f"PULLING THE {bob_name(self.pulling).upper()} BOB  "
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
            text = ("[drag cart] pull it  [drag elsewhere] pull a bob  [←/→] push  "
                    "[space] pause  [r] reset  [s] save  [esc] quit")
        c.itemconfig(self.hud3, text=clip(f"{live}{state}{text}", HUD3_CHARS))

    def update_plots(self):
        hist = self.history
        if hist:
            recent = hist[-5:]
            self.grow_ranges(max(max(abs(rec[1]), abs(rec[2])) for rec in recent),
                             max(rec[4] + rec[5] for rec in recent),
                             max(abs(rec[6] or 0.0) for rec in recent))
        t_max = max(MIN_TIME_AXIS, self.sim.t)
        for plot in self.plots:
            plot.set_x_range(0, t_max, " s")
        ts = [rec[0] for rec in hist]
        ke = [rec[4] for rec in hist]
        pe = [rec[5] for rec in hist]
        self.p_angles.draw_series(0, ts, [rec[1] for rec in hist], wrap="y")
        self.p_angles.draw_series(1, ts, [rec[2] for rec in hist], wrap="y")
        self.p_x.draw_series(0, ts, [rec[3] for rec in hist])
        self.p_energy.draw_series(0, ts, ke)
        self.p_energy.draw_series(1, ts, pe)
        self.p_energy.draw_series(2, ts, [a + b for a, b in zip(ke, pe)])
        fourth = [rec[6] for rec in hist]
        if self.idea is None:
            self.p_fourth.draw_series(0, ts, fourth)
        else:
            self.p_fourth.draw_gappy(0, ts, fourth)


# --------------------------------------------------------------------------
# Replay window
# --------------------------------------------------------------------------

class Replay:
    """Plays back a Recording, from simulate() (an idea) or simulate_take()
    (a recorded live run): the pendulum as it was at the chosen moment,
    graphs of the whole run with a cursor, and buttons to play, pause and
    scrub, as in rail_pendulum.Replay.

    root is the window: the main one, or a second one (make_popup). If
    on_save is given, a Save button calls it; it returns a message to show.
    on_close, if given, is called when the window closes.
    """

    def __init__(self, root, rec: Recording, idea=None, on_save=None, on_close=None):
        self.root, self.rec, self.idea = root, rec, idea
        self.on_save, self.on_close = on_save, on_close
        self.next_mode = None         # "live" when the Run live button closed the window
        self.time = 0.0               # the moment being shown [s]
        self.playing = True
        self.speed = 1.0
        self.scrubbing = False        # dragging along a graph
        self.slider_value = 0.0       # where this code last put the time slider
        self.notice, self.notice_until = "", 0.0   # a message for the HUD, and until when
        self.puppet = DrivenDoublePendulum(replace(rec.params))   # set to each recorded state
        on = [abs(a) for a in rec.accel if a is not None]
        self.a_max = max(on) if on else 0.0
        self.p_max = max(abs(p) for p in rec.momentum)
        self.hands = any(rec.hand) or any(rec.tug)   # did someone push or pull (a live run)?

        root.title(f"Double pendulum on a rail: {rec.name} (replay)")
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
        root.bind("<Escape>", lambda e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.hud1 = c.create_text(16, 16, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud2 = c.create_text(16, 36, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud3 = c.create_text(16, 56, anchor="w", fill=DIM, font=("Menlo", 10))
        self.view = DoubleView(c)
        self.plots = build_plots(c, rec.fourth)
        self.draw_curves()
        self.cursor_lines = [c.create_line(0, 0, 0, 0, fill=FG, dash=(2, 3))
                             for _ in self.plots]
        for line in self.cursor_lines:
            c.tag_lower(line, "label")      # above the curves, below the titles
        fourth = PARTICLE if rec.fourth == "motor" else CM_COLOR
        # A dot on each curve: theta1 and theta2 share the first graph.
        self.cursor_dots = [(plot, c.create_oval(0, 0, 0, 0, fill=color, outline=BG))
                            for plot, color in ((0, Y_COLOR), (0, THETA2_COLOR), (1, X_COLOR),
                                                (2, TOTAL_E), (3, fourth))]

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
        p_angles, p_x, p_energy, p_fourth = self.plots
        for plot in self.plots:
            plot.set_x_range(0, rec.duration, " s")
        swing = max(max(abs(math.degrees(th)) for th in rec.theta1),
                    max(abs(math.degrees(th)) for th in rec.theta2))
        th_range = min(180.0, max(10.0, 1.15 * swing))
        p_angles.set_y_range(-th_range, th_range, "°")
        e_max = max(k + p for k, p in zip(rec.ke, rec.pe))
        p_energy.set_y_range(0, max(0.1, 1.1 * e_max))
        if rec.fourth == "motor":
            a_range = max(0.1, 1.15 * self.a_max)
            p_fourth.set_y_range(-a_range, a_range)
        else:
            p_range = max(0.5, 1.15 * self.p_max)
            p_fourth.set_y_range(-p_range, p_range)
        p_angles.draw_series(0, ts, [math.degrees(rec.theta1[i]) for i in idx], wrap="y")
        p_angles.draw_series(1, ts, [math.degrees(rec.theta2[i]) for i in idx], wrap="y")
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

    def doing(self, i):
        """What you did at sample i, in a few words, and with what force [N]."""
        rec = self.rec
        if rec.pull[i] is not None:
            return f"pulling the {bob_name(rec.pull[i][0])} bob", rec.tug[i]
        if rec.grab[i] is not None:
            return "pulling the cart", rec.hand[i]
        if rec.push[i]:
            return ("pushing right" if rec.push[i] > 0 else "pushing left"), rec.hand[i]
        return "hands off", 0.0

    # ---- mouse: click or drag along a graph to jump there ------------------

    def over_plots(self, event) -> bool:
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
        sim.x, sim.v, sim.theta1, sim.omega1, sim.theta2, sim.omega2 = rec.state_at(i)
        sim.t = rec.t[i]
        sim.cart_accel = rec.accel[i]
        sim.grab_target, sim.pull, sim.push = rec.grab[i], rec.pull[i], rec.push[i]

        # The trail: where the lower bob was over the last TRAIL_LEN frames.
        trail = []
        for k in range(TRAIL_LEN - 1, -1, -1):
            tk_ = rec.t[i] - k / FPS
            if tk_ < 0:
                continue
            j = rec.index(tk_)
            q = rec.params_at(j)
            trail.append((rec.x[j] + q.L1 * math.sin(rec.theta1[j]) + q.L2 * math.sin(rec.theta2[j]),
                          -q.L1 * math.cos(rec.theta1[j]) - q.L2 * math.cos(rec.theta2[j])))
        a = rec.accel[i]
        frac = None if a is None or self.a_max == 0 else a / self.a_max
        self.view.draw(sim, trail, grab_target=sim.grab_target, push=sim.push, accel=frac,
                       pull=sim.pull)

        # HUD.
        E = rec.ke[i] + rec.pe[i]
        c.itemconfig(self.hud1, text=(
            f"t = {rec.t[i]:7.2f} s   cart x = {sim.x:+5.2f} m  v = {sim.v:+6.2f} m/s   "
            f"θ₁ = {math.degrees(sim.theta1):+6.1f}°  ω₁ = {sim.omega1:+6.2f}   "
            f"θ₂ = {math.degrees(sim.theta2):+6.1f}°  ω₂ = {sim.omega2:+6.2f} rad/s   "
            f"p = {rec.momentum[i]:+7.3f} kg·m/s"))
        energies = f"KE = {rec.ke[i]:6.2f} J  PE = {rec.pe[i]:6.2f} J  E = {E:6.2f} J"
        what, force = self.doing(i)
        if rec.fourth == "motor":
            motor = ("motor off" if a is None
                     else f"motor a = {a:+6.2f} m/s² ({rec.force[i]:+.1f} N)")
            middle = (f"you: {what} {force:+.1f} N" if self.hands
                      else f"motor work = {rec.work[i]:+7.3f} J")
            line2 = f"{motor:<32}    {middle:<36}    {energies}"
        else:
            line2 = (f"you: {what:<22} {force:+7.2f} N    "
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
                     "[−/+] speed  " + ("[esc] close" if self.on_close else "[esc] quit"))
        c.itemconfig(self.hud3, text=clip(f"REPLAY “{clip(rec.name, 18)}”  {state} at "
                                          f"{self.speed:g}×    {help_}", HUD3_CHARS))

        # Cursor on every graph, with a dot on each curve.
        t = rec.t[i]
        values = (math.degrees(rec.theta1[i]), math.degrees(rec.theta2[i]), rec.x[i], E,
                  a if rec.fourth == "motor" else rec.momentum[i])
        for plot, line in zip(self.plots, self.cursor_lines):
            x0, y0, x1, y1 = plot.box
            px = plot.sx(t)
            c.coords(line, px, y0, px, y1)
        for (k, dot), value in zip(self.cursor_dots, values):
            if value is None:
                c.itemconfig(dot, state="hidden")
            else:
                plot = self.plots[k]
                px, py = plot.sx(t), plot.sy(value)
                c.coords(dot, px - 4, py - 4, px + 4, py + 4)
                c.itemconfig(dot, state="normal")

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

def replay(rec: Recording):
    """Open a replay window for a Recording from simulate()."""
    root = make_root()
    Replay(root, rec)
    root.mainloop()


def show(idea: Idea, live=False):
    """Replay an idea, or run it live. The windows' Run live and Replay idea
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
    """The command line of double_controls.py:

        python3 double_controls.py [name] [--live]

    runs the idea called `name` (or `default`) and replays it, or with
    --live (or live=True) runs it live. `name` may also be a replay file (a
    saved live run, e.g. double-1), which is replayed."""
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
        files = list_replays()
        print(f"There is no idea or replay file called {name!r}. The ideas are: "
              f"{', '.join(ideas)}" + (f"; the replay files: {', '.join(files)}" if files else ""))
        sys.exit(2)
    if live:
        print("A replay file can only be replayed, not run live.")
    replay_file(name)


def replay_file(name):
    """Replay a saved run: a replay file, given by its name in recordings/
    (such as double-1) or by its path. For the command line, so a problem
    ends the program with a message."""
    path = find_recording(name)
    if path is None:
        files = list_replays()
        print(f"There is no replay file called {name!r}. " + (
            f"The double pendulum's replay files are: {', '.join(files)}" if files
            else "Save a live run first (the Save button)."))
        sys.exit(2)
    try:
        take = Take.load(path)
    except (OSError, ValueError) as err:
        print(f"Cannot replay {shown(path)}: {err}")
        sys.exit(2)
    rec = simulate_take(take, path.stem)
    print(rec.summary())
    root = make_root()
    Replay(root, rec)
    root.mainloop()
    cancel_pending(root)


def main():
    """python3 double_pendulum.py: the interactive window.
    python3 double_pendulum.py double-1: replay the saved run double-1 (see Take)."""
    if len(sys.argv) > 1:
        replay_file(sys.argv[1])
        return
    root = make_root()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
