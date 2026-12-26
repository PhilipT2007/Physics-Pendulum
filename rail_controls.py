"""
Ideas for moving the cart of the pendulum on a rail (rail_pendulum.py).

Run this file to simulate one idea and watch it replayed:

    python3 rail_controls.py                 the idea named in RUN below
    python3 rail_controls.py pump            the idea called "pump"
    python3 rail_controls.py pump --live     run it live instead: you can
                                             grab the bob or push the cart
    python3 rail_controls.py pump-1          replay a live run you saved

The replay window has a "Run live" button and the live window a "Replay
idea" button, so you can switch between the two.

The live window records everything that happens to the cart in a run: the
motor, and your pushes. Its Save button (or the S key) writes the run to a
replay file in recordings/ (pump-1.json, then pump-2.json, ...), and its
Replay button shows the run so far in a second window. A replay file always
replays exactly the run you saw, even after you change the idea below.

Every idea has a control, which says how the cart should accelerate, in m/s²
(+ = to the right, - = to the left). A motor pushes the cart with exactly the
force needed for that, however the pendulum swings. A control is either

  (i)  a list of steps: (duration [s], acceleration [m/s²]) pairs, one after
       the other, turned into a control with steps([...]); or any formula of
       the time t; or
  (ii) a function control(t, s) that looks at the state s of the system (see
       section (ii) below) and returns the acceleration.

None switches the motor off: the cart then runs free on the rail, just as in
rail_pendulum.py. Careful: 0 is not "off". It means "keep the cart's speed
constant", and the motor works to do that while the pendulum tugs at the
cart. After the last of a list of steps the motor switches off.

The control is read every millisecond of simulated time (the timestep) and
held in between, like a real digital controller. Near the ends of the rail
the bumpers push back on top of the motor, so the cart cannot leave the rail.
"""

import math

from rail_pendulum import Params, steps, run_ideas

# Which idea to run (one of the names in IDEAS at the bottom), and how. RUN
# can also name a saved run, such as "pump-1" (a replay file in recordings/).
RUN = "sequence"
LIVE = False          # False: simulate it, then replay it.  True: run it live.


# ===========================================================================
# (i) Controls that only depend on the time
# ===========================================================================

# Steps: (how long [s], cart acceleration [m/s²]). After the last step the
# motor switches off and the cart runs free.
SEQUENCE = [
    (1.0, -0.1),      # for 1 s:   accelerate to the left at 0.1 m/s²
    (0.5, +0.4),      # for 0.5 s: accelerate to the right at 0.4 m/s²
]


def shake(t, s):
    """Shake the cart gently back and forth, in time with the swing.

    The cart only moves a few centimetres, but because the shake comes once
    per swing, the swing builds up (resonance). While the motor moves the
    cart, the pendulum swings with s.swing_period, the period it would have
    on a fixed pivot."""
    return 0.3 * math.cos(2 * math.pi * t / s.swing_period)


# ===========================================================================
# (ii) Controls that depend on the state
# ===========================================================================
# control(t, s) gets the time t [s] and the state s of the system:
#   s.x, s.v            cart position [m] and velocity [m/s]
#   s.theta, s.omega    rod angle [rad] (0 = straight down, + = bob to the
#                       right of the cart) and angular velocity [rad/s]
#   s.theta_deg         the angle in degrees
#   s.height            how high the bob is above its lowest point [m]
#   s.swing_height      how high the bob would swing up if the cart kept a
#                       steady speed from now on [m]
#   s.bob_x, s.bob_y    bob position [m] (y = 0 at the rail, up is +)
#   s.bob_vx, s.bob_vy  bob velocity [m/s]
#   s.swing_period      period of small swings while the motor drives the cart [s]
#   s.params            the settings (s.params.L is the rod length, ...)
# and returns the cart acceleration [m/s²], or None to switch the motor off.


def pump(t, s):
    """Pump the swing up, like a child on a swing.

    Push the cart against the bob's swing, hardest when the bob is low
    (cos θ is 1 at the bottom and 0 when the rod is level). Every pass
    through the bottom then adds energy, until the bob swings up to the
    height of the rail (90°); above that the same rule takes energy out.
    A gentle pull towards the middle keeps the cart off the bumpers."""
    target = s.params.L                             # swing up to rail height
    effort = 2.0 * (1 - s.swing_height / target)    # > 0 pumps, < 0 brakes
    push = -effort * math.cos(s.theta) * s.omega
    centre = -0.5 * s.x - 1.0 * s.v
    return push + centre


def calm(t, s):
    """The opposite of pump: move the cart along with the swing, which takes
    its energy out, and park the cart in the middle of the rail."""
    push = 1.5 * math.cos(s.theta) * s.omega
    centre = -1.0 * s.x - 1.0 * s.v
    return push + centre


# ===========================================================================
# The ideas
# ===========================================================================
# Each idea: its control, how many seconds to simulate, and the settings.
# Params(...) takes mc (cart mass, kg), m (bob mass, kg), M (rod mass, kg),
# L (rod length, m), g (gravity, m/s²), gamma (pivot damping, 1/s),
# theta0 (start angle in rad, e.g. math.radians(30)) and v0 (start speed of
# everything, m/s). Anything left out keeps its default (see rail_pendulum.py).
# The cart starts where it puts the centre of mass in the middle of the rail.

IDEAS = {
    "sequence": dict(control=steps(SEQUENCE), duration=10, params=Params(theta0=0.0)),
    "shake": dict(control=shake, duration=40, params=Params(theta0=0.0)),
    "pump": dict(control=pump, duration=25, params=Params(theta0=math.radians(5))),
    "calm": dict(control=calm, duration=15, params=Params(theta0=math.radians(45))),
}


if __name__ == "__main__":
    run_ideas(IDEAS, RUN, LIVE)
