"""
Ideas for moving the cart of the double pendulum on a rail (double_pendulum.py).

Run this file to simulate one idea and watch it replayed:

    python3 double_controls.py                    the idea named in RUN below
    python3 double_controls.py pump               the idea called "pump"
    python3 double_controls.py balance --live     run it live instead: you can
                                                  pull a bob or push the cart
    python3 double_controls.py double-balance-1   replay a live run you saved

The replay window has a "Run live" button and the live window a "Replay
idea" button, so you can switch between the two.

The live window records everything that happens in a run: the motor, and
your pulls and pushes. Its Save button (or the S key) writes the run to a
replay file in recordings/ (double-balance-1.json, then double-balance-2.json,
...), and its Replay button shows the run so far in a second window. A
replay file always replays exactly the run you saw, even after you change
the idea below.

Every idea has a control, which says how the cart should accelerate, in m/s²
(+ = to the right, - = to the left). A motor pushes the cart with exactly the
force needed for that, however the pendulum swings. A control is either

  (i)  a list of steps: (duration [s], acceleration [m/s²]) pairs, one after
       the other, turned into a control with steps([...]); or any formula of
       the time t; or
  (ii) a function control(t, s) that looks at the state s of the system (see
       section (ii) below) and returns the acceleration.

None switches the motor off: the cart then runs free on the rail, just as in
double_pendulum.py. Careful: 0 is not "off". It means "keep the cart's speed
constant", and the motor works to do that while the pendulum tugs at the
cart (the idea "still" below uses that). After the last of a list of steps
the motor switches off.

The control is read every millisecond of simulated time (the timestep) and
held in between, like a real digital controller. Near the ends of the rail
the bumpers push back on top of the motor, so the cart cannot leave the rail.
"""

import math

from double_pendulum import Params, mass_terms, steps, run_ideas

# Which idea to run (one of the names in IDEAS at the bottom), and how. RUN
# can also name a saved run, such as "double-balance-1" (a replay file in
# recordings/).
RUN = "balance"
LIVE = False          # False: simulate it, then replay it.  True: run it live.

A_LIMIT = 30.0        # the most any idea below asks of the motor [m/s²], about 3 g


def clamp(a):
    """a, limited to what the motor is allowed: -A_LIMIT to +A_LIMIT."""
    return max(-A_LIMIT, min(A_LIMIT, a))


# ===========================================================================
# (i) Controls that only depend on the time
# ===========================================================================

# Steps: (how long [s], cart acceleration [m/s²]). After the last step the
# motor switches off and the cart runs free.
SEQUENCE = [
    (0.25, +2.0),     # for 0.25 s: accelerate to the right at 2 m/s²
    (0.5, -2.0),      # for 0.5 s:  accelerate to the left at 2 m/s²
    (0.25, +2.0),     # for 0.25 s: to the right again, which stops the cart
]                     # where it started


def still(t, s):
    """Keep the cart where it is: it starts at rest, and an acceleration of
    0 keeps its speed. The pivot is then fixed, as in the textbook double
    pendulum, and the motor takes whatever force that needs."""
    return 0.0


def shake(t, s):
    """Shake the cart gently back and forth, in time with the slow normal
    mode (s.swing_periods[0], about 2.6 s): both links swing the same way,
    the lower one further, and the swing builds up (resonance)."""
    return 0.3 * math.cos(2 * math.pi * t / s.swing_periods[0])


def shake_fast(t, s):
    """The same, in time with the fast normal mode (s.swing_periods[1],
    about 1.1 s): now the links swing against each other, the middle joint
    going one way while the lower bob goes the other. This swing soon gets
    out of step with the shake (a wider swing is a slower one), so it grows
    and shrinks by turns instead of building up for long."""
    return 0.3 * math.cos(2 * math.pi * t / s.swing_periods[1])


# ===========================================================================
# (ii) Controls that depend on the state
# ===========================================================================
# control(t, s) gets the time t [s] and the state s of the system:
#   s.x, s.v              cart position [m] and velocity [m/s]
#   s.theta1, s.omega1    upper link angle [rad] (0 = straight down, + = its
#                         bob to the right of the pivot) and angular
#                         velocity [rad/s]
#   s.theta2, s.omega2    the same for the lower link, about the middle
#                         joint. Both angles are measured from straight down.
#   s.theta1_deg, s.theta2_deg   the angles in degrees
#   s.lean1, s.lean2      each link's tilt from straight up [rad] (+ = its bob
#                         to the left of the joint it hangs from)
#   s.bob1_x, s.bob1_y    upper bob position [m] (y = 0 at the rail, up is +)
#   s.bob2_x, s.bob2_y    lower bob position [m]
#   s.swing_energy        the energy of the swing as seen from the cart [J]
#   s.top_energy          what it takes to stand both links upright [J]
#   s.swing_momentum      the swing's sideways momentum as seen from the cart
#                         [kg·m/s]. Accelerating the cart at a changes the
#                         swing energy at the rate -a times this.
#   s.swing_periods       (slow, fast): the periods of the two normal modes
#                         while the motor drives the cart [s]
#   s.terms               Mt, S1, S2, I1, I2, C (see double_pendulum.mass_terms)
#   s.params              the settings (s.params.L1 is the upper rod length, ...)
# and returns the cart acceleration [m/s²], or None to switch the motor off.


def pump(t, s):
    """Pump energy into the swing until it has as much as it takes to stand
    both links upright (Åström and Furuta's method, as in the "classic" idea
    of rail_controls.py).

    Pushing the cart against the swing's momentum adds energy, pushing with
    it takes energy out; how hard depends on how far the energy is from
    s.top_energy. A pull towards the middle keeps the cart off the bumpers.
    With the energy of the top the pendulum does not stand up, though: it
    tumbles, chaotically, through ever new ways of moving."""
    S1, S2 = s.terms[1:3]
    push = 0.5 * (s.swing_energy - s.top_energy) * s.swing_momentum / (S1 + S2) ** 2
    centre = -1.5 * s.x - 2.5 * s.v
    return clamp(push + centre)


def calm(t, s):
    """The opposite of pump: move the cart along with the swing, which takes
    its energy out, and park the cart in the middle of the rail."""
    S1, S2 = s.terms[1:3]
    push = 3.0 * s.swing_momentum / (S1 + S2)
    centre = -1.0 * s.x - 1.5 * s.v
    return clamp(push + centre)


# Balancing both links upright. Near the top the motion is almost linear:
# with lean1, lean2 small, the equations of motion become
#
#   [ I1  C  ] [lean1'']   [ S1 g     0  ] [lean1]   [ S1 ]
#   [ C   I2 ] [lean2''] = [ 0     S2 g  ] [lean2] + [ S2 ] a
#
# (plus the joint damping, if there is any): gravity pushes both links
# further over, and the cart's acceleration a pushes them back. Write the
# state as a list z = (x, v, lean1, lean2, omega1, omega2); then z' = A z +
# B a, with A and B worked out from the masses and lengths by upright_model.
#
# The controller feeds the state back: a = -(k1 x + k2 v + ... + k6 omega2).
# Then z' = (A - B k) z, which settles back to z = 0, all upright with the
# cart in the middle, if the real parts of all the eigenvalues ("poles") of
# A - B k are negative. Ackermann's formula (place_poles) picks the six
# gains k that put the poles where we want them.
#
# Where to want them: left alone, the links fall away from the top along
# two modes, the two normal modes of swinging at the bottom with gravity
# turned around: at the top it pushes the links over instead of pulling
# them back, so a swing becomes a fall. A pole at +r is a fall that grows
# like e^(rt). The controller turns each fall around: it puts the pole at
# -r instead, so the lean dies away just as fast as it would have grown
# (poles that already settle stay where they are). This asks for the least
# acceleration, which matters,
# because the motor may give at most A_LIMIT. The cart's own two poles,
# CART_POLES, bring it back to the middle. The gains depend on the settings,
# so they are worked out again whenever a slider changes them (and kept for
# next time).

CART_POLES = (-1.0, -1.5)   # how fast the cart returns to the middle [1/s]
CATCH = math.radians(30)    # balance only tries while both links lean less than this


def mat_mul(A, B):
    """The product of the matrices A and B (each a list of rows)."""
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def mat_vec(A, v):
    """The matrix A times the vector v."""
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def solve(A, b):
    """Solve A x = b for x, by Gaussian elimination. Raises ValueError if A
    is singular (or nearly so)."""
    n = len(b)
    M = [list(row) + [value] for row, value in zip(A, b)]
    biggest = max(abs(a) for row in A for a in row)
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[pivot][i]) <= 1e-12 * biggest:
            raise ValueError("singular matrix")
        M[i], M[pivot] = M[pivot], M[i]
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            for c in range(i, n + 1):
                M[r][c] -= f * M[i][c]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (M[i][n] - sum(M[i][c] * x[c] for c in range(i + 1, n))) / M[i][i]
    return x


def upright_model(p):
    """A and B of the motion near the top, z' = A z + B a, for the settings p
    (see the comment above)."""
    _, S1, S2, I1, I2, C = mass_terms(p)
    det = I1 * I2 - C * C
    K_inv = [[I2 / det, -C / det], [-C / det, I1 / det]]
    gravity = mat_mul(K_inv, [[S1 * p.g, 0.0], [0.0, S2 * p.g]])
    # The joint damping, a torque -gamma (I1 + I2) omega1 + gamma I2 omega2
    # on the upper link and gamma I2 (omega1 - omega2) on the lower one.
    c = p.gamma
    damping = mat_mul(K_inv, [[-c * (I1 + I2), c * I2], [c * I2, -c * I2]])
    push = mat_vec(K_inv, [S1, S2])
    A = [[0, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 0],
         [0, 0, 0, 0, 0, 1],
         [0, 0] + gravity[0] + damping[0],
         [0, 0] + gravity[1] + damping[1]]
    B = [0, 1, 0, 0] + push
    return A, B


def roots(coefficients):
    """The roots (complex numbers) of the polynomial with these coefficients,
    highest power first, by the Durand-Kerner iteration: each guess moves by
    p(z) / (its distances to the other guesses, multiplied), until none
    moves any more."""
    c = [a / coefficients[0] for a in coefficients]
    z = [complex(0.4, 0.9) ** k for k in range(len(c) - 1)]
    for _ in range(1000):
        moved = []
        for k, zk in enumerate(z):
            value = 0j
            for a in c:
                value = value * zk + a
            others = 1 + 0j
            for j, zj in enumerate(z):
                if j != k:
                    others *= zk - zj
            moved.append(zk - value / others)
        done = max(abs(a - b) for a, b in zip(moved, z)) <= 1e-12 * max(1.0, max(map(abs, moved)))
        z = moved
        if done:
            break
    return z


def falling_poles(p):
    """The four poles of the links' own motion near the top, with the cart
    held still: the roots s of det(K s² + D s - G) = 0, with K and G the
    matrices of the comment above and D the joint damping's (see
    upright_model). Without damping they are +-2 pi / T for the two
    normal-mode periods T (s.swing_periods)."""
    _, S1, S2, I1, I2, C = mass_terms(p)
    d11, d12, d22 = p.gamma * (I1 + I2), -p.gamma * I2, p.gamma * I2
    g1, g2 = S1 * p.g, S2 * p.g
    return roots([I1 * I2 - C * C,
                  I1 * d22 + I2 * d11 - 2 * C * d12,
                  d11 * d22 - d12 * d12 - I1 * g2 - I2 * g1,
                  -(d11 * g2 + d22 * g1),
                  g1 * g2])


def place_poles(A, B, poles):
    """The gains k that put the poles of z' = (A - B k) z at `poles`
    (Ackermann's formula): k = (last row of the inverse of [B, AB, A²B, ...])
    times p(A), where p is the polynomial whose roots are the poles. Complex
    poles must come in pairs a + bi, a - bi; their imaginary parts cancel."""
    n = len(B)
    columns = [B]               # B, AB, A²B, ...: the controllability matrix
    for _ in range(n - 1):
        columns.append(mat_vec(A, columns[-1]))
    # The last row w of its inverse: w · columns[j] is 1 for the last j, else 0.
    w = solve(columns, [0.0] * (n - 1) + [1.0])
    P = [[float(i == j) for j in range(n)] for i in range(n)]
    for pole in poles:          # p(A) = (A - pole1) (A - pole2) ...
        P = mat_mul(P, [[A[i][j] - (pole if i == j else 0.0) for j in range(n)]
                        for i in range(n)])
    return [sum(w[i] * P[i][j] for i in range(n)).real for j in range(n)]


_gains = {}       # the gains for each setting worked out so far


def balance_gains(p):
    """The gains for the settings p, or None if no gains can balance them
    (with no gravity the links cannot be told apart, say)."""
    key = (p.m1, p.M1, p.L1, p.m2, p.M2, p.L2, p.g, p.gamma)
    if key not in _gains:
        try:
            # Each pole of the fall mirrored to the left (settling) side.
            poles = CART_POLES + tuple(complex(-abs(r.real), r.imag) for r in falling_poles(p))
            k = place_poles(*upright_model(p), poles)
            _gains[key] = k if all(map(math.isfinite, k)) else None
        except (ValueError, ZeroDivisionError, OverflowError):
            _gains[key] = None
    return _gains[key]


def balance(t, s):
    """Hold both links upright, with the cart in the middle of the rail.

    While both links lean less than CATCH from the top, the cart's
    acceleration is a weighted sum of how far off everything is: the
    cart's position and speed, both leans and how fast they change (pole
    placement, see the comment above). Further over it lets go: the motor
    switches off and the pendulum falls. Run it live and poke a bob or push
    the cart to see it recover.

    With the default settings it catches both links leaning the same way by
    up to about 20° (starting from rest), but a zigzag, the links leaning
    opposite ways, only up to about 9°: straightening a bend takes more
    than A_LIMIT. Joint damping makes that harder still, because it makes
    the two links move as one."""
    k = balance_gains(s.params)
    if k is None or abs(s.lean1) > CATCH or abs(s.lean2) > CATCH:
        return None
    z = (s.x, s.v, s.lean1, s.lean2, s.omega1, s.omega2)
    return clamp(-sum(ki * zi for ki, zi in zip(k, z)))


# ===========================================================================
# The ideas
# ===========================================================================
# Each idea: its control, how many seconds to simulate, and the settings.
# Params(...) takes mc (cart mass, kg), m1 and m2 (bob masses, kg), M1 and
# M2 (rod masses, kg), L1 and L2 (rod lengths, m), g (gravity, m/s²), gamma
# (joint damping, 1/s), theta1_0 and theta2_0 (start angles in rad, e.g.
# math.radians(30), both from straight down) and v0 (start speed of
# everything, m/s). Anything left out keeps its default (see
# double_pendulum.py). The cart starts where it puts the centre of mass in
# the middle of the rail.

HANGING = dict(theta1_0=0.0, theta2_0=0.0)

IDEAS = {
    "sequence": dict(control=steps(SEQUENCE), duration=10, params=Params(**HANGING)),
    "still": dict(control=still, duration=30, params=Params()),
    "shake": dict(control=shake, duration=40, params=Params(**HANGING)),
    "shake_fast": dict(control=shake_fast, duration=40, params=Params(**HANGING)),
    "pump": dict(control=pump, duration=30,
                 params=Params(theta1_0=math.radians(5), theta2_0=math.radians(5))),
    "calm": dict(control=calm, duration=20,
                 params=Params(theta1_0=math.radians(60), theta2_0=math.radians(-30))),
    "balance": dict(control=balance, duration=20,
                    params=Params(theta1_0=math.radians(175), theta2_0=math.radians(-175))),
}


if __name__ == "__main__":
    run_ideas(IDEAS, RUN, LIVE)
