"""
Pendulum simulation.

A particle (the "bob") attached to a fixed pivot by a rigid rod that has its
own mass, swinging under gravity, with optional damping.

Display: tkinter (standard library, no extra installs).
  - Left:          the pendulum, with trail, angle arc and a scale bar.
  - Right, top:    angle theta(t) and angular velocity omega(t).
  - Right, bottom: phase space (theta vs omega) and energy (KE, PE, total).
  - Below:         sliders for every parameter.

Controls:
  Click / drag   grab the bob anywhere in the left panel; release to let go
  Space          pause / resume
  R              reset (also the Reset button) using the start-angle and
                 start-velocity sliders
  Esc            quit

Bob mass, rod mass, length, gravity and damping apply immediately, even
mid-swing. Start angle and start velocity apply on reset.
"""

import math
import time
import tkinter as tk
from dataclasses import dataclass

from widgets import ClickButton

# Reuse colours and tick spacing from the falling-particle sim.
from falling_particle import App as _FallingApp, BG, FG, DIM, GRID, PARTICLE, Y_COLOR, V_COLOR

nice_step = _FallingApp.nice_step


# --------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------

@dataclass
class Params:
    m: float = 1.0               # bob mass [kg]
    M: float = 0.5               # rod mass [kg] (uniform rod)
    L: float = 2.0               # rod length [m]
    g: float = 9.81              # gravitational acceleration [m/s^2]
    gamma: float = 0.0           # damping [1/s]: angular accel -= gamma * omega
    theta0: float = math.radians(60)   # start angle [rad], 0 = hanging down
    omega0: float = 0.0          # start angular velocity [rad/s]
    dt: float = 0.001            # physics timestep [s]


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class Pendulum:
    """Physical pendulum: point mass m at distance L plus a uniform rod of mass M."""

    def __init__(self, p: Params):
        self.p = p
        self.reset()

    def reset(self):
        self.t = 0.0
        self.theta = wrap_angle(self.p.theta0)
        self.omega = self.p.omega0

    # Moment of inertia about the pivot: bob m L^2, rod (about its end) M L^2 / 3.
    @property
    def inertia(self) -> float:
        p = self.p
        return p.m * p.L ** 2 + p.M * p.L ** 2 / 3

    # Sum of mass x distance of the centre of mass: bob at L, rod's centre at L/2.
    @property
    def mass_moment(self) -> float:
        p = self.p
        return (p.m + p.M / 2) * p.L

    def alpha(self, theta: float, omega: float) -> float:
        """Angular acceleration: gravity torque / inertia, minus damping."""
        torque = -self.p.g * self.mass_moment * math.sin(theta)
        return torque / self.inertia - self.p.gamma * omega

    def step(self, dt: float):
        """Advance one timestep with RK4 on the state (theta, omega)."""
        th, om = self.theta, self.omega
        k1t, k1o = om, self.alpha(th, om)
        k2t, k2o = om + 0.5 * dt * k1o, self.alpha(th + 0.5 * dt * k1t, om + 0.5 * dt * k1o)
        k3t, k3o = om + 0.5 * dt * k2o, self.alpha(th + 0.5 * dt * k2t, om + 0.5 * dt * k2o)
        k4t, k4o = om + dt * k3o, self.alpha(th + dt * k3t, om + dt * k3o)
        self.theta = wrap_angle(th + dt / 6 * (k1t + 2 * k2t + 2 * k3t + k4t))
        self.omega = om + dt / 6 * (k1o + 2 * k2o + 2 * k3o + k4o)
        self.t += dt

    @property
    def kinetic(self) -> float:
        return 0.5 * self.inertia * self.omega ** 2

    @property
    def potential(self) -> float:
        """Zero when hanging straight down."""
        return self.mass_moment * self.p.g * (1 - math.cos(self.theta))

    @property
    def energy(self) -> float:
        return self.kinetic + self.potential

    @property
    def small_angle_period(self) -> float:
        if self.p.g <= 0:
            return math.inf
        return 2 * math.pi * math.sqrt(self.inertia / (self.p.g * self.mass_moment))


# --------------------------------------------------------------------------
# Plot helper
# --------------------------------------------------------------------------

MAX_TICKS = 12
SEGMENT_POOL = 200            # line pieces per broken (wrapping) series


def fmt_num(v: float) -> str:
    a = abs(v)
    if a >= 10:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


class Plot:
    """A box on the canvas with axes, ticks and one or more data series.

    All canvas items are created once; each frame only moves them.
    """

    def __init__(self, canvas, box, title, title_color, series, max_xticks=8):
        self.c = canvas
        self.box = box
        self.max_xticks = max_xticks
        x0, y0, x1, y1 = box
        canvas.create_rectangle(x0, y0, x1, y1, outline=GRID)
        canvas.create_text(x0 + 6, y0 + 4, text=title, anchor="nw", fill=title_color,
                           font=("Menlo", 11))
        self.ticks = [(canvas.create_line(0, 0, 0, 0, fill=GRID, state="hidden"),
                       canvas.create_text(0, 0, anchor="n", fill=DIM, font=("Menlo", 9),
                                          state="hidden"))
                      for _ in range(MAX_TICKS)]
        self.zero = canvas.create_line(0, 0, 0, 0, fill=GRID, dash=(3, 3), state="hidden")
        self.ymax_label = canvas.create_text(x0 - 6, y0, anchor="ne", fill=DIM, font=("Menlo", 9))
        self.ymin_label = canvas.create_text(x0 - 6, y1, anchor="se", fill=DIM, font=("Menlo", 9))
        # Each series: (pool of line items, colour). A pool > 1 lets a series
        # break where the angle wraps from +180 to -180 degrees.
        self.series = []
        for color, pool in series:
            items = [canvas.create_line(0, 0, 0, 0, fill=color, width=2, state="hidden")
                     for _ in range(pool)]
            self.series.append(items)
        self.shown = [0] * len(self.series)   # how many items of each are visible
        self.ticks_shown = 0
        self.x_range = (0.0, 1.0)
        self.y_range = (0.0, 1.0)
        self.y_set = None

    def set_y_range(self, lo, hi, unit=""):
        if self.y_set == (lo, hi):
            return
        self.y_set = (lo, hi)
        self.y_range = (lo, hi)
        c = self.c
        x0, y0, x1, y1 = self.box
        c.itemconfig(self.ymax_label, text=fmt_num(hi) + unit)
        c.itemconfig(self.ymin_label, text=fmt_num(lo) + unit)
        if lo < 0 < hi:
            zy = self.sy(0)
            c.coords(self.zero, x0, zy, x1, zy)
            c.itemconfig(self.zero, state="normal")
        else:
            c.itemconfig(self.zero, state="hidden")

    def set_x_range(self, lo, hi, unit):
        self.x_range = (lo, hi)
        c = self.c
        x0, y0, x1, y1 = self.box
        step = nice_step(hi - lo, self.max_xticks)
        fmt = "{:.0f}" if step >= 1 else "{:.1f}"
        first = math.ceil(lo / step - 1e-9)
        n = 0
        for k, (gline, label) in enumerate(self.ticks):
            v = (first + k) * step
            if v > hi + 1e-9:
                break
            tx = self.sx(v)
            c.coords(gline, tx, y0, tx, y1)
            c.coords(label, tx, y1 + 3)
            c.itemconfig(label, text=fmt.format(v) + unit)
            if k >= self.ticks_shown:
                c.itemconfig(gline, state="normal")
                c.itemconfig(label, state="normal")
            n += 1
        # Only touch items whose visibility actually changes.
        for gline, label in self.ticks[n:self.ticks_shown]:
            c.itemconfig(gline, state="hidden")
            c.itemconfig(label, state="hidden")
        self.ticks_shown = n

    def sx(self, v):
        x0, _, x1, _ = self.box
        lo, hi = self.x_range
        v = min(hi, max(lo, v))
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    def sy(self, v):
        _, y0, _, y1 = self.box
        lo, hi = self.y_range
        v = min(hi, max(lo, v))
        return y1 - (v - lo) / (hi - lo) * (y1 - y0)

    def draw_series(self, i, xs, ys, wrap=None):
        """Draw series i. wrap = 'x' or 'y' breaks the line where that
        coordinate jumps by more than 180 (an angle wrapping around)."""
        items = self.series[i]
        segs, cur = [], []
        px = py = None
        for x, y in zip(xs, ys):
            if wrap and px is not None:
                d = (x - px) if wrap == "x" else (y - py)
                if abs(d) > 180:
                    segs.append(cur)
                    cur = []
            cur.append(self.sx(x))
            cur.append(self.sy(y))
            px, py = x, y
        segs.append(cur)
        segs = [s for s in segs if len(s) >= 4]
        if len(segs) > len(items):
            # More pieces than line items: join the oldest pieces together.
            extra = len(segs) - len(items) + 1
            joined = [v for s in segs[:extra] for v in s]
            segs = [joined] + segs[extra:]
        # Only touch items whose visibility actually changes: re-hiding ~200
        # unused pieces every frame costs a lot of frame rate.
        c, shown = self.c, self.shown[i]
        for k, seg in enumerate(segs):
            c.coords(items[k], seg)
            if k >= shown:
                c.itemconfig(items[k], state="normal")
        for item in items[len(segs):shown]:
            c.itemconfig(item, state="hidden")
        self.shown[i] = len(segs)


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

WIDTH, HEIGHT = 1150, 580
VIEW_W = 460                  # width of the pendulum view (left panel)
PIVOT = (VIEW_W / 2, 310)
R_PIX = 200                   # rod length on screen [px], whatever L is
FPS = 60
TRAIL_LEN = 60
MIN_TIME_AXIS = 10.0          # time axis starts as 0..10 s, then grows to 0..t
MAX_POINTS = 3000             # history is thinned out above this many points

ROD = "#9aa0ad"
TOTAL_E = FG


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.params = Params()
        self.pend = Pendulum(self.params)
        self.paused = False
        self.holding = False
        self.ready = False            # ignore slider callbacks during setup
        self.history = []             # (t, theta_deg, omega, KE, PE)
        self.record_every = 1
        self.frame_count = 0
        self.trail = []               # recent theta values

        root.title("Pendulum")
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
        root.bind("<Escape>", lambda e: root.destroy())

        self.build_scene()
        self.reset()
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
        ClickButton(buttons, text="Reset", width=9, command=self.reset_from_sliders).pack(pady=3)
        self.pause_btn = ClickButton(buttons, text="Pause", width=9, command=self.toggle_pause)
        self.pause_btn.pack(pady=3)

        p = self.params
        # (attribute, label, from, to, resolution, initial value, live?)
        specs = [
            ("m", "bob mass m [kg]", 0.1, 5.0, 0.1, p.m, True),
            ("M", "rod mass M [kg]", 0.0, 5.0, 0.1, p.M, True),
            ("L", "rod length L [m]", 0.5, 5.0, 0.1, p.L, True),
            ("g", "gravity g [m/s²]", 0.0, 25.0, 0.01, p.g, True),
            ("gamma", "damping γ [1/s]", 0.0, 1.0, 0.01, p.gamma, True),
            ("theta0", "start angle θ₀ [°]", -179, 179, 1, math.degrees(p.theta0), False),
            ("omega0", "start velocity ω₀ [rad/s]", -10.0, 10.0, 0.1, p.omega0, False),
        ]
        self.vars = {}
        for k, (attr, label, lo, hi, res, val, live) in enumerate(specs):
            var = tk.DoubleVar(master=self.root, value=val)
            self.vars[attr] = var
            scale = tk.Scale(panel, label=label + ("" if live else "  (on reset)"),
                             variable=var, from_=lo, to=hi, resolution=res,
                             orient="horizontal", length=230,
                             bg=BG, fg=FG, troughcolor=GRID, highlightthickness=0,
                             font=("Menlo", 10),
                             command=(lambda _v: self.on_param_change()) if live else None)
            scale.grid(row=k // 4, column=1 + k % 4, padx=6, sticky="w")

    def on_param_change(self):
        """Live sliders: update the physics immediately, keep theta and omega."""
        if not self.ready:
            return
        v = self.vars
        p = self.params
        p.m, p.M, p.L = v["m"].get(), v["M"].get(), v["L"].get()
        p.g, p.gamma = v["g"].get(), v["gamma"].get()
        self.e_ref = self.pend.energy      # new energy baseline for the % readout
        self.update_ranges(force=False)

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")

    def reset_from_sliders(self):
        self.params.theta0 = math.radians(self.vars["theta0"].get())
        self.params.omega0 = self.vars["omega0"].get()
        self.reset()

    def reset(self):
        self.pend.reset()
        self.history.clear()
        self.trail.clear()
        self.record_every = 1
        self.frame_count = 0
        self.e_ref = self.pend.energy
        self.update_ranges(force=True)

    # Mouse: grab anywhere in the left panel; the bob points at the mouse.
    def in_view(self, x):
        return x < VIEW_W

    def set_angle_from_mouse(self, event):
        dx, dy = event.x - PIVOT[0], event.y - PIVOT[1]
        if dx == 0 and dy == 0:
            return
        theta = math.atan2(dx, dy)       # 0 = straight down, + = to the right
        self.params.theta0 = theta
        self.params.omega0 = 0.0
        self.vars["theta0"].set(round(math.degrees(theta)))
        self.vars["omega0"].set(0.0)
        self.reset()

    def on_press(self, event):
        if self.in_view(event.x):
            self.holding = True
            self.set_angle_from_mouse(event)

    def on_drag(self, event):
        if self.holding:
            self.set_angle_from_mouse(event)

    def on_release(self, event):
        if self.holding:
            self.holding = False
            self.set_angle_from_mouse(event)
            self.last_time = time.perf_counter()

    def on_hover(self, event):
        cursor = "hand2" if self.in_view(event.x) else ""
        if self.canvas.cget("cursor") != cursor:
            self.canvas.config(cursor=cursor)

    # ---- plot ranges -------------------------------------------------------

    def update_ranges(self, force: bool):
        """Pick y-ranges from the current energy. On reset (force) they are
        recomputed; otherwise they only grow, so the plots don't jump around."""
        pend = self.pend
        E = pend.energy
        # Largest angle reachable with this energy (180 if it goes over the top).
        top = 2 * pend.mass_moment * self.params.g
        if E >= top or top <= 0:
            th = 180.0
        else:
            th = math.degrees(math.acos(1 - E / (pend.mass_moment * self.params.g)))
        th = min(180.0, max(10.0, th * 1.15))
        om = max(0.5, 1.15 * math.sqrt(2 * E / pend.inertia))
        en = max(0.1, 1.1 * E)
        if force:
            self.th_range, self.om_range, self.en_range = th, om, en
        else:
            self.th_range = max(self.th_range, th)
            self.om_range = max(self.om_range, om)
            self.en_range = max(self.en_range, en)
        self.apply_ranges()

    def grow_ranges(self, theta_deg, omega, energy):
        changed = False
        if abs(theta_deg) > self.th_range:
            self.th_range = min(180.0, abs(theta_deg) * 1.15)
            changed = True
        if abs(omega) > self.om_range:
            self.om_range = abs(omega) * 1.15
            changed = True
        if energy > self.en_range:
            self.en_range = energy * 1.15
            changed = True
        if changed:
            self.apply_ranges()

    def apply_ranges(self):
        self.p_theta.set_y_range(-self.th_range, self.th_range, "°")
        self.p_omega.set_y_range(-self.om_range, self.om_range)
        self.p_phase.set_y_range(-self.om_range, self.om_range)
        self.p_phase.set_x_range(-self.th_range, self.th_range, "°")
        self.p_energy.set_y_range(0, self.en_range)

    # ---- main loop ---------------------------------------------------------

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now - self.last_time, 0.1)   # don't jump after a stall
        self.last_time = now

        if not self.paused and not self.holding:
            self.sim_debt += elapsed
            dt = self.params.dt
            pend = self.pend
            while self.sim_debt >= dt:
                pend.step(dt)
                self.sim_debt -= dt
            self.frame_count += 1
            if self.frame_count % self.record_every == 0:
                self.history.append((pend.t, math.degrees(pend.theta), pend.omega,
                                     pend.kinetic, pend.potential))
            if len(self.history) > MAX_POINTS:
                self.history = self.history[::2]
                self.record_every *= 2
            self.trail.append(pend.theta)
            del self.trail[:-TRAIL_LEN]

        self.update_scene()
        self.root.after(self.frame_ms, self.tick)

    # ---- drawing -----------------------------------------------------------

    def build_scene(self):
        c = self.canvas
        px, py = PIVOT

        # HUD.
        self.hud1 = c.create_text(16, 16, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud2 = c.create_text(16, 36, anchor="w", fill=FG, font=("Menlo", 12))
        self.hud3 = c.create_text(16, 56, anchor="w", fill=DIM, font=("Menlo", 10))

        # Reference circle the bob moves on, and the vertical through the pivot.
        c.create_oval(px - R_PIX, py - R_PIX, px + R_PIX, py + R_PIX, outline=GRID, dash=(2, 4))
        c.create_line(px, py, px, py + R_PIX + 25, fill=GRID, dash=(4, 4))

        # Scale bar (its length in metres changes with L).
        self.scale_bar = c.create_line(0, 0, 0, 0, fill=DIM, width=2)
        self.scale_text = c.create_text(0, 0, anchor="s", fill=DIM, font=("Menlo", 10))

        # Trail.
        self.trail_items = []
        for i in range(TRAIL_LEN):
            frac = (i + 1) / TRAIL_LEN
            shade = int(30 + 110 * frac)
            color = f"#{shade:02x}{int(shade * 0.62):02x}{int(shade * 0.26):02x}"
            self.trail_items.append((c.create_oval(0, 0, 0, 0, fill=color, outline="",
                                                   state="hidden"), 1 + 3 * frac))

        # Angle arc and label.
        self.arc = c.create_arc(px - 50, py - 50, px + 50, py + 50, start=270, extent=0,
                                style="arc", outline=Y_COLOR, width=2)
        self.arc_text = c.create_text(0, 0, fill=Y_COLOR, font=("Menlo", 10))

        # Rod, pivot mount, bob.
        self.rod = c.create_line(px, py, px, py + R_PIX, fill=ROD, width=3, capstyle="round")
        c.create_line(px - 30, py - 10, px + 30, py - 10, fill=DIM, width=3)
        for k in range(-30, 31, 10):
            c.create_line(px + k, py - 10, px + k + 8, py - 18, fill=DIM)
        c.create_oval(px - 5, py - 5, px + 5, py + 5, fill=FG, outline="")
        self.bob = c.create_oval(0, 0, 0, 0, fill=PARTICLE, outline="#ffd29a", width=2)
        self.len_text = c.create_text(0, 0, fill=DIM, font=("Menlo", 10))

        # Plots.
        L, R = 525, WIDTH - 20
        self.p_theta = Plot(c, (L, 75, R, 200), "angle θ(t) [°]", Y_COLOR,
                            [(Y_COLOR, SEGMENT_POOL)])
        self.p_omega = Plot(c, (L, 228, R, 353), "angular velocity ω(t) [rad/s]", V_COLOR,
                            [(V_COLOR, 1)])
        self.p_phase = Plot(c, (L, 390, 805, 550), "phase space: ω vs θ", FG,
                            [("#b388ff", SEGMENT_POOL)], max_xticks=6)
        self.p_energy = Plot(c, (850, 390, R, 550), "energy [J]", FG,
                             [(PARTICLE, 1), (Y_COLOR, 1), (TOTAL_E, 1)], max_xticks=5)
        for k, (name, color) in enumerate((("KE", PARTICLE), ("PE", Y_COLOR), ("total", TOTAL_E))):
            c.create_text(R - 6 - (2 - k) * 50, 394, text=name, anchor="ne", fill=color,
                          font=("Menlo", 10))
        self.phase_dot = c.create_oval(0, 0, 0, 0, fill="#b388ff", outline=FG)

    def bob_screen_pos(self, theta):
        px, py = PIVOT
        return px + R_PIX * math.sin(theta), py + R_PIX * math.cos(theta)

    def update_scene(self):
        c = self.canvas
        pend, prm = self.pend, self.params
        px, py = PIVOT

        # HUD.
        T0 = pend.small_angle_period
        t0_text = "∞" if math.isinf(T0) else f"{T0:.3f} s"
        c.itemconfig(self.hud1, text=(
            f"t = {pend.t:7.2f} s    θ = {math.degrees(pend.theta):+7.1f}°    "
            f"ω = {pend.omega:+7.2f} rad/s    small-angle period T₀ = {t0_text}    "
            f"I = {pend.inertia:.2f} kg·m²"))
        E = pend.energy
        pct = f"{100 * E / self.e_ref:6.1f}%" if self.e_ref > 1e-9 else "   —  "
        c.itemconfig(self.hud2, text=(
            f"KE = {pend.kinetic:8.2f} J    PE = {pend.potential:8.2f} J    "
            f"E = {E:8.2f} J  ({pct} of baseline)"))
        state = "HOLDING  " if self.holding else ("PAUSED  " if self.paused else "")
        c.itemconfig(self.hud3, text=(
            f"{state}[click/drag] grab bob  [space] pause  [r] reset  [esc] quit"))

        # Scale bar: R_PIX pixels = L metres.
        px_per_m = R_PIX / prm.L
        bar_m = nice_step(prm.L, 2)
        bx, by = 30, HEIGHT - 20
        c.coords(self.scale_bar, bx, by, bx + bar_m * px_per_m, by)
        c.coords(self.scale_text, bx + bar_m * px_per_m / 2, by - 4)
        c.itemconfig(self.scale_text, text=f"{bar_m:g} m")

        # Trail.
        offset = TRAIL_LEN - len(self.trail)
        for i, (item, r) in enumerate(self.trail_items):
            j = i - offset
            if j < 0:
                c.itemconfig(item, state="hidden")
                continue
            tx, ty = self.bob_screen_pos(self.trail[j])
            c.coords(item, tx - r, ty - r, tx + r, ty + r)
            c.itemconfig(item, state="normal")

        # Angle arc (tk angles: 0 = east, counter-clockwise; 270 = straight down).
        deg = math.degrees(pend.theta)
        c.itemconfig(self.arc, extent=deg)
        mid = math.radians(deg / 2)
        c.coords(self.arc_text, px + 68 * math.sin(mid), py + 68 * math.cos(mid))
        c.itemconfig(self.arc_text, text=f"{deg:.0f}°")

        # Rod (thicker for a heavier rod) and bob (bigger for a heavier bob).
        bx, by = self.bob_screen_pos(pend.theta)
        c.coords(self.rod, px, py, bx, by)
        c.itemconfig(self.rod, width=2 + 1.6 * prm.M)
        r = 8 + 6 * math.sqrt(prm.m)
        c.coords(self.bob, bx - r, by - r, bx + r, by + r)
        c.coords(self.len_text, (px + bx) / 2 + 14 * math.cos(pend.theta),
                 (py + by) / 2 - 14 * math.sin(pend.theta))
        c.itemconfig(self.len_text, text=f"L = {prm.L:.1f} m")

        # Plots.
        h = self.history
        if h:
            self.grow_ranges(max(abs(rec[1]) for rec in h[-5:]),
                             max(abs(rec[2]) for rec in h[-5:]),
                             max(rec[3] + rec[4] for rec in h[-5:]))
        t_max = max(MIN_TIME_AXIS, pend.t)
        for plot in (self.p_theta, self.p_omega, self.p_energy):
            plot.set_x_range(0, t_max, " s")
        ts = [rec[0] for rec in h]
        th = [rec[1] for rec in h]
        om = [rec[2] for rec in h]
        ke = [rec[3] for rec in h]
        pe = [rec[4] for rec in h]
        self.p_theta.draw_series(0, ts, th, wrap="y")
        self.p_omega.draw_series(0, ts, om)
        self.p_phase.draw_series(0, th, om, wrap="x")
        self.p_energy.draw_series(0, ts, ke)
        self.p_energy.draw_series(1, ts, pe)
        self.p_energy.draw_series(2, ts, [a + b for a, b in zip(ke, pe)])

        dx = self.p_phase.sx(math.degrees(pend.theta))
        dy = self.p_phase.sy(pend.omega)
        c.coords(self.phase_dot, dx - 4, dy - 4, dx + 4, dy + 4)


def main():
    root = tk.Tk()
    root.resizable(False, False)
    root.configure(bg=BG)
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
