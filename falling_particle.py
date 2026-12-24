"""
Falling particle simulation.

A point mass dropped from a height under gravity, with optional quadratic
air drag and inelastic bounces off the ground.

Display: tkinter (standard library, no extra installs).
  - Left:  the world view with a height scale, the particle and a trail.
  - Right: live plots of height y(t) and velocity v(t).
  - Top:   numeric readout (time, height, velocity, energy).

Controls:
  Click  (anywhere left of the plots) drop the particle from that height;
         hold and drag to choose the height, release to drop
  Space  pause / resume
  R      reset (also the Reset button)
  D      toggle air drag
  Up/Dn  change restitution (bounciness)
  Esc    quit
"""

import math
import time
import tkinter as tk
from dataclasses import dataclass

from widgets import ClickButton


# --------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------

@dataclass
class Params:
    g: float = 9.81              # gravitational acceleration [m/s^2]
    mass: float = 1.0            # [kg]
    drag_coeff: float = 0.05     # k in F_drag = -k * v * |v|  [kg/m]
    drag_on: bool = False
    restitution: float = 0.75    # fraction of speed kept after a bounce
    y0: float = 20.0             # initial height [m]
    view_height: float = 25.0    # top of the world view [m]
    v0: float = 0.0              # initial velocity [m/s], + is up
    dt: float = 0.001            # physics timestep [s]


class Particle:
    def __init__(self, p: Params):
        self.p = p
        self.reset()

    def reset(self):
        self.t = 0.0
        self.y = self.p.y0
        self.v = self.p.v0
        self.bounces = 0
        self.resting = False
        self.impact = None       # (t, v_in, v_out) of the latest bounce

    def accel(self, v: float) -> float:
        a = -self.p.g
        if self.p.drag_on:
            a -= (self.p.drag_coeff / self.p.mass) * v * abs(v)
        return a

    def step(self, dt: float):
        """Advance one timestep with RK4, then handle ground contact."""
        if self.resting:
            self.t += dt
            return

        y, v = self.y, self.v
        k1y, k1v = v, self.accel(v)
        k2y, k2v = v + 0.5 * dt * k1v, self.accel(v + 0.5 * dt * k1v)
        k3y, k3v = v + 0.5 * dt * k2v, self.accel(v + 0.5 * dt * k2v)
        k4y, k4v = v + dt * k3v, self.accel(v + dt * k3v)

        self.y = y + dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        self.v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        self.t += dt

        if self.y <= 0.0 and self.v < 0.0:
            self.y = 0.0
            v_in = self.v
            self.v = -self.v * self.p.restitution
            self.bounces += 1
            # Stop bouncing once the rebound is negligibly small. The cutoff
            # scales with dt: one step of gravity alone adds g*dt of speed,
            # so a fixed cutoff could be unreachable for a large dt.
            if self.v < max(0.05, 3 * self.p.g * dt):
                self.v = 0.0
                self.resting = True
            self.impact = (self.t, v_in, self.v)

    @property
    def kinetic(self) -> float:
        return 0.5 * self.p.mass * self.v ** 2

    @property
    def potential(self) -> float:
        return self.p.mass * self.p.g * self.y


# --------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------

WIDTH, HEIGHT = 1000, 640
WORLD_W = 380                 # width of the world view (left panel)
MARGIN_TOP, MARGIN_BOTTOM = 70, 50
FPS = 60
MIN_TIME_AXIS = 10.0          # time axis starts as 0..10 s, then grows to 0..t
MAX_POINTS = 3000             # history is thinned out above this many points
MAX_TICKS = 12
PLOT_LEFT = WORLD_W + 70      # x where the plots start
TRAIL_LEN = 40

BG = "#0f1117"
FG = "#e6e6e6"
DIM = "#5a5f6e"
GRID = "#23262f"
PARTICLE = "#ff9f43"
Y_COLOR = "#4fc3f7"
V_COLOR = "#ef5350"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.params = Params()
        self.particle = Particle(self.params)
        self.paused = False
        self.holding = False       # True while the mouse is holding the particle
        self.history = []          # (t, y, v, is_key); key points survive thinning
        self.record_every = 1      # record one history point every N frames
        self.frame_count = 0
        self.trail = []            # recent y positions

        root.title("Falling Particle")
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg=BG,
                                highlightthickness=0)
        self.canvas.pack()

        # Mouse: press anywhere in the left half to grab the particle, drag to
        # choose a height, release to drop it.
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Motion>", self.on_hover)

        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", pady=6)
        ClickButton(bar, text="Reset", width=10, command=self.reset).pack(side="left", padx=(20, 6))
        self.pause_btn = ClickButton(bar, text="Pause", width=10, command=self.toggle_pause)
        self.pause_btn.pack(side="left", padx=6)
        self.drag_btn = ClickButton(bar, text="Drag: off", width=10, command=self.toggle_drag)
        self.drag_btn.pack(side="left", padx=6)
        tk.Label(bar, text="Click or drag in the left panel to drop the particle from that height",
                 bg=BG, fg=DIM).pack(side="left", padx=12)

        root.bind("<space>", lambda e: self.toggle_pause())
        root.bind("<r>", lambda e: self.reset())
        root.bind("<R>", lambda e: self.reset())
        root.bind("<d>", lambda e: self.toggle_drag())
        root.bind("<D>", lambda e: self.toggle_drag())
        root.bind("<Up>", lambda e: self.change_restitution(+0.05))
        root.bind("<Down>", lambda e: self.change_restitution(-0.05))
        root.bind("<Escape>", lambda e: root.destroy())

        self.build_scene()
        self.frame_ms = int(1000 / FPS)
        self.last_time = time.perf_counter()
        self.sim_debt = 0.0
        self.tick()

    # ---- controls ----------------------------------------------------------

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")

    def reset(self):
        self.particle.reset()
        self.history.clear()
        self.record_every = 1
        self.frame_count = 0
        self.trail.clear()
        self.update_axis_labels()

    def in_world_panel(self, x: float) -> bool:
        # Everything left of the plots counts, not just the strip with the ball.
        return x < PLOT_LEFT - 10

    def set_drop_height(self, sy: float):
        y = self.screen_to_world_y(sy)
        self.params.y0 = min(self.params.view_height, max(0.5, y))
        self.params.v0 = 0.0
        self.reset()

    def on_press(self, event):
        if not self.in_world_panel(event.x):
            return
        self.holding = True
        self.set_drop_height(event.y)

    def on_drag(self, event):
        if self.holding:
            self.set_drop_height(event.y)

    def on_release(self, event):
        if self.holding:
            self.holding = False
            self.set_drop_height(event.y)
            self.last_time = time.perf_counter()

    def on_hover(self, event):
        cursor = "hand2" if self.in_world_panel(event.x) else ""
        if self.canvas.cget("cursor") != cursor:
            self.canvas.config(cursor=cursor)

    def toggle_drag(self):
        self.params.drag_on = not self.params.drag_on
        self.drag_btn.config(text="Drag: ON" if self.params.drag_on else "Drag: off")
        self.reset()

    def change_restitution(self, delta: float):
        self.params.restitution = min(1.0, max(0.0, self.params.restitution + delta))
        self.reset()

    # ---- coordinate transforms --------------------------------------------

    def world_to_screen_y(self, y: float) -> float:
        usable = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
        return HEIGHT - MARGIN_BOTTOM - (y / self.params.view_height) * usable

    def screen_to_world_y(self, sy: float) -> float:
        usable = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
        return (HEIGHT - MARGIN_BOTTOM - sy) / usable * self.params.view_height

    # ---- main loop ---------------------------------------------------------

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now - self.last_time, 0.1)   # don't jump after a stall
        self.last_time = now

        if not self.paused and not self.holding:
            # Advance the physics by real elapsed time in fixed dt steps.
            self.sim_debt += elapsed
            dt = self.params.dt
            p = self.particle
            while self.sim_debt >= dt:
                p.step(dt)
                self.sim_debt -= dt
                if p.impact:
                    # Record the exact moment of impact so the velocity jump
                    # stays sharp in the plot no matter how compressed it gets.
                    t_hit, v_in, v_out = p.impact
                    self.history.append((t_hit, 0.0, v_in, True))
                    self.history.append((t_hit, 0.0, v_out, True))
                    p.impact = None
            self.frame_count += 1
            if self.frame_count % self.record_every == 0:
                self.history.append((p.t, p.y, p.v, False))
            if len(self.history) > MAX_POINTS:
                self.thin_history()
            self.trail.append(p.y)
            del self.trail[:-TRAIL_LEN]

        self.update_scene()
        self.root.after(self.frame_ms, self.tick)

    def thin_history(self):
        """Halve the number of ordinary points (keeping bounce points) and
        record half as often from now on, so the history stays bounded while
        always covering the full run from t = 0."""
        n_keys = sum(1 for rec in self.history if rec[3])
        thin_plain = len(self.history) - n_keys > MAX_POINTS // 2
        # With very bouncy settings the bounce points themselves can pile up;
        # then keep only every other bounce (each bounce is a pair of points).
        thin_keys = n_keys > MAX_POINTS // 2

        kept, keep_plain, key_idx = [], True, 0
        for rec in self.history:
            if rec[3]:
                if not thin_keys or (key_idx // 2) % 2 == 0:
                    kept.append(rec)
                key_idx += 1
            else:
                if not thin_plain or keep_plain:
                    kept.append(rec)
                keep_plain = not keep_plain
        self.history = kept
        if thin_plain:
            self.record_every *= 2

    @staticmethod
    def nice_step(span: float, max_ticks: int = 8) -> float:
        """Smallest step of the form 1, 2 or 5 x 10^n giving <= max_ticks ticks."""
        raw = span / max_ticks
        mag = 10 ** math.floor(math.log10(raw))
        for m in (1, 2, 5, 10):
            if m * mag >= raw:
                return m * mag
        return 10 * mag

    # ---- drawing -----------------------------------------------------------
    # The scene is built once; each frame only moves/updates existing items.
    # Deleting and recreating everything every frame is too slow in Tk and
    # starves the event loop, so mouse clicks get dropped.

    def build_scene(self):
        c = self.canvas
        self.x_center = WORLD_W / 2 + 30
        ground = self.world_to_screen_y(0)

        # HUD.
        self.hud_text = c.create_text(20, 22, anchor="w", fill=FG, font=("Menlo", 13))
        self.status_text = c.create_text(20, 46, anchor="w", fill=DIM, font=("Menlo", 11))

        # Height scale with gridlines every 5 m.
        h = 0
        while h <= self.params.view_height:
            sy = self.world_to_screen_y(h)
            c.create_line(60, sy, WORLD_W, sy, fill=GRID)
            c.create_text(52, sy, text=f"{h} m", anchor="e", fill=DIM, font=("Menlo", 10))
            h += 5

        # Ground.
        c.create_rectangle(40, ground, WORLD_W + 20, ground + 12, fill="#3b3f4c", outline="")

        # Drop-height marker.
        self.drop_line = c.create_line(60, 0, WORLD_W, 0, fill=DIM, dash=(4, 4))
        self.drop_text = c.create_text(WORLD_W, 0, anchor="e", fill=DIM, font=("Menlo", 10))

        # Trail (older = fainter, smaller).
        self.trail_items = []
        for i in range(TRAIL_LEN):
            frac = (i + 1) / TRAIL_LEN
            shade = int(40 + 120 * frac)
            color = f"#{shade:02x}{int(shade * 0.62):02x}{int(shade * 0.26):02x}"
            self.trail_items.append((c.create_oval(0, 0, 0, 0, fill=color, outline="",
                                                   state="hidden"), 2 + 6 * frac))

        # Particle and velocity arrow.
        self.ball = c.create_oval(0, 0, 0, 0, fill=PARTICLE, outline="#ffd29a", width=2)
        self.arrow = c.create_line(0, 0, 0, 0, fill=V_COLOR, width=3, arrow=tk.LAST)

        # Plots.
        right = WIDTH - 30
        top = MARGIN_TOP + 10
        bottom = HEIGHT - MARGIN_BOTTOM
        mid_gap = 40
        plot_h = (bottom - top - mid_gap) / 2
        self.plots = [
            self.build_plot(PLOT_LEFT, top, right, top + plot_h, idx=1,
                            color=Y_COLOR, label="height y(t) [m]"),
            self.build_plot(PLOT_LEFT, top + plot_h + mid_gap, right, bottom, idx=2,
                            color=V_COLOR, label="velocity v(t) [m/s]"),
        ]
        self.update_axis_labels()

    def build_plot(self, x0, y0, x1, y1, idx, color, label):
        c = self.canvas
        c.create_rectangle(x0, y0, x1, y1, outline=GRID)
        c.create_text(x0 + 6, y0 + 4, text=label, anchor="nw", fill=color, font=("Menlo", 11))
        return {
            "box": (x0, y0, x1, y1), "idx": idx,
            "zero": c.create_line(0, 0, 0, 0, fill=GRID, dash=(3, 3), state="hidden"),
            "ymax": c.create_text(x0 - 6, y0, anchor="ne", fill=DIM, font=("Menlo", 9)),
            "ymin": c.create_text(x0 - 6, y1, anchor="se", fill=DIM, font=("Menlo", 9)),
            # Time ticks: gridline + label, shown/hidden as the axis rescales.
            "ticks": [(c.create_line(0, 0, 0, 0, fill=GRID, state="hidden"),
                       c.create_text(0, 0, anchor="n", fill=DIM, font=("Menlo", 9),
                                     state="hidden"))
                      for _ in range(MAX_TICKS)],
            "line": c.create_line(0, 0, 0, 0, fill=color, width=2, state="hidden"),
            "range": (0.0, 1.0),
        }

    def update_axis_labels(self):
        """Value ranges depend on drop height and drag, so refresh on reset."""
        c = self.canvas
        v_max = self.estimate_v_max()
        ranges = [(0.0, self.params.view_height), (-v_max, v_max)]
        for plot, (lo, hi) in zip(self.plots if hasattr(self, "plots") else [], ranges):
            plot["range"] = (lo, hi)
            x0, y0, x1, y1 = plot["box"]
            c.itemconfig(plot["ymax"], text=f"{hi:.0f}")
            c.itemconfig(plot["ymin"], text=f"{lo:.0f}")
            if lo < 0 < hi:
                zy = y1 - (0 - lo) / (hi - lo) * (y1 - y0)
                c.coords(plot["zero"], x0, zy, x1, zy)
                c.itemconfig(plot["zero"], state="normal")

    def estimate_v_max(self) -> float:
        prm = self.params
        v_free = math.sqrt(prm.v0 ** 2 + 2 * prm.g * prm.y0)
        if prm.drag_on:
            v_term = math.sqrt(prm.mass * prm.g / prm.drag_coeff)
            v_free = min(v_free, v_term)
        return max(v_free * 1.1, 1.0)

    def update_scene(self):
        c = self.canvas
        p, prm = self.particle, self.params

        # HUD.
        e_total = p.kinetic + p.potential
        e0 = prm.mass * prm.g * prm.y0 + 0.5 * prm.mass * prm.v0 ** 2
        c.itemconfig(self.hud_text, text=(
            f"t = {p.t:6.2f} s    y = {p.y:6.2f} m    v = {p.v:+7.2f} m/s    "
            f"E = {e_total:7.1f} J ({100 * e_total / e0:5.1f}%)    bounces = {p.bounces}"))
        state = "HOLDING  " if self.holding else ("PAUSED   " if self.paused else "")
        c.itemconfig(self.status_text, text=(
            f"drag: {'ON' if prm.drag_on else 'off'}   restitution: {prm.restitution:.2f}   "
            f"{state}[click/drag] drop  [space] pause  [r] reset  [d] drag  [↑/↓] bounciness"))

        # Drop-height marker.
        sy0 = self.world_to_screen_y(prm.y0)
        c.coords(self.drop_line, 60, sy0, WORLD_W, sy0)
        c.coords(self.drop_text, WORLD_W, sy0 - 8)
        c.itemconfig(self.drop_text, text=f"drop {prm.y0:.1f} m")

        # Trail.
        xc = self.x_center
        offset = TRAIL_LEN - len(self.trail)
        for i, (item, r) in enumerate(self.trail_items):
            j = i - offset
            if j < 0:
                c.itemconfig(item, state="hidden")
                continue
            sy = self.world_to_screen_y(self.trail[j]) - 10
            c.coords(item, xc - r, sy - r, xc + r, sy + r)
            c.itemconfig(item, state="normal")

        # Particle (drawn so it sits on top of the ground at y = 0).
        r = 10
        sy = self.world_to_screen_y(p.y) - r
        c.coords(self.ball, xc - r, sy - r, xc + r, sy + r)

        # Velocity arrow.
        if abs(p.v) > 0.05:
            length = max(-120, min(120, p.v * 6))
            c.coords(self.arrow, xc + 25, sy, xc + 25, sy - length)
            c.itemconfig(self.arrow, state="normal")
        else:
            c.itemconfig(self.arrow, state="hidden")

        # Plots.
        # The time axis always spans 0..t (at least 0..MIN_TIME_AXIS), so the
        # whole run is visible and gets compressed as time goes on.
        t_max = max(MIN_TIME_AXIS, p.t)
        step = self.nice_step(t_max)
        fmt = "{:.0f} s" if step >= 1 else "{:.1f} s"
        for plot in self.plots:
            x0, y0, x1, y1 = plot["box"]
            lo, hi = plot["range"]
            xs = (x1 - x0) / t_max
            for k, (gline, label) in enumerate(plot["ticks"]):
                tk_t = k * step
                if tk_t <= t_max + 1e-9:
                    tx = x0 + tk_t * xs
                    c.coords(gline, tx, y0, tx, y1)
                    c.coords(label, tx, y1 + 4)
                    c.itemconfig(gline, state="normal")
                    c.itemconfig(label, state="normal", text=fmt.format(tk_t))
                else:
                    c.itemconfig(gline, state="hidden")
                    c.itemconfig(label, state="hidden")
            if len(self.history) < 2:
                c.itemconfig(plot["line"], state="hidden")
                continue
            ys = (y1 - y0) / (hi - lo)
            idx = plot["idx"]
            pts = []
            for rec in self.history:
                val = min(hi, max(lo, rec[idx]))
                pts.append(x0 + rec[0] * xs)
                pts.append(y1 - (val - lo) * ys)
            c.coords(plot["line"], pts)
            c.itemconfig(plot["line"], state="normal")


def main():
    root = tk.Tk()
    root.resizable(False, False)
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
