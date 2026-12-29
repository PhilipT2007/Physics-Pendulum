"""
The phase map of the pendulum on a rail: every state of the rod at once.

The live window and the replay window of rail_pendulum.py show it in place
of their graphs (the Map button, or the M key). Across is the tilt from
upright, + when the bob is to the right of the cart: from hanging (-180°)
through upright (0°) to hanging again (+180°). Up is how fast the tilt
changes [rad/s]. The dot is the pendulum now, the line behind it its last
2.5 s.

With a control (an idea from rail_controls.py), each point is coloured by
the cart acceleration the control asks for in that state, with the cart at
rest in the middle of the rail (and at t = 0, for a control that also looks
at the time): orange to the right, blue to the left, grey for none or motor
off, full colour at 10 m/s² (the trained agents' limit). These are the
colours of the map in docs/rail_rl_explainer.html. The dashed curves are the
states with just the energy it takes to reach the top: between them, around
hanging, the swing has too little.

The colours are for the settings of the moment. A control that reads them
(classic, or the anyrod agent, which is told the rod) gets new colours when a
slider moves; the agents for one rod (swingup, balance) do not look at them.
A large network takes some seconds for the whole map, so it is worked out
in passes: a rough picture first, then sharper ones.

It needs only tkinter.
"""

import math
import time
import tkinter as tk

from falling_particle import BG, DIM, FG, GRID

NX, NY = 181, 121             # the map is worked out every 2° and every 0.133 rad/s ...
TILT, RATE = 180.0, 8.0       # ... from -180° to +180° and from -8 to +8 rad/s
PASSES = (4, 2, 1)            # but first only every 4th point, for a quick rough picture,
                              # then every 2nd, then all (each pass reuses the points before)
A_SCALE = 10.0                # full colour at this acceleration [m/s²]
TRAIL_S = 2.5                 # the line behind the dot [s]
TRAIL_PIECES = 8              # line items for it (it breaks where the tilt wraps at ±180°)
LEFT, MID, RIGHT = "#338ced", "#383838", "#ff4f00"   # the page's colours on a dark background
PLAIN = "#1b1e26"             # the map without a control
WORK_S = 0.008                # time per frame for working out the map [s]
FONT = ("Menlo", 10)


# ---- colours: mixed in OKLab, as on the page ---------------------------------

def _linear(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gamma(c):
    c = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return round(255 * min(1.0, max(0.0, c)))


def _oklab(colour):
    r, g, b = (_linear(int(colour[i:i + 2], 16)) for i in (1, 3, 5))
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _srgb(lab):
    L, A, B = lab
    l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3
    m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3
    s = (L - 0.0894841775 * A - 1.2914855480 * B) ** 3
    return "#%02x%02x%02x" % (_gamma(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
                              _gamma(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
                              _gamma(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))


def ramp(left=LEFT, mid=MID, right=RIGHT):
    """201 colours, for u = -1, -0.99, ..., 1: left through mid to right."""
    a, m, b = map(_oklab, (left, mid, right))
    out = []
    for k in range(201):
        u = k / 100 - 1
        end = a if u < 0 else b
        out.append(_srgb([mv + (ev - mv) * abs(u) for mv, ev in zip(m, end)]))
    return out


def signed(v, digits=0):
    """+35, −1.2, 0: with a real minus sign."""
    text = f"{abs(v):.{digits}f}"
    if float(text) == 0:
        return text
    return ("+" if v > 0 else "−") + text


# ---- the map -----------------------------------------------------------------

def _between(n, m):
    """For each of n pixels: the map point i to its left and how far it is
    towards point i + 1 (m points, the first and last on the edges)."""
    out = []
    for k in range(n):
        g = (k + 0.5) * (m - 1) / n
        i = min(int(g), m - 2)
        out.append((i, g - i))
    return out


class _Pass:
    """One pass over the map: every step-th point of every step-th row (step
    1: all of them), the rows worked out so far, and how far down the
    picture they are painted. (NX - 1 and NY - 1 must divide by step, so
    that the pass reaches all four edges.)"""

    def __init__(self, step, pw, ph):
        self.step = step
        self.columns = range(0, NX, step)            # the map columns it works out
        self.nrows = (NY - 1) // step + 1
        self.xs = _between(pw, len(self.columns))    # where each pixel falls between them
        self.ys = _between(ph, self.nrows)
        self.clear()

    def clear(self):
        self.rows = []                # rows of u = a / A_SCALE worked out, top (+8 rad/s) first
        self.xrows = []               # ... each spread over the plot's width in pixels
        self.part = []                # the points of the next row worked out so far
        self.painted = 0              # pixel rows of the picture painted so far

    @property
    def worked_out(self) -> bool:
        return len(self.rows) >= self.nrows


class PhaseMap:
    """The map on a tkinter canvas, inside box = (x0, y0, x1, y1), on top of
    whatever is there: show() raises it, hide() hides it again.

    title is its first line, hint an extra last line of the caption.
    answer(theta, omega) gives the acceleration [m/s²] a control asks for
    in that state, or None for motor off; leave it out for a map without
    colours. While it is shown, call work() every frame: it works out the
    map a few points at a time (WORK_S per frame), so the window stays
    smooth: first every 4th point, which it paints as a rough picture of the
    whole map, then every 2nd, then every point (PASSES). update() moves the
    dot and its trail."""

    def __init__(self, canvas, box, title, answer=None, hint=None):
        self.c = c = canvas
        x0, y0, x1, y1 = box
        self.x0 = x0 + 10                         # where the words start
        self.l, self.t = x0 + 56, y0 + 40         # the plot's top left corner
        self.pw, self.ph = int(x1 - 16 - self.l), int(y1 - 166 - self.t)
        self.r, self.b = self.l + self.pw, self.t + self.ph
        self.answer = answer
        self.shown = False
        self.mouse = None             # where the mouse points on the plot, or None
        self.curves_for = None        # the settings the dashed curves were drawn for
        self.pal = ramp()
        # The rough pass, then the finer ones (see _Pass), and every point worked
        # out so far (None: not yet), which the later passes reuse.
        self.passes = tuple(_Pass(step, self.pw, self.ph) for step in PASSES)
        self.grid = [[None] * NX for _ in range(NY)]
        self.failed = None            # what went wrong when asking the control

        on, later = ("phasemap",), ("phasemap-dyn",)   # later: shown by update()
        c.create_rectangle(x0, y0, x1, y1, fill=BG, outline="", tags=on)
        c.create_text(self.x0, y0 + 12, text=title, anchor="w", fill=FG,
                      font=("Menlo", 11), tags=on)
        c.create_text(self.x0, self.t - 14, text="tilt rate [rad/s]", anchor="w", fill=DIM,
                      font=FONT, tags=on)
        self.image = tk.PhotoImage(master=c, width=self.pw, height=self.ph)
        self.image.put(MID if answer else PLAIN, to=(0, 0, self.pw, self.ph))
        c.create_image(self.l, self.t, image=self.image, anchor="nw", tags=on)
        c.create_rectangle(self.l, self.t, self.r, self.b, outline=GRID, tags=on)
        for tilt in (-180, -90, 0, 90, 180):
            x = self.sx(tilt)
            anchor = "nw" if tilt == -180 else "ne" if tilt == 180 else "n"
            c.create_line(x, self.b, x, self.b + 5, fill=DIM, tags=on)
            c.create_text(x, self.b + 7, text=f"{signed(tilt)}°", anchor=anchor, fill=DIM,
                          font=FONT, tags=on)
            if tilt % 180 == 0:
                c.create_text(x, self.b + 21, text="hanging" if tilt else "upright",
                              anchor=anchor, fill=DIM, font=FONT, tags=on)
        for rate in (-8, -4, 0, 4, 8):
            y = self.sy(rate)
            c.create_line(self.l - 5, y, self.l, y, fill=DIM, tags=on)
            c.create_text(self.l - 8, y, text=signed(rate), anchor="e", fill=DIM, font=FONT,
                          tags=on)
        lines = ["across: tilt from upright, + = bob right of the cart; up: how fast it changes"]
        if answer:
            # The colour scale.
            sx0, sx1, y = self.l + 70, self.r - 90, self.b + 50
            self.scale = tk.PhotoImage(master=c, width=sx1 - sx0, height=10)
            n = sx1 - sx0
            row = "{" + " ".join(self.pal[round(200 * k / (n - 1))] for k in range(n)) + "}"
            self.scale.put(" ".join([row] * 10))
            c.create_image(sx0, y, image=self.scale, anchor="w", tags=on)
            c.create_text(sx0 - 6, y, text=f"−{A_SCALE:g} m/s² left", anchor="e", fill=DIM,
                          font=FONT, tags=on)
            c.create_text(sx1 + 6, y, text=f"right +{A_SCALE:g} m/s²", anchor="w", fill=DIM,
                          font=FONT, tags=on)
            c.create_text((sx0 + sx1) / 2, y + 8, text="0", anchor="n", fill=DIM, font=FONT,
                          tags=on)
            lines.append("colour: the acceleration asked for, with the cart at rest in the middle")
        lines.append("dashed: just the energy to reach the top · dot: now, line: the last 2.5 s")
        if hint:
            lines.append(hint)
        for k, line in enumerate(lines):
            c.create_text(self.x0, self.b + 104 + 16 * k, text=line, anchor="w", fill=DIM,
                          font=FONT, tags=on)
        self.readout = c.create_text(self.x0, self.b + 82, text="", anchor="w", fill=FG,
                                     font=FONT, tags=on)
        self.curves = [c.create_line(0, 0, 0, 0, fill=FG, dash=(5, 4), tags=later)
                       for _ in range(2)]
        self.trail = [c.create_line(0, 0, 0, 0, fill=FG, width=2, tags=later)
                      for _ in range(TRAIL_PIECES)]
        self.cross = [c.create_line(0, 0, 0, 0, fill=FG, dash=(2, 3), tags=later)
                      for _ in range(2)]
        self.dot = c.create_oval(0, 0, 0, 0, fill=FG, outline=BG, width=2, tags=later)
        self.hide()

    # ---- where things are -----------------------------------------------------

    def sx(self, tilt):
        return self.l + self.pw * (tilt + TILT) / (2 * TILT)

    def sy(self, rate):
        return self.t + self.ph * (RATE - max(-RATE, min(RATE, rate))) / (2 * RATE)

    def inside(self, x, y) -> bool:
        return self.shown and self.l <= x <= self.r and self.t <= y <= self.b

    def at(self, x, y):
        """(tilt [°], tilt rate [rad/s]) at a point of the canvas, kept on the map."""
        fx = min(1.0, max(0.0, (x - self.l) / self.pw))
        fy = min(1.0, max(0.0, (y - self.t) / self.ph))
        return TILT * (2 * fx - 1), RATE * (1 - 2 * fy)

    def state_at(self, x, y):
        """(theta, omega) at a point of the canvas, as the simulation counts them."""
        tilt, rate = self.at(x, y)
        return self.theta_omega(tilt, rate)

    @staticmethod
    def tilt_rate(theta, omega):
        """(tilt [°], tilt rate [rad/s]) of the state (theta, omega)."""
        return math.degrees(math.remainder(math.pi - theta, 2 * math.pi)), -omega

    @staticmethod
    def theta_omega(tilt, rate):
        """The state (theta, omega) at (tilt [°], tilt rate [rad/s])."""
        return math.remainder(math.pi - math.radians(tilt), 2 * math.pi), -rate

    # ---- showing it ---------------------------------------------------------------

    def show(self):
        self.shown = True
        self.curves_for = None        # draw them again at the next update
        self.c.itemconfigure("phasemap", state="normal")
        self.c.tag_raise("phasemap")
        self.c.tag_raise("phasemap-dyn")

    def hide(self):
        self.shown = False
        self.mouse = None
        self.c.itemconfigure("phasemap", state="hidden")
        self.c.itemconfigure("phasemap-dyn", state="hidden")

    def hover(self, x=None, y=None):
        """The mouse is at (x, y), or has left (None)."""
        self.mouse = (x, y) if x is not None and self.inside(x, y) else None

    def restart(self):
        """Work the colours out again (the control's answers changed)."""
        for one in self.passes:
            one.clear()
        self.grid = [[None] * NX for _ in range(NY)]
        self.failed = None

    @property
    def done(self) -> bool:
        """Is the whole map worked out and painted?"""
        return self.passes[-1].painted >= self.ph

    # ---- working it out --------------------------------------------------------

    def work(self):
        """Work out and paint the next few points of the map, if any are
        left: the rough pass first, then the finer ones, which paint over it."""
        if self.answer is None or self.failed or self.done:
            return
        end = time.perf_counter() + WORK_S
        try:
            for one in self.passes:
                while not one.worked_out and time.perf_counter() < end:
                    self._row(one, end)
                if not one.worked_out:
                    break
        except Exception as err:          # whatever the control raised
            self.failed = str(err) or type(err).__name__
            return
        for one in self.passes:
            self._paint(one)

    def _row(self, one, end):
        """Work out points of the next row of a pass until the row is done or
        the time is up (perf_counter() reaches end): a large network takes
        longer for a row than a frame has."""
        j = len(one.rows) * one.step                  # the map row
        rate = RATE * (1 - 2 * j / (NY - 1))
        row, columns, known = one.part, one.columns, self.grid[j]
        while len(row) < len(columns):
            i = columns[len(row)]
            u = known[i]
            if u is None:
                a = self.answer(*self.theta_omega(TILT * (2 * i / (NX - 1) - 1), rate))
                u = known[i] = 0.0 if a is None else max(-1.0, min(1.0, a / A_SCALE))
                if time.perf_counter() >= end:
                    row.append(u)
                    break
            row.append(u)
        if len(row) == len(columns):
            one.rows.append(row)
            one.xrows.append([row[i] + (row[i + 1] - row[i]) * f for i, f in one.xs])
            one.part = []

    def _paint(self, one):
        """Paint the pixel rows of a pass whose rows of points are worked out,
        smoothly between them."""
        pal, done, rows = self.pal, len(one.rows), []
        y = one.painted
        while y < self.ph:
            j, f = one.ys[y]
            if j + 1 >= done:
                break
            a, b = one.xrows[j], one.xrows[j + 1]
            rows.append("{" + " ".join([pal[int((p + (q - p) * f + 1) * 100 + 0.5)]
                                        for p, q in zip(a, b)]) + "}")
            y += 1
        if rows:
            self.image.put(" ".join(rows), to=(0, one.painted))
            one.painted = y

    def progress(self) -> str:
        """How far working out the map has come, in words."""
        names = ("a rough picture", "a sharper one", "every point")
        for k, one in enumerate(self.passes):
            if not one.worked_out:
                return f"{names[min(k, len(names) - 1)]} ... {100 * len(one.rows) // one.nrows}%"
        return "100%"

    # ---- every frame -------------------------------------------------------------

    def update(self, theta, omega, trail, params=None):
        """Show the state (theta, omega) as the dot, with trail behind it:
        (tilt [°], tilt rate) pairs, oldest first. params: the settings, for
        the dashed curves."""
        c = self.c
        if params is not None:
            self._curves(params)
        tilt, rate = self.tilt_rate(theta, omega)
        x, y = self.sx(tilt), self.sy(rate)
        c.coords(self.dot, x - 6, y - 6, x + 6, y + 6)
        c.itemconfigure(self.dot, state="normal")

        # The trail, broken where the tilt wraps from +180° to -180°.
        pieces, piece = [], []
        for k, (t, r) in enumerate(trail):
            if piece and abs(t - trail[k - 1][0]) >= 180:
                pieces.append(piece)
                piece = []
            piece += (self.sx(t), self.sy(r))
        pieces.append(piece)
        pieces = pieces[-TRAIL_PIECES:]
        for k, item in enumerate(self.trail):
            points = pieces[k] if k < len(pieces) else []
            if len(points) >= 4:
                c.coords(item, *points)
                c.itemconfigure(item, state="normal")
            else:
                c.itemconfigure(item, state="hidden")

        # The values under the mouse, with a cross hair.
        if self.mouse is not None:
            mx, my = self.mouse
            c.coords(self.cross[0], mx, self.t, mx, self.b)
            c.coords(self.cross[1], self.l, my, self.r, my)
            for item in self.cross:
                c.itemconfigure(item, state="normal")
            t, r = self.at(mx, my)
            text = f"tilt {signed(t)}°, tilt rate {signed(r, 1)} rad/s"
            if self.answer is not None and not self.failed:
                try:
                    a = self.answer(*self.theta_omega(t, r))
                except Exception:
                    a = None
                if a is None:
                    text += ": motor off"
                else:
                    way = " to the right" if a >= 0.05 else " to the left" if a <= -0.05 else ""
                    text += f": the control asks for {signed(a, 1)} m/s²{way}"
        else:
            for item in self.cross:
                c.itemconfigure(item, state="hidden")
            if self.failed:
                text = f"could not work out the colours: {self.failed}"
                text = text if len(text) <= 80 else text[:79] + "…"
            elif self.answer is not None and not self.done:
                text = f"working out the map ... {self.progress()}"
            else:
                text = "point at the map for its values"
        if c.itemcget(self.readout, "text") != text:
            c.itemconfigure(self.readout, text=text)

    def _curves(self, params):
        """The dashed curves: the states with just the energy to reach the top,
        ½ I rate² = S g (1 - cos tilt), for these settings."""
        key = (params.m, params.M, params.L, params.g)
        if key == self.curves_for:
            return
        self.curves_for = key
        S = (params.m + params.M / 2) * params.L
        I = params.m * params.L ** 2 + params.M * params.L ** 2 / 3
        k = 2 * S * params.g / I if I > 0 else 0.0
        for sign, item in zip((1, -1), self.curves):
            points = []
            for tilt in range(-180, 181, 2):
                rate = sign * math.sqrt(max(0.0, k * (1 - math.cos(math.radians(tilt)))))
                points += (self.sx(tilt), self.sy(rate))
            self.c.coords(item, *points)
            self.c.itemconfigure(item, state="normal")
