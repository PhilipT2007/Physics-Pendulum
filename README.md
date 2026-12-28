# Physics-Pendulum

Small physics simulations in Python with live plots. They use only the standard
library (tkinter), so there is nothing to install.

## Simulations

### Falling particle — `falling_particle.py`
A particle dropped from a height under gravity, with optional air drag and
bounces off the ground. Shows height and velocity over time.

```
python3 falling_particle.py
```

Click or drag in the left panel to set the drop height. Space pauses, R resets,
D toggles drag, Up/Down change the bounciness.

### Pendulum — `pendulum.py`
A particle on a rigid rod that has its own mass, swinging under gravity, with
optional damping. Shows angle and angular velocity over time, phase space, and
kinetic, potential and total energy.

```
python3 pendulum.py
```

Sliders set the bob mass, rod mass, rod length, gravity and damping (applied
immediately), plus the start angle and start velocity (applied on reset).
Click or drag in the left panel to grab the bob. Space pauses, R resets.

### Pendulum on a rail — `rail_pendulum.py`
The same pendulum, but its pivot is a cart that slides without friction along a
horizontal rail with spring bumpers at both ends. The cart moves opposite to
the swing, so the centre of mass stays put until something pushes the cart.
Shows the angle, cart position, energy and horizontal momentum over time.

```
python3 rail_pendulum.py
```

Drag the cart to pull it along the rail, or drag anywhere else to grab the bob.
Let go while still moving the mouse to throw the bob: it keeps spinning as fast
as you were turning it (up to 15 rad/s). Hold Left/Right to push the cart.
Sliders set the cart, bob and rod mass, rod length, gravity and pivot damping
(immediately), plus the start angle and start speed (on reset). Space pauses,
R resets.

The **Map** button (or M) shows the phase map in place of the graphs, and
again shows the graphs. Across it is the tilt from upright, up how fast the
tilt changes; a dot marks the pendulum now, with a line for its last 2.5 s,
and dashed curves the states with just the energy to reach the top. Click or
drag on the map to put the pendulum in that state, with the cart at rest in
the middle. When an idea drives the cart (below), the map is coloured by the
acceleration its control asks for in each state, as on the explainer page:
orange to the right, blue to the left. The replay window has the map too
(`rail_map.py`).

#### Recording and replaying your runs
Everything you do in a run is recorded, timestep by timestep: the mouse, the
arrow keys and the sliders. A run starts at a reset, or when you let go of the
bob. **Save** (or S) writes the run so far to a replay file in `recordings/`:
`run-1.json`, then `run-2.json` for the next run (saving the same run again
updates its file). **Replay** shows the run so far in a second window, with
graphs of the whole run, play/pause, speeds and a time slider; the live window
waits until you close it. To replay a saved run later:

```
python3 rail_pendulum.py run-1
```

The replay is simulated again from what you did, so it is exactly the run you
saw, to the last digit. The terminal prints a summary: how long you pulled or
pushed the cart, the work you did, bumper hits and the energy.

A replay file is plain JSON: the settings and the state at the start, then one
line per change, such as `[2.5, "drag", 1.2]` (from t = 2.5 s the mouse pulls
the cart towards x = 1.2 m; `null` lets go), `[3.1, "push", -1]` (the arrow
keys push left; `0` stops) or `[4.0, "set", "L", 2.0]` (a slider set the rod
length). So you can also write or edit one by hand; `Take.save` in
`rail_pendulum.py` describes every entry. Files of your own runs are small,
because only the changes are stored.

How it is simulated (equations of motion, conservation laws, the bumpers and
the timestep), with a live in-browser demo, is explained in
[docs/rail_pendulum_explainer.html](docs/rail_pendulum_explainer.html); open it
in a browser.

### Programming the cart — `rail_controls.py`
Instead of moving the cart by hand, write down how it should move and watch
the result. Each "idea" in `rail_controls.py` has a control that gives the
cart's acceleration in m/s² (+ is right, − is left):

- a list of steps, e.g. `steps([(1.0, -0.1), (0.5, +0.4)])`: accelerate left
  at 0.1 m/s² for 1 s, then right at 0.4 m/s² for 0.5 s; or any formula of
  the time;
- a function `control(t, s)` of the current state `s` (cart position and
  velocity, rod angle, bob height and more), e.g. "push harder when the bob
  is low".

A motor makes the cart accelerate exactly like that, however the pendulum
swings. `None` switches the motor off, so the cart runs free; `0` means the
motor holds the cart's speed. The file explains the details and has four
examples: `sequence`, `shake` (resonance), `pump` (swing up to 90°) and
`calm` (stop the swing and park the cart). Three more swing the pendulum up
and balance it upright: `classic`, the textbook way, and `swingup` and
`balance`, which were learned (see below).

```
python3 rail_controls.py               # the idea named in RUN
python3 rail_controls.py pump          # a particular idea
python3 rail_controls.py pump --live   # run it live instead
python3 rail_controls.py pump-1        # replay a saved live run
```

The run is computed first (a fraction of a second), a summary is printed,
and a replay window opens: play/pause, speeds from 0.1× to 4×, a time slider,
and graphs of the whole run (angle, cart position, energy, the motor's
acceleration) with a cursor; click a graph to jump. "Run live" plays the same
idea in real time in the interactive window, where you can grab the bob or
push the cart and watch the control react; "Replay idea" switches back.

The live window records its runs as well, motor included: Save writes
`recordings/pump-1.json` (named after the idea) and Replay shows the run so
far. A saved run replays exactly as it happened, even after you change the
idea in `rail_controls.py`. Its file stores the motor's acceleration for every
timestep, about 34 kB per second of run.

### Teaching the cart to balance — `rl_train.py`
Instead of writing a control yourself, let the computer learn one by trial
and error (reinforcement learning). The agent looks at the cart and the rod
every 20 ms and picks the cart's acceleration, at most 10 m/s². It is paid
for keeping the rod upright, the cart near the middle, the swing calm and its
effort small, and an episode ends when the cart touches a bumper. It learns
with SAC (Soft Actor-Critic) from Stable-Baselines3, on the exact physics of
`rail_pendulum.py`, with random pushes and the settings changed by up to
±20%.

The trained agents are in `policies/` and run in plain Python, so watching
them needs nothing installed:

```
python3 rail_controls.py swingup          # swing up from hanging, then balance
python3 rail_controls.py swingup --live   # drop or throw the bob, push with ←/→
python3 rail_controls.py balance          # trained only to balance near the top
python3 rail_controls.py classic          # the textbook controller, to compare
python3 rl_evaluate.py swingup classic    # success rates over many random starts
python3 rl_evaluate.py swingup classic --show hanging pushed 32   # replay one test run
```

To train them again, make a virtual environment with the training packages
(about 1 GB, mostly PyTorch) and run the two stages:

```
python3.13 -m venv .venv
.venv/bin/pip install -r requirements-rl.txt
.venv/bin/python rl_train.py balance      # stage 1: balance, about 10-15 minutes
.venv/bin/python rl_train.py swingup      # stage 2: swing up and balance, 25-30 minutes
```

Each stage logs its progress to `runs/` and saves the trained network in
`policies/`, replacing the one there (`--out` saves it elsewhere); `--seed`
gives a different agent and `--steps` a longer or shorter training. The
agents in `policies/` came from `--seed 2` (balance) and `--seed 1`
(swingup). In the 600 test runs of `rl_evaluate.py` (hanging, anywhere and
near the top, each calm and pushed), `swingup` ends upright in 598 without
ever touching a bumper, `balance` in 572 and `classic` in 507; the table it
prints lists the failed runs, and `--show` replays one. `rl_env.py` is the
environment (what the agent sees, the reward, the starts and the pushes) and
`rl_policy.py` runs a trained network as a control. How it all works, with a live demo, is explained in
[docs/rail_rl_explainer.html](docs/rail_rl_explainer.html).

On macOS, a Python with a recent Tk (for example Homebrew's `python3.13` with
`python-tk@3.13`) avoids missed button clicks in all the windows.
