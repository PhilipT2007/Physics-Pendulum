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
