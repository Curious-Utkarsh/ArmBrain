"""ArmBrain calib (v0.0 Day 1 → v0.1 Day 2) — learn a motor's response from logged (PWM, speed) pairs.

Day 1 model:  speed_hat = gain * pwm                    (one knob, line through 0)
Day 2 model:  speed_hat = gain * pwm + offset           (two knobs: gain AND dead-band)
              dead-band = -offset / gain  (the duty below which the motor doesn't move)
Learn:        gradient descent on mean squared error, with feature scaling (Day 2 stage D)
              so one learning rate suits both knobs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def fit_gain(pwm: list[float], speed: list[float], lr: float | None = None, steps: int = 200) -> float:
    """Day 1: return the gain that best maps pwm → speed (least squares, by gradient descent)."""
    n = len(pwm)
    if lr is None:
        # Day 1: steps explode when lr > 2 / (2·Σx²/N). Use a safe fraction of that limit.
        curvature = 2 * sum(x * x for x in pwm) / n
        lr = 0.5 / curvature
    gain = 0.0
    for _ in range(steps):
        grad = sum(2 * (gain * x - y) * x for x, y in zip(pwm, speed)) / n
        gain -= lr * grad
    return gain


@dataclass
class MotorFit:
    gain: float      # rpm per % duty
    offset: float    # rpm at 0 % duty (negative for a motor with a dead-band)
    steps: int       # gradient-descent steps used

    @property
    def deadband(self) -> float:
        """Duty (%) where the fitted line crosses speed 0."""
        return -self.offset / self.gain

    def predict(self, pwm: float) -> float:
        """Speed for a duty command; 0 inside the dead-band (the motor just hums)."""
        return max(0.0, self.gain * pwm + self.offset)


def fit_gain_offset(pwm: list[float], speed: list[float], lr: float = 0.25,
                    max_steps: int = 2000, tol: float = 1e-10) -> MotorFit:
    """Day 2: fit speed = gain·pwm + offset by gradient descent on SCALED inputs.

    1. scale:   u = (pwm − mean) / std        → the loss bowl becomes round
    2. descend: on (a, c) in  speed_hat = a·u + c    (gradient = partial derivatives)
    3. unscale: gain = a / std,  offset = c − a·mean/std
    """
    n = len(pwm)
    mean = sum(pwm) / n
    std = math.sqrt(sum((p - mean) ** 2 for p in pwm) / n) or 1.0
    us = [(p - mean) / std for p in pwm]
    a = c = 0.0
    prev = float("inf")
    for step in range(1, max_steps + 1):
        da = dc = 0.0
        for u, y in zip(us, speed):
            e = a * u + c - y          # forward: error of this example
            da += 2 * e * u            # chain rule: ∂(e²)/∂a = 2e·u
            dc += 2 * e                #             ∂(e²)/∂c = 2e·1
        a -= lr * da / n
        c -= lr * dc / n
        L = sum((a * u + c - y) ** 2 for u, y in zip(us, speed)) / n
        if prev - L < tol:             # stopped improving → done
            break
        prev = L
    return MotorFit(gain=a / std, offset=c - a * mean / std, steps=step)


if __name__ == "__main__":
    import random
    random.seed(2)
    # A fake log: true gain 1.6 rpm per % duty, dead-band 12 %, a little sensor noise.
    pwm = [20, 30, 40, 50, 60, 70, 80, 90, 100]
    speed = [1.6 * (p - 12) + random.gauss(0, 1.0) for p in pwm]
    print(f"Day 1  gain only     : gain = {fit_gain(pwm, speed):.4f}")
    fit = fit_gain_offset(pwm, speed)
    print(f"Day 2  gain + offset : gain = {fit.gain:.4f}, offset = {fit.offset:.3f}, "
          f"dead-band = {fit.deadband:.1f} %  ({fit.steps} steps)   true: 1.6, 12 %")
    for p in (10, 25, 55, 90):
        print(f"  command {p:>3}% duty → predicted wheel speed {fit.predict(p):6.1f} rpm")
