"""ArmBrain v0.0 (Day 1) — learn a motor's gain from logged (PWM, speed) pairs.

Model:   speed_hat = gain * pwm          (one knob: gain)
Loss:    mean squared error over the log
Learn:   gradient descent, exactly Day 1 Stage C, packaged as a reusable function.
Day 2 upgrades this to  speed_hat = gain * pwm + offset  (two knobs).
"""
from __future__ import annotations


def fit_gain(pwm: list[float], speed: list[float], lr: float | None = None, steps: int = 200) -> float:
    """Return the gain that best maps pwm → speed (least squares, by gradient descent)."""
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


if __name__ == "__main__":
    # A fake log from an AMR wheel: true gain 1.6 rpm per % duty, plus a little sensor noise.
    import random
    random.seed(1)
    pwm = [10, 20, 30, 40, 50, 60, 70, 80]
    speed = [1.6 * p + random.gauss(0, 1.0) for p in pwm]
    g = fit_gain(pwm, speed)
    print(f"learned gain = {g:.4f}  (true 1.6)")
    for p in (25, 55, 90):
        print(f"  command {p:>3}% duty → predicted wheel speed {g * p:6.1f} rpm")
