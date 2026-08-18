"""Small SE(2) helpers shared by EKF, A* smoothing, and the visualizer."""

from __future__ import annotations

import math

import numpy as np

PI = math.pi
TWO_PI = 2.0 * math.pi


def wrap_to_pi(angle: float) -> float:
    angle = math.remainder(angle, TWO_PI)
    if angle <= -PI:
        return PI
    return float(angle)


def angle_delta(a: float, b: float) -> float:
    return wrap_to_pi(b - a)


def integrate_unicycle(x: float, y: float, theta: float, v: float, omega: float, dt: float) -> tuple[float, float, float]:
    if dt < 0.0 or not math.isfinite(dt):
        raise ValueError("dt must be finite and >= 0")
    theta = wrap_to_pi(theta)
    if abs(omega) < 1e-9:
        return x + v * math.cos(theta) * dt, y + v * math.sin(theta) * dt, theta
    new_theta = wrap_to_pi(theta + omega * dt)
    r = v / omega
    return (
        x + r * (math.sin(new_theta) - math.sin(theta)),
        y - r * (math.cos(new_theta) - math.cos(theta)),
        new_theta,
    )


def gaussian(rng: np.random.Generator, std: float) -> float:
    return float(rng.normal(0.0, max(std, 0.0)))
