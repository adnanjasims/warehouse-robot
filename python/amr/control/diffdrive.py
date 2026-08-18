"""Robot kinematic state and acceleration-limited differential-drive plant."""

from __future__ import annotations

from dataclasses import dataclass

from amr.math2d import integrate_unicycle, wrap_to_pi


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    v: float = 0.0
    omega: float = 0.0

    @property
    def pose(self) -> tuple[float, float, float]:
        return self.x, self.y, self.theta


@dataclass
class DriveConfig:
    v_max: float = 1.05
    omega_max: float = 1.7
    acc_lin: float = 1.4
    acc_ang: float = 2.8
    wheel_base_m: float = 0.58


class DiffDrive:
    """First-order rate limits, then exact unicycle integration."""

    def __init__(self, config: DriveConfig | None = None) -> None:
        self.config = config or DriveConfig()

    def apply(self, state: RobotState, v_cmd: float, omega_cmd: float, dt: float) -> RobotState:
        if dt <= 0.0:
            return state
        cfg = self.config
        v_cmd = max(0.0, min(cfg.v_max, v_cmd))
        omega_cmd = max(-cfg.omega_max, min(cfg.omega_max, omega_cmd))
        dv = cfg.acc_lin * dt
        dw = cfg.acc_ang * dt
        v = max(state.v - dv, min(state.v + dv, v_cmd))
        omega = max(state.omega - dw, min(state.omega + dw, omega_cmd))
        x, y, theta = integrate_unicycle(state.x, state.y, state.theta, v, omega, dt)
        return RobotState(x=x, y=y, theta=wrap_to_pi(theta), v=v, omega=omega)
