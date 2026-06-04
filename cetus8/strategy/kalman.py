from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class KalmanSpread:
    beta: float
    alpha: float
    residual_variance: float
    delta: float = 0.001
    p0_diagonal: float = 1.0
    z_window: int = 720
    z_cap_abs: float = 6.0
    p: np.ndarray = field(init=False)
    q: np.ndarray = field(init=False)
    residuals: deque[float] = field(default_factory=deque, init=False)

    def __post_init__(self) -> None:
        self.p = np.eye(2) * self.p0_diagonal
        self.q = (self.delta / (1.0 - self.delta)) * np.eye(2)

    def update(self, y: float, x: float) -> dict[str, float | None]:
        theta = np.array([self.beta, self.alpha], dtype=float)
        f = np.array([x, 1.0], dtype=float)
        r = max(float(self.residual_variance), 1e-12)
        theta_pred = theta
        p_pred = self.p + self.q
        obs_pred = float(f @ theta_pred)
        error = y - obs_pred
        s = float(f @ p_pred @ f.T + r)
        k = (p_pred @ f.T) / s
        theta_new = theta_pred + k * error
        self.p = p_pred - np.outer(k, f) @ p_pred
        self.beta = float(theta_new[0])
        self.alpha = float(theta_new[1])
        spread = y - self.alpha - self.beta * x
        self.residuals.append(float(spread))
        if len(self.residuals) > self.z_window:
            self.residuals.popleft()
        if len(self.residuals) < self.z_window:
            return {"spread": spread, "z_uncapped": None, "z_signal": None, "beta": self.beta, "alpha": self.alpha}
        arr = np.array(self.residuals, dtype=float)
        mu = float(arr.mean())
        sigma = float(arr.std(ddof=1))
        if sigma <= 0.0 or not np.isfinite(sigma):
            z = None
        else:
            z = (spread - mu) / sigma
        return {
            "spread": spread,
            "z_uncapped": None if z is None else float(z),
            "z_signal": None if z is None else float(np.clip(z, -self.z_cap_abs, self.z_cap_abs)),
            "beta": self.beta,
            "alpha": self.alpha,
        }
