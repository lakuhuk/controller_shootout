"""Four controllers for the MuJoCo cart-pole shootout: PID, LQR, MPC, and RL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from controller_shootout.env import CartPoleEnv, EpisodeConfig, run_episode


class BaseController:
    name: str = "Base"

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, torque_limit: float) -> float:
        raise NotImplementedError


class PIDController(BaseController):
    """Cascaded PID on pole angle with outer cart-position centering."""

    name = "PID"

    def __init__(self, dt: float = 0.01) -> None:
        self.dt = dt
        self.kp_th = 42.0
        self.ki_th = 4.0
        self.kd_th = 8.5
        self.kp_x = 2.8
        self.kd_x = 3.2
        self._int_th = 0.0

    def reset(self) -> None:
        self._int_th = 0.0

    def act(self, obs: np.ndarray, torque_limit: float) -> float:
        x, th, x_dot, th_dot = obs
        self._int_th = float(np.clip(self._int_th + th * self.dt, -0.3, 0.3))
        u = (
            self.kp_th * th
            + self.ki_th * self._int_th
            + self.kd_th * th_dot
            + self.kp_x * x
            + self.kd_x * x_dot
        )
        return float(np.clip(u, -torque_limit, torque_limit))


class LQRController(BaseController):
    """Exact discrete-time LQR computed from MuJoCo's linearized dynamics."""

    name = "LQR"

    def __init__(self, env: CartPoleEnv) -> None:
        A, B = env.linearize_upright()
        Q = np.diag([2.0, 40.0, 0.5, 4.0])
        R = np.array([[0.08]])
        P = solve_discrete_are(A, B, Q, R)
        self.K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)

    def act(self, obs: np.ndarray, torque_limit: float) -> float:
        u = -float((self.K @ obs).item())
        return float(np.clip(u, -torque_limit, torque_limit))


class MPCController(BaseController):
    """Receding-horizon linear MPC with explicit box torque constraints."""

    name = "MPC"

    def __init__(self, env: CartPoleEnv, horizon: int = 18) -> None:
        self.H = horizon
        A, B = env.linearize_upright()
        Q = np.diag([2.0, 45.0, 0.5, 4.0])
        R_val = 0.06
        P = solve_discrete_are(A, B, Q, np.array([[R_val]]))

        nx = A.shape[0]
        Sx = np.zeros((horizon * nx, nx))
        Su = np.zeros((horizon * nx, horizon))

        A_pow = np.eye(nx)
        for k in range(horizon):
            A_pow = A @ A_pow
            Sx[k * nx : (k + 1) * nx, :] = A_pow
            for j in range(k + 1):
                A_kj = np.linalg.matrix_power(A, k - j)
                Su[k * nx : (k + 1) * nx, j] = (A_kj @ B).ravel()

        Q_bar = np.zeros((horizon * nx, horizon * nx))
        for k in range(horizon - 1):
            Q_bar[k * nx : (k + 1) * nx, k * nx : (k + 1) * nx] = Q
        Q_bar[(horizon - 1) * nx :, (horizon - 1) * nx :] = P

        self.Hess = Su.T @ Q_bar @ Su + R_val * np.eye(horizon)
        self.F = Su.T @ Q_bar @ Sx
        self.step_size = 1.0 / float(np.linalg.eigvalsh(self.Hess)[-1])
        self._u_prev = np.zeros(horizon, dtype=np.float64)

    def reset(self) -> None:
        self._u_prev.fill(0.0)

    def act(self, obs: np.ndarray, torque_limit: float) -> float:
        # Warm-start from shifted previous plan and run projected gradient on the QP
        u = np.empty_like(self._u_prev)
        u[:-1] = self._u_prev[1:]
        u[-1] = 0.0
        g = self.F @ obs
        for _ in range(25):
            grad = self.Hess @ u + g
            u = np.clip(u - self.step_size * grad, -torque_limit, torque_limit)
        self._u_prev = u
        return float(u[0])


class RLController(BaseController):
    """Compact nonlinear policy trained directly in MuJoCo via Augmented Random Search."""

    name = "RL"

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights.astype(np.float64, copy=True)

    @staticmethod
    def _features(obs: np.ndarray) -> np.ndarray:
        x, th, x_dot, th_dot = obs
        return np.array(
            [x, th, x_dot, th_dot, np.tanh(3.0 * th), np.tanh(x)],
            dtype=np.float64,
        )

    def act(self, obs: np.ndarray, torque_limit: float) -> float:
        raw = float(np.dot(self.weights, self._features(obs)))
        return float(torque_limit * np.tanh(raw / max(torque_limit, 1e-6)))

    @classmethod
    def train_or_load(
        cls,
        env: CartPoleEnv,
        cache_path: Path | None = None,
        iterations: int = 45,
        seed: int = 7,
    ) -> RLController:
        if cache_path is not None and cache_path.exists():
            data = np.load(cache_path)
            return cls(data["weights"])

        rng = np.random.default_rng(seed)
        w = np.array([2.0, 25.0, 2.0, 5.0, 8.0, 1.0], dtype=np.float64)
        n_dirs = 12
        top_k = 5
        sigma = 2.5
        lr = 0.6

        train_cfgs = [
            EpisodeConfig(duration_s=3.5, kick_impulse=1.2, noise_std=0.01),
            EpisodeConfig(duration_s=3.5, kick_impulse=1.8, noise_std=0.015),
        ]

        def eval_weights(candidate: np.ndarray, ep_seed: int) -> float:
            ctrl = cls(candidate)
            score = 0.0
            for idx, cfg in enumerate(train_cfgs):
                m = run_episode(env, ctrl, cfg, seed=ep_seed + idx, kick_sign=1.0 if idx % 2 == 0 else -1.0)
                score += (3.5 if m.survived else m.steps * cfg.dt)
                score -= 0.002 * m.energy
                score -= 0.8 * m.peak_angle_rad
                if m.settling_time_s is not None:
                    score -= 0.15 * m.settling_time_s
            return score / len(train_cfgs)

        best_w = w.copy()
        best_score = eval_weights(best_w, seed)

        for it in range(iterations):
            deltas = rng.normal(0.0, 1.0, size=(n_dirs, w.size))
            rewards = np.zeros((n_dirs, 2), dtype=np.float64)
            ep_seed = seed + it * 17
            for i in range(n_dirs):
                rewards[i, 0] = eval_weights(w + sigma * deltas[i], ep_seed)
                rewards[i, 1] = eval_weights(w - sigma * deltas[i], ep_seed)

            max_per_dir = np.max(rewards, axis=1)
            order = np.argsort(max_per_dir)[::-1][:top_k]
            std_r = float(np.std(rewards[order])) + 1e-6
            step = np.zeros_like(w)
            for idx in order:
                step += (rewards[idx, 0] - rewards[idx, 1]) * deltas[idx]
            w = w + (lr / (top_k * std_r)) * step

            cur_score = eval_weights(w, ep_seed)
            if cur_score > best_score:
                best_score = cur_score
                best_w = w.copy()
            sigma *= 0.97

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, weights=best_w)

        return cls(best_w)
