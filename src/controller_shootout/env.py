"""MuJoCo cart-pole environment with shared kicks, sensor noise, and torque limits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "cartpole.xml"


@dataclass(frozen=True)
class EpisodeConfig:
    """Shared disturbance and constraint settings for a fair rollout."""

    duration_s: float = 6.0
    dt: float = 0.01
    torque_limit: float = 15.0
    noise_std: float = 0.01
    kick_time_s: float = 1.5
    kick_impulse: float = 1.2  # angular velocity impulse (rad/s) on pole hinge
    max_angle_rad: float = 0.45  # ~25.8 deg failure threshold
    max_pos_m: float = 2.0
    settle_angle_rad: float = 0.03  # ~1.7 deg settled band
    settle_hold_s: float = 0.4


@dataclass(frozen=True)
class RolloutMetrics:
    survived: bool
    settling_time_s: float | None
    energy: float
    peak_angle_rad: float
    steps: int


class CartPoleEnv:
    """Thin MuJoCo wrapper for cart-pole stabilization."""

    def __init__(self, xml_path: Path = MODEL_PATH) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)

    def reset(
        self,
        init_pos: float = 0.0,
        init_angle: float = 0.05,
        init_vel: float = 0.0,
        init_ang_vel: float = 0.0,
    ) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = init_pos
        self.data.qpos[1] = init_angle
        self.data.qvel[0] = init_vel
        self.data.qvel[1] = init_ang_vel
        mujoco.mj_forward(self.model, self.data)
        return self.true_state()

    def true_state(self) -> np.ndarray:
        """Return [x, theta, x_dot, theta_dot]."""
        return np.array(
            [
                self.data.qpos[0],
                self.data.qpos[1],
                self.data.qvel[0],
                self.data.qvel[1],
            ],
            dtype=np.float64,
        )

    def observe(self, rng: np.random.Generator, noise_std: float) -> np.ndarray:
        state = self.true_state()
        if noise_std <= 0.0:
            return state
        scale = np.array([noise_std, noise_std, 2.0 * noise_std, 2.0 * noise_std])
        return state + rng.normal(0.0, scale)

    def apply_kick(self, impulse: float) -> None:
        self.data.qvel[1] += impulse
        mujoco.mj_forward(self.model, self.data)

    def step(self, force: float, torque_limit: float) -> tuple[np.ndarray, float]:
        u = float(np.clip(force, -torque_limit, torque_limit))
        self.data.ctrl[0] = u
        mujoco.mj_step(self.model, self.data)
        return self.true_state(), u

    def linearize_upright(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact discrete-time (A, B) at upright equilibrium via MuJoCo FD."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[0] = 0.0
        mujoco.mj_forward(self.model, self.data)
        nx = 2 * self.model.nv
        nu = self.model.nu
        A = np.zeros((nx, nx), dtype=np.float64)
        B = np.zeros((nx, nu), dtype=np.float64)
        mujoco.mjd_transitionFD(self.model, self.data, 1e-6, True, A, B, None, None)
        return A, B


def run_episode(
    env: CartPoleEnv,
    controller,
    cfg: EpisodeConfig,
    seed: int,
    kick_sign: float = 1.0,
) -> RolloutMetrics:
    """Run one deterministic episode with shared kick, noise, and torque limit."""
    rng = np.random.default_rng(seed)
    init_angle = float(rng.uniform(-0.04, 0.04))
    env.reset(init_angle=init_angle)
    controller.reset()

    n_steps = int(round(cfg.duration_s / cfg.dt))
    kick_step = int(round(cfg.kick_time_s / cfg.dt))
    hold_steps = int(round(cfg.settle_hold_s / cfg.dt))

    energy = 0.0
    peak_angle = abs(init_angle)
    survived = True
    settled_run = 0
    settling_time_s: float | None = None

    for step_idx in range(n_steps):
        if step_idx == kick_step and cfg.kick_impulse != 0.0:
            env.apply_kick(kick_sign * cfg.kick_impulse)
            settled_run = 0
            settling_time_s = None

        obs = env.observe(rng, cfg.noise_std)
        u_cmd = controller.act(obs, cfg.torque_limit)
        state, u_applied = env.step(u_cmd, cfg.torque_limit)

        energy += (u_applied * u_applied) * cfg.dt
        angle = abs(state[1])
        peak_angle = max(peak_angle, angle)

        if angle > cfg.max_angle_rad or abs(state[0]) > cfg.max_pos_m:
            survived = False
            return RolloutMetrics(
                survived=False,
                settling_time_s=None,
                energy=energy,
                peak_angle_rad=peak_angle,
                steps=step_idx + 1,
            )

        if step_idx >= kick_step and settling_time_s is None:
            if angle <= cfg.settle_angle_rad:
                settled_run += 1
                if settled_run >= hold_steps:
                    settling_time_s = (step_idx - kick_step - hold_steps + 1) * cfg.dt
            else:
                settled_run = 0

    return RolloutMetrics(
        survived=survived,
        settling_time_s=settling_time_s,
        energy=energy,
        peak_angle_rad=peak_angle,
        steps=n_steps,
    )
