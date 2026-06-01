"""Fast verification tests for the MuJoCo controller shootout."""

from __future__ import annotations

from pathlib import Path

from controller_shootout.benchmark import evaluate_shootout, generate_robustness_heatmap
from controller_shootout.controllers import LQRController, MPCController, PIDController, RLController
from controller_shootout.env import CartPoleEnv, EpisodeConfig, run_episode


def test_all_controllers_survive_nominal_kick() -> None:
    env = CartPoleEnv()
    controllers = [
        PIDController(dt=env.dt),
        LQRController(env),
        MPCController(env),
        RLController.train_or_load(env, iterations=12),
    ]
    cfg = EpisodeConfig(duration_s=4.0, kick_impulse=1.0, noise_std=0.005, torque_limit=15.0)
    for ctrl in controllers:
        metrics = run_episode(env, ctrl, cfg, seed=42)
        assert metrics.survived, f"{ctrl.name} failed nominal kick"
        assert metrics.energy > 0.0


def test_benchmark_table_and_heatmap(tmp_path: Path) -> None:
    env = CartPoleEnv()
    controllers = [PIDController(dt=env.dt), LQRController(env)]
    cfg = EpisodeConfig(duration_s=3.0, kick_impulse=1.0, noise_std=0.01, torque_limit=15.0)

    rows = evaluate_shootout(env, controllers, cfg, n_trials=2)
    assert len(rows) == 2
    assert all(0.0 <= r.survival_rate_pct <= 100.0 for r in rows)

    heatmap = generate_robustness_heatmap(env, controllers, tmp_path / "heatmap.png", trials_per_cell=1)
    assert heatmap.exists() and heatmap.stat().st_size > 1000
