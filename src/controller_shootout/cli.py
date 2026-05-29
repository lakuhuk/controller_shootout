"""CLI entry point for the MuJoCo controller shootout."""

from __future__ import annotations

import argparse
from pathlib import Path

from controller_shootout.benchmark import (
    evaluate_shootout,
    format_markdown_table,
    generate_robustness_heatmap,
    save_summary,
)
from controller_shootout.controllers import LQRController, MPCController, PIDController, RLController
from controller_shootout.env import CartPoleEnv, EpisodeConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo cart-pole shootout: PID vs LQR vs MPC vs RL")
    parser.add_argument("--trials", type=int, default=20, help="Trials per controller for summary table")
    parser.add_argument("--heatmap-trials", type=int, default=5, help="Trials per cell in robustness heat-map")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--retrain-rl", action="store_true", help="Retrain RL policy even if cached")
    args = parser.parse_args()

    env = CartPoleEnv()
    rl_cache = args.out_dir / "rl_policy.npz"
    if args.retrain_rl and rl_cache.exists():
        rl_cache.unlink()

    controllers = [
        PIDController(dt=env.dt),
        LQRController(env),
        MPCController(env),
        RLController.train_or_load(env, cache_path=rl_cache),
    ]

    cfg = EpisodeConfig(
        duration_s=6.0,
        torque_limit=15.0,
        noise_std=0.015,
        kick_impulse=1.6,
    )
    rows = evaluate_shootout(env, controllers, cfg, n_trials=args.trials)
    md_path, csv_path = save_summary(rows, args.out_dir)
    heatmap_path = generate_robustness_heatmap(
        env,
        controllers,
        out_path=args.out_dir / "robustness_heatmap.png",
        torque_limit=cfg.torque_limit,
        trials_per_cell=args.heatmap_trials,
    )

    print("\nController Shootout Results (MuJoCo Cart-Pole)")
    print(f"Kick: ±{cfg.kick_impulse} rad/s | Noise σ: {cfg.noise_std} | Torque limit: ±{cfg.torque_limit} N\n")
    print(format_markdown_table(rows))
    print(f"\nSaved: {md_path}, {csv_path}, {heatmap_path}")


if __name__ == "__main__":
    main()
