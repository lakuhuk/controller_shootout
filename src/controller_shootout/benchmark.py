"""Fair controller shootout benchmark: summary table + robustness heat-map."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controller_shootout.controllers import BaseController
from controller_shootout.env import CartPoleEnv, EpisodeConfig, run_episode


@dataclass(frozen=True)
class SummaryRow:
    controller: str
    survival_rate_pct: float
    mean_settling_s: float | None
    mean_energy: float
    mean_peak_deg: float


def evaluate_shootout(
    env: CartPoleEnv,
    controllers: list[BaseController],
    cfg: EpisodeConfig,
    n_trials: int = 20,
    base_seed: int = 100,
) -> list[SummaryRow]:
    """Evaluate every controller on the exact same seeds, kicks, noise, and torque limit."""
    rows: list[SummaryRow] = []
    for ctrl in controllers:
        survived_count = 0
        settling_times: list[float] = []
        energies: list[float] = []
        peaks: list[float] = []

        for trial in range(n_trials):
            kick_sign = 1.0 if trial % 2 == 0 else -1.0
            m = run_episode(env, ctrl, cfg, seed=base_seed + trial, kick_sign=kick_sign)
            if m.survived:
                survived_count += 1
                if m.settling_time_s is not None:
                    settling_times.append(m.settling_time_s)
            energies.append(m.energy)
            peaks.append(np.degrees(m.peak_angle_rad))

        rows.append(
            SummaryRow(
                controller=ctrl.name,
                survival_rate_pct=100.0 * survived_count / n_trials,
                mean_settling_s=float(np.mean(settling_times)) if settling_times else None,
                mean_energy=float(np.mean(energies)),
                mean_peak_deg=float(np.mean(peaks)),
            )
        )
    return rows


def format_markdown_table(rows: list[SummaryRow]) -> str:
    lines = [
        "| Controller | Survival Rate | Settling Time (s) | Energy (∫u² dt) | Peak Angle (°) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        settle_str = f"{r.mean_settling_s:.2f}" if r.mean_settling_s is not None else "—"
        lines.append(
            f"| {r.controller} | {r.survival_rate_pct:.1f}% | {settle_str} | "
            f"{r.mean_energy:.1f} | {r.mean_peak_deg:.1f} |"
        )
    return "\n".join(lines)


def save_summary(rows: list[SummaryRow], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "summary_table.md"
    csv_path = out_dir / "summary.csv"

    md_path.write_text(format_markdown_table(rows) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["controller", "survival_rate_pct", "mean_settling_s", "mean_energy", "mean_peak_deg"])
        for r in rows:
            writer.writerow(
                [
                    r.controller,
                    f"{r.survival_rate_pct:.2f}",
                    "" if r.mean_settling_s is None else f"{r.mean_settling_s:.4f}",
                    f"{r.mean_energy:.4f}",
                    f"{r.mean_peak_deg:.4f}",
                ]
            )
    return md_path, csv_path


def generate_robustness_heatmap(
    env: CartPoleEnv,
    controllers: list[BaseController],
    out_path: Path,
    torque_limit: float = 15.0,
    trials_per_cell: int = 5,
) -> Path:
    """Plot a 1x4 survival-rate heat-map across kick impulses and sensor noise levels."""
    kicks = [0.6, 1.0, 1.4, 1.8, 2.2, 2.6]
    noises = [0.0, 0.01, 0.02, 0.04, 0.06]

    grids: dict[str, np.ndarray] = {}
    for ctrl in controllers:
        grid = np.zeros((len(noises), len(kicks)), dtype=np.float64)
        for i, noise in enumerate(noises):
            for j, kick in enumerate(kicks):
                cfg = EpisodeConfig(
                    duration_s=5.0,
                    torque_limit=torque_limit,
                    noise_std=noise,
                    kick_impulse=kick,
                )
                survived = 0
                for t in range(trials_per_cell):
                    m = run_episode(
                        env,
                        ctrl,
                        cfg,
                        seed=500 + i * 31 + j * 7 + t,
                        kick_sign=1.0 if t % 2 == 0 else -1.0,
                    )
                    if m.survived:
                        survived += 1
                grid[i, j] = 100.0 * survived / trials_per_cell
        grids[ctrl.name] = grid

    fig, axes = plt.subplots(1, len(controllers), figsize=(14, 3.6), sharey=True, constrained_layout=True)
    im = None
    for ax, ctrl in zip(axes, controllers):
        im = ax.imshow(grids[ctrl.name], origin="lower", vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
        ax.set_title(ctrl.name, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(kicks)), [f"{k:.1f}" for k in kicks])
        ax.set_xlabel("Kick impulse (rad/s)")
        for i in range(len(noises)):
            for j in range(len(kicks)):
                val = grids[ctrl.name][i, j]
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8, color="black")

    axes[0].set_yticks(range(len(noises)), [f"{n:.2f}" for n in noises])
    axes[0].set_ylabel("Sensor noise σ")

    cbar = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cbar.set_label("Survival rate (%)")
    fig.suptitle(f"Controller Robustness Heat-Map (torque limit = ±{torque_limit:.0f} N)", fontsize=12)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
