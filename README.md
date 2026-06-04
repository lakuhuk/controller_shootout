# Controller Shootout: PID vs LQR vs MPC vs RL (MuJoCo)

A fair, side-by-side comparison of four control paradigms on a **MuJoCo cart-pole** under identical disturbance kicks, sensor noise, and actuator torque limits.

## Controllers
- **PID** (`PIDController`) — Cascaded pole-angle PID with outer cart-position centering.
- **LQR** (`LQRController`) — Discrete-time optimal state feedback solved via `scipy.linalg.solve_discrete_are` on MuJoCo's linearized dynamics (`mjd_transitionFD`).
- **MPC** (`MPCController`) — Receding-horizon linear MPC (`H = 18`) solved with warm-started projected gradient under explicit torque box constraints `[-u_max, u_max]`.
- **RL** (`RLController`) — Compact nonlinear policy trained directly in MuJoCo via Augmented Random Search (ARS) under kicks, noise, and torque limits.

## Measured Results
*20 trials per controller · Kick: ±1.6 rad/s at t = 1.5 s · Sensor noise σ = 0.015 · Torque limit: ±15.0 N*

| Controller | Survival Rate | Settling Time (s) | Energy (∫u² dt) | Peak Angle (°) |
|---|---:|---:|---:|---:|
| PID | 100.0% | 1.75 | 15.2 | 6.9 |
| LQR | 100.0% | 1.43 | 22.7 | 7.7 |
| MPC | 100.0% | 1.41 | 23.6 | 7.6 |
| RL | 100.0% | 1.19 | 20.2 | 2.6 |

## Robustness Heat-Map
Survival rate (%) swept across kick impulses (`0.6` to `2.6 rad/s`) and sensor noise (`σ = 0.00` to `0.06`) at `±15 N` torque limit:

![Controller Robustness Heat-Map](results/robustness_heatmap.png)

## Quick Start
```sh
uv sync --extra dev
uv run pytest -q
uv run shootout
```

Outputs are written to `results/summary_table.md`, `results/summary.csv`, `results/robustness_heatmap.png`, and `results/rl_policy.npz`.
