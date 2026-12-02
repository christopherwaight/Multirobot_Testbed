# Archive: simulation outputs from the as-built robot step (2026-11-16 to 2026-11-22)

Made 2026-11-23, before rerunning the critical points paper's simulations.

These outputs came from the alpha update `v' = alpha v + (1 - alpha) g u_L` with `alpha = exp(-0.1/0.02)` and `p' = p + dt v'`. At dt 0.1 it responds after 0.056 s, where the fitted continuous model (paper Eq. 12, L 0.055 s, tau 0.02 s) responds after 0.075 s. The rerun steps Eq. 12 exactly (`Omnibot` `time_constant`, `vecsim` `tau`, `rigidsim`).

- `simulation/`, `limit_cycle/`: copies of `analysis/simulation/` and `analysis/limit_cycle/` (outputs and scripts as they were)
- `paper/`: `extra_numbers.json`, `markers.csv`, `numbers_map.csv` as they were
- v4 sweep: moved to `data_simulation_campaign/hyperparameter_v4_asbuilt_2026-11-16/` (1.9 GB, not copied); campaign logs to `data_simulation_campaign/logs_asbuilt_2026-11-16/`

The before/after comparison is in `analysis/RERUN_EXACT_REPORT.md`.
