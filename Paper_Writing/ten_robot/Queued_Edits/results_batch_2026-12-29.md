# Evidence for the queued results (2026-12-29, applied 2026-12-29)

The text itself is in `apply_results_batch.py`. With it applied the paper runs
to about 5.4 pages.

Code: `VF_Robot/experiments/ten_robot_runs.py` (seed 20261229) and
`ten_robot_studies.py`. Data: `VF_Robot/experiments/outputs/ten_robot/`.

## Main runs, noise-free (`summary.csv`)

| Controller | Success | Settling time, median (max) | RMS error last 10 s, median (max) |
|---|---|---|---|
| s1 | 70/70 | 9.2 s (17.7 s) | 0.010 m (0.024 m) |
| Eddy | 100/100 | 3.1 s (4.6 s) | 0.017 m (0.017 m) |
| Front | 100/100 | 2.4 s (4.8 s) | 0.018 m (0.020 m) |

Sideways motion at the pass, S1 to S3: median 0.083 m before the coasting rule,
0.007 m after. Largest over S1 to S4 after: 0.018 m.

## Noise, successes out of 21 (`study_noise.csv`)

| Noise (mm/s) | s1 cubic | s1 quad. | Eddy cubic | Eddy quad. | Front cubic | Front quad. |
|---|---|---|---|---|---|---|
| 0 | 21 | 21 | 21 | 21 | 21 | 21 |
| 0.5 | 19 | 21 | 21 | 21 | 21 | 21 |
| 1 | 19 | 21 | 21 | 21 | 21 | 21 |
| 2 | 16 | 17 | 21 | 21 | 21 | 21 |
| 5 | 5 | 9 | 1 | 10 | 19 | 17 |
| 10 | 1 | 4 | 0 | 1 | 14 | 5 |

The s1 baseline is the six-robot tracker at radius 0.15 m with its published
gains, so it also differs in ride speed.

## Weaker features, noise-free, successes out of 21 (`study_strength.csv`)

| Strength | Cubic eddy / front | Quad. tuned at full strength | Quad. tuned at quarter strength |
|---|---|---|---|
| 1 | 21 / 21 | 21 / 21 | 21 / 21 |
| 1/2 | 21 / 21 | 21 / 18 | 21 / 21 |
| 1/4 | 21 / 21 | 0 / 0 | 21 / 21 |

At 2 mm/s and full strength, the quarter-strength tuning gives 18 / 19.

## Observer (`study_observer.csv`), seven starts, six rates, against a fixed observer

| Robot | Largest distance off the path, median (max) | Distance between ends, max |
|---|---|---|
| Ideal | 0.008 m (0.021 m) | 0.001 m |
| Hardware model | 0.024 m (0.027 m) | 0.026 m |

## Crossing the pass (`study_crossing.csv`), rigid formations, no noise

240 of 240 runs crossed at radii of 0.10 and 0.15 m. At 0.20 m, 36 of 48 did;
the other 12 are all of the S3 runs, which held the upstream saddle.

## Open

- The coasting distance rho/3 is the only value tried.
- S3 is exactly one formation radius from the upstream saddle, so it is marginal.
- Formation table: triangle radius 0.5 rho, rotation 8.57 deg, smallest spacing
  0.51 rho, condition number 49.1. Two rotated pentagons: 44.3 and 0.61 rho.

## Time-periodic gyre (`study_gyre.csv`, `experiments/ten_robot_gyre.py`), applied to Limitations

Share of 300 trials (S1 to S3, noise-free, radius 0.075 m) that reached the
downstream saddle and never lost the straddle.

| Controller | eps 0.05 | eps 0.10 | eps 0.15 |
|---|---|---|---|
| Quadratic s1 | 11.7 | 10.0 | 6.0 |
| Cubic s1 | 34.3 | 21.3 | 2.3 |
| Cubic s1, no coasting | 17.0 | 19.0 | 3.7 |
| Quadratic D | 100.0 | 94.7 | 75.7 |

The cubic here uses the quadratic trackers' gain, limit and ride speed.
