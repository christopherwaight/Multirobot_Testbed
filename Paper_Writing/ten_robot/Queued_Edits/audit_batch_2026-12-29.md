# Second audit of ten_robot_paper.tex (2026-12-29, applied 23:41)

Edits: `apply_audit_batch.py`. Preview: `audit_preview.pdf` (6 pages, no errors).
Checks: `audit_scripts/`, run from `VF_Robot`. They read stored CSV files, the
fit, and the exact fields. No closed-loop simulation was run.

| # | Problem in the current text | Evidence |
|---|---|---|
| 1 | The quadratic controllers "fail in all 42 runs". They hold the feature steadily, just outside the 0.05 m tolerance. Tuned to the weak feature they also settle closer than the cubic ones at full strength, which was not said. The noise comparison set 21 runs against 100 different ones | `study_strength.csv`: eddy 0.076 m in all 21, front 0.057 to 0.094 m (median 0.066). Weak tuning at full strength: 0.0047 and 0.0087 m, cubic 0.0173 and 0.0185 m. Same starts at 2 mm/s: cubic 21/21 and 21/21 (`study_noise.csv`) |
| 2 | Formation and position error are never tested, and the paper does not say so | Largest formation error in 1716 runs: 3e-10 m |
| 3 | The s1 tangent rule holds only in part of the gyre | Exact field: tan(pi abs(x)) tan(pi abs(y)) < 1, so abs(x) + abs(y) < 1/2. The fit agrees at 5000 cases except on the boundary itself. Starts reach 0.40 |
| 4 | "Farther away only its direction is used" | With the exact field the step is 0.27 m at 0.8 m from the eddy and 0.22 m at 0.8 m from the front, below rho = 0.30 |
| 5 | The 0.6 s had lost "of the last 10 s". The s1 count depends on run length | 16 of 19 failures reached the saddle, then left (`full_noise_failures.csv`) |
| 6 | "Crossing did not depend on the formation" was followed by a radius where 12 of 48 did not cross | `study_crossing.csv` |
| 7 | Proposition 4 needs "at a given position", since the path changes with strength | e changes by at most 2e-14 at 200 random positions |
| 8 | The lag U/k is for a command gain of 1 | With 0.86 it is U/(0.86 k) |
| 9 | Robots past the seventh on a ring still average noise | They add no equations |

The batch also restores the biography spacing from before the last cuts.
