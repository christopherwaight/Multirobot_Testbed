# Accuracy batch for ten_robot_paper.tex (2026-12-29, applied 23:28)

The edits are in `apply_accuracy_batch.py`, under the same numbers. With them
applied the paper builds to 6 pages. New numbers come from `check_accuracy.py`
(fit, exact fields, and stored CSV files; no robot simulation) or from the
stored study files, as noted.

## Statements that were wrong

| # | Was | Problem | Evidence |
|---|---|---|---|
| 5 | "This holds for any flow" | It also covered "the cubic fit recovers the trench", which is not general | Proposition 1 covers only the quadratic fit |
| 10 | "The obvious ten-robot formations fail" | The triangular 4-3-2-1 lattice works | condition number 82.5 |
| 16 | "n is its normal" | Not where the curvature crosses zero, 0.26 m from the front | up to 82 deg off at 0.30 m; e.g <= 0 still holds |
| 16 | Ride speed "zero until then" | The code tests every cycle, it does not latch | `front_step` |
| 18 | An s1 run "reaches the separatrix, rides it, and holds" | Only the distance to the downstream saddle is scored | `ten_robot_runs.run` |
| 21 | "Three triangle rotations, radii of 0.10 and 0.15 m" | The 0.10 m radius was run at one rotation only | `FORMATIONS` in `ten_robot_studies.py` |
| 21 | "Crossing does not depend on" | It is a result of 240 runs, not a general fact | `study_crossing.csv` |

## Statements that hid something a reviewer would ask about

| # | Added | Evidence |
|---|---|---|
| 24 | In the moving gyre the s1 controller reached the saddle in 100, 95, 62% of trials. The paper gave only the 34, 21, 2% that also kept the separatrix. Also the gain, ride speed, and size of the tilt | `study_gyre.csv`; tilt 2.9, 5.6, 8.1 deg; 94.8 to 100% of losses within 0.1 m of the crest |
| 22 | The quadratic controllers tuned to the weak feature lose 3/21 and 2/21 runs at 2 mm/s | `study_strength.csv` |
| 9 | A flow known to be divergence free needs fewer than ten robots | 14 free coefficients; seven robots give full rank |
| 11 | Two pentagons also work, and at 36 deg are slightly better conditioned | 44 against 49; 136 when aligned |
| 19 | The s1 baseline rides at 0.091 m/s, not 0.05, and the front baseline uses a strain normal | `ten_robot_studies.py`, `quadratic_baselines.py` |

## Missing settings and definitions

A = 0.1 m^2/s (4), triangle radius and turn (11), 10 Hz control rate, 60 deg front
angle, robots not carried by the flow, field used past |y| = 1/2 (17), radius
behind the rms errors (5), what "error" means in the results table (18),
Gaussian noise on both components (19), (x_c, y_c) in the formation figure (12).

## Precision

Steady gyre in the abstract (1), fixed core (2), signed distance (3), which half
of the separatrix attracts (4), strict local minimum (6), "nearly straight" (7),
derivatives of the fitted flow (8), truncation error (13), where s1 = 0 marks
zero strain (14), a broken sentence after the eddy equation (15), closed form of
the steady offset, 0.0163 and 0.0169 m (20), dead-zone distance v_c/k (23).

## Checked and left alone

- Propositions 1 to 3 and their proofs, equations (1) to (9), and the inflection
  points r = sigma and tanh^2(d/w) = 1/3.
- Every number in the results table, the noise, strength, observer, crossing and
  moving-gyre text, recomputed from the stored files.
- `tests/test_cubic_primitives.py`: 61 passed.
- Bos 1991 does contain Proposition 3 (its Section 5, seven and three points on
  two circles). Six robots for the Hessian matches Brinon-Arranz (five on a
  circle and one at the center).
- The related-work sentences, against the PDFs on disk. Not on disk: Saffman
  1992 (standard source, but the page was not seen) and Nolan 2019 (abstract
  level only).

## Open

- Three `\todo` citations of the second-order paper.
- The closed-loop runs were not repeated.
- Page 6 has only a few lines of slack.

## Follow-up (`apply_followup_batch.py`, applied 23:30)

The 2 mm/s rows were added to the results table just before this batch went in.
The follow-up restores 6 pages (architecture figure 0.75 column width, results
figure 0.72 text width) and rewords the last part of edit 22: 18/21 and 19/21
for the weakly tuned quadratic controllers against 92/100 and 100/100 for the
cubic ones (`study_strength.csv`, `study_full_noise.csv`).

Still open: the abstract says success held up to 2 mm/s for the eddy (now
92/100), and the 0.6 s and "16 reached the saddle and later left it" figures in
the noise paragraph are not in the stored CSV.
