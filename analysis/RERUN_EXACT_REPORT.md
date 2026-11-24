# Critical points paper: rerun on the exact robot step (2026-11-23)

Nothing in the paper or the letter has been edited. The proposed edits are queued in `analysis/paper/queued_exact_model_batch.md` and wait for "apply".

## 1. What was wrong and what changed

Eq. 12 of the paper, tau dv/dt = -v + g u(t - L) with g 0.86, L 0.055 s and tau 0.02 s, is the fitted robot. The fit (`robot_fit_2026-11-16/physics_fit.py`, 718 healthy robot-runs) gives 0.0285 m/s, and any split of L + tau = 0.075 s fits about as well.

Eq. 13, the 10 Hz update in every simulator, did not follow from Eq. 12. It blended the delay over the step and then applied the lag as alpha = e^(-dt/tau) = 0.007. At dt 0.1 that turns the 20 ms lag into 0.7 ms, so the simulated robot followed a step command after 0.056 s instead of 0.075 s.

The new update is the exact solution of Eq. 12 for a command held over the step. With a = e^(-dt/tau) and b = e^(-(dt - L)/tau):

```
Robot step j (dt = 0.1 s, L < dt)
  Input: command u[j]; stored v[j] and u[j-1]
  if |u[j]| < v_c: u[j] <- 0                      # dead zone, before the delay
  u[j] <- u[j] min(1, v_max / (g |u[j]|))         # speed cap on g u, before the lag
  p <- p + tau(1 - a) v + g [ (dt - L - tau(1 - b)) u[j] + (L - tau(b - a)) u[j-1] ]
  v <- a v + g [ (1 - b) u[j] + (b - a) u[j-1] ]
```

It is implemented in `Omnibot` (`time_constant`), `vecsim` (`tau`, with `exact_coeffs` and `shape_commands`) and `rigidsim`. `OmniCluster` and `QuadCluster` use it by default. A caller that sets alpha without tau keeps the old update: the ideal-robot cells and the v1 to v3 studies.

Checks:

| Check | Result |
|---|---|
| `tests/test_omnibot_stiction.py` (36 tests; new: cluster robot against a fine integration of Eq. 12 at dt 0.1, 0.05, 0.02; step lag) | all pass; position matches to 1e-9 m; step lag 0.0750 s |
| `validate_rigidsim.py`: rigidsim against vecsim (3R) and QuadCluster/Omnibot (4R) | differences of 1e-16 to 1e-8 m, and 1e-13 m |
| Old update, called with an explicit alpha, against the committed vecsim | bit-identical (difference 0.0) on vortex, saddle and gyre |
| Free-run fit to the 718 hardware robot-runs (`robot_fit_2026-11-16/exact_score.py`) | as built 0.0307 m/s; exact Eq. 12 **0.0290 m/s**; 75 ms with no lag 0.0288 m/s (reproduces the original) |

The paper's "RMS error of 0.029 m/s" was computed for the 75 ms no-lag model, not for the model the simulations ran. For the exact model it is 0.0290 m/s, so the printed value stands and only its source changes. The as-built update scores 0.0307 m/s.

## 2. What was rerun

Everything in the paper that comes from simulation. Old outputs are in `analysis/_archive_asbuilt_2026-11-16/` and `data_simulation_campaign/hyperparameter_v4_asbuilt_2026-11-16/`, and all logs are in `data_simulation_campaign/logs/`.

- `paired_runs.py`, `theory_check.py`, `limit_cycle.py`, `figure_limit_cycle.py`, `figure_paired.py`
- `run_campaign.sh`: the v4 sweep (8635 cells) and the revision_metrics lane (run_all, baselines, baselines_v2s, nonlinear, triangle_rescore, gyre_diamond_split, fig_sim_convergence, fig_nonlinear, fig_v2s_effort, tables, figures, summary, table_merged)
- `baselines_v2s.py --table` (not in the campaign), `extra_numbers.py`, `v4_numbers.py`
- Comparison scripts: `analysis/rerun_compare.py` (every summary number and table line) and `analysis/rerun_markers.py` (each text number of the paper, from its stated definition; the old value reproduces the printed one). Their outputs are `rerun_compare_out.txt` and `rerun_markers_out.txt`.

Hardware scoring was not rerun, since it does not use the robot model.

## 3. Results

The changes are small and point the expected way. The simulated robot now answers 19 ms later, so:
- orbits settle a few millimeters wider;
- the attraction loop coasts slightly further past the dead zone;
- the closed form matches simulation more closely;
- the simulation sits closer to the hardware.

One stated claim needs new wording (3.4).

### 3.1 Stability (Sec. III-D)

| Quantity | Printed | New |
|---|---|---|
| Bound from the Jury test | 1/(gL) = 21.1 /s (lag neglected) | 1/(g(L + tau)) = **15.5 /s** (lag treated as added delay, f = (L + tau)/dt = 0.75) |
| Exact sampled loop of the new Eq. 13 (eigenvalues, `theory_check.py`) | | **16.1 /s** |
| Simulation, `theory_check.py` | | stable at 15.0, 15.5, 16.0 /s; unstable from 16.5 /s |
| Poles at k = 1 /s | 0.91, 0.05 | two-state Jury model 0.91, 0.07; exact loop 0.907, 0.092, 0.016 |

The gain used everywhere, k = 1 /s, is far inside either bound.

### 3.2 Text numbers (`rerun_markers_out.txt`)

| Paper | Quantity | Printed | New | Change in text |
|---|---|---|---|---|
| IV-A | analytical success, every field and threshold | 100% | 100% | none |
| IV-A | covariance prediction of mean error (ideal robot, v4 E6) | within 5% | 4.85% (unchanged; the ideal robot keeps the old update) | none |
| IV-A | white noise up to 0.03 m/s on reconstructed fields (ideal robot) | 3.0 mm | 3.0 mm | none |
| IV-A | nonlinear estimate offset, successful trials | 2.6 to 4.9 mm | 2.59 to 4.95 mm | **2.6 to 5.0** |
| IV-A | sign of det J-hat at start predicts the type reached | all 2000 | **1998 of 2000** | **wording** |
| IV-B | linear fields, within-run sd | below 0.001 m | 9.8e-5 m | none |
| IV-B | reconstructed fields bias from 0.20 m | 0.019 to 0.050 m | 0.019 to 0.051 m | **0.051** |
| IV-B | practical range, analytical and reconstructed | 0.10 m | 0.10 m | none |
| IV-B | gyre bias at r_d 0.3 | 0.064 m | 0.063 m | **0.063** |
| IV-B | rotational saddle shift over chi | 0.17 m | 0.173 m | none |
| IV-B | irrotational saddle cancellation | 0.01 m | 0.012 m | none |
| IV-C | classification: nodes, spirals, saddles, vortex, gyre | 94, 95, 100, 86, 83% | same | none |
| IV-C | reconstructed vortex, noise-free and noisy | 73, 52% | 73.1, 51.6% | none |
| III-C | robot model RMS error | 0.029 m/s | 0.0290 m/s (exact model) | source only |
| VI-A | closed form against simulation at the paper settings | within 3 mm | max 1.8 mm (r_d 0.01 to 0.50) | **2 mm** |
| VI-A | closed form, median across sweeps (v4 E2) | 1.2 mm | **0.21 mm** (1594 cells; within 1 mm 46% -> 60%, within 5 mm 96% -> 94%; max 12.9 -> 24.1 mm at k_t 0.5 with the speed cap active, where the small-angle step of the closed form fails) | **0.2** |
| VI-A | paired saddle attraction error, sim against hardware | 0.026 vs 0.023 m | 0.026 vs 0.023 m | none |
| VI-A | hardware vortex farther than paired sims | 0.4 to 1.5 cm | 0.43 to 1.56 cm | **0.4 to 1.6** |
| VI-A | orbit r_d 0.01, hardware minus paired recon sim | 14 to 19 mm | **10.7 to 14.6 mm** | **11 to 15** |
| VI-A | recon sim share of hardware within-run spread, r_d >= 0.3 | 27 to 63% | 27.6 to 63.7% | **28 to 64** |
| VI-A | analytical sim spread | at most 1 mm | 0.92 mm | none |
| VI-B | simulated limit cycle at r_d 0.10: mean radius, radial variation | 0.111, 0.029 m | 0.114, 0.031 m | **0.114, 0.031** |
| VI-C | V2S effort over Jacobian effort | 1.6 times | 1.56 | none |
| VI-C | V2S with oracle against Jacobian, orbit RMSE | within 0.004 m | 0.0035 m | **0.003** |
| VI-C | anisotropic node success; oracle orbits lost at 0.1 (node), 0.3 and 0.5 (gyre) | 6, 88, 92, 100% | 6, 88, 92, 100% | none |

The hardware numbers do not change, including every abstract and conclusion number except the det-sign sentence in the conclusion.

### 3.3 Tables

**Table II** (`tab:simulation_results`; the paper's condensed form of `table_sim_merged.tex`). These rows change:

| Row | Anal. | Recon. vort. | Recon. sadd. | Gyre | Irrot. | Rot. |
|---|---|---|---|---|---|---|
| Bias (m) | 0.0011 (0.0012) | 0.0031 | 0.0091 | 0.0018 (0.0017) | 0.0011 | 0.0012 |
| sigma (m) | 0.0221 (0.0226) | 0.0207 (0.0212) | 0.0238 (0.0242) | 0.0235 (0.0240) | 0.0219 (0.0224) | 0.0230 (0.0235) |
| e_f +- s_e (mm) | 22.1+-0.9 (22.6) | 19.7+-7.3 (20.1) | 24.4+-7.4 (24.7+-7.5) | 23.3+-3.3 (23.8+-3.4) | 21.7+-3.5 (22.1) | 22.9+-2.1 (23.4+-2.2) |
| Loc. error (m) | same | same | same | same | 0.0050 (0.0049) | same |
| E_u (m^2/s) | 0.069 (0.068) | 0.066 (0.065) | 0.067 (0.066) | 0.043 (0.042) | 0.071 (0.070) | 0.056 (0.055) |
| <= 3/4/5 cm (%) | 100 | 94/100/100 (91) | 69/100/100 (68) | 100 (99/100/100) | 100 | 100 |
| Orbit bias at r_d 0.01 | +0.046 (+0.042) | +0.043 (+0.039) | +0.038 (+0.034) | +0.048 (+0.044) | +0.046 (+0.042) | +0.047 (+0.043) |
| 0.10 | +0.020 (+0.018) | +0.009 (+0.006) | +0.003 (0.000) | +0.020 (+0.018) | +0.020 (+0.018) | +0.020 (+0.018) |
| 0.20 | +0.011 (+0.010) | +0.040 (+0.038) | +0.047 (+0.045) | -0.012 (-0.013) | +0.013 (+0.011) | -0.004 (-0.005) |
| 0.30 | +0.008 (+0.007) | +0.049 (+0.048) | +0.051 (+0.050) | -0.063 (-0.064) | +0.023 (+0.021) | -0.043 (-0.044) |
| 0.40 | +0.006 (+0.005) | +0.046 | +0.043 | -- | -- | -0.097 |
| 0.50 | +0.005 (+0.004) | +0.027 | +0.019 | -- | -- | -- |

Old values are in parentheses; unchanged cells are left out. Success, T_conv and classification do not change. Because the recon vortex bias at 0.10 m rises from +0.006 to +0.009 m and the recon saddle from 0.000 to +0.003 m, the sentence "nearly cancel it at 0.10 m" still holds.

**V2S table** (`tab:baselines`, `table_v2s.tex`): the Jacobian rows read 0.022 m, E_u 0.068, orbit RMSE 0.020/0.008/0.005; V2S orbit RMSE rises (0.279/0.180/0.129 on the linear fields); success counts do not change. The full new table is in the queued batch.

### 3.4 The one claim that changes

Sec. IV-A says "The initial sign of det J-hat determined the critical point type reached in all 2000 gyre and rotational-saddle trials", and the conclusion repeats it. With the robot answering 19 ms later, 2 of the 1000 gyre trials cross: trials 227 and 241. Both started with the formation straddling the det J = 0 diamond (centroid |x| + |y| = 0.573 and 0.501 m against the diamond at 0.5 m). In trial 227 the first fit's sign said center and the cluster reached a saddle; in trial 241 it said saddle and the cluster reached the center. The rotational saddle is unaffected (1000 of 1000).

This also bears on the thesis reviewer's point that the det J = 0 contour is a proven barrier only for the continuous Newton flow, not for the sampled controller. The queued wording says 1998 of 2000 and names the straddling starts.

### 3.5 Figures

`fig_limit_cycle_2026.pdf` (from `analysis/limit_cycle/figures/fig_limit_cycle_column.pdf`) and `fig_nonlinear_triangles_2026.pdf` (from `revision_metrics/figures/fig_nonlinear_triangles.pdf`) were regenerated. The simulated limit cycle is slightly larger and closer to the hardware cycle; the nonlinear figure looks the same. The paper's other figures are hardware or static.

## 4. The queued batch and the page limit

`analysis/paper/apply_exact_model.py` holds 34 edits: 31 to the paper and 3 to the letter. Every number is computed from the rerun outputs. A dry run checks that each old string occurs exactly once and writes `analysis/paper/queued_exact_model_batch.md` with old and new text side by side. `--apply` writes the paper and the letter, copies the two figures and adds rows to `numbers_map.csv`.

The batch was applied to a scratch copy of the paper and compiled three times: **12 pages, no errors, no undefined references, no overfull boxes**. The reference list ends where it does now. Before the paper had one line of slack, and the first draft ran to 13 pages, which took two wording compromises:
- In the conclusion, "decided which type of critical point the cluster reached" became "decided the type of critical point reached in 1998 of 2000 trials". The longer form pushed the biographies onto page 13.
- Eq. 13 names its coefficients b_1, b_0, c_v, c_1, c_0 in the "where" clause. The position line is broken in two so the equation number clears it.

The Sec. III-D draft keeps the Jury derivation with f = (L + tau)/dt, gives 15.5 /s, and adds the exact 16.1 /s in parentheses.

## 5. Open for Chris

1. The wording of Eq. 13, Sec. III-D and the det-sign sentences (IV-A, conclusion, letter 1.1). These are drafts; change any of them before applying.
2. After apply: three pdflatex passes, `sh make_diff.sh`, a new git tag (the 2026-11-23 tag stays as the record of the as-built version), and an update to `FROZEN.md` and the `CLAUDE.md` status line.
3. Draft_14 (Separatrix) and the thesis are not touched. Both carry the same Eq. 13 slip and need their own pass.

## Correction after the apply (2026-11-23, 22:30)

The applied batch printed the nonlinear estimate offset as 2.6 to 4.3 mm (paper IV-A and letter 1.1). The
table above has the right value, 2.6 to 5.0 mm: the printed 2.6 to 4.9 is the range over all three nonlinear
fields (gyre 4.32, irrotational saddle 4.94, rotational saddle 2.59 mm), and `rerun_markers.py` had used only
two of them. The script now uses all three (old 2.592 to 4.942, new 2.593 to 4.952), and the paper and letter
were corrected to 5.0 by exact match. After the fix: 12 pages, 0 errors, letter quotes 37 of 37, diff rebuilt.
Every other number the batch took from `rerun_markers.py` was rechecked against the table above and matches.
