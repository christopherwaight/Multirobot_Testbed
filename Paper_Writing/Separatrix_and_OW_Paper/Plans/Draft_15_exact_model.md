# Draft_15: rerun on the exact robot step (notes, 2026-11-23)

Nothing here is applied. Draft_14 stays frozen; every change below goes into a `Draft_15.tex` copy after Chris
says apply. Paths are relative to `trunk/Python_Simulations/Vector_Fields/VF_Robot/` unless they start with
`Paper_Writing/`.

## Why

Draft_14 states the robot model of [10] (g 0.86, L 0.055 s, tau 0.02 s), but its runs stepped it with the alpha
update, which at dt = 0.1 turns the 20 ms lag into 0.7 ms (robot responds after 0.056 s, not 0.075 s). This is the
same Eq. 13 slip fixed in the critical points paper (applied 2026-11-23, `analysis/RERUN_EXACT_REPORT.md`). The
ocean runs use the legacy model (g 1, no delay) and are not affected; neither are the estimator checks of Sec. II.

## Code (done)

- `src/robot/pentagon_cluster.py`: new `time_constant` argument, passed to each `Omnibot` (exact step).
- `experiments/_mc_common.py`: `ROBOT_2026` now uses `time_constant=0.02`; `ROBOT_2026_ASBUILT` is the Draft_14
  dict; `ROBOT_MODELS["2026_asbuilt"]` and `D14_ROBOT=2026_asbuilt` select it.
- `D14_SUFFIX` (default `_d14`) in `mc_mechanism_starts.py`, `main_separatrix_traverse.py`,
  `objectivity_rotating_mc.py`, `plot_flip_resolution_rows.py`, `draft14/fig_beyond.py`, so the rerun writes
  `_d15` files and nothing Draft_14 includes is overwritten.
- `experiments/draft14/extra_summaries.py`: the clean-ride offsets, the basin summary and the g_perp check, which
  were computed by hand for Draft_14. The basin summary reproduces `zone_d14_summary.txt` exactly. The ride
  offsets do not reproduce `clean_ride_offsets.txt` (its definition is not recoverable), so the script fixes one
  definition (from the first step inside |x| < 0.05) and compares both models under it.
- Tests: `tests/test_omnibot_stiction.py` 38 pass, including two new six-robot tests (exact step matches Eq. 12;
  the as-built dict keeps the 0.056 s response).

## Runs

`experiments/draft14/run_exact_rerun.sh`, started 2026-11-23 13:45, log
`experiments/draft14/outputs/run_exact_rerun.log`. Same runs and trial counts as Draft_14 (10^4 per cell).

| Step | Output | State at 22:15 |
|---|---|---|
| Rotating observer (IV-D, Fig. 8) | `outputs/oecs/objectivity_rotating_summary_d15.csv` | done |
| Mechanism (IV-C) | `outputs/mc_mechanism/*_d15.csv` | done |
| Basin (Fig. 5) | `outputs/mc_zone/zone_trials_d15_10k.csv` | done |
| g_perp check | `draft14/outputs/pilot_gperp_d15_10k.csv` | done |
| Table II (TP, bent, Bickley) | `unsteady_dg/outputs/{trials,bent,bickley}_d15_10k.csv` | done |
| Fig. 7 sweeps S1 to S7 | `outputs/mc_noise_both/noise_both_S<i>_d15_10k.csv` | done |
| Radius sweeps | `noise_both_S{3,4}_r{050,1125}_d15_10k.csv` | running, about 2:00 |
| Table II ratio column | `unsteady_dg/outputs/path_ratio_d15_10k.csv` | queued, about 3:30 to 4:00 |
| Figures and summaries | `noise_summary_d15_10k.txt`, `beyond_summary_d15_10k.txt`, new figures | at the end |

After it finishes: `venv/bin/python3 experiments/draft14/extra_summaries.py --robot 2026 --zone _d15_10k
--gperp pilot_gperp_d15_10k.csv > experiments/draft14/outputs/extra_summaries_d15.txt`.

## Text that must change (not number swaps)

1. **III-A, robot model.** "A Python simulation integrates each robot's position by explicit Euler at the control
   period Delta t = 0.1 s." The simulation now steps the continuous model exactly over each period with the
   command held. Mirror the wording of [10]'s revised Sec. III-C.
2. **III-D, loop-gain bound.** "below 1/(gL) = 21.1 per unit time, or 16.1 with the lag included." [10] now says
   the two-state bound is 1/(g(L + tau)) = 15.5, and 16.1 for the exact loop. Decision for Chris: compare the
   channel gains against 16.1 (the exact loop, which the simulation now runs) or 15.5.
   - Against 16.1: "within 0.14 of the saddles", "|y| > 0.19", "below y = -0.19" all stay.
   - Against 15.5: 0.142 becomes 0.145 (still 0.14), 0.19 becomes 0.18, and IV-B's "below y = -0.19" follows.
   Recommendation: state both as [10] does and compare against 16.1, so the thresholds stay.
3. **IV-B, end of the clean ride.** "the s1 tracker within 0.009" becomes about 0.021 (S1 to S7 end 0.017 to
   0.021 below p1*, `traverse_vs_logic_c_seven_d15.csv`). The added lag makes the s1 hold settle farther out;
   the D tracker is nearly unchanged.
4. **IV-D, rotating frame.** The s1 inertial end distance moves outside the quoted range (0.018 against "0.012 to
   0.015"), and the D straddle loss at 0.18 rises from 28 to 32 % to 33 to 37 %.
5. **IV-E, bent gyre.** The headline comparison "70 % instead of 29 %" becomes 66 % against 26 %; the D tracker
   on the bent gyre at delta = 0.2 succeeds in 60 % instead of 51 %.
6. **Still open from the Draft_14 freeze:** IV-E "every successful trial that loses it does so within 0.1" is
   99.8 % on the new run (24764 trials), not every.

## Provisional numbers (old Draft_14 value, then new)

Rounded to the text's precision. "Borderline" marks a value within 0.05 of a rounding edge; take it from the
final summary file, with more decimals, before writing it.

### III-A, III-D, Table I

| Where | Draft_14 | Draft_15 | Note |
|---|---|---|---|
| g, L, tau; Table I | 0.86, 0.055, 0.02 | same | model unchanged |
| bound | 21.1, 16.1 | 15.5, 16.1 | from [10] |
| 0.14, 0.19, 29, 0.008, 0.103, 0.21, 13 % | | same | closed forms (see item 2) |

### IV-B (clean runs and basin)

| Where | Draft_14 | Draft_15 | Source |
|---|---|---|---|
| basin within 0.40 near mid-height; 0.25 at abs(y) 0.2 | 0.40, 0.25 | 0.40, 0.25 | `zone_trials_d15_10k.csv`, extra_summaries |
| D settles from p1* | 0.005 to 0.006 | 0.004 to 0.005 | `traverse_vs_logic_c_seven_d15.csv` (final_y -0.4954 to -0.4961) |
| s1 within | 0.009 | 0.021 | same file (-0.5170 to -0.5209) |
| s1 ride offset below y = -0.19, S6 and S7 | 0.004 | 0.004 to 0.005 | extra_summaries: 0.0042, 0.0048 (as-built under the same definition: 0.0023, 0.0028) |
| D ride offset | under 0.001 | under 0.001 | 0.0009, 0.0007 (as-built 0.0002, 0.0003) |
| acquisition steps | 0 to 10 | 0 to 10 | unchanged |

### IV-C (noise, Fig. 7)

| Where | Draft_14 | Draft_15 | Source |
|---|---|---|---|
| max retention at sigma_uv 0.01 | 62 % | 62 % | S5 D 62.4 |
| D 50 % level ratio rho 0.05 to 0.075 | 5.1, 5.1 | pending | radius sweeps |
| D never below 50 % at rho 0.1125 | | pending | radius sweeps |
| s1 ratio rho 0.075 to 0.1125 | 2.6 | pending | radius sweeps |
| sigma_uv ratios above the origin | 4.4 to 5.7 | 4.6 to 5.9 | S1 4.57, S2 5.92, S3 5.51 |
| at the origin | 3.7 | 3.8 | S4 3.84 |
| from S6, S7 | 1.3 to 1.4 | 1.5 to 1.6 | 1.58, 1.51 |
| sigma_p ratios | 2.6 to 4.6, 1.4 | 2.8 to 4.6, 1.5 | S4 2.79 to S3 4.62; S6 1.46, S7 1.46 |
| curves cross near | 0.005 | 0.005 | linear crossing about 0.0048 (S6), 0.0055 (S7) |
| g_perp halved | 1.3 points | 1.6 points | extra_summaries 1.57 (success 0.43) |
| s1 misses ending at p2* | 96 to 99 % | 96 to 99 % | 0.962 to 0.986 |
| reversal hazard, top tenth | 0.14 | 0.13 | 0.130 |
| midway | 0.002 to 0.004 | 0.003 to 0.004 | 0.0027 to 0.0039 |
| definite Hessian, S6 and S7 | 95, 87 | 95, 87 | 0.953, 0.867 |
| of those reaching p1* | 33, 40 | 34, 42 | 0.344, 0.424 |
| of the rest | 80, 81 | 84, 82 | 0.836, 0.816 (S7 borderline at 0.8155) |
| S1, S2 | 75, 85 | 76, 85 | 0.764, 0.848 |

### IV-D (rotating observer)

| Where | Draft_14 | Draft_15 | Source |
|---|---|---|---|
| s1 offset inertial; at most, rotating | 0.010; 0.015 | 0.012; 0.016 | 0.0116; 0.0157 |
| s1 ends from p1* | 0.012 to 0.015 | 0.012 to 0.018 | inertial 0.0181, rotating 0.0124 to 0.0150 |
| D offset, 0, 0.10, 0.18 | 0.004, 0.035, 0.063 | 0.004, 0.035 to 0.036, 0.064 | 0.0042; 0.0355, 0.0355 (borderline); 0.0640, 0.0642 |
| D straddle lost at 0.18 | 28 to 32 % | 33 to 37 % | 0.333, 0.367 |
| D final at 0.10; s1 | 0.072; 0.012 | 0.072; 0.012 to 0.015 | check which frame the text quotes |
| D final at 0.18 | 0.138 | 0.140 to 0.141 | 0.1403, 0.1410 |
| 0.032, 0.058, 0.091 | | same | closed forms |

### IV-E (Table II and text)

| Row (D/s1) | Draft_14 | Draft_15 |
|---|---|---|
| Time-periodic 0.1: succ, ret, rev | 97/96, 97/61, 3/4 | 97/96, 97/61, 3/4 |
| Time-periodic 0.25: succ, ret, rev | 40/62, 12/15, 15/26 | 38/62 or 63 (62.5, borderline), 11/14 or 15 (14.5, borderline), 15/27 |
| Bent 0.1: succ, ret, own | 71/100, 67/29, 71/70 | 71/100, 67/26 (25.5, borderline), 71/66 |
| Bent 0.2: succ, ret, own, rev | 51/61, 8/9, 50/26, 0/9 | 60/61, 9/7, 57/23, 0/9 |
| Bickley: succ, rev | 9/0, 20/0 | 12/0, 22/0 |
| ratio column (all rows) | | pending (path_ratio) |
| text: s1 own vs separatrix retention, delta 0.1 | 70 vs 29 | 66 vs 26 |
| text: retention by ratio band | 97; 29 to 67; at most 9 | 97; 26 to 67; at most 9 (bands pending) |
| text: Bickley s1 end offset from its trench | 0.007 | 0.007 or 0.008 (0.0075, borderline) |
| text: D on the Bickley jet | 9 % | 12 % |
| text: s1 straddle kept at eps 0.1 | 61 % | 61 % |
| bent D from S6/S7 ends at the corner saddle | every trial | every trial (40000 timeouts) |

## Figures

New files carry `_d15`; Draft_15 switches its `\includegraphics` to them.

| Fig. | Draft_14 file | Draft_15 file | Producer |
|---|---|---|---|
| 4 | `s1_channels_d14.png` | unchanged | field only |
| 5 | `traverse_vs_logic_c_seven_d14.png` | `outputs/oecs/traverse_vs_logic_c_seven_d15.png` (copy to `figures/` by hand) | `main_separatrix_traverse.py` |
| 6 | `separatrix_formation_seven_d14.png` | `outputs/oecs/separatrix_formation_seven_d15.png` (copy by hand) | `main_separatrix_formation.py` |
| 7 | `noise_seven_starts_col_d14.png` | `figures/noise_seven_starts_col_d15.png` | `plot_flip_resolution_rows.py` |
| 8 | `objectivity_rotating_d14.png` | `outputs/oecs/objectivity_rotating_d15.png` (copy by hand) | `objectivity_rotating_mc.py` |
| 9 | `beyond_steady_d14.png` | `figures/beyond_steady_d15.png` | `draft14/fig_beyond.py` |
| 10 | ocean | unchanged | legacy model |

The Draft_14 names in this table match its `\includegraphics` lines (checked 2026-11-23).

## Steps after the run

1. Read the final summaries (`noise_summary_d15_10k.txt`, `beyond_summary_d15_10k.txt`,
   `extra_summaries_d15.txt`) and fill the pending and borderline rows above.
2. Write `Plans/Draft_15_numbers.md` (the Draft_14 ledger with new sources) and an exact-match apply script, in
   the style of `analysis/paper/apply_exact_model.py`, that copies Draft_14 to Draft_15 and applies the batch.
   Dry run first; numbers go in only on "apply".
3. Compile three passes and check the page count (Draft_14 is 11 pages).
4. Update `TEX_FILE` in `scripts/_common.py`, write `Plans/Draft_15_FROZEN.md` if it freezes, and point
   `SRC['sep']` in `PhD Thesis/sources/assemble/port.py` at Draft_15. Then run `all.py` and re-anchor every
   chapter it reports (Ch. 7 for certain).

## Thesis, also pending

- Sec. 4.6 (the discrete robot step) has the same slip; rewrite it as the exact step, plus the glossary entry.
- The thesis ports the critical points paper from the revised copy (`port.py` `SRC['sys']`), which the exact-model
  batch changed on 2026-11-23. An anchor-only check (nothing written) after the apply: `ch02.py` aborts (end
  anchor "so the robot reaches $g$ times its command within one cycle.", the Eq. 13 passage) and `ch06.py` aborts
  (substitution "($\alpha \approx 0$)"); the other eight chapters port cleanly and pick up the new numbers on the
  next build. Re-anchor those two, then rebuild.
- The outside review's minor items (planned, not applied).

## Final values (2026-12-02; all runs done except the Table II ratio column)

Supersedes the provisional tables above. Sources: `experiments/draft14/outputs/` and `experiments/outputs/` d15
files; the radius sweeps finished 2026-11-26; `path_ratio_d15_10k.csv` (ratio column) is still running.

| Where | Draft_14 | Draft_15 | Unrounded |
|---|---|---|---|
| III-D bound | 21.1, 16.1 | 15.5, 16.1 | 1/(0.86 * 0.075); exact loop |
| IV-B basin | 0.40, 0.25 | 0.40, 0.25 | unchanged at 10^4 |
| IV-B D settles from p1* | 0.005 to 0.006 | 0.004 to 0.005 | 0.0039 to 0.0046 |
| IV-B s1 within | 0.009 | 0.021 | 0.0170 to 0.0209 |
| IV-B s1 wiggle below y = -0.19 (S6, S7); D | 0.004; under 0.001 | 0.004 to 0.005; under 0.001 | 0.0042, 0.0048; 0.0009, 0.0007 (one fixed definition, see above) |
| IV-C max retention at 0.01 | 62 | 62 | 62.4 (S5 D) |
| IV-C D 50 % level, rho 0.05 to 0.075 | 5.1, 5.1 | 5.2, 5.1 | 5.16 (S3), 5.14 (S4) |
| IV-C D never below 50 % at rho 0.1125 | holds | holds | |
| IV-C s1, rho 0.075 to 0.1125 | 2.6 | 2.7 | 2.65 (S3), 2.73 (S4) |
| IV-C sigma_uv ratios above the origin | 4.4 to 5.7 | 4.6 to 5.9 | S1 4.57, S2 5.92, S3 5.51 |
| at the origin | 3.7 | 3.8 | S4 3.84 |
| from S6, S7 | 1.3 to 1.4 | 1.5 to 1.6 | 1.58, 1.51 |
| sigma_p ratios | 2.6 to 4.6; 1.4 | 2.8 to 4.6; 1.5 | S4 2.79 to S3 4.62; S6 1.46, S7 1.46 |
| curves cross near | 0.005 | 0.005 | about 0.0048 (S6), 0.0055 (S7) |
| g_perp halved | 1.3 points | 1.6 points | 1.57 |
| s1 misses at p2* | 96 to 99 % | 96 to 99 % | 0.962 to 0.986 |
| reversal hazard top; midway | 0.14; 0.002 to 0.004 | 0.13; 0.003 to 0.004 | 0.130; 0.0027 to 0.0039 |
| definite Hessian S6, S7; of those reaching p1*; of the rest | 95, 87; 33, 40; 80, 81 | 95, 87; 34, 42; 84, 82 | 0.953, 0.867; 0.344, 0.424; 0.836, 0.8155 |
| S1, S2 | 75, 85 | 76, 85 | 0.764, 0.848 |
| IV-D s1 offset inertial; rotating at most | 0.010; 0.015 | 0.012; 0.016 | 0.0116; 0.0157 |
| IV-D s1 ends from p1* | 0.012 to 0.015 | 0.012 to 0.018 | rotating 0.0124 to 0.0150, inertial 0.0181 |
| IV-D D offset at 0, 0.10, 0.18 | 0.004, 0.035, 0.063 | 0.004, 0.035, 0.064 | 0.0042; 0.03545 and 0.03551; 0.0640, 0.0642 |
| IV-D D straddle lost at 0.18 | 28 to 32 % | 33 to 37 % | 0.333, 0.367 |
| IV-D D final at 0.10; s1 | 0.072; 0.012 | 0.072; 0.012 to 0.015 | 0.0715; 0.0124 (+0.10), 0.0149 (-0.10) |
| IV-D D final at 0.18 | 0.138 | 0.141 | 0.1403 (+0.18), 0.1410 (-0.18) |
| Table II TP 0.1 succ, ret, rev | 97/96, 97/61, 3/4 | 97/96, 97/61, 3/4 | D 97.43, 97.43, 2.57; s1 96.11, 60.74, 3.89 |
| Table II TP 0.25 | 40/62, 12/15, 15/26 | 38/63, 11/15, 15/27 | D 38.20, 11.33, 15.25; s1 62.54, 14.51, 26.71 |
| Table II Bent 0.1 succ, ret, own, rev | 71/100, 67/29, 71/70, 0/<1 | 71/100, 67/25, 71/66, 0/<1 | s1 99.86, 25.45, 66.07, 0.14 |
| Table II Bent 0.2 | 51/61, 8/9, 50/26, 0/9 | 60/61, 9/7, 57/23, 0/9 | D 59.74, 9.24, 57.41; s1 61.09, 7.01, 23.34, 8.85 |
| Table II Bickley succ, rev | 9/0, 20/0 | 12/0, 22/0 | D 11.55, 21.86 |
| Table II ratio column | 0.01/0.02 ... 0.61/0.62 | pending | `path_ratio_d15_10k.csv` |
| IV-E s1 own vs separatrix retention, delta 0.1 | 70 vs 29 | 66 vs 25 | 66.07, 25.45 |
| IV-E retention by ratio band | 97; 29 to 67; at most 9 | 97; 25 to 67; at most 9 | bands pending the ratio column |
| IV-E Bickley s1 end offset | 0.007 | 0.008 | 0.00751 |
| IV-E D on the Bickley jet | 9 % | 12 % | 11.55 |
| IV-E s1 straddle kept, eps 0.1 | 61 % | 61 % | 60.74 |
| IV-E "every successful trial ... within 0.1" | | 99.8 % (24764 trials) | still not "every" |
| IV-E bent D from S6/S7 ends at the corner saddle | every trial | every trial | 40000 timeouts |

## Batch (2026-12-02, queued)

`Plans/apply_draft15.py` (dry run by default) copies Draft_14 to Draft_15.tex and applies 34 exact-match edits: the
header note, III-A (exact step, with [10]), III-D (bound 15.5 with the lag as delay, 16.1 exact; thresholds compared
against the exact bound), every number in the final-values table, Table II with its ratio column computed from
`path_ratio_d15_10k.csv`, the IV-E "every" changed to 99.8 %, and the five figure files switched to `_d15`. Review copy:
`Plans/Draft_15_batch.md`. `--apply` refuses until the ratio file and the d15 figures exist, and never overwrites an
existing Draft_15.tex. After apply: compile three passes (Draft_14 is 11 pages), point `TEX_FILE` in
`scripts/_common.py` and `SRC['sep']` in the thesis `port.py` at Draft_15, drop the Ch. 7 bound substitution in
`ch07.py` (Draft_15 carries it), re-anchor what `all.py` reports, and write `Plans/Draft_15_numbers.md`.
Check after the ratio column lands: the IV-E ratio bands (near 0.1, near 0.3, above 0.5) still group the rows as before.

## Applied (2026-12-02, Chris: "do it")

- The rerun finished 2026-12-02 10:57 (figures and summaries included). Ratio column: steady 0.01/0.03, time-periodic
  0.12/0.07 and 0.07/0.19, bent 0.25/0.33 and 0.52/0.54, Bickley 0.61/0.63. The IV-E ratio bands still group the rows
  as before (0.1: time-periodic 0.1; 0.3: bent 0.1; above 0.5: bent 0.2 and Bickley).
- `apply_draft15.py --apply` wrote `Draft_15.tex` and copied the three oecs figures into `figures/`. Three passes:
  0 errors, 0 overfull, 0 undefined. 12 pages; only reference [37] is on page 12 (Draft_14 is 11). Trimming two lines
  would restore 11 pages, for example dropping "when the lag is treated as added delay" in III-D or "with each command
  held over the period" in III-A. Not done; Chris's call.
- `scripts/_common.py` `TEX_FILE` and thesis `port.py` `SRC['sep']` now point at Draft_15. Thesis `ch07.py`: figure
  names to `_d15` (thesis copies `ch7_*.png` replaced; old ones in the session scratchpad), the temporary bound
  substitution removed, the end anchor "it ends \rev{0.140} to \rev{0.141} away." re-anchored, and the new III-A
  citation of [10] (the critical points paper, Chapter 6 in the thesis) removed by substitution.
- `experiments/draft14/outputs/extra_summaries_d15.txt` saved.
