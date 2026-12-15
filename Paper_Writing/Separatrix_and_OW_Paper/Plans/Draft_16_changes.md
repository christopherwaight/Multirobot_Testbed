# Draft_16: proofread and strip-down of Draft_15 (2026-12-08)

Source: Chris's "Draft 15 Thoughts" and the dense-chunk list (#1 to #8), decided 2026-12-08.
Built by `Plans/apply_draft16.py --through 3 --apply` from an untouched Draft_15.tex; every
old/new pair is in `Plans/Draft_16_batch.md`. Result: 10 pages (Draft_15: 12), compiles clean,
no undefined references, no overfull boxes. About 18 lines free on page 10.

The PhD thesis still ports Draft_15 (`port.py` 'sep'); Draft_15 is byte-identical to HEAD.

## Stage 0: the agreed batch
- II-B: dropped "the second-order counterpart of the three-robot minimum ... [10, Prop. 1]".
- II-E: Eq. (13) stacked; the Jacobian entries are their own numbered equation (`eq:dg_jac`).
- II-E: deleted the fit-check paragraph and the H_D paragraph (#3, with the 3.5 degree fact).
  Ripples: III-B pointer to Section II-E dropped; IV-C pointer dropped.
- II-D: deleted "A small ratio is necessary rather than sufficient."
- III-C (#4): kept the incompressible sentence and one benchmark sentence on the isotropic
  crest; dropped the isolated-point sentence, the shear clause, and the OECS-typing sentence.
- III-C capture test: dropped "so the test can also pass at a smooth crest".
- III-D Closed-Loop Behavior (#5): deleted in full. Table I is now cited in IV-A. IV-B loses
  the friction-ring clause and "Where its gain exceeds the bound"; IV-C loses the halving-g_perp
  sentence. A bounds section returns after the reviews.
- IV-C (#7): deleted the noise-floor and radius paragraph.
- IV-D (#2): the rotating-frame drift is one sentence; "so the match is empirical rather than
  exact" dropped.
- IV-E: deleted "Two failures have other causes."  V-B: deleted "Small changes to the shared
  start show which of these behaviors are reliable."
- VI: deleted the two caveat paragraphs (trenches of their own fields; kinematic simulation,
  no head-to-head, Decabot premise). Centralization and Future Work stay.
- Fig. 3: 0.8 to 0.6 column width.
- Fig. 7: `noise_seven_starts_col_d15_v2.png` (no locator insets, S1 to S7 labels, 50% values
  at lower left). `plot_flip_resolution_rows.py --paper --column --variants A --sparse` with
  `D14=1 D14_TAG=d15_10k D14_SUFFIX=_d15_v2`. Re-plot only; crossings equal Draft_15's.
- Fig. 9: `beyond_fields_d15.png` from `VF_Robot/experiments/draft14/fig_beyond_fields.py`:
  bent gyre (delta 0.2) and Bickley jet over D and s1 in Fig. 1's color scales. Four noise-free
  rides on the exact-step model; outcomes equal the old Fig. 9 (bent: D p1, s1 timeout;
  jet: D exit, s1 timeout). New caption; IV-E's "(Fig. 9(a))" now points at Fig. 1.

## Stages toward 10 pages
- Stage 1: deleted the IV-C S6/S7 fitted-Hessian paragraph.
- Stage 2: deleted the II-C opening sentence and the Formation subsubsection.
- Stage 3: Measurement Noise keeps only its model (the Phi^-1 eta covariance and the noise
  gains are gone). II-C is renamed "Noise Models" (label `sec:sensitivity` kept).
  Position Noise and Eq. (5) are kept in full at Chris's request.
- Stage 4: IV-E "Beyond the Steady Gyre" is its own Section V, "Time-Periodic Gyre, Bent Gyre,
  and Bickley Jet" (label `sec:beyond` kept). SBC, Limitations and Conclusion renumber to VI to VIII.
  Still 10 pages.
- Stage 5: restored the Measurement Noise covariance from Draft_15 (Phi^-1 eta, no bias,
  sigma^2 (Phi^T Phi)^-1), without the heading clause (II-B states it) or the gain numbers.
- Stage 6: trimmed seven one-word last lines (II-A, II-E, III-A, III-B twice, VII, Table II caption).
- Stage 7: Fig. 1 width 0.95 to 0.88. Shrinking Fig. 7 (down to 0.90) did not recover a page.
  10 pages.
- Stage 8: III-A robots follow their velocity command "over ground" (defines the no-advection
  model without a caveat); Fig. 9 caption drops the start names (S1, B2), which the paper never
  defined for the jet. 10 pages.
- Stage 9: figures as large as 10 pages allow. Fig. 1 0.88 to 0.89 and Fig. 3 0.6 to 0.7 column width
  (0.90 or 0.72 reach 11 pages); every other figure is already full column or text width.

## Open
- Future Work's third item (a cubic fit recovering the third derivatives) lost its setup
  with #3 and VI paragraph 2.
