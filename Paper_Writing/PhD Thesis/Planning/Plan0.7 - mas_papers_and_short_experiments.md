# Plan 0.7: the two Mas papers and two short experiments (experiments run 2026-11-24; thesis text not yet written)

Date: 2026-11-23, late. Chris: two new papers (conditioning; model-based control), "how would you add those in? Is
there a short experiment you can do ... maybe 100 runs?" Then: "look at the critical points paper for ideas."

## The papers

- [54 in the paper source; prints as 44] I. Mas, C. Kitts, R. Lee, "Model-based nonlinear cluster space control of
  mobile robot formations," InTech 2011. A partitioned controller: a model-based term inverts the closed-loop robot
  dynamics (their DYN) to decouple the cluster variables, and a servo term then sees ideal plants. Kinematic form
  (velocity commands through the inverse Jacobian) on two rovers; dynamic form (Jacobian transpose) on three ASVs.
- [55; prints as 45] I. Mas, J. Acain, O. Petrovic, C. Kitts, "Error characterization in the vicinity of
  singularities in multi-robot cluster space control," ROBIO 2008 (pub. 2009). Robot position error propagated to
  first order through the cluster forward kinematics, checked on a held three-robot UWB testbed (sigma 4 cm,
  0.36 deg); the cluster Jacobian's condition number is proposed as the metric; x, y and heading errors were nearly
  uncorrelated (rho_xy 0.0087).

## How the critical points paper uses them (second batch, 2026-11-23 evening)

- Sec. VI-A, after the orbit closed form: "A model-based cluster space controller, which cancels the modeled robot
  dynamics [54], could remove it" (the small-radius offset).
- Sec. VI-A, conditioning: "Near degenerate formation shapes, the cluster space Jacobian amplifies robot position
  error, and its condition number measures the amplification [55]. Likewise, A becomes singular when the robots are
  collinear, and the equilateral triangle minimizes its condition number among formations of the same size when the
  origin is at the centroid."

## Into the thesis

1. Ch. 6 error analysis: automatic. `ch06.py` ports the whole section from the paper, so both sentences and both
   references arrive on the next `all.py` (re-anchored 23:2x for the OptiTrack sentence; dry check passes).
2. Ch. 4, cluster space controller layer: one sentence that the controller is the kinematic cluster space controller
   [48], and that a model-based partitioned form inverts the robot dynamics [54].
3. Ch. 8, sampling geometry: [55] made the same first-order propagation for the cluster Jacobian and proposed its
   condition number as the metric; Table 8.x is the field-fit counterpart (kappa of Phi). One sentence.
4. Sec. 3.2.1 independence (outside-review item): [55] measured near-zero correlation between one robot's x, y and
   heading errors. It supports independence across a robot's axes, not across robots; cite it only for that.
5. Ch. 9 or 10 future work: the model-based controller as the fix for the orbit offset, stated with the result of
   experiment A if it is run.

## Experiment A: does a model-based controller remove the orbit offset? (about 100 runs)

Tests the paper's "could remove it". Closed form (paper Eq. orbit_cf): r* = (r_d + sqrt(r_d^2 + 4C))/2,
C = T V^2 / (loop gain), T = L + tau + dt/2 = 0.125 s.

Model-based orbit, each cycle j (model g, T):

    p_c <- measured centroid;  p_hat* <- critical point estimate (unchanged)
    p_pred <- p_c + T * g * u[j-1]             # where the commands already sent will carry the centroid
    u_servo <- orbit_law(p_pred - p_hat*; k_t, k_r, r_d)
    u[j] <- u_servo / g                        # cancel the robot gain
    cap: if g * |u[j]| > v_max, scale u[j] down

Predicted bias (mm) at r_d = 0.01 / 0.05 / 0.10 / 0.30, default gains:

| Controller | Bias |
|---|---|
| as built | 44.4 / 30.2 / 20.1 / 7.9 |
| gain cancelled only | 48.3 / 33.6 / 22.9 / 9.1 (worse: the orbit speed rises to k_t) |
| gain + predictor over L + tau only | 28.9 / 16.8 / 10.2 / 3.7 |
| gain + predictor over all of T | 0 (limited by the dead zone, cap and prediction error) |

Runs: linear vortex, exact robot step, 60 s, mean radius after 20 s. As built vs gain + predictor, r_d in {0.01,
0.05, 0.10, 0.20, 0.30}, 10 starts each = 100 runs. Mismatch check: plant gain 0.80 and 0.89 (the hardware per-robot
range) with the controller assuming 0.86, r_d 0.01, 10 starts each = 20 more. Also confirm attraction is unharmed
(final error; the 1/g scaling shrinks the friction ring to g v_c / k).

## Experiment B: conditioning against formation shape (100 draws per shape)

Tests the paper's [55] paragraph for both error paths.

    for beta in {60, 90, 120, 150, 165, 170, 175} deg, p = q = 0.30 m (and p/q = 0.5, 0.25 at beta 60):
        kappa_A <- cond(A) about the centroid;  kappa_Jc <- cond(cluster Jacobian)
        repeat 100 times:
            field path: v_i <- v(p_i) + N(0, sigma_uv^2 I), sigma_uv = 0.02 m/s; p_hat* <- -J_hat^-1 h_hat
            kinematic path: p_i <- p_i + N(0, sigma_p^2 I); cluster variables <- forward kinematics
        compare std(p_hat*) and std(cluster variables) with their first-order predictions

kappa(A) for p = q (radius-normalized, about the centroid): 1.41 at 60 deg, 2.00 at 90, 3.16 at 120, 6.54 at 150,
13.2 at 165, 19.8 at 170, 39.7 at 175, 99.2 at 178. Static draws, no robot dynamics, seconds of CPU. Optional:
closed-loop attraction, 100 runs each at beta 60 and 170.

## Paper-search candidates (titles only, not yet read)

The corpus lists 141 papers. Matched by title against the thesis bibliography (69 references), these relevant ones
are not cited. Each needs a paper-search read before anything is written about it.

| Corpus file | Possible place |
|---|---|
| [130] Peak-seeking control using gradient and Hessian estimates | Ch. 4 or 7: second-order estimation driving a Newton-like step, beside the D tracker |
| [129] Potential field methods and their inherent limitations | Ch. 8, vector fields as scalar landscapes: local minima of a descended scalar |
| [94] 3-D adaptive navigation, seeking and tracking a moving source (R. K. Lee, Kitts lab, 2020) | Ch. 1 related work or Ch. 10 future work (3D) |
| [116] Flow-based localization and mapping for multi-robot systems | Ch. 1: robots that use the flow they measure |
| [83] EnKode: active learning of unknown flows with Koopman operators | Ch. 1: mapping a flow, against reading features in place |
| [131] High-order Melnikov method for heteroclinic orbits in planar vector fields | Ch. 10 future work (heteroclinic orbits) |
| [111] Dynamic rotation and stretch tensors (dynamic polar decomposition) | Ch. 7, objectivity |
| Barros 2012, flow topology and scalar mixing | Ch. 3, Okubo-Weiss and flow topology |
| [126] Nonholonomic source seeking with tuning of angular velocity | Ch. 1, source seeking (marginal) |

Already cited, though a title match missed them: Haller's Annual Review (thesis [46]) and Lee's 3D UAV paper (thesis [69]).

## Not done

- The paper-search reads behind the table above (the searches were stopped at Chris's request before they ran).
- Nothing in this file has been run or written into the thesis.

## Results (2026-11-24; Chris: "run experiments")

### A. Model-based orbit: `analysis/simulation/thesis_model_based_orbit.py`, output `..._out.txt`

`rigidsim.simulate` gained `model_based=dict(g=, T=)` (default None leaves every earlier run unchanged;
`validate_rigidsim.py` agrees as before). Linear vortex, exact robot step, 60 s, 10 starts per radius; every start
reached the same limit cycle (spread across starts 0).

| Controller | Bias at r_d 0.01 / 0.05 / 0.10 / 0.20 / 0.30 (mm) | Closed form |
|---|---|---|
| as built | 46.2 / 30.9 / 20.4 / 11.5 / 7.9 | 44.4 / 30.2 / 20.1 / 11.4 / 7.9 |
| gain cancelled only | 50.6 / 34.6 / 23.3 / 13.3 / 9.1 | 48.3 / 33.6 / 22.9 / 13.2 / 9.1 |
| model-based (gain + predictor, T = 0.125 s) | 8.0 / -1.2 / -0.9 / -0.5 / -0.3 | 0 |

- Plant gain 0.80 or 0.89 against the model's 0.86, r_d 0.01: 4.7 and 9.8 mm.
- Predictor horizon: 0.100 s leaves 18.7 mm at r_d 0.01 and 1.7 to 8.7 mm above; 0.150 s and longer remove the
  r_d 0.01 residual but pull larger orbits inward (-15 mm at 0.05 for 0.150 s, -35 mm for 0.200 s). The model's
  T is the best single horizon; the 8 mm left at r_d 0.01 comes from predicting a curved path with a straight line
  (the cluster turns about 1 rad within T there).
- Attraction unaffected: final distance 22.0 mm as built, 21.6 mm model-based (20 starts).

### B. Conditioning against shape: `analysis/simulation/thesis_conditioning.py`, output `..._out.txt`

Same formation radius (0.173 m) for every shape; sigma_uv 0.02 m/s, sigma_p 1 mm; 100 draws per shape; closed loop
100 attraction runs per shape on the linear vortex with noise (rigidsim, exact step).

| Shape | kappa(A) | p* error median (mm), share > 0.1 m | first order holds? | kappa(J_fk) | attraction final, mean (p95) mm |
|---|---|---|---|---|---|
| equilateral | 1.41 | 19.5, 0 % | yes (RMS 24.4 vs 25.8) | 11.7 | 3.3 (5.9) |
| p = q, beta 90 | 2.00 | 24.5, 0 % | yes | 15.3 | 3.5 (6.6) |
| beta 120 | 3.16 | 28.9, 1 % | yes (39.3 vs 37.8) | 18.9 | 3.6 (6.8) |
| beta 150 | 6.54 | 43.4, 17 % | no, heavy tail | 21.5 | 6.9 (16.9) |
| beta 165 | 13.2 | 73.1, 37 % | no | 22.3 | 15.5 (36.8) |
| beta 170 | 19.8 | 105, 54 % | no | 22.4 | 19.8 (50.4) |
| beta 175 | 39.7 | 147, 67 % | no | 22.5 | 83.5 (251) |
| beta 60, p:q 1:2 | 2.43 | 24.2, 0 % | yes | 18.3 | 3.5 (6.5) |
| beta 60, p:q 1:4 | 4.89 | 32.0, 9 % | near | 35.7 | 4.6 (9.8) |

- Equilateral minimizes kappa(A) at fixed size: closed form kappa = sqrt(3/lambda_min) of the normalized scatter;
  20000 random triangles give a minimum of 1.417 at side ratios 0.997 and 0.999.
- With the SAS variables of this cluster (`src/control/kinematics.forward_kinematics`), the forward kinematics does
  not amplify position error toward a straight line: sd beta 0.3 to 0.7 deg, sd theta_c 0.2 to 0.4 deg, and
  kappa(J_fk) saturates near 22. The short-side shape (p:q 1:4) is the worst, kappa 36 and theta_c 0.85 deg, the
  p -> 0 case of [45]. beta = pi itself is the fold of the unsigned angle; first order near it stays finite.
- What degrades toward collinear is the field fit, not the cluster variables. Write it that way in the thesis.
- Side observation: with noise the attraction runs end closer (3 to 4 mm) than without (22 mm), because noise
  dithers the command past the dead zone. Not followed up.

## Corpus papers, read (2026-11-24)

The paper-search server dropped its connection on the first query and would not reconnect, so each paper was read
directly from `Paper_Writing/Reference Papers/` (abstract, introduction, first pages via pdftotext). Ranked by fit.

| Paper | What it does | Where | Fit |
|---|---|---|---|
| de Barros, Dentz, Koch, Nowak, GRL 2012, "Flow topology and scalar mixing in spatially heterogeneous flow fields" | Links the Okubo-Weiss parameter to scalar mixing: strain-dominated regions raise local mixing strongly, vorticity-dominated regions barely; maps of Q delineate mixing potential (porous-media flow, simulation) | Ch. 3, after "Where D < 0 the flow is strain-dominated...": the physical use of the partition (mind the sign: their Q > 0 is the thesis's D < 0) | strong |
| Ryan, Speyer, ACC 2010, "Peak-seeking control using gradient and Hessian estimates" | A linear time-varying Kalman filter estimates the gradient and Hessian of a scalar performance function from one plant's coordinate and magnitude measurements; a Newton step drives it to the extremum (a "parametric" peak seeker) | Ch. 8 Newton-step paragraph or Ch. 4 related work: same Newton step, but on a scalar, with memory, from one plant's path; here an instantaneous spatial fit of a vector field | strong |
| Kumar, Silva, Edwards, Hsieh, RA-L 2025, "Flow-based localization and mapping for multi-robot systems" | Multi-robot SLAM in feature-free marine flows: jointly optimizes odometry, relative bearings and flow parameters (SINDy); tested on the Duffing oscillator, the wind-driven double gyre and Gulf of Mexico data | Ch. 1 or Ch. 7 related work: identifies a global flow model, where the cluster reads local features in place | strong |
| Li, Silva, Hsieh, RA-L 2024, "EnKode: active learning of unknown flows with Koopman operators" | Active sampling to model a whole vector field with Koopman ensembles and uncertainty; Bickley jet, lid-driven cavity, NOAA currents | Same place as Kumar et al.; it also shares Ch. 7's Bickley jet benchmark | strong |
| Koren, Borenstein, ICRA 1991, "Potential field methods and their inherent limitations" | Systematic analysis of potential-field obstacle avoidance: trap situations at local minima, no passage between close obstacles, oscillation | Ch. 8, vector fields as scalar landscapes: descending a scalar finds a minimum and nothing else (there, local minima; here, every critical point is a minimum of the speed) | moderate |
| Lee, Kitts, Neumann, McDonald, 2020, "3-D adaptive navigation: multirobot formation control for seeking and tracking of a moving source" | Same multilayer architecture in 3D: cluster space formation control, gradient estimation, source seeking and tracking in static and dynamic scalar fields, simulation only | Ch. 1, the lab's adaptive navigation lineage (the thesis cites only the 2021 UAV paper) | moderate |
| Cochran, Krstic, TAC 2009, "Nonholonomic source seeking with tuning of angular velocity" | Extremum seeking for a unicycle with no position sensing and constant speed; proves local exponential convergence to an orbit-like attractor around the source | Ch. 1 source seeking; a contrast for Ch. 6's orbit limit cycle (their orbit comes from the seeking dither, ours from delay) | moderate to weak |
| Zhong, J. Math. 2021, "A high-order Melnikov method for heteroclinic orbits in planar vector fields" | Extends high-order Melnikov functions to heteroclinic orbits; perturbations under which the orbit stays unbroken | Ch. 8 heteroclinic paragraph or Ch. 7 beyond the steady gyre; a classical Melnikov reference would serve better | weak |
| Haller, JMPS 2016, "Dynamic rotation and stretch tensors from a dynamic polar decomposition" | A dynamically consistent rotation tensor; the relative rotation is objective for planar deformations | Ch. 7 objectivity, at most one clause | weak; skip |

No thesis text has been written for any of these.

## Thesis rebuilt against the submitted paper (2026-11-24)

- Chris submitted the critical points paper and moved the package to
  `Systems Paper Revision/cwaight_systems_paper_revised_submitted_2026-11-23_final/`; the old path is gone. `port.py`
  `SRC['sys']` now points at the submitted copy (read only). Every chapter ports cleanly.
- `ch06.py`: the OptiTrack sentence substitution re-anchored to the evening batch's "(error below 0.1~mm, negligible
  here)".
- `chapters/bib_sources.tex`: added `sys:54` and `sys:55` (Mas, Kitts, Lee 2011; Mas, Acain, Petrovic, Kitts 2009),
  verbatim from the submitted paper. `build_bib.py` aborts on an unknown key, so this was required.
- Rebuilt with `all.py`. Through the port, Ch. 6 now has the paper's [44] and [45] sentences (model-based control
  could remove the small-radius offset; the cluster Jacobian's condition number near degenerate shapes) and the rest
  of the evening batch. The thesis bibliography is still 69 entries: Mas 2011 and 2009 in as thesis [54] and [55],
  X. Wang 2022 and Li 2020 out, as in the paper.

## Queued as Plan 0.8 (2026-11-24, not applied)

`Planning/apply_plan08.py` (dry run by default) holds 9 exact-match edits plus 5 thesis-only references (`th:1` to
`th:5` in `bib_sources.tex`, with `th` added to `build_bib.py` PREFER); the review copy is
`Planning/Plan0.8 - queued_batch.md`. Drafted: Ch. 6 model-based check and conditioning sweep, Ch. 3 de Barros,
Ch. 8 Ryan and Speyer, Koren and Borenstein, Mas 2009, Ch. 7 Kumar and Li, Ch. 4 Mas 2011 (flagged: confirm the
Simulink cluster controller has no model term). Not drafted: Lee 2020 (venue unconfirmed), Cochran and Krstic,
Zhong, Haller 2016, and Mas 2009 for Sec. 3.2.1 (it measured one robot's axis independence, not independence of
readings across robots). Checked on a scratch copy: all chapters port, 74 references.

## Plan 0.8 applied (2026-12-02, Chris: "do it")

Applied with the Ch. 4 sentence "The controller here omits that term" removed first (not verifiable for the Simulink
cluster controller). Rebuilt together with the port of Draft_15 (see the Separatrix `Plans/Draft_15_exact_model.md`):
74 references.
