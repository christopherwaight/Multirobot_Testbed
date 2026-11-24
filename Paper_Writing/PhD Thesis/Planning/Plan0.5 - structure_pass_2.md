# Plan 0.5: conclusion, zeroth order against the speed reduction, hand-offs, the offset law

Date: 2026-11-23. Follows the spine review of the same day. Chris asked for four things:

1. Fix the conclusion.
2. Separate the zeroth order (a single vector, the measured or average flow) from the vector-to-scalar primitive (a reduction of dimension, not a rung).
3. Add hand-offs between chapters.
4. Fix item 5: the speed-over-loop-gain law does not depend on fit order, so do not present it as a ladder result.

Every edit is in `sources/assemble/*.py` or `thesis_main.tex`; `chapters/*.tex` were regenerated. The full before/after diff is `Plan0.5 - assemble.diff` in this folder (apply it in reverse to undo).
Build: 166 pages (was 165), no errors, no undefined references or citations. Box warnings are the same 3 underfull and 2 overfull as before; only their line numbers moved.
No new numbers: every number in new text is restated from the section it cites (list at the end).

## 1. Conclusion (`ch10.py`)

- Sec. 10.1 was the IDETC conclusion (transcribed) plus the Ch. 6 and Ch. 7 summaries ported word for word. Chapter 8 did not appear. It also said the testbed primitives ran "confirming behaviors previously demonstrated only in simulation", which contradicts the drift result.
- New 10.1 is new text, one paragraph per job: the question (back to Sec. 1.3), the testbed, the zeroth order and the speed reduction, the first order, the second order, and where the orders meet (one flow, nesting, the offset law). Each order paragraph gives what it gave, what it cost, and when its feature is the flow's.
- Table 10.1: the vector-to-scalar Order entry changed from `0` to `none`. The caption gained: "The vector-to-scalar primitive fits no order of the vector field: it reduces each reading to its speed and fits a plane to that scalar."
- Sec. 10.2: "The claims of this dissertation rest on one habit:" became "The claims were tested with one habit:". The old sentence competed with the thesis statement. Everything else in 10.2 is unchanged.
- The tracker-choice sentences (compass or GNSS) are no longer in the conclusion. They remain in the Ch. 7 summary and in guideline four of Sec. 8.10.

## 2. Zeroth order against the speed reduction

The thesis put the vector-to-scalar primitive on the zeroth rung ("it reconstructs the vector field only to zeroth order, so it sits on the lowest rung"). It now says what Chris said: the zeroth order is the flow itself, and the vector-to-scalar primitive is a reduction of dimension. The working distinction is the order of operations. The second-order trackers fit the vector field and then compute a scalar (D, s1) from the fit. The vector-to-scalar primitive reduces each reading to its speed first and fits that scalar, so the direction of the flow, and with it the type, is gone before any fit.

| Where | Change |
|---|---|
| Sec. 1.4 thesis statement (`ch01.py`) | Old: "A heading, or the slope of the sensed magnitude, read directly from the samples supports direction-following behaviors, which reach a target that the flow carries the cluster to and drift when asked to orbit." New: zeroth order is the measured flow at one robot or the average flow across several; it supports moving along the flow or holding station against it; moving along it reaches a target only when the flow carries the cluster there and drifts on orbits. A new sentence says that reducing the flow to its speed is a reduction of dimension and not a rung. |
| Sec. 1.5 contribution two | "tests the vector-sum and vector-to-scalar primitives ... where direction-only navigation reaches its target" became "tests two baselines ... The vector-sum primitive steers on the average flow, and the vector-to-scalar primitive reduces the flow to its speed." |
| Sec. 1.8 organization | "from direction-only primitives on hardware" became "from primitives that steer on the measured flow or its speed on hardware". |
| Sec. 3.3 ladder (`ch04.py`) | The "sits on the lowest rung" sentence is gone. The zeroth order is defined as the flow itself (the constant term of the fit). A new paragraph says the vector-to-scalar primitive is not a rung and explains why (reduce, then fit). |
| Table 3.1 | The "Zeroth, magnitude slope" row is removed. "Zeroth, sensed vector" became "Zeroth", with "moving along the flow or holding station against it; drifts on orbits". The column widths went back to 1.6/5.2 cm (Plan0.4 had widened them for the split row). Caption: the magnitude-slope sentence was replaced by "The vector-to-scalar primitive is not a row, since it reduces the field to its speed before it fits." |
| Ch. 5 (`ch05.py`) | Retitled "Zeroth-Order Baselines" to **"Zeroth-Order and Scalar Baselines"**. Sec. 5.1 "Direction-Only Navigation" became "Navigation Without the Velocity Gradient", and its intro now names vector-sum as the zeroth-order fit and the vector-to-scalar primitive as a reduction. Sec. 5.6 "Direction Without Location" became "Summary", for parallel headings with 6.8 and 7.10. |
| Sec. 5.6 text | The old first sentence, "Both primitives reached their target when the field carried the cluster there", was false for the vector-to-scalar primitive, which does not ride the flow. Rewritten: the vector-sum primitive reached its target only when the flow carried it there. The vector-to-scalar primitive reached the fixed-vortex center by descending the speed, but the speed is least at every critical point, so it cannot name the type. |
| Sec. 6.1 opener (`ch06.py`) | "direction-only primitives" became "steering on the measured flow", plus one sentence on the speed reduction; the paragraph now ends "to the coordinate and type of the critical point". |
| Sec. 8.1 (`ch08.py`) | Retitled from "One Flow at Three Orders" to "One Flow Read Three Ways". The zeroth order was never run on the gyre; the "Zeroth" row was the vector-to-scalar primitive. "Each rung of the ladder was run on this flow" became "The first- and second-order fits were both run on this flow, as was the reduction to its speed". The table header changed from Rung to Fit, with rows "Plane on the speed", "First order", "Second order", and a new caption. The figure caption "at three orders" became "at two orders", which is what the figure shows. |
| Sec. 8.2 | New paragraph: there are two ways to reach a scalar landscape, fit then reduce (the trackers) or reduce then fit (vector-to-scalar). Only the first climbs the ladder. |
| Table 8.6 (fitted against true) | Header changed from Rung to Fit. A new **Zeroth** row: steers to "wherever the measured flow leads"; true when "the flow converges on the feature, as at a sink"; fails on "the fixed vortex ... drifted outward instead of holding an orbit (Sec. 5.4)". The old Zeroth row is relabeled "Plane on the speed". |
| Sec. 8.9 | "The zeroth rung cannot say: the speed looks the same..." became "The zeroth rung cannot say, since the flow at one point carries no type, and the reduction to the speed cannot either: the speed looks the same...". |
| Abstract (`thesis_main.tex`) | "direction-only primitives reach a target the flow carries them to, but drift outward when asked to orbit" became "steering on the measured flow reaches a target only when the flow carries the cluster there, and it drifts outward when asked to orbit". |

Left as they were: the zeroth row of the SNR table (Table 8.4) and the "measured flow (order 0)" use in Table 10.1. Both are the vector-sum sense of zeroth order, so they were already right.

## 3. Hand-offs

The style guide bans forward-pointing scaffolding, so no chapter promises the next one. A chapter ends on the limit of its own rung, stated as a fact, and the next chapter opens with a backward reference to it.

| Joint | End of the earlier chapter | Start of the later chapter |
|---|---|---|
| 1 to 2 | (Sec. 1.8 organization) | New first sentence of Ch. 2: Sec. 1.3 named the critical points and separatrices. |
| 2 to 3 | New closing paragraph: the quantities are defined on the true field; a cluster has one reading per robot and must estimate derivatives from differences. | (unchanged opener: same instant, local polynomial) |
| 3 to 4 | | New opener of Ch. 4: the framework assumes readings and positions; on hardware both come from the testbed (printed floor, motion capture). |
| 4 to 5 | | New opener of Ch. 5: each robot on the testbed reads the local flow and knows its position. |
| 5 to 6 | Sec. 5.6 rewritten (above): drift and type both need location and the velocity gradient. | Sec. 6.1 opener (above). |
| 6 to 7 | New paragraph after the Sec. 6.8 summary. A first-order fit gives one velocity gradient for the whole formation. A separatrix lies along a trench of a field built from J where strain outweighs rotation (Sec. 2.5). Steering onto the trench needs the field's gradient, a second derivative, which three robots at one instant cannot supply. | Ch. 7 opener: "...from a first-order fit, which gives one velocity gradient for the whole formation ... the cluster needs the velocity gradient as it varies across its footprint." The ported Michini paragraph already says their analysis assumes a straddling start, so it was left alone. |
| 7 to 8 | New paragraph after the Sec. 7.10 summary on the cost of the curves: six robots off a conic, second-derivative noise 2.53 sigma_uv/rho^2 meeting the gyre's largest second derivative near sigma_uv = 0.007, and each tracker riding its own trench. | New first sentence of Ch. 8: Chapters 5 to 7 each tested one rung, on fields chosen for it. |
| 8 to 9 | | New first sentence of Ch. 9: the guidelines of Sec. 8.10 hold only as far as the evidence behind them. |
| 9 to 10 | | New 10.1 opens on the question of Sec. 1.3. |

## 4. The offset law (item 5)

- Sec. 3.1 adaptive navigation layer (`ch04.py`): added "The cluster controller and robot controller layers stay the same at every rung, so how the robots answer a command affects every primitive alike, whatever the order of its fit." It names no delay or dead zone, since those are defined later, in Ch. 4.
- Sec. 8.5: after the law, added "This law does not depend on the order of the fit. Every rung closes its loop through the same cluster controller and robot controller layers of Section 3.1, so the delay, lag, and dead zone of the robots enter every primitive alike."
- Ch. 8 opener: added "and it gives one law that holds at every rung alike, for the steady offset of a cluster from its target".
- Sec. 1.5 "Finally": the steady offsets moved out of the list of rung comparisons into their own sentence: "...follows one law at every rung, set by the loop and not by the fit."
- Sec. 1.8: Ch. 8 "gives the law behind the steady offsets that every rung shares".
- Abstract: the rho^-q sentence and the offset sentence were split. The second now opens "Independent of fit order," and ends "and with no loop to oppose it the same speed produced the outward drift on the testbed".
- **Not done:** the subtitle "From Hardware Testbed to Second-Order Field Structure". Correction: the title is not Chris's. It first appears in `thesis.tex` on 2026-07-10 (commit d36db4e), alongside the agent-written `Thesis_Execution_Plan.md`, whose front matter was "drafted fresh for this session". It was copied into `thesis_main.tex` on 2026-09-29. "Distributed" became "Cooperative" on 2026-11-19 at the request of `Plan0 - thesis_review.pdf`. The whole title is open for Chris to write.

## Numbers restated in new text (none new)

| Number | Source in thesis |
|---|---|
| R^2 0.96 / 0.91, 6.1 deg, 3.8% | old 10.1 (IDETC), Sec. 4.4 |
| 0.1 m (sinking vortex), 0.2 m (vector-to-scalar) | Sec. 5.4 |
| 459 runs, 0.05 m, 99%, 91%, 0.034 m, 0.20 m, 0.10 m | Sec. 6.8 summary |
| flat in radius, within 6% of norm(J^-1) sigma/sqrt(3) | Sec. 8.4 |
| kappa 8.26 and 1.41 | Sec. 8.3, Table 8.3 |
| rho^-2 transverse error | Sec. 8.4 |
| sigma_uv = 0.01, 62% | Secs. 7.8.3 and 8.4 |
| 2.53 sigma_uv/rho^2, sigma_uv = 0.007 | Secs. 7.2.2 and 7.8.3 |
