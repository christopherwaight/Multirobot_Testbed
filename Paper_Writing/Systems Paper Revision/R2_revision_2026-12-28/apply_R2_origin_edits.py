"""Second set of round 2 paper edits (2026-12-29): the attraction runs are scored against the OptiTrack origin.
Runs after apply_R2_edits.py. Each old text must match exactly once, or nothing is written.

python3 apply_R2_origin_edits.py                check the matches only
python3 apply_R2_origin_edits.py --apply        edit the paper in this folder and swap in the new Fig. 6
python3 apply_R2_origin_edits.py --to DIR       write the edited paper and Fig. 6 to DIR instead (trial build)
Numbers: analysis/hardware/score_hardware.py, centre_check.py and analysis/simulation/paired_runs.py.
"""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE / "cwaight_systems_paper_revised"
TEX = "cwaight_systems_paper_with_revisions.tex"
FIG6 = HERE.parents[2] / "analysis" / "hardware" / "figures" / "fig_hw_attraction.pdf"

EDITS = [
    # Abstract and conclusion
    (r"\rev{99}\% (saddle) and \rev{91}\% (vortex) of three-robot trials and in \rev{100}\% of four-robot vortex trials, with mean errors of \rev{0.034}~m or less.",
     r"\rev{99}\% (saddle) and \rev{86}\% (vortex) of three-robot trials and in \rev{100}\% of four-robot vortex trials, with mean errors of \rev{0.037}~m or less."),
    (r"\rev{99}\% of saddle and \rev{91}\% of vortex trials with three robots and in every vortex trial with four, with mean errors of \rev{0.034}~m or less.",
     r"\rev{99}\% of saddle and \rev{86}\% of vortex trials with three robots and in every vortex trial with four, with mean errors of \rev{0.037}~m or less."),
    # Comments 1 to 3, shortened
    (r"Each robot carries its own sensor, as separate vehicles in the field would, so measurement noise is independent across robots; a shared calibration error is instead a fixed distortion (Section~VI-A).",
     r"Each robot is a separate vehicle with its own sensor, so measurement noise is independent across robots."),
    (r"This limit applies for $\Delta t/4 \le L + \tau \le \Delta t$, a total delay between a quarter and all of one sampling period; here it is $0.75\,\Delta t$.",
     r"This limit applies for $\Delta t/4 \le L + \tau \le \Delta t$; here $L + \tau = 0.75\,\Delta t$."),
    (r"within about $6^\circ$ of the imaginary or real axis, a design tolerance of 10\% of its magnitude, as a center or a node. A wider band would catch more noisy centers but absorb weak spirals, and noise",
     r"within about $6^\circ$ of the imaginary or real axis (10\% of its magnitude) as a center or a node. A wider band would absorb weak spirals, and noise"),
    # Sec. V-B: what p* is on hardware
    (r"Every trial is scored with the metrics of Section~\ref{sec:metrics}.",
     r"Every trial is scored with the metrics of Section~\ref{sec:metrics}. In attraction, $\mathbf{p}^*$ is the OptiTrack origin, which was placed on the printed critical point. For the orbits and two later saddle trials, whose maps lay elsewhere, it is fitted to the readings."),
    # Sec. V-C
    (r"\rev{99}\% of the saddle trials and \rev{91}\% of the vortex trials at the 0.05~m threshold, and in \rev{80}\% and \rev{39}\% at 0.03~m.",
     r"\rev{99}\% of the saddle trials and \rev{86}\% of the vortex trials at the 0.05~m threshold, and in \rev{76}\% and \rev{34}\% at 0.03~m."),
    (r"In the vortex field, bias was \rev{0.007}~m with precision of \rev{0.036}~m. In the saddle field, bias was \rev{0.002}~m with",
     r"In the vortex field, bias was \rev{0.018}~m with precision of \rev{0.036}~m. In the saddle field, bias was \rev{0.007}~m with"),
    (r"With four robots in the vortex, \rev{100}\% of trials ended within 0.05~m and \rev{99}\% within 0.03~m. Precision improved to \rev{0.014}~m from \rev{0.036}~m with three, and the localization error to \rev{0.011}~m from \rev{0.015}~m. In geometry, the fourth reading lowers $c_w$ in (\ref{eq:cov}) at $\mathbf{p}^*$ from $1/3$ to $1/4$; in size, the square's larger radius in these runs, $R = \rev{0.17}$~m against \rev{0.15}~m, raises the curvature term of (\ref{eq:bound}). Varied one at a time on the reconstructed vortex, within 3~cm of $\mathbf{p}^*$ and averaged over heading, the fourth robot lowers the localization error by \rev{3} to \rev{4}~mm, and the change in radius moves it by less than \rev{1}~mm.",
     r"With four robots in the vortex, in a separate session, \rev{100}\% of trials ended within 0.05~m and \rev{80}\% within 0.03~m. Precision improved to \rev{0.014}~m from \rev{0.036}~m with three, while the bias (\rev{0.021}~m) and localization error (\rev{0.024}~m) stayed similar, because averaging readings does not remove a fixed distortion. The fourth reading lowers $c_w$ in (\ref{eq:cov}) at $\mathbf{p}^*$ from $1/3$ to $1/4$, and a larger $R$ raises the curvature term of (\ref{eq:bound}). In simulation near $\mathbf{p}^*$ on the reconstructed vortex, the fourth robot lowers the localization error by \rev{3} to \rev{4}~mm, and changing $R$ from \rev{0.15} to \rev{0.17}~m moves it by under \rev{1}~mm."),
    # Table III(a)
    (r"Bias (mm) & 7 & 4 & 2 & -- \\", r"Bias (mm) & 18 & 21 & 7 & -- \\"),
    (r"34$\pm$14 & 13$\pm$7 & 23$\pm$9 & -- \\", r"37$\pm$17 & 23$\pm$9 & 24$\pm$10 & -- \\"),
    (r"Loc.\ error (mm) & 15 & 11 & 14 & -- \\", r"Loc.\ error (mm) & 28 & 24 & 18 & -- \\"),
    (r"$T_{\mathrm{conv}}$ (s) & 3.9 & 2.8 & 3.4 & -- \\", r"$T_{\mathrm{conv}}$ (s) & 3.6 & 2.7 & 3.3 & -- \\"),
    (r"39/69/91 & 99/100/100 & 80/98/99 & -- \\", r"34/60/86 & 80/90/100 & 76/98/99 & -- \\"),
    (r"22/19 & 22/18 & 22/26 & -- \\", r"22/18 & 22/19 & 22/26 & -- \\"),
    # Sec. VI-A
    (r"\rev{0.026}~m against \rev{0.023}~m, while the hardware vortex ends \rev{1.2} to \rev{1.6}~cm farther from $\mathbf{p}^*$ with three robots and \rev{0.5} to \rev{0.9}~cm closer with four (Table",
     r"\rev{0.026}~m against \rev{0.024}~m, while the hardware vortex ends \rev{1.5} to \rev{1.8}~cm farther from $\mathbf{p}^*$ with three robots and \rev{0.1} to \rev{0.5}~cm farther with four (Table"),
    # Sec. VI-D
    (r"The static printed field approach enables precise ground truth validation but does not advect the robots:",
     r"The static printed field gives a known, fixed critical point but does not advect the robots:"),
    # Formation size: always R (Sec. II-B), and "footprint" for the area the cluster covers
    (r"can approximate the vector field components across the cluster's spatial extent using linear planar models:",
     r"can approximate the vector field components across the cluster's footprint using linear planar models:"),
    (r"grows with the square of the formation size, and larger formations",
     r"grows with $R^2$, and larger formations"),
    # Sec. IV-C, Chris's wording
    (r"Every trial started with all robots inside it converged to the target.",
     r"When all three robots started inside the diamond, the cluster always reached the target."),
    # Restored: the first pass had cut this to "any other type"
    (r"locates it as well as any other type.",
     r"locates it as well as any other critical point."),
    # Space: Sec. V-B already gives the 200 to 300 cycles at 10 Hz
    (r"For each radius, the orbital controller (\ref{eq:11}) was run for \rev{200 to 300} cycles at 10~Hz, and the mean radial error",
     r"For each radius, the mean radial error"),
    # Space: paragraphs whose last line held only a word or two
    (r"printing and sensing errors distort the field the robots read, identically on every pass.",
     r"printing and sensing errors distort the field identically on every pass."),
    (r"would be trailed by that speed divided by $gk$.",
     r"would be trailed by that speed over $gk$."),
    (r"which is passed to the cluster space controller for transformation into individual robot commands.",
     r"which the cluster space controller transforms into individual robot commands."),
    (r"We evaluate (\ref{eq:9}) directly, without a conditioning threshold, to show the baseline estimator alone.",
     r"We use (\ref{eq:9}) without a conditioning threshold to show the baseline estimator alone."),
]

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--to", type=Path)
args = ap.parse_args()

text = (PAPER / TEX).read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches, nothing written: {old[:90]}")
    text = text.replace(old, new)
print(f"{len(EDITS)} edits match")
out = PAPER if args.apply else args.to
if out:
    (out / TEX).write_text(text)
    shutil.copy(FIG6, out / "fig_hw_attraction_2026.pdf")
    print("written to", out)
