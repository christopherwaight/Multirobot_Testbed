"""Queued paper edits for round 2 (Reviewer 1). Each old text must match exactly once, or nothing is written.

python3 apply_R2_edits.py                check the matches only
python3 apply_R2_edits.py --apply        edit the paper in this folder and swap in the new Fig. 6
python3 apply_R2_edits.py --to DIR       write the edited paper and Fig. 6 to DIR instead (trial build)
"""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE / "cwaight_systems_paper_revised"
TEX = "cwaight_systems_paper_with_revisions.tex"
FIG6 = HERE.parents[2] / "analysis" / "hardware" / "figures" / "fig_hw_attraction.pdf"
BIO = [r"\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{fig1.jpg}}]",
       r"\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{ckitts.png}}]"]

EDITS = [
    # Comment 1, Sec. II-B
    (r"Each robot carries its own sensor, so measurement noise is independent across robots.",
     r"Each robot carries its own sensor, as separate vehicles in the field would, so measurement noise is independent across robots; a shared calibration error is instead a fixed distortion (Section~VI-A)."),
    # Comment 2, Sec. III-D
    (r"For $f \ge 1/4$, the first condition binds; since",
     r"For $1/4 \le f \le 1$, a total delay between a quarter and all of one sampling period (here $f = 0.75$), the first condition binds; since"),
    # Comment 3, Sec. IV-E
    (r"The classifier counts an eigenvalue pair within about $6^\circ$ of the imaginary or real axis as a center or a node, but noise",
     r"The classifier was designed with a small tolerance: an eigenvalue pair whose distance from the imaginary or real axis is at most 10\% of its magnitude, about $6^\circ$, counts as a center or a node, but noise"),
    # Comment 4, Sec. V-C, V-B, VI-A, Table III(a)
    (r"\rev{65}\% within 0.03~m. Precision improved to \rev{0.014}~m from \rev{0.036}~m with three, but the bias of \rev{0.024}~m matched the localization error of \rev{0.025}~m.",
     r"\rev{99}\% within 0.03~m. Precision improved to \rev{0.014}~m from \rev{0.036}~m with three, and the localization error to \rev{0.011}~m from \rev{0.015}~m. The fourth reading lowers $c_w$ in (\ref{eq:cov}) at $\mathbf{p}^*$ from $1/3$ to $1/4$, while the square's larger radius, $R = \rev{0.17}$~m against \rev{0.15}~m, raises the curvature term of (\ref{eq:bound}). The matched simulations show little net effect of geometry or size, localizing to \rev{8}~mm with either formation."),
    (r"held a mean side of about \rev{0.3}~m.",
     r"held a mean side of \rev{0.26}~m in vortex attraction and \rev{0.30}~m otherwise."),
    (r"Every trial is scored with the metrics of Section~\ref{sec:metrics}.",
     r"Every trial is scored with the metrics of Section~\ref{sec:metrics}, with $\mathbf{p}^*$ the zero of an affine field fitted to the robots' own readings."),
    (r"ends \rev{0.4} to \rev{1.6}~cm farther from $\mathbf{p}^*$ (Table",
     r"ends \rev{1.2} to \rev{1.6}~cm farther from $\mathbf{p}^*$ with three robots and \rev{0.5} to \rev{0.9}~cm closer with four (Table"),
    (r"Bias (mm) & 7 & 24 & 2", r"Bias (mm) & 7 & 4 & 2"),
    (r"34$\pm$14 & 26$\pm$9", r"34$\pm$14 & 13$\pm$7"),
    (r"Loc.\ error (mm) & 15 & 25", r"Loc.\ error (mm) & 15 & 11"),
    (r"39/69/91 & 65/86/100", r"39/69/91 & 99/100/100"),
    (r"23/19 & 22/19 & 23/26", r"22/19 & 22/18 & 22/26"),
    # Space: two repeated passages, four figures, the gap above the two biographies
    (r" To uniquely determine three unknowns requires at least three equations. Therefore: three robots are the minimum required for critical point estimation.",
     r" Three unknowns require at least three equations, hence three robots."),
    ("Following the test plan, \\rev{80} vortex and \\rev{80} saddle trials with three robots and \\rev{79} vortex trials with four were analyzed. Due to file management errors, one four-robot vortex trial was lost.\n\n", ""),
    (r"and \rev{79} vortex trials with four.", r"and \rev{79} vortex trials with four (one file was lost)."),
    (r"[width=0.58\columnwidth]{testbed_with_four.png}", r"[width=0.58\columnwidth,trim=0 10 0 75,clip]{testbed_with_four.png}"),
    (r"[width=\columnwidth]{fig_limit_cycle_2026.pdf}", r"[width=0.9\columnwidth]{fig_limit_cycle_2026.pdf}"),
    (r"[width=0.90\columnwidth]{fig_nonlinear_triangles_2026.pdf}", r"[width=0.84\columnwidth]{fig_nonlinear_triangles_2026.pdf}"),
    (r"[width=0.85\columnwidth]{fig_reconstruction_3x2_2026.png}", r"[width=0.78\columnwidth]{fig_reconstruction_3x2_2026.png}"),
] + [(b, "\\vspace{-2\\baselineskip}\n" + b) for b in BIO]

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
