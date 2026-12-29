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

EDITS = [
    # Comment 1, Sec. II-B
    (r"Each robot carries its own sensor, so measurement",
     r"Each robot carries its own sensor, as separate vehicles in the field would, so measurement"),
    (r"independent across robots. For zero-mean",
     r"independent across robots; a shared calibration error is instead a fixed distortion (Section~VI-A). For zero-mean"),
    # Comment 2, Sec. III-D
    (r"With $f = (L + \tau)/\Delta t$, for each axis",
     r"With $f = (L + \tau)/\Delta t \le 1$, for each axis"),
    ('\\end{equation}\nFor $g = 0.86$ and $L + \\tau = 0.075$~s, the upper bound',
     '\\end{equation}\nThis limit applies for $\\Delta t/4 \\le L + \\tau \\le \\Delta t$, a total delay between a quarter and all of one sampling period; here it is $0.75\\,\\Delta t$. For $g = 0.86$ and $L + \\tau = 0.075$~s, the upper bound'),
    # Comment 3, Sec. IV-E
    (r"The classifier counts an eigenvalue pair within about $6^\circ$ of the imaginary or real axis as a center or a node, but noise still moves",
     r"The classifier counts an eigenvalue pair within about $6^\circ$ of the imaginary or real axis, a design tolerance of 10\% of its magnitude, as a center or a node. A wider band would catch more noisy centers but absorb weak spirals, and noise still moves"),
    # Comment 4, Sec. V-C, VI-A, Table III(a)
    (r"\rev{65}\% within 0.03~m. Precision improved to \rev{0.014}~m from \rev{0.036}~m with three, but the bias of \rev{0.024}~m matched the localization error of \rev{0.025}~m.",
     r"\rev{99}\% within 0.03~m. Precision improved to \rev{0.014}~m from \rev{0.036}~m with three, and the localization error to \rev{0.011}~m from \rev{0.015}~m. In geometry, the fourth reading lowers $c_w$ in (\ref{eq:cov}) at $\mathbf{p}^*$ from $1/3$ to $1/4$; in size, the square's larger radius in these runs, $R = \rev{0.17}$~m against \rev{0.15}~m, raises the curvature term of (\ref{eq:bound}). Varied one at a time on the reconstructed vortex, within 3~cm of $\mathbf{p}^*$ and averaged over heading, the fourth robot lowers the localization error by \rev{3} to \rev{4}~mm, and the change in radius moves it by less than \rev{1}~mm."),
    (r"ends \rev{0.4} to \rev{1.6}~cm farther from $\mathbf{p}^*$ (Table",
     r"ends \rev{1.2} to \rev{1.6}~cm farther from $\mathbf{p}^*$ with three robots and \rev{0.5} to \rev{0.9}~cm closer with four (Table"),
    (r"Bias (mm) & 7 & 24 & 2",
     r"Bias (mm) & 7 & 4 & 2"),
    (r"34$\pm$14 & 26$\pm$9",
     r"34$\pm$14 & 13$\pm$7"),
    (r"Loc.\ error (mm) & 15 & 25",
     r"Loc.\ error (mm) & 15 & 11"),
    (r"39/69/91 & 65/86/100",
     r"39/69/91 & 99/100/100"),
    (r"23/19 & 22/19 & 23/26",
     r"22/19 & 22/18 & 22/26"),
    # Space: run counts repeated from V-B, two figures 5% smaller, four short last lines
    ('Following the test plan, \\rev{80} vortex and \\rev{80} saddle trials with three robots and \\rev{79} vortex trials with four were analyzed. Due to file management errors, one four-robot vortex trial was lost.\n\n',
     r""),
    (r"and \rev{79} vortex trials with four.",
     r"and \rev{79} vortex trials with four (one file was lost)."),
    (r"[width=0.58\columnwidth]{testbed_with_four.png}",
     r"[width=0.55\columnwidth]{testbed_with_four.png}"),
    (r"[width=\columnwidth]{fig_limit_cycle_2026.pdf}",
     r"[width=0.95\columnwidth]{fig_limit_cycle_2026.pdf}"),
    (r"In the vortex field, systematic bias was \rev{0.007}~m with precision of \rev{0.036}~m. In the saddle field, systematic bias",
     r"In the vortex field, bias was \rev{0.007}~m with precision of \rev{0.036}~m. In the saddle field, bias"),
    (r"any other critical point.",
     r"any other type."),
    (r"The coefficients are determined by solving the linear systems:",
     r"The coefficients solve the linear systems:"),
    (r"Every trial initialized with all three robots inside the diamond converged to the target.",
     r"Every trial started with all robots inside it converged to the target."),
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
