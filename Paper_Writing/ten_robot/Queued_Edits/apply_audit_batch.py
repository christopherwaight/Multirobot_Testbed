"""Second accuracy audit of ten_robot_paper.tex (2026-12-29). Reasons are in audit_batch_2026-12-29.md.

    python3 apply_audit_batch.py --out PATH   write an edited copy
    python3 apply_audit_batch.py --apply      edit ten_robot_paper.tex
"""
import argparse
from pathlib import Path

TEX = Path(__file__).resolve().parent.parent / "ten_robot_paper.tex"

EDITS = [
# 1. The 42 "failures" are steady holds just outside the tolerance
(r"""When the eddy or the front
is weakened to a quarter of its strength, the cubic controllers settle in the
same 3.1 and 2.4~s, while the quadratic controllers tuned at full strength fail
in all 42 runs. Tuned to the weak feature instead, they succeed at every
strength without noise, but at 2~mm/s and full strength they succeed in 18 of 21
eddy runs and 19 of 21 front runs, against 92 and 100 of 100 for the cubic
controllers.""",
 r"""Without noise, when the eddy or the front
is weakened to a quarter of its strength, the cubic controllers settle in the
same 3.1 and 2.4~s. The quadratic controllers tuned at full strength still hold
the feature, but at median distances of 0.076 and 0.066~m, so all 42 runs miss the
0.05~m tolerance. Tuned to the weak feature instead, they succeed at every
strength without noise and settle closer at full strength, at 0.005 and 0.009~m.
At 2~mm/s and full strength, however, they succeed in 18 and 19 of 21 runs, against
all 21 for the cubic controllers from the same starts."""),
# 2. The simulated formation is never disturbed
(r"""and a formation with exactly ten robots cannot lose one.""",
 r"""and a formation with exactly ten robots cannot lose one. The simulated robots are
identical and know their positions exactly, so the formation never deforms, and
neither position noise nor formation error is tested."""),
# 3. Where the tangent rule holds
(r"""and $\mathbf{n}$ is the other
eigenvector.""",
 r"""and $\mathbf{n}$ is the other
eigenvector. On the double gyre this rule picks the separatrix direction only where
$|x| + |y| < \tfrac{1}{2}$~m, which contains every start used here."""),
# 4. Far from the feature the step is not always rho
(r"""and farther away only its direction is used.""",
 r"""and farther away it is only a step of at most $\rho$ toward the feature."""),
(r"""while (\ref{eq:distance}) returns $\rho$.""",
 r"""while (\ref{eq:distance}) returns a step of length $\rho$."""),
# 5. What the noise failures were scored over
(r"""by at most 0.015~m, for no more than 0.6~s.
Of the 19 $s_1$ failures, 16 reached the downstream saddle and later left it.""",
 r"""by at most 0.015~m, for no more than 0.6~s of the last 10~s.
Of the 19 $s_1$ failures, 16 reached the downstream saddle and later left it, so
this count depends on the 60~s length of the runs."""),
# 6. Crossing was not independent of the formation at 0.20 m
(r"""Crossing did not depend on the formation or on a perturbation.""",
 r"""At radii up to 0.15~m, crossing did not depend on the formation or on a perturbation."""),
# 7. Proposition 4 compares errors at one position
(r"""does not change the error $\mathbf{e}$ of
its controller.""",
 r"""does not change the error $\mathbf{e}$ that
its controller computes at a given position."""),
# 8. The lag U/k is for a command gain of 1
(r"""With $k\,\mathbf{e}$ alone, the cluster
would trail the eddy by""",
 r"""With $k\,\mathbf{e}$ alone, even ideal
robots would trail the eddy by"""),
# 9. Extra robots on a ring still average noise
(r"""so robots beyond the seventh on one ring add nothing.""",
 r"""so robots beyond the seventh on one ring add no new equations."""),
# Layout only, to stay at six pages: the tighter biography spacing used before the last cuts
(r"""\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{figures/cwaight.jpg}}]""",
 r"""\vspace{-2.5\baselineskip}
\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{figures/cwaight.jpg}}]"""),
(r"""\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{figures/ckitts.png}}]""",
 r"""\vspace{-2.5\baselineskip}
\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{figures/ckitts.png}}]"""),
]

parser = argparse.ArgumentParser()
target = parser.add_mutually_exclusive_group(required=True)
target.add_argument("--out", type=Path)
target.add_argument("--apply", action="store_true")
args = parser.parse_args()

text = TEX.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"found {text.count(old)} times, nothing written: {old[:60]!r}")
    text = text.replace(old, new)
(TEX if args.apply else args.out).write_text(text)
