"""Follow-up to apply_accuracy_batch.py, after the 2 mm/s rows joined the table.

    python3 apply_followup_batch.py --out PATH   write an edited copy
    python3 apply_followup_batch.py --apply      edit ten_robot_paper.tex
"""
import argparse
from pathlib import Path

TEX = Path(__file__).resolve().parent.parent / "ten_robot_paper.tex"

EDITS = [
# The 21-run comparison read as if the cubic eddy controller never fails at 2 mm/s.
(r"""strength without noise, but at 2~mm/s and full strength they lose 3 of 21 eddy
runs and 2 of 21 front runs, where the cubic controllers lose none.""",
 r"""strength without noise, but at 2~mm/s and full strength they succeed in 18 of 21
eddy runs and 19 of 21 front runs, against 92 and 100 of 100 for the cubic
controllers."""),
# Figure widths, to return to six pages.
(r"width=\columnwidth]{figures/control_architecture.png}",
 r"width=0.75\columnwidth]{figures/control_architecture.png}"),
(r"width=0.84\textwidth]{figures/results.pdf}",
 r"width=0.72\textwidth]{figures/results.pdf}"),
]

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path)
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()

text = TEX.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"found {text.count(old)} times, nothing written: {old[:60]!r}")
    text = text.replace(old, new)
if args.apply:
    TEX.write_text(text)
elif args.out:
    args.out.write_text(text)
