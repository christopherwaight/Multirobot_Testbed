"""Noise wording after the 2 mm/s campaign (study_full_noise.csv, full_noise_failures.csv).

    python3 apply_noise_wording.py --out PATH   write an edited copy
    python3 apply_noise_wording.py --apply      edit ten_robot_paper.tex
"""
import argparse
from pathlib import Path

TEX = Path(__file__).resolve().parent.parent / "ten_robot_paper.tex"

EDITS = [
# Abstract: the eddy controller succeeded in 92 of 100 runs, so success did not hold.
(r"""it. Success held up to a reading noise of 2~mm/s for the eddy and the front,
and it was more sensitive for the strain trench.""",
 r"""it. At a reading noise of 2~mm/s, 100\% of the runs succeeded on the front, 92\%
on the eddy, and 73\% on the strain trench."""),
# That run was outside for 0.3 s, by 0.0026 m.
(r"""later left it, one held it just outside the tolerance, and two that started""",
 r"""later left it, one held it but was 0.003~m outside the tolerance for 0.3~s, and two that started"""),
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
