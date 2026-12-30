"""
Queued results for ten_robot_paper.tex (2026-12-29). APPLIED 2026-12-29; kept as a record.

Each entry replaces one exact piece of text. Nothing is written if any piece
is missing or repeated. The evidence is in results_batch_2026-12-29.md.

  python3 Queued_Edits/apply_results_batch.py --out /some/preview.tex
  python3 Queued_Edits/apply_results_batch.py --apply
"""
import argparse
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "ten_robot_paper.tex"

EDITS = [
(r"% \todo{} marks every placeholder. No measured result is typed in this file yet.",
 r"% \todo{} marks every placeholder."),

(r"\todo{One or two sentences of closed-loop results.}",
 r"""In 270 noise-free simulated runs every cluster reached its feature and held
it. Success held up to a reading noise of 2~mm/s for the eddy and the front,
and it was more sensitive for the strain trench."""),

(r"reproduce the field \todo{rms error of each}.",
 r"""reproduce the field, with an rms error of 0.027~s$^{-1}$ for the quadratic fit
and 0.0015~s$^{-1}$ for the cubic fit."""),

(r"""\todo{Setup: robot model, formation radius, gains, field parameters, noise.}
""",
 r"""Each robot follows the model identified on hardware in \cite{5}, with command
gain 0.86, input delay 0.055~s, time constant 0.02~s, dead zone 0.025~m/s, and
speed limit 0.3~m/s. The gains are $k = 1$~s$^{-1}$ and $v_r = 0.05$~m/s. The
formation radius is 0.15~m on the double gyre and 0.30~m on the other two
fields. The eddy has $\omega_0 = 0.4$~s$^{-1}$ and $\sigma = 0.4$~m in a stream
of 0.10~m/s, and the front has $a = 0.2$~s$^{-1}$ and $w = 0.4$~m in a stream of
0.12~m/s. Every run lasts 60~s, starts at a random heading, and has no noise.
"""),

(r"$s_1$ & \todo{7 fixed} & \todo{10 per start} & Rotating \\",
 r"$s_1$ & 7 fixed & 10 per start & $\pm 0.18$ rad/s \\"),
(r"Eddy & \todo{random} & \todo{100} & Fixed \\", r"Eddy & Within 0.8 m & 100 & Fixed \\"),
(r"Front & \todo{random} & \todo{100} & Fixed \\", r"Front & Within 0.8 m & 100 & Fixed \\"),

(r"""\todo{Tolerances and
hold times.}""",
 r"""The
tolerance is 0.06~m over the last 2~s for $s_1$ and 0.05~m over the last 10~s
for the other two."""),

(r"\todo{Noise levels, rates, and run counts.}",
 r"""Each noise level has 21 runs per controller, and the observer study has six
rates up to 0.18~rad/s."""),

(r"""Fig.~\ref{fig:results} shows the path of every run. \todo{Results table and
paragraphs are queued in Queued\_Edits/results\_batch\_2026-12-29.md.}
""",
 r"""Every run succeeded (Table~\ref{tab:results}, Fig.~\ref{fig:results}). The
eddy and front clusters settle 0.017 and 0.018~m from their features. This
offset comes mostly from the command gain of 0.86, which leaves part of the
stream uncorrected.

\begin{table}[!t]
    \centering
    \caption{Noise-free results. Median (interquartile range; maximum).}
    \label{tab:results}
    \footnotesize
    \setlength{\tabcolsep}{3pt}
    \begin{tabular}{llll}
    \hline
    & \textbf{Success} & \textbf{Settling time (s)} & \textbf{RMS error, last 10 s (m)} \\
    \hline
    $s_1$ & 70/70 & 9.2 (5.0--16.2; 17.7) & 0.010 (0.007--0.013; 0.024) \\
    Eddy & 100/100 & 3.1 (2.5--3.6; 4.6) & 0.017 (0.017--0.017; 0.017) \\
    Front & 100/100 & 2.4 (1.6--3.1; 4.8) & 0.018 (0.018--0.019; 0.020) \\
    \hline
    \end{tabular}
\end{table}

The $s_1$ clusters crossed the origin with at most 0.018~m of sideways motion.
Crossing does not depend on the formation or on a perturbation. Rigid
formations with three triangle rotations, radii of 0.10 and 0.15~m, and two
rotated pentagons crossed in all 240 runs, including one placed symmetrically
on the separatrix. At a radius of 0.20~m, the 12 runs that started 0.15~m from
the upstream saddle held that saddle instead.

All three controllers tolerate noise up to a point (Fig.~\ref{fig:noise}). The
eddy and front controllers succeeded in every run up to 2~mm/s. At 5~mm/s the
eddy controller succeeded in 1 of 21 runs and the front controller in 19. The
$s_1$ controller lost 2 of 21 runs at 0.5~mm/s, both from the start 0.15~m from
the upstream saddle, and 5 of 21 at 2~mm/s.

The cubic fit does not make the controllers more tolerant of noise overall. The
quadratic controllers did as well or better on $s_1$ and the eddy at every
noise level, and worse on the front above 2~mm/s. The benefit of the measured
curvature is that nothing is tuned to the feature. When the eddy or the front
is weakened to a quarter of its strength, the cubic controllers settle in the
same 3.1 and 2.4~s, while the quadratic controllers tuned at full strength fail
in all 42 runs. Tuned to the weak feature instead, they succeed at every
strength, so the quadratic fit is sufficient when the weakest feature is known
in advance.

Observers agree on the feature and nearly agree on the path. With ideal robots,
the path under a rotating observer stays within 0.021~m of the path under a
fixed one, with a median largest distance of 0.008~m, and ends within 0.001~m
of the same point. With the hardware model the ends differ by up to 0.026~m,
because the dead zone stops the cluster short of the saddle when the observer
is fixed.
"""),

(r"\todo{One sentence of results.}",
 r"""Every noise-free run reached its feature, and the measured curvature
removed the need to tune the controllers to the strength of the eddy or the
front."""),
]


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--apply", action="store_true")
    target.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = TEX.read_text()
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"found {text.count(old)} times, nothing written: {old[:70]!r}")
        text = text.replace(old, new)
    (TEX if args.apply else args.out).write_text(text)


if __name__ == "__main__":
    main()
