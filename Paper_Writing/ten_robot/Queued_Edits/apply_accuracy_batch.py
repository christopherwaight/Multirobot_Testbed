r"""
Queued accuracy fixes for ten_robot_paper.tex (2026-12-29). NOT APPLIED YET.

Each entry replaces one exact piece of text. Nothing is written if any piece
is missing or repeated. The reason for each edit is in
accuracy_batch_2026-12-29.md, under the same number.

  python3 Queued_Edits/apply_accuracy_batch.py --out /some/preview.tex
  python3 Queued_Edits/apply_accuracy_batch.py --apply
"""
import argparse
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "ten_robot_paper.tex"

ACCURACY = [
# 1. Abstract: the gyre is steady
(r"the trench of the smaller strain eigenvalue of a double gyre.",
 r"the trench of the smaller strain eigenvalue of a steady double gyre."),

# 2. Eddy: the core does not grow
(r"of peak vorticity $\omega_0$ and core size", r"of peak vorticity $\omega_0$ and fixed core size"),

# 3. Front: d has a sign
(r"""is the
distance from the drifting front.""", r"""is the
signed distance from the drifting front."""),

# 4. Gyre: A was never given, and the two halves act differently
(r"""with $x_f = x + 1$ and
$y_f = y + \tfrac{1}{2}$,""",
 r"""with $A = 0.1$~m$^2$/s,
$x_f = x + 1$, and $y_f = y + \tfrac{1}{2}$,"""),
(r"""$s_1 = -\pi^2 A\,|\cos\pi x_f \cos\pi y_f|$. The trench has""",
 r"""$s_1 = -\pi^2 A\,|\cos\pi x_f \cos\pi y_f|$. The compression runs across the
separatrix for $y > 0$ and along it for $y < 0$, so the upper half attracts
nearby water and the lower half repels it. The trench has"""),

# 5. The rms errors depend on the radius, and "This holds for any flow" also covered the cubic fit, which is false
(r"cluster is placed at every point", r"cluster of radius 0.15~m is placed at every point"),
(r"""$s_1$ that slopes along the separatrix and is flat across it, while the cubic
fit recovers the trench. This holds for any flow.""",
 r"""$s_1$ that slopes along the separatrix and is nearly flat across it, while the
cubic fit recovers the trench. The quadratic fit loses the trench in any flow."""),

# 6. Proposition 1: the minimum is local
(r"""A concave function has no strict minimum along
any line, and a trench is a strict minimum along the line across it.""",
 r"""A concave function has no strict local minimum
along any line, and a trench is a strict local minimum along the line across it."""),
(r"but it cannot tell how far away the feature is.",
 r"but one set of measurements does not tell it how far away the feature is."),

# 7. Caption of the s1 figure
(r"""The contours of the quadratic fit are
    straight, so it shows no trench.""",
 r"""The contours of the quadratic fit are
    nearly straight, so it shows no trench."""),

# 8. The coefficients are derivatives of the fit
(r"""each coefficient a derivative of the flow at
$\mathbf{p}_c$.""", r"""each coefficient a derivative of the fitted flow at
$\mathbf{p}_c$."""),

# 9. Proposition 2: ten is the count for a general flow
(r"""Ten robots are the fewest that determine a cubic vector field from one set of
simultaneous measurements.""",
 r"""Ten robots are the fewest that determine a general cubic vector field from one
set of simultaneous velocity measurements."""),
(r"here is the size of the cluster.",
 r"""here is the size of the cluster. It assumes nothing about the flow. If the flow
were known to be divergence free, 14 coefficients would remain of the 20 and
seven robots could be enough, but a convergence front is not divergence free."""),

# 10. Not every obvious formation fails
(r"""The obvious ten-robot formations fail this condition. On a ring, a cubic""",
 r"""Ten robots on one ring fail this condition, and so do nine around a center
robot. On a ring, a cubic"""),

# 11. Formation numbers, in place of the table placeholder
(r"""\todo{Table: triangle radius, rotation, smallest robot
spacing, and condition number of $\boldsymbol{\Phi}$, against the two rotated
pentagons.}""",
 r"""The triangle has half the heptagon's radius $\rho$ and is
turned by $\pi/21$ from it, which leaves $0.51\rho$ between the closest robots.
With lengths in units of $\rho$, the condition number of $\boldsymbol{\Phi}$ is
49 at every rotation of the triangle. Other formations also work: two pentagons
of radii $\rho$ and $0.6\rho$ have 44 when one is turned by $36^\circ$ but 136
when they are aligned."""),

# 12. Formation caption: the cluster center is not the centroid
(r"""Headings $\theta_i$ are from the
    $x$ axis (dotted).}""",
 r"""Headings $\theta_i$ are from the
    $x$ axis (dotted). The cluster center $(x_c, y_c)$ is $0.08\rho$ from
    $\mathbf{p}_c$.}"""),

# 13. The distance estimate carries the error of the fit
(r"""estimate. It approaches the true distance near the feature, and farther away
only its direction is used.""",
 r"""estimate. Near the feature it approaches the true distance, up to the
truncation error of the fit, and farther away only its direction is used."""),

# 14. The s1 controller's two special places
(r"""appears as a slope across it. To first order this point
is $|\hat{s}_1|/\|\mathbf{g}\|$ away.""",
 r"""appears as a slope across it. In a divergence-free flow
$s_1$ is zero there, so to first order this point is
$|\hat{s}_1|/\|\mathbf{g}\|$ away."""),
(r"trench, which is a flow saddle.", r"trench, which in the double gyre is a flow saddle."),

# 15. Eddy controller: broken sentence, and the feedforward is an estimate
(r"""\dot{\mathbf{p}}_c = k\,\mathbf{e} + \hat{\mathbf{v}}_e .
    \label{eq:eddy_control}
\end{equation}
with $\mathbf{e}$ again limited to a length $\rho$.""",
 r"""\dot{\mathbf{p}}_c = k\,\mathbf{e} + \hat{\mathbf{v}}_e ,
    \label{eq:eddy_control}
\end{equation}
where $\mathbf{e}$ is again shortened to at most $\rho$."""),
(r"""The second term is the fitted flow at the eddy center. The
eddy's own swirl is zero there, so this term is the current that carries the
eddy, and the cluster drifts with it.""",
 r"""The second term is the fitted flow at the estimated center.
The eddy's own swirl is zero at its center, so this term estimates the current
that carries the eddy, and the cluster drifts with it."""),

# 16. Front controller: the test runs every cycle, and n fails at the inflection
(r"The ride speed $v_r$ is zero until then.",
 r"""The ride speed $v_r$ is zero in any cycle that fails a test. Where the
curvature across a straight front passes through zero, $\mathbf{n}$ can point far
from the normal, but the correction never climbs the divergence, since
$\mathbf{e}\cdot\mathbf{g} \le 0$ for any $\mathbf{n}$."""),

# 17. Test plan: settings a reader needs to repeat the runs
(r"Each controller is tested in simulation on the field it was built for.",
 r"""Each controller is tested in simulation on the field it was built for. The
robots measure the flow but are not carried by it."""),
(r"""speed limit 0.3~m/s. The gains are""", r"""speed limit 0.3~m/s, at a control rate of 10~Hz. The gains are"""),
(r"""in a stream of
0.12~m/s. Every run""",
 r"""in a stream of
0.12~m/s at $60^\circ$ to the front. The peak swirl is 0.072~m/s, and the front has
$aw = 0.08$~m/s against 0.104~m/s of stream across it, so neither flow has a
critical point. The double gyre is evaluated past $|y| = \tfrac{1}{2}$, where a
cluster that holds a saddle has some of its robots. Every run"""),
(r"runs ten times from each of seven fixed starts, each time",
 r"runs ten times from each of the seven starts in Fig.~\ref{fig:results}(a), each time"),

# 18. The success rule that was actually scored
(r"""An $s_1$ run succeeds when the cluster reaches the separatrix,
rides it, and holds the downstream saddle.""",
 r"""An $s_1$ run succeeds when the centroid holds the downstream saddle."""),
(r"""tolerance is 0.06~m over the last 2~s for $s_1$ and 0.05~m over the last 10~s
for the other two.""",
 r"""tolerance on the error, the distance from the centroid to the feature, is 0.06~m
over the last 2~s for $s_1$ and 0.05~m over the last 10~s for the other two. A run
has settled once its error stays within the tolerance."""),

# 19. What the baselines are
(r"""The first adds noise to
every velocity reading.""",
 r"""The first adds zero-mean Gaussian
noise to both components of every velocity reading."""),
(r"""the six-robot tracker \todo{cite the second-order paper}, and for the eddy and the front it is
(\ref{eq:eddy_control}) and (\ref{eq:front_control}) with a curvature fixed in
advance, since a quadratic fit cannot measure it.""",
 r"""the six-robot tracker \todo{cite the second-order paper} with its own gains, which
ride at 0.091~m/s. For the eddy and the front it is (\ref{eq:eddy_control}) and
(\ref{eq:front_control}) with a curvature fixed in advance, since a quadratic fit
cannot measure it, and with the most compressive strain direction as the front
normal."""),

# 20. The steady offset, in closed form
(r"""This
offset comes mostly from the command gain of 0.86, which leaves part of the
stream uncorrected.""",
 r"""Most
of this offset comes from the command gain of 0.86, which alone leaves an error of
$0.14/(0.86\,k)$ times the stream speed. That is 0.016~m for the eddy and, with the
stream across it, 0.017~m for the front."""),

# 21. Which clusters crossed, and what the 240 runs were
(r"""The $s_1$ clusters crossed the origin with at most 0.018~m of sideways motion.
Crossing does not depend on the formation or on a perturbation. Rigid
formations with three triangle rotations, radii of 0.10 and 0.15~m, and two
rotated pentagons crossed in all 240 runs, including one placed symmetrically
on the separatrix.""",
 r"""The 40 $s_1$ clusters from S1 to S4 crossed the origin with at most 0.018~m of
sideways motion. Crossing did not depend on the formation or on a perturbation.
Rigid formations that follow every command exactly crossed in all 240 runs, with
three triangle rotations at a radius of 0.15~m, one at 0.10~m, and two rotated
pentagons, including runs placed symmetrically on the separatrix."""),

# 22. Cubic against quadratic
(r"""noise level, and worse on the front above 2~mm/s. The benefit of the measured
curvature is that nothing is tuned to the feature.""",
 r"""noise level. They did worse on the front, with 17 and 5 successes against 19 and
14 at 5 and 10~mm/s. The benefit of the measured curvature is that nothing is
tuned to the feature, since (\ref{eq:distance}) does not change when the feature
is scaled."""),
(r"""Tuned to the weak feature instead, they succeed at every
strength, so the quadratic fit is sufficient when the weakest feature is known
in advance.""",
 r"""Tuned to the weak feature instead, they succeed at every
strength without noise, but at 2~mm/s and full strength they lose 3 of 21 eddy
runs and 2 of 21 front runs, where the cubic controllers lose none. The quadratic
fit is therefore sufficient when the weakest feature is known in advance and the
noise is low."""),

# 23. Observer: size of the dead-zone effect
(r"because the dead zone stops the cluster short of the saddle",
 r"because the dead zone stops the cluster about 0.025~m short of the saddle"),

# 24. Moving gyre: report how often the saddle was reached, and the settings
(r"""with a formation
radius of 0.075~m and a correction limit of 0.12~m/s. For
$\epsilon = 0.05$, 0.10, and 0.15, the $s_1$ controller reached the downstream
saddle in 34, 21, and 2\% of trials without losing the separatrix from between
its robots once it was there. The six-robot $s_1$ tracker did so in 12, 10, and 6\%, and a
six-robot tracker of the trench of $\det\mathbf{J}$
\todo{cite the second-order paper} in 100, 95, and 76\%. The cause is the
direction of the correction and not its size. Near the crest the moving gyre
tilts the strain eigenvectors by a few degrees, so part of the steep slope along
the separatrix appears as a slope across it and pushes the cluster away.""",
 r"""with a formation
radius of 0.075~m, a gain of 3~s$^{-1}$, and a correction limit of 0.12~m/s. Both
$s_1$ trackers ride at 0.091~m/s. For $\epsilon = 0.05$, 0.10, and 0.15, the $s_1$
controller reached the downstream saddle in 100, 95, and 62\% of trials, but in
only 34, 21, and 2\% did it keep the instantaneous separatrix between its robots
once it was there. The six-robot $s_1$ tracker reached the saddle in 100, 95, and
70\% and kept the separatrix in 12, 10, and 6\%. A six-robot tracker of the trench
of $\det\mathbf{J}$ \todo{cite the second-order paper} did both in 100, 95, and
76\%. In every case at least 94\% of the losses are within 0.1~m of the crest, where
the correction points the wrong way. The moving gyre tilts the strain eigenvectors
there, by up to 3, 6, and 8$^\circ$ at 0.05~m from the crest, so part of the steep
slope along the separatrix appears as a slope across it and pushes the cluster
away."""),
]

# Fig. 1 slightly smaller, which holds the paper at six pages.
LAYOUT = [
(r"width=\columnwidth]{figures/eddy_stream.pdf}", r"width=0.92\columnwidth]{figures/eddy_stream.pdf}"),
]


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--apply", action="store_true")
    target.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = TEX.read_text()
    for old, new in ACCURACY + LAYOUT:
        if text.count(old) != 1:
            raise SystemExit(f"found {text.count(old)} times, nothing written: {old[:70]!r}")
        text = text.replace(old, new)
    (TEX if args.apply else args.out).write_text(text)


if __name__ == "__main__":
    main()
