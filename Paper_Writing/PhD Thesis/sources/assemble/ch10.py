import port
from port import P, T, write
port.PRE = 'ch10'

parts = [
T(r"""
% ===================================================================
% CHAPTER 10: CONCLUSION
% ===================================================================
\chapter{Conclusion}
\label{ch:conclusion}

\section{Summary of Contributions}
\label{sec:ch10:summary}

% New text, 2026-11-23 (Plan0.5). Replaces the IDETC conclusion and the
% ported summaries of Chapters 6 and 7, which repeated those chapters word
% for word and left out Chapter 8. Every number is restated from the
% section it cites; none is new.
This dissertation asked what a small cluster of robots can learn about a
planar vector field from one synchronized set of measurements, and how it
can steer on what it learns (Section~\ref{sec:ch1:problem}). The answer
depends on the order of the fit that the cluster makes to those
measurements. Each order gives the cluster a feature of the flow, costs it
robots, formation geometry, and noise, and holds only under a condition on
the flow.

The testbed of Chapter~\ref{ch:tools} put the zeroth and first orders on
hardware. It encodes direction in hue and magnitude in saturation on
printed floor maps, and a cross-robot neural network calibration reads
both with $R^2$ accuracies of 0.96 for direction and 0.91 for magnitude.
After preventive maintenance, a pooled recalibration read direction to
within 6.1$^\circ$ and magnitude to within 3.8\% for the trained robots
(Section~\ref{sec:ch2:calibration}). A remeasurement of the robots'
dynamics gave the delay, lag, and dead zone that the simulators of
Section~\ref{sec:ch2:simulation} reproduce.

At zeroth order the cluster steers on the flow itself, which one robot can
read and several can average (Chapter~\ref{ch:zeroth}). On the testbed the
vector-sum primitive reached the center of a sinking vortex, settling
about 0.1~m from it, because the flow carried the cluster there. On a
fixed vortex it circled the center and drifted steadily outward. The
earlier simulations had not predicted the drift, and the delay and lag of
the robots explain it. The vector-to-scalar primitive reduces the flow to
its speed, a reduction of dimension rather than a rung, and it descended
that speed to within 0.2~m of the fixed vortex center. The speed vanishes
at every critical point, however, so the reduction cannot say which type
it reached, and on the gyre cell it could not tell the center from the
saddles.

A first-order fit from three robots off a common line recovers the
velocity gradient, and with it the location and type of a critical point
(Chapter~\ref{ch:first_order}). In 459 hardware runs, the cluster
converged within 0.05~m in 99\% of saddle and 91\% of vortex trials with
three robots and in every vortex trial with four, with mean errors of
0.034~m or less. Three-robot orbit experiments held radial bias below a
quarter of the commanded radius from 0.20~m upward in both fields. Below
that the orbits stayed bounded but did not track the commanded radius, and
at 0.10~m the vortex orbit settled onto a limit cycle sized by the robots'
delay and lag. Simulations matched to each run reproduced the saddle's
attraction error and about half of the orbit fluctuation. The estimate
costs three robots, and its noise does not depend on formation size: the
scatter of the estimated critical point was flat in formation radius and
matched $\lVert\mathbf{J}^{-1}\rVert\sigma/\sqrt{3}$ to within 6\%
(Section~\ref{sec:ch8:noise_order}). It is the critical point of the flow
when the field is affine from the cluster out to that point. On the gyre
cell the field is not, and the sign of $\det\hat{\mathbf{J}}$ on the first
cycle decided which critical point the cluster reached.

A second-order fit from six robots off a common conic recovers the
velocity gradient as a field over the formation
(Chapter~\ref{ch:second_order}). On it, the $D$ tracker and the $s_1$
tracker acquire and ride the trench of their field from instantaneous
measurements, with no integration horizon and no pre-straddling. In
simulation without noise, both traverse the double-gyre separatrix from
every start and hold the downstream saddle. The $D$ tracker withstands
more measurement and position noise from every start tested, while the
$s_1$ tracker, built from objective quantities, alone holds its path under
a rotating observer. On the Santa Barbara Channel record both acquire the
dominant transport corridor, but under small changes to the start only the
$D$ tracker keeps its direction. This order costs the most. The pentagon
plus center gives $\kappa(\boldsymbol{\Phi}_2) = 8.26$, against 1.41 for
the equilateral triangle at first order, and the transverse error of both
trackers grows as $\rho^{-2}$ as the formation shrinks
(Sections~\ref{sec:ch8:geometry} and~\ref{sec:ch8:noise_order}). By
$\sigma_{uv} = 0.01$ neither tracker keeps the straddle in more than 62\%
of trials from any start. Each tracker rides the trench of its own field,
which is the separatrix only where strain outweighs rotation, and on the
bent gyre and the Bickley jet the two came apart.

The orders also meet on one flow. The gyre cell of
Chapter~\ref{ch:first_order} is one cell of the double gyre of
Chapter~\ref{ch:second_order}. On it, the curve $\det\mathbf{J} = 0$ that
bounds the first-order basins touches the separatrix at the crest, where
the Newton step of the $D$ tracker stalls
(Section~\ref{sec:ch8:one_flow}). The $D$ tracker also carries the lower
orders inside it. It signs its direction against the measured flow, and it
latches the attraction law of Chapter~\ref{ch:first_order} once its fit
holds a saddle (Section~\ref{sec:ch8:nesting}). One law holds at every
order alike. A cluster settles off its target by the speed its loop does
not cancel divided by the loop gain, from the friction ring of the
attraction law to the limit cycle of the orbit, and with no radial loop
the same speed produced the outward drift on the testbed
(Section~\ref{sec:ch8:offsets}).
"""),

T(r"""
% New text. Primitive library, moved from Chapter 8 on 2026-09-30.
Table~\ref{tab:ch10:library} collects every primitive in this
dissertation with its fit order, the smallest cluster it was run with,
the quantity it steers on, its stability result, how it was verified, and
the lower rungs it calls on. The robot counts are the smallest clusters
with which each primitive was run and, for the fits, the minimum for an
unrestricted fit of that order from one set of instantaneous measurements;
they are not minimums for navigation in general.

\begin{table}[htbp]
\centering
\footnotesize
\caption{Primitive library. Stability entries are as stated in the
chapter that defines each primitive, and each is local and conditional on
the assumptions stated there. The vector-to-scalar primitive fits no order
of the vector field: it reduces each reading to its speed and fits a plane
to that scalar.}
\label{tab:ch10:library}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{1.7cm} c c >{\raggedright\arraybackslash}p{2.3cm} >{\raggedright\arraybackslash}p{3.1cm} >{\raggedright\arraybackslash}p{2.9cm} >{\raggedright\arraybackslash}p{2.1cm}}
\hline
Primitive & Order & Robots & Steers on & Stability & Verification & Uses \\
\hline
Vector-sum & 0 & 3 & mean sensed vector & none stated & hardware, fixed and sinking vortex, 10 runs each & none \\
Vector-to-scalar & none & 3 & slope of the sensed magnitude & none stated & hardware, fixed vortex, 10 runs plus randomized starts & none \\
Attraction & 1 & 3 & $\hat{\mathbf{p}}^* = -\hat{\mathbf{J}}^{-1}\hat{\mathbf{h}}$ & exponential convergence to a stationary estimate, $\tau = 1/k$ & simulation, 11 fields; hardware, 239 trials & none \\
Orbital & 1 & 3 & $\hat{\mathbf{p}}^*$ with radial and tangential terms & radial error $\dot{e}_r = -k_r e_r$ & simulation, 11 fields; hardware, 220 runs & none \\
$D$ tracker & 2 & 6 & $\hat{D}$ and $\hat{\mathbf{H}}_{D,0}$ & across-trench error bounded by $\delta/a_\perp$ for an ideal robot; local and linearized for the refit model (Appendix~\ref{app:stability}) & simulation: double gyre, three further fields, Santa Barbara Channel & measured flow (order 0); stop test and attraction law (order 1) \\
$s_1$ tracker & 2 & 6 & $\hat{s}_1$ and $\nabla\hat{s}_1$ & same bound; features objective, command covariant where the sign test is decisive (Appendix~\ref{app:frame_equivariance}) & same & strain eigenvectors (order 1); memory of the last tangent \\
\hline
\end{tabular}
\end{table}

Table~\ref{tab:ch10:assumptions} states, for each primitive, the
assumptions its results rest on.

\begin{table}[htbp]
\centering
\footnotesize
\caption{Assumptions behind each primitive. Every primitive also assumes a
static field that does not advect the robots, and the second-order trackers
assume a centralized cluster with ample communication.}
\label{tab:ch10:assumptions}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.6cm} >{\raggedright\arraybackslash}p{12.0cm}}
\hline
Primitive & Assumptions \\
\hline
Vector-sum, vector-to-scalar & A sensed vector or magnitude that is decoded accurately away from zero speed; for the vector-to-scalar primitive, a speed that grows equally in every direction about the target. \\
Attraction, orbital & Three robots not on a line; $\det\mathbf{J} \neq 0$; a field that is affine from the cluster out to the critical point; an estimate that is stationary over the analysis; a robot that realizes the command, with a loop gain below the sampled-loop limit. \\
$D$ tracker & Six robots not on a conic; a fitted quadratic that is adequate across the footprint; a trench of $D$ that marks the separatrix, which needs strain to outweigh rotation on it; a measured flow that gives the direction downstream. \\
$s_1$ tracker & The same fit and the same trench condition; an along-trench slope of $\hat{s}_1$ large enough to select the tangent; a tangent seed taken from the measured flow, which is the one input that is not objective. \\
\hline
\end{tabular}
\end{table}

\section{Final Thoughts}
\label{sec:ch10:final}

% New text
The primitives in this dissertation are admittedly simple, reactive, and
minimal. Each uses the smallest cluster its fit order allows and only the
measurements of the current instant. Even in this form, however, they
show that the order of the instantaneous local fit that a cluster makes
determines the features of a flow it can navigate, from a heading, to a
critical point, to a separatrix, and what navigating them costs.

The evidence changed in kind from one study to the next. The testbed study
reported an outward drift that simulation had not predicted. The
first-order study explained it with a closed form that matches simulation
within 2~mm. The second-order study stated where both of its trackers must
fail, near $\sigma_{uv} = 0.007$, before it ran the Monte Carlo sweeps that
confirm it. The test conditions widened in the same order, from ten runs
per case, to 459 hardware runs with matched simulations, to sweeps over
rotating frames, three further fields, and perturbations of the start of
the ocean run. Each claim also carries its scope condition, such as an
affine field out to the critical point, strain that dominates rotation, or
the tested environments. Only the second rung has reached measured ocean
currents, and it has done so in simulation.

% Moved from the end of the Verification Tools chapter on 2026-11-23, where
% its rows named concepts that later chapters define. Its paragraph on the
% sequence of studies was dropped, since the paragraph above says the same.
% 2026-11-23 (Plan0.5): was "The claims of this dissertation rest on one
% habit", which competed with the thesis statement.
The claims were tested with one habit: swap one part of the system, hold
the rest fixed, and see what changes.
Table~\ref{tab:ch10:substitution} lists the substitutions, and each isolates
a single question.

\begin{table}[htbp]
\centering
\caption{Substitutions used to isolate one question at a time.}
\label{tab:ch10:substitution}
\small
\begin{tabular}{>{\raggedright\arraybackslash}p{5.2cm} >{\raggedright\arraybackslash}p{7.0cm} c}
\hline
Substitution & What it isolates & Chapter \\
\hline
Robot R4 held out of the calibration training & whether the sensor calibration generalizes to a new robot & \ref{ch:tools} \\
Analytical field against reconstructed field & the fixed distortion of the printed map against measurement noise that changes in time & \ref{ch:first_order} \\
A simulation matched to each hardware run & what the model reproduces and what it omits & \ref{ch:first_order} \\
The vector-to-scalar primitive alone, with an oracle target, and with a speed estimate & the missing critical point coordinate against the steering direction & \ref{ch:first_order} \\
Measurement noise and position noise swept separately & which noise limits each tracker & \ref{ch:second_order} \\
Scoring against the separatrix and against the tracker's own trench, with analytic trenches & the field against the tracker & \ref{ch:second_order} \\
A rotating observer & objectivity & \ref{ch:second_order} \\
A replay of the ocean start with small perturbations & whether the headline run was selected & \ref{ch:second_order} \\
\hline
\end{tabular}
\end{table}

Ongoing and future work targets a) hardware trials of the second-order
trackers on the Decabot testbed, b) control that accounts for a flow that
advects the robots, c) a third-order fit from ten robots, and d) switching
between estimator orders from the indicators of
Section~\ref{sec:ch8:fitted_true}.
"""),
]

write('ch10_conclusion.tex', parts)
