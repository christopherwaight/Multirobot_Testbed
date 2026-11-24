"""Plan 0.8: queued thesis edits for the two Mas papers, the two short experiments and the corpus papers.

    python3 "Paper_Writing/PhD Thesis/Planning/apply_plan08.py"            # dry run: check matches, write the batch file
    python3 "Paper_Writing/PhD Thesis/Planning/apply_plan08.py" --apply    # only when Chris says apply; then run all.py

Every edit is an exact string that must occur once in its file; the script stops at the first miss. Numbers come
from analysis/simulation/thesis_model_based_orbit_out.txt and thesis_conditioning_out.txt (2026-11-24).
"""
import os
import sys

TH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # PhD Thesis/
A = os.path.join(TH, "sources", "assemble")
OUT = os.path.join(TH, "Planning", "Plan0.8 - queued_batch.md")

E = []   # (file, title, old, new)

# 1. Ch. 6, The Orbit as a Limit Cycle: the model-based check.
E.append((os.path.join(A, "ch06.py"), "Ch. 6 limit cycle: model-based check (new paragraph)",
r'''Section~\ref{sec:ch2:dynamics} give 0.125~s.
"""),''',
r'''Section~\ref{sec:ch2:dynamics} give 0.125~s.

% New text. Check: analysis/simulation/thesis_model_based_orbit.py, output
% thesis_model_based_orbit_out.txt (2026-11-24).
Section~\ref{sec:ch6:error} notes that a model-based cluster space
controller, which cancels the modeled robot dynamics \cite{sys:54}, could
remove the small-radius offset. A simulation supports this. The
model-based term divides each command by $g$ and gives the orbital law the
centroid predicted $T$ ahead, $\mathbf{p}_c + Tg\,\mathbf{u}[j-1]$, which is
where the commands already sent will carry the cluster. On the linear
vortex with the robot model of Section~\ref{sec:ch2:dynamics}, it reduced
the radial bias at $r_d = 0.01$~m from 46~mm to 8~mm, and from
$r_d = 0.05$~m upward it held the orbit within 1.2~mm of the commanded
radius, where the controller without it is 31~mm out at 0.05~m and 8~mm at
0.30~m. Dividing by $g$ alone raised the bias to 51~mm at 0.01~m, since the
orbit then runs faster. The 8~mm left at 0.01~m comes from predicting a
curved path with a straight line: there the cluster turns about one radian
within $T$. A longer prediction removes it but pulls the larger orbits
inside their commanded radius. With the plant gain set to 0.80 or 0.89
while the model assumed 0.86, the bias at 0.01~m was 5 and 10~mm, and the
attraction law still ended 22~mm from the critical point.
"""),'''))

# 2. Ch. 6, Error Analysis: the conditioning sweep, after the ported [45] paragraph.
E.append((os.path.join(A, "ch06.py"), "Ch. 6 error analysis: conditioning sweep (new paragraphs)",
r'''T(r"""
\subsection{The Orbit as a Limit Cycle}''',
r'''T(r"""
% New text. Check: analysis/simulation/thesis_conditioning.py, output
% thesis_conditioning_out.txt (2026-11-24).
A sweep of the triangle's shape separates the two matrices. Holding the
formation radius at 0.17~m and opening the angle $\beta$ between two equal
sides from $60^\circ$ to $175^\circ$ raises $\kappa(\mathbf{A})$ from 1.41
to 40. With measurement noise of 0.02~m/s on every reading and the cluster
0.15~m from the critical point, the median error of $\hat{\mathbf{p}}^*$
grew from 20 to 147~mm, and the share of estimates off by more than 0.1~m
from none to 67\%. The covariance (\ref{eq:ch6:cov}) predicted the RMS
error within 6\% up to $\kappa(\mathbf{A}) = 3.2$ and fell short from 4.9
on, where the noise in $\hat{\mathbf{J}}$ is no longer small against
$\hat{\mathbf{J}}$ and the estimates develop heavy tails. In closed loop
the attraction law ended a mean of 3~mm from the critical point with the
equilateral shape and 84~mm at $175^\circ$.

The cluster variables did not degrade the same way. Position noise of 1~mm
on every robot moved $\beta$ and $\theta_c$ by less than $0.7^\circ$ at
every angle with equal sides, and the condition number of the forward
kinematics, in meters and radians, rose only from 12 to 23. A short side,
$p:q = 1:4$, raised it to 36, the case of a side shrinking toward zero in
\cite{sys:55}. Near a straight line the fit loses the gradient across the
line, while the SAS variables stay defined until $\beta = 180^\circ$. Among
triangles of one size about their centroid,
$\kappa(\mathbf{A}) = \sqrt{3/\lambda_{\min}}$, where $\lambda_{\min}$ is the
smaller eigenvalue of the radius-normalized second moment of the robot
positions, so the equilateral triangle, whose second moment is isotropic,
gives the minimum $\sqrt{2}$.
"""),

T(r"""
\subsection{The Orbit as a Limit Cycle}'''))

# 3. Ch. 3, Okubo-Weiss partition: de Barros et al.
E.append((os.path.join(A, "ch03.py"), "Ch. 3 Okubo-Weiss: physical reading (de Barros et al.)",
r"""  end='it is rotation-dominated.'),""",
r"""  end='it is rotation-dominated.'),
T(r'''
% New text (2026-11-24).
The partition also sorts where material carried by the flow mixes. In
simulations of flow through heterogeneous porous media, de Barros et al.
found that local mixing of a dissolved scalar rises strongly where strain
dominates and changes little where vorticity dominates \cite{th:1}.
'''),"""))

# 4. Ch. 8, the Newton step: Ryan and Speyer.
E.append((os.path.join(A, "ch08.py"), "Ch. 8 Newton step: peak-seeking comparison (Ryan and Speyer)",
r"""is one Newton step toward $\mathbf{v} = \mathbf{0}$, and the same
$\hat{\mathbf{J}}$ names the type.""",
r"""is one Newton step toward $\mathbf{v} = \mathbf{0}$, and the same
$\hat{\mathbf{J}}$ names the type. Peak-seeking control takes the same kind
of step on a scalar. Ryan and Speyer estimated the gradient and Hessian of
an unknown performance function with a Kalman filter over the measurements
one plant gathers as it moves, then stepped toward the extremum by Newton's
method \cite{th:2}. The cluster's estimate is instead a fit to readings
taken at one time by robots at different points."""))

# 5. Ch. 8, scalar landscapes: Koren and Borenstein.
E.append((os.path.join(A, "ch08.py"), "Ch. 8 scalar landscapes: potential-field traps (Koren and Borenstein)",
r"""point is therefore a minimum of the magnitude, saddles included.""",
r"""point is therefore a minimum of the magnitude, saddles included.
Descending a scalar is also the principle of potential-field navigation,
and traps at local minima head the limitations of that method that Koren
and Borenstein identified \cite{th:5}."""))

# 6. Ch. 8, sampling geometry: Mas et al. on the cluster Jacobian.
E.append((os.path.join(A, "ch08.py"), "Ch. 8 sampling geometry: the cluster Jacobian's condition number (Mas et al.)",
r"""its condition number indicates how much the fit amplifies noise.""",
r"""its condition number indicates how much the fit amplifies noise. Mas et
al. used the same measure for the cluster space Jacobian, whose error in
the cluster variables grows as a formation nears a singular shape
\cite{sys:55}."""))

# 7. Ch. 7 related work: flow models (Kumar et al.; Li et al.).
E.append((os.path.join(A, "ch07.py"), "Ch. 7 related work: learning a model of the whole flow",
r"""  end='\\cite{26,27} or that the center robot starts on it \\cite{29}.'),""",
r"""  end='\\cite{26,27} or that the center robot starts on it \\cite{29}.'),
T(r'''
% New text (2026-11-24).
Other work learns a model of the whole flow. Kumar et al. estimate the
parameters of a flow model jointly with the positions of the robots it
carries, on a wind-driven double gyre and on Gulf of Mexico currents
\cite{th:3}. Li et al. choose where to sample next to learn a flow model
with Koopman operators, on the Bickley jet and on ocean currents
\cite{th:4}. Neither steers the robots onto a coherent structure.
'''),"""))

# 8. Ch. 4 cluster space layer: the model-based form (CHECK the hardware controller first).
E.append((os.path.join(A, "ch04.py"), "Ch. 4 cluster space layer: model-based form (Mas, Kitts and Lee)",
r"""P('sys', 'We refer to the group of robots as a cluster: a formation treated as a single virtual rigid body'),""",
r"""P('sys', 'We refer to the group of robots as a cluster: a formation treated as a single virtual rigid body'),
T(r'''
% New text (2026-11-24). CHECK before apply: that the Simulink cluster
% controller has no model term.
Mas et al. describe a model-based form of the kinematic controller, which
inverts a model of each robot's closed-loop velocity response so that the
cluster variables respond as decoupled systems \cite{sys:54}. The
controller here omits that term.
'''),"""))

# 9. Bibliography: thesis-only references and their prefix.
BIB_NEW = r'''
% Thesis-only references (th:N), added 2026-11-24 by Plan 0.8.
\bibitem{th:1} F. P. J. de Barros, M. Dentz, J. Koch, and W. Nowak, "Flow topology and scalar mixing in spatially heterogeneous flow fields," \textit{Geophysical Research Letters}, vol. 39, no. 8, p. L08404, 2012.
\bibitem{th:2} J. J. Ryan and J. L. Speyer, "Peak-seeking control using gradient and Hessian estimates," in \textit{Proc. American Control Conference}, Baltimore, MD, USA, 2010, pp. 611--616.
\bibitem{th:3} A. Kumar, T. C. Silva, V. Edwards, and M. A. Hsieh, "Flow-based localization and mapping for multi-robot systems," \textit{IEEE Robotics and Automation Letters}, vol. 10, no. 4, pp. 3278--3285, Apr. 2025.
\bibitem{th:4} A. K. Li, T. C. Silva, and M. A. Hsieh, "EnKode: Active learning of unknown flows with Koopman operators," \textit{IEEE Robotics and Automation Letters}, vol. 9, no. 12, pp. 11282--11289, Dec. 2024.
\bibitem{th:5} Y. Koren and J. Borenstein, "Potential field methods and their inherent limitations for mobile robot navigation," in \textit{Proc. IEEE International Conference on Robotics and Automation}, Sacramento, CA, USA, Apr. 1991, pp. 1398--1404.
'''
BIB = os.path.join(TH, "chapters", "bib_sources.tex")
BB = os.path.join(A, "build_bib.py")
E.append((BB, "build_bib.py: accept the th: prefix",
          "PREFER = {'sys': 0, 'idc': 1, 'sep': 2}   # full journal names first",
          "PREFER = {'sys': 0, 'idc': 1, 'sep': 2, 'th': 3}   # full journal names first; th: thesis-only"))


def main(apply):
    texts, log = {}, []
    for path, title, old, new in E:
        t = texts.get(path) or open(path).read()
        n = t.count(old)
        if n != 1:
            sys.exit(f"ABORT {title}: matched {n} times in {os.path.basename(path)}")
        texts[path] = t.replace(old, new)
        log.append((path, title, old, new))
    bib = open(BIB).read()
    if "th:1" in bib:
        sys.exit("ABORT: th: references already present")
    texts[BIB] = bib.rstrip("\n") + "\n" + BIB_NEW
    with open(OUT, "w") as f:
        f.write("# Plan 0.8: queued thesis batch (not applied)\n\n"
                "Generated by `Planning/apply_plan08.py`. Apply only on Chris's \"apply\", then run "
                "`sources/assemble/all.py` and compile.\n\n")
        for i, (path, title, old, new) in enumerate(log, 1):
            f.write(f"## {i}. {title} (`{os.path.relpath(path, TH)}`)\n\nOld:\n```\n{old}\n```\nNew:\n```\n{new}\n```\n\n")
        f.write(f"## {len(log) + 1}. Bibliography (`chapters/bib_sources.tex`), appended\n\n```\n{BIB_NEW.strip()}\n```\n")
    print(f"{len(E)} edits match exactly once; batch written to {os.path.basename(OUT)}")
    if apply:
        for path, t in texts.items():
            open(path, "w").write(t)
        print("applied; now run sources/assemble/all.py and compile")
    else:
        print("dry run: nothing applied")


if __name__ == "__main__":
    main("--apply" in sys.argv)
