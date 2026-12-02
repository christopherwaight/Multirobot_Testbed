import port
from port import P, T, write
port.PRE = 'ch4'

parts = [
T(r"""
% ===================================================================
% CHAPTER 3: COOPERATIVE ESTIMATION FRAMEWORK (file ch04, moved 2026-11-23)
% ===================================================================
\chapter{Cooperative Estimation Framework}
\label{ch:estimation}

% New text
Every primitive in this dissertation runs on the same control
architecture and follows the same estimation pattern. The robots sample
the field at one instant, a local polynomial is fit to those samples, and
a control law steers the cluster on what the fit reveals. This chapter
describes the architecture and the estimation pattern once.

\section{Multilayer Control Architecture}
\label{sec:ch4:architecture}
"""),
P('sep', 'The cluster runs the three-layer cluster space architecture of',
  end='layer drives each robot.',
  subs=[('\\cite{2,10}', '\\cite{2}'),
        (' This paper fills two blocks of the first layer:', '')]),
T(r"""
% Ported from: IDETC 2025 (DETC2025-167604), Sec. 2.1, transcribed from the published PDF
This architecture was selected because its modular layered approach
allows for independent development and testing of different components
of the overall architecture. This approach also maximizes system
reusability, enabling systematic comparison of navigation strategies
using standardized components in downstream layers. Additionally, the
architecture enables the same control laws to be applied across different
robot platforms and formations.
"""),
# Kept from the submitted paper: the revision reworded this control-cycle
# summary into a denser paragraph; the thesis keeps the plainer statement.
P('sys0', 'At each control cycle (10~Hz), each robot reports its position and vector field measurement.'),
P('sys', '\\caption{Hierarchical control architecture: adaptive navigation, cluster space, and robot',
  end='\\end{figure}', back=3,
  subs=[('control_architecture_2.png', 'ch4_control_architecture.png'),
        ('width=0.98\\columnwidth', 'width=0.55\\textwidth'),
        ('are new in this paper.', 'are the contributions of this dissertation.')]),

T(r"""
\subsection{Robot Controller Layer}
\label{sec:ch4:robot_layer}
"""),
# The revision merged the robot-dynamics description onto this line; the
# dynamics are ported in Section~\ref{sec:ch2:dynamics}, so trim that tail here.
P('sys', "Each robot's controller receives velocity commands and translates them into motion.",
  subs=[('providing the inputs to the estimation framework described in Section~II.',
         'providing the inputs to the estimation framework of Section~\\ref{sec:ch4:estimation}.'),
        (' In simulation, each robot is modeled as a single omnidirectional point mass that follows its command after a transport delay $L$, through a first order response with actuator time constant $\\tau$, a dead zone $v_c$, and a speed limit $v_{\\max}$. The robot attains a fraction $g$ of each command, so its velocity $\\mathbf{v}_{r,i} = \\dot{\\mathbf{p}}_i$ follows', '')]),
T(r"""
% 2026-11-23: the pointer to Section ch2:dynamics was cut; after the reorder
% that section comes later, in the Verification Tools chapter.
\subsection{Cluster Space Controller Layer}
\label{sec:ch4:cluster_space}

% Ported from: IDETC 2025, Sec. 2.3, transcribed from the published PDF
To maintain a fixed formation while commanding all robots with individual
velocity commands, a cluster space controller was used. Cluster space
control is a technique developed by Kitts and colleagues at Santa Clara
University \cite{idc:17}. In this technique, all robot positions are
described geometrically relative to a cluster frame via a set of
kinematic equations.

% New text
It is an operational space control approach in which the multirobot
formation is represented as a virtualized full degree-of-freedom
articulating mechanism.
"""),
P('sys', 'We refer to the group of robots as a cluster: a formation treated as a single virtual rigid body'),
T(r'''
% New text (2026-11-24).
Mas et al. describe a model-based form of the kinematic controller, which
inverts a model of each robot's closed-loop velocity response so that the
cluster variables respond as decoupled systems \cite{sys:54}.
'''),
T(r"""
% Ported from: IDETC 2025, Sec. 2.3, transcribed from the published PDF
Cluster space control also provides a closed form method for converting
between cluster-level commands and robot-level commands. This allows for
the user or adaptive navigation layer to specify the behaviour commands
for the entire cluster, while the individual robots are then commanded by
the robot control layer to react accordingly. These conversions happen on
a centralized computer, after the individual robots communicate their
instantaneous position and sensed information.

\subsubsection{Three-Robot SAS Formation}
\label{sec:ch4:sas}
"""),
# The three-robot SAS block (controller role, SAS parameterization, figure,
# forward kinematics) is kept from the submitted paper: the revision folded
# it into one dense paragraph that also introduces the four-robot square,
# which does not belong in the thesis's three-robot subsection.
P('sys0', "The cluster space controller maintains the cluster's formation geometry while executing"),
P('sys0', 'In this study, we consider a cluster of three robots forming a triangular configuration.',
  subs=[('In this study, we consider', 'Chapters~\\ref{ch:zeroth} and~\\ref{ch:first_order} consider')]),
P('sys0', '\\caption{Three-robot triangular formation parameterized by SAS variables',
  end='\\end{figure}', back=3,
  subs=[('SAS_Robots.png', 'ch4_SAS_Robots.png'),
        ('width=0.30\\textwidth', 'width=0.45\\textwidth')]),
P('sys0', 'The forward kinematic equations map the robot positions',
  subs=[('The full equations are given in Appendix~B.',
         'The full equations are given in Appendix~\\ref{app:kin3}.')]),

T(r"""
\subsubsection{Six-Robot Pentagon-Plus-Center Formation}
\label{sec:ch4:pentagon}
"""),
# Draft 14 opens this paragraph with a one-sentence definition of cluster
# space control; Section~\ref{sec:ch4:cluster_space} already gives it, so the
# thesis starts at the six-robot state.
P('sep', 'six planar robots the cluster state has twelve variables.',
  end='Jacobian of the cluster kinematics.', back=1,
  subs=[('articulated mechanism \\cite{30}. For\n', 'For '),
        ('Jacobian of the cluster kinematics.', 'Jacobian of the cluster kinematics (Appendix~\\ref{app:kin6}).')]),
P('sep', '\\caption{Pentagon-plus-center formation. Robot 1 sits at the centroid',
  end='\\end{figure}', back=3,
  subs=[('figures/pentagon_formation.png', 'ch4_pentagon_formation.png')],
  width='0.45\\textwidth'),

T(r"""
\subsection{Adaptive Navigation Layer}
\label{sec:ch4:an_layer}

% Ported from: IDETC 2025, Sec. 2.4, transcribed from the published PDF
The adaptive navigation layer integrates the cluster shape policy,
feature estimator, and control law, determining the desired actions of
the entire cluster in cluster space variables.

% New text
The feature estimator is the part that changes from rung to rung.
Section~\ref{sec:ch4:estimation} describes it in general, and each of
Chapters~\ref{ch:zeroth} to~\ref{ch:second_order} gives the control law
that consumes it. The cluster controller and robot controller layers stay
the same at every rung, so how the robots answer a command affects every
primitive alike, whatever the order of its fit.

\section{Local Polynomial Field Estimation}
\label{sec:ch4:estimation}

% New text. Generalizes the first-order fit of the critical-points paper
% and the second-order fit of Draft 11 to order k; checked 2026-09-29.
Each estimator fits a polynomial to the velocity samples the robots take
at one instant. The order of that polynomial decides what the cluster can
learn about the field.

\subsection{Monomial Basis and Formation Matrix}
\label{sec:ch4:basis}

Let $\boldsymbol{\phi}_k(\mathbf{p})$ collect the monomials $x^a y^b$
with $a + b \leq k$, each scaled by $1/(a!\,b!)$, with coordinates
measured from the cluster centroid. The scaling makes each fitted
coefficient an estimate of the corresponding Taylor derivative of the field
at the centroid. The basis
has
\begin{equation}
    n_k = \tfrac{1}{2}(k+1)(k+2)
    \label{eq:ch4:nk}
\end{equation}
entries. Robot $i$ at $\mathbf{p}_i$ contributes the row
$\boldsymbol{\phi}_k(\mathbf{p}_i)^{\top}$ to the formation matrix
$\boldsymbol{\Phi}_k$, and each velocity component is fit separately,
\begin{equation}
    \boldsymbol{\Phi}_k\,\hat{\boldsymbol{\theta}}_u = \mathbf{m}_u, \qquad
    \boldsymbol{\Phi}_k\,\hat{\boldsymbol{\theta}}_v = \mathbf{m}_v ,
    \label{eq:ch4:fit}
\end{equation}
where $\mathbf{m}_u$ and $\mathbf{m}_v$ stack the robots' readings. The
first-order fit of Chapter~\ref{ch:first_order} is the case $k = 1$, and
the second-order fit of Chapter~\ref{ch:second_order} is $k = 2$. The two
chapters order the columns differently, which changes nothing in the fit.

Every robot reads the field with its own sensor, so the measurement noise
on one reading is independent of the noise on another. Suppose each
reading carries zero-mean noise of variance $\sigma^2$ and
$\boldsymbol{\Phi}_k$ has full column rank. The least-squares coefficients
of one velocity component are then unbiased, with covariance
\begin{equation}
    \operatorname{Cov}(\hat{\boldsymbol{\theta}}) =
    \sigma^{2}\,(\boldsymbol{\Phi}_k^{\top}\boldsymbol{\Phi}_k)^{-1},
    \label{eq:ch4:cov}
\end{equation}
conditional on the robot positions being known.

\subsection{Minimality and Degeneracy}
\label{sec:ch4:minimality}

Each robot adds one equation per component, so a unique fit needs at
least $n_k$ robots. The first order needs three and the second order
needs six. With exactly $n_k$ robots $\boldsymbol{\Phi}_k$ is square. It
is singular exactly when a nonzero coefficient vector $\mathbf{c}$
satisfies $\boldsymbol{\Phi}_k\mathbf{c} = \mathbf{0}$, which says that
the polynomial $\mathbf{c}^{\top}\boldsymbol{\phi}_k(\mathbf{p})$
vanishes at every robot. The fit therefore fails exactly when the robots
lie on a common algebraic curve of degree at most $k$. For $k = 1$ that
curve is a line, and for $k = 2$ it is a conic, which may be a pair of
lines. With more than $n_k$ robots the
system is overdetermined and is solved by least squares.

\subsection{Formation Size}
\label{sec:ch4:size}

Formation size enters through the columns of $\boldsymbol{\Phi}_k$. If a
formation keeps its shape and is scaled to radius $\rho$, a monomial of
degree $q$ scales as $\rho^{\,q}$, so the noise reaching a coefficient of
order $q$ scales as $\rho^{-q}$ (Section~\ref{sec:ch8:noise_order}).
Truncation error runs the other way. The neglected terms are of degree
$k + 1$, so the bias they leave grows with $\rho$. Under smoothness and a
fixed, full-rank normalized formation, the truncation error in an
order-$q$ derivative estimated by an order-$k$ fit generally behaves as
$O(\rho^{\,k+1-q})$, and leading terms can cancel by symmetry or by the
structure of the field. A larger formation therefore trades truncation
bias for noise suppression.

\section{The Fit-Order Ladder}
\label{sec:ch4:ladder}

Table~\ref{tab:ch4:ladder} organizes this dissertation by fit order, the
order to which the vector field itself is reconstructed from one set of
simultaneous measurements (Section~\ref{sec:ch1:thesis}). Each rung fixes
a failure of the one below it. The zeroth order is the flow itself: the
measured flow at one robot, or its average over the cluster, which is the
constant term of the fit. It supports moving along the flow or holding
station against it. Neither measures the distance to a feature, so a
cluster asked to orbit on it drifts. The first-order fit of
Chapter~\ref{ch:first_order} locates and classifies a critical point, but
it gives the velocity gradient at one point only, so one instantaneous
first-order fit does not by itself identify a curve to follow. The second-order fit of Chapter~\ref{ch:second_order} gives the
velocity gradient as a field over the formation, which is enough to
acquire and ride a separatrix. A third-order fit from ten robots would
recover the third derivatives the second-order trackers lack, and
Chapter~\ref{ch:limitations} leaves it as future work.

% Paragraph added 2026-11-23 (Plan0.5). The vector-to-scalar primitive was
% the second zeroth-order row of the table; it is a reduction, not a rung.
The vector-to-scalar primitive of Chapter~\ref{ch:zeroth} is not a rung.
It reduces each reading to its magnitude, the speed, and then fits a plane
to that scalar, so it needs three robots off a common line, as the first
order does. The trackers of Chapter~\ref{ch:second_order} also steer on
scalars, $D$ and $s_1$, but they compute them from a fit of the vector
field. The vector-to-scalar primitive discards the direction of the flow
before it fits anything, and with it the type of the critical point, since
the speed vanishes at a saddle and at a center alike.

\begin{table}[htbp]
\centering
\caption{The fit-order ladder. The minimum robot count is $n_k$ of
(\ref{eq:ch4:nk}), and the degeneracy is the curve on which that many
robots cannot support the fit. The vector-to-scalar primitive is not a
row, since it reduces the field to its speed before it fits.}
\label{tab:ch4:ladder}
\begin{tabular}{>{\raggedright\arraybackslash}p{1.6cm} c >{\raggedright\arraybackslash}p{2.4cm} >{\raggedright\arraybackslash}p{5.2cm} c}
\hline
Fit order & Robots & Degenerate on & Enabled navigation capabilities & Chapter \\
\hline
Zeroth & 1 & none & moving along the flow or holding station against it; drifts on orbits & \ref{ch:zeroth} \\
First & 3 & common line & critical points, with location, type, and orbit & \ref{ch:first_order} \\
Second & 6 & common conic & separatrices, OECS, flow saddles as minima & \ref{ch:second_order} \\
Third & 10 & common cubic & third derivatives, the true $\mathbf{H}_D$ and transverse curvature & \ref{ch:limitations} \\
\hline
\end{tabular}
\end{table}
"""),
]

write('ch04_estimation_framework.tex', parts)
