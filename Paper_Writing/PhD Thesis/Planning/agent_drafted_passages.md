# Agent-drafted passages in the thesis

Recorded 2026-12-18, when the thesis stopped building from the papers and the `% New text` markers were stripped from `chapters/*.tex`. Each row is a passage an agent drafted, not Chris. Opening words are as they stood that day.

| File | Chapter | Section | Opening words |
|---|---|---|---|
| appA_fields.tex | Canonical Field Definitions | Testbed Vortex Fields | The fixed and sinking vortex maps of Chapter~\ref{ch:zeroth} are given by (\ref{eq:ch5:rtheta})--(\ref{eq:ch5:sinking}). |
| appA_fields.tex | Canonical Field Definitions | Steady Double Gyre | The steady double gyre of Chapter~\ref{ch:second_order} is defined in (\ref{eq:ch3:dg_u}), with its |
| appC_kinematics6.tex | Six-Robot Cluster Kinematics | Six-Robot Cluster Kinematics | The six-robot cluster of Chapter~\ref{ch:second_order} is a cluster of clusters. The robots |
| appD_frame_equivariance.tex | Objectivity and Frame Equivariance of the $s_1$ Tracker | Objectivity and Frame Equivariance of the $s_1$ Tracker | Section~\ref{sec:ch3:relation} states that an observer rotating at rate $\Omega$ sees the determinant |
| appE_stability.tex | Transverse Stability of the Trackers | Transverse Stability of the Trackers | This appendix gives two arguments about the loop across the trench: a |
| appE_stability.tex | Transverse Stability of the Trackers | Transverse Stability of the Trackers | The proposition describes the unsaturated, delay-free loop across the trench. With the |
| appF_statistics.tex | Statistical Methods | Statistical Methods | \section{Bias and Precision} Chapter~\ref{ch:first_order} summarizes each set of convergence trials by its |
| ch01_introduction.tex | Introduction | Problem Statement | This dissertation asks what a small cluster of robots can learn about |
| ch01_introduction.tex | Introduction | Thesis Statement | The order of the instantaneous local fit that a cluster makes to |
| ch01_introduction.tex | Introduction | Contributions | This dissertation makes seven contributions. First, it presents an indoor testbed for |
| ch01_introduction.tex | Introduction | Publications | Portions of this dissertation appear in the following papers. \begin{itemize} \item C. |
| ch01_introduction.tex | Introduction | Availability of Code and Data | The code for every simulation, the scripts behind each figure, the calibration |
| ch01_introduction.tex | Introduction | Dissertation Organization | Chapter~\ref{ch:preliminaries} defines the vector field quantities the later chapters estimate, from critical |
| ch02_verification_tools.tex | Verification Tools | Verification Tools | The framework of Chapter~\ref{ch:estimation} assumes that each robot reads the local velocity |
| ch02_verification_tools.tex | Verification Tools | Printed Field Construction | Each printed map is generated from an analytical field. The fixed and |
| ch02_verification_tools.tex | Verification Tools | Recalibration After Maintenance | The robots were recalibrated after preventive maintenance, before the critical point experiments |
| ch02_verification_tools.tex | Verification Tools | Robot Dynamics Identification | The dead zone of 0.025~m/s is a fitted value. The 2025 tests |
| ch02_verification_tools.tex | Verification Tools | Simulation Environment | Both simulation studies use a Python implementation of the three-layer architecture of |
| ch03_preliminaries.tex | Vector Field Preliminaries | Vector Field Preliminaries | Section~\ref{sec:ch1:problem} named the features that organize transport in a flow, the critical |
| ch03_preliminaries.tex | Vector Field Preliminaries | Rotation, Strain, and the Okubo-Weiss Partition | A critical point is one place where the field vanishes. Most of |
| ch03_preliminaries.tex | Vector Field Preliminaries | Rotation, Strain, and the Okubo-Weiss Partition | The partition also sorts where material carried by the flow mixes. In |
| ch03_preliminaries.tex | Vector Field Preliminaries | Objective Eulerian Coherent Structures | Coherent structures are the curves that organize transport in a flow. Lagrangian |
| ch03_preliminaries.tex | Vector Field Preliminaries | Relation Between the Fields | Both fields are instantaneous and Eulerian, so they are surrogates for the |
| ch03_preliminaries.tex | Vector Field Preliminaries | Canonical Linear Fields | Each critical point type of Table~\ref{tab:ch3:field_summary} has a linear representative, shown in |
| ch03_preliminaries.tex | Vector Field Preliminaries | The Steady Double Gyre | The gyre cell that tests the first-order estimate in Chapter~\ref{ch:first_order} is the |
| ch03_preliminaries.tex | Vector Field Preliminaries | The Steady Double Gyre | Every quantity in this chapter is defined from the true field and |
| ch04_estimation_framework.tex | Cooperative Estimation Framework | Cooperative Estimation Framework | Every primitive in this dissertation runs on the same control architecture and |
| ch04_estimation_framework.tex | Cooperative Estimation Framework | Cluster Space Controller Layer | It is an operational space control approach in which the multirobot formation |
| ch04_estimation_framework.tex | Cooperative Estimation Framework | Cluster Space Controller Layer | Mas et al. describe a model-based form of the kinematic controller, which |
| ch04_estimation_framework.tex | Cooperative Estimation Framework | Adaptive Navigation Layer | The feature estimator is the part that changes from rung to rung. |
| ch04_estimation_framework.tex | Cooperative Estimation Framework | Local Polynomial Field Estimation | Each estimator fits a polynomial to the velocity samples the robots take |
| ch05_zeroth_order.tex | Zeroth-Order and Scalar Baselines | Navigation Without the Velocity Gradient | Each robot on the testbed of Chapter~\ref{ch:tools} reads the local flow and |
| ch05_zeroth_order.tex | Zeroth-Order and Scalar Baselines | Vector-to-Scalar Primitive | The implementation fits a plane to the magnitudes $z_i = \lVert\mathbf{v}(\mathbf{p}_i)\rVert$ read |
| ch05_zeroth_order.tex | Zeroth-Order and Scalar Baselines | Summary | The vector-sum primitive reached its target only when the flow carried the |
| ch06_first_order.tex | First-Order Primitives: Critical Points | Introduction | Chapter~\ref{ch:zeroth} showed that steering on the measured flow reaches a feature only |
| ch06_first_order.tex | First-Order Primitives: Critical Points | Hardware Testbed and Field Representation | The testbed, the printed color maps and their sensor calibration, and the |
| ch06_first_order.tex | First-Order Primitives: Critical Points | Offline Classification of the Attraction Trials | The same fit that locates the critical point also names its type. |
| ch06_first_order.tex | First-Order Primitives: Critical Points | Error Analysis | A sweep of the triangle's shape separates the two matrices. Holding the |
| ch06_first_order.tex | First-Order Primitives: Critical Points | The Orbit as a Limit Cycle | The same delay and lag account for the outward drift of the |
| ch06_first_order.tex | First-Order Primitives: Critical Points | The Orbit as a Limit Cycle | Section~\ref{sec:ch6:error} notes that a model-based cluster space controller, which cancels the modeled |
| ch06_first_order.tex | First-Order Primitives: Critical Points | Summary | The first-order fit gives a single velocity gradient for the whole formation. |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Introduction | Chapter~\ref{ch:first_order} located isolated critical points from a first-order fit, which gives one |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Introduction | Other work learns a model of the whole flow. Kumar et al. |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Determinant Field | Section~\ref{sec:ch3:ow} gives the physical reading of $D$, which separates strain-dominated from rotation-dominated |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Strain Eigenvalue Field | Section~\ref{sec:ch3:oecs} defines the attracting and repelling OECS that the trenches of $s_1$ |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Fit Check on the Double Gyre | These closed forms also check the fit. Along the separatrix at $\rho |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Six-Robot Control Architecture | The cluster runs on the three-layer architecture of Section~\ref{sec:ch4:architecture}, with the pentagon-plus-center |
| ch07_second_order.tex | Second-Order Primitives: Coherent Structures | Summary | These curves cost more to follow than the critical points of Chapter~\ref{ch:first_order}. |
| ch08_crosscutting.tex |  | (chapter start) | \chapter{Trade-Offs Across Fit Orders} \label{ch:crosscutting} |
| ch08_crosscutting.tex | Trade-Offs Across Fit Orders | One Flow Read Three Ways | A cell of the double gyre is a bounded eddy: water circulates |
| ch08_crosscutting.tex | Trade-Offs Across Fit Orders | Steady Offsets: Speed over Loop Gain | Every primitive of this dissertation closes a loop around a target, and |
| ch08_crosscutting.tex | Trade-Offs Across Fit Orders | Fitted Features and True Features | A cluster steers on a feature of its fit, and the fit |
| ch08_crosscutting.tex | Trade-Offs Across Fit Orders | Lower Rungs Inside Higher Ones | The rungs also nest in use. The $D$ tracker is a composition |
| ch08_crosscutting.tex | Trade-Offs Across Fit Orders | Classification and Frames Across the Rungs | Every rung is asked what it is looking at. The zeroth rung |
| ch08_crosscutting.tex | Trade-Offs Across Fit Orders | Design Guidelines | The thresholds of the second-order trackers are stated in formation radii, which |
| ch09_limitations.tex | Limitations and Future Work | Limitations and Future Work | The design guidelines of Section~\ref{sec:ch8:guidelines} hold only as far as the evidence |
| ch09_limitations.tex | Limitations and Future Work | First-Order Estimation and Control | The fitted robot model of Section~\ref{sec:ch2:dynamics} closes part of the gap between |
| ch09_limitations.tex | Limitations and Future Work | Time-Varying Fields | The Santa Barbara Channel trial of Section~\ref{sec:ch7:ocean} ran the second-order trackers on |
| ch09_limitations.tex | Limitations and Future Work | Choosing the Fit Order | The indicators of Table~\ref{tab:ch8:indicators} give a cluster the inputs for choosing its |
| ch09_limitations.tex | Limitations and Future Work | Three-Dimensional Fields | The estimator of Section~\ref{sec:ch4:estimation} extends to three dimensions by counting monomials in |
| ch09_limitations.tex | Limitations and Future Work | Additional Topological Features | On the steady double gyre the separatrix between the two saddles is |
| ch09_limitations.tex | Limitations and Future Work | Testbed Extensions | Part of this has been done. Section~\ref{sec:ch2:dynamics} fits the dynamics of the |
| ch10_conclusion.tex | Conclusion | Summary of Contributions | This dissertation asked what a small cluster of robots can learn about |
| ch10_conclusion.tex | Conclusion | Summary of Contributions | Table~\ref{tab:ch10:library} collects every primitive in this dissertation with its fit order, the |
| ch10_conclusion.tex | Conclusion | Final Thoughts | The primitives in this dissertation are admittedly simple, reactive, and minimal. Each |
