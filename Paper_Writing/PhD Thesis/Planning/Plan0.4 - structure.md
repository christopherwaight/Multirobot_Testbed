# Plan 0.4: structure changes from the outside critique

Date: 2026-11-23. Every edit made to answer the structure critique (thesis statement, chapter order, Table 4.1, paper seams).
Edits go through `sources/assemble/*.py` and `thesis_main.tex`; `chapters/*.tex` are regenerated.
Build: 165 pages, no undefined references or citations, two overfull boxes (the same count as before).
Compile with `TEXMFHOME=/nonexistent` (as in Plan0.1): the hyperref 2026 in `~/Library/texmf` breaks TeX Live 2025.

## New chapter order

| Thesis chapter | File | Was |
|---|---|---|
| 2 Vector Field Preliminaries | `ch03_*` | 3 |
| 3 Cooperative Estimation Framework | `ch04_*` | 4 |
| 4 Verification Tools | `ch02_*` | 2 |

File names and label prefixes keep the old numbers. Old Table 4.1 is now Table 3.1, and old Table 2.2 is now Table 10.3.
Forward references to later chapters fell from 43 to 34. The tools chapter keeps eight "used in Chapter 5/6/7" pointers, and the framework chapter keeps its ladder roadmap.

## Step 0: `port.py`
`SRC['sys']` now points to `Systems Paper Revision/cwaight_systems_paper_revised/cwaight_systems_paper_with_revisions.tex`. The old file was deleted at the resubmission. The two differ only in the `\thanks` date line, and the rebuild changed nothing but the `% Ported from:` comments.

## Reorder: `thesis_main.tex`, `build_bib.py`, `all.py`, banners
`\input` order is ch01, ch03, ch04, ch02, ch05, and so on. `build_bib.py` `ORDER` matches, so the references renumber in order of first citation. The banner comments in `ch02/03/04/08.py` were updated.

## `ch01.py`, Sec. 1.4 thesis statement
Old first sentence:
```
The order of the instantaneous local fit that a cluster makes to its
measurements determines the field information available to it, and so the
feature-based navigation it can perform.
```
New:
```
The order of the instantaneous local fit that a cluster makes to its
measurements determines the features of a flow it can navigate and what
navigating them costs.
```
Old last sentence:
```
Each rung needs more robots than the one below it, and its highest-order
coefficients are more sensitive to measurement noise.
```
New:
```
Each order costs more than the one below it. An order-$k$ fit needs at least
$n_k = \tfrac{1}{2}(k+1)(k+2)$ robots that do not all lie on a common curve
of degree $k$, a line at first order and a conic at second, and the noise
on a fitted coefficient of order $q$ grows as $\rho^{-q}$ for a formation
of radius $\rho$. The feature a cluster steers to also belongs to its fit,
and whether it is the feature of the flow depends on a condition on the
flow that differs at each order.
```

## `ch01.py`, Sec. 1.8 organization
The sentences are reordered to Preliminaries, Framework, then Tools. The Tools sentence ends "..., the robot dynamics, and the simulators that use them." (was "... and the robot dynamics.").

## `thesis_main.tex`, abstract
Old: `determines the field information available to it, and so the feature-based navigation it can perform.`
New: `determines the features of a flow it can navigate and what navigating them costs in robots, formation geometry, and noise.`
Added after the last sentence: `At each rung the feature the cluster steers to belongs to its fit, and it is the feature of the flow only under a condition on the flow, such as strain that outweighs rotation on a separatrix.`
The abstract body is now about 410 words.

## `ch04.py` (framework, now Ch. 3)
- Table 3.1: the zeroth row is split into "Zeroth, sensed vector" (1, none, heading only, which drifts on orbits) and "Zeroth, magnitude slope" (3, common line, heading down the speed, which cannot tell a saddle from a center). The first column was widened from 1.6 to 2.4 cm and the capabilities column narrowed from 5.2 to 4.6 cm. Caption addition: `The magnitude-slope row is a first-order fit of a scalar, the sensed speed, so it takes the count and degeneracy of the first order.`
- Cut (it would be a forward reference after the move): `Section~\ref{sec:ch2:dynamics} gives the first-order lag, speed limit, and stiction floor identified for the Decabots, which the simulations of later chapters reproduce.`

## `ch05.py`, Sec. 5.3
Old: `with the same formation matrix $\mathbf{A}$ as the first-order fit of Section~\ref{sec:ch6:estimation}.`
New: `where row $i$ of the formation matrix $\mathbf{A}$ is $[x_i,\ y_i,\ 1]$, so the three robots must not lie on a line.`
Deviation from the plan: the plan said to write $\boldsymbol{\Phi}_1$ of Sec. 3.2.1. But the $\mathbf{A}$ of Ch. 6 uses absolute coordinates with columns $(x, y, 1)$, while $\boldsymbol{\Phi}_1$ is centroid-relative with columns $(1, x, y)$, so $[\hat a, \hat b, \hat c]$ would have been misstated. $\mathbf{A}$ is now defined where it is first used.

## `ch06.py`
- Sec. 6.7.3: subs on the ported paragraph. `The vector-to-scalar primitive \cite{48}` became `The vector-to-scalar primitive of Section~\ref{sec:ch5:vector_to_scalar} \cite{48}`, and the speed symbol $S_i, S_c$ became $z_i, z_c$, the symbol of Sec. 5.3.
- Sec. 6.8: the end anchor is now `and about half of the orbit fluctuation.`, which drops `Ongoing and future work includes a) ..., b) moving the computation onto the robots, and c) detecting separatrices and heteroclinic orbits with a six-robot second-order fit.` Items a) and b) are in Ch. 9.

## `ch07.py`, Sec. 7.4
A sub removes ` The simulation code and the scripts\nbehind every figure are available from the authors on request.` Sec. 1.7 covers all code.

## `ch08.py`
The title changed from `Cross-Cutting Findings` to `Trade-Offs Across Fit Orders`.

## `ch02.py` and `ch10.py`: Verification by Substitution
The section moved from the end of the tools chapter to Sec. 10.2: the habit sentence, the table sentence, and the table (label now `tab:ch10:substitution`). It sits after "The evidence changed in kind..." and before "Ongoing and future work". The old second paragraph was dropped. Facts it carried that 10.2 does not: the testbed paper "promised digital twins of the Decabots ... together with controller substitution on a fixed lower architecture," and "the first-order study delivered both."
Sec. 10.2, first paragraph. Old: `determines the field information it has, and so the features of a flow that it can navigate, from a heading, to a critical point, to a separatrix.` New: `determines the features of a flow it can navigate, from a heading, to a critical point, to a separatrix, and what navigating them costs.`

## `apps.py`, Table A.1
Retitled "Fields used in this dissertation, with the chapters that use each and the section that defines it." The second column is renamed Features, and a "Defined in" column was added. New rows: reconstructed vortex and saddle, anisotropic node, saddle with rates 1 and -1/3, double-gyre cell, curved saddles, time-periodic double gyre, bent gyre, Bickley jet. The features entries repeat only what the defining section states.

## Not done
- No forward pointer in Sec. 5.6 to the V2S results of 6.7.3 and 8.2; both now point back to Sec. 5.3 instead.
- Nesting is not in the thesis statement: Sec. 8.8 calls it a suggested rule.
- (Done after the pass) `thesis_main.tex`: `\phantomsection` added before `\addcontentsline{toc}{chapter}{References}`, so the References TOC entry now links to the reference list on p. 131. Before, it linked to the last anchor ahead of it (Table 10.3; earlier, Sec. 10.2).
