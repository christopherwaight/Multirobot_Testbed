"""Draft_16: proofread and strip-down of Draft_15 (Chris's "Draft 15 Thoughts", 2026-12-08).

    python3 Paper_Writing/Separatrix_and_OW_Paper/Plans/apply_draft16.py --through 0            # dry run, writes the batch
    python3 Paper_Writing/Separatrix_and_OW_Paper/Plans/apply_draft16.py --through 2 --apply    # write Draft_16.tex

Draft_15.tex is read, never written (the thesis ports it). Stage 0 is the agreed batch; stages 1 to 3 are
the cuts toward 10 pages, in Chris's order, applied only as far as needed. Every edit is exact: a replace
must match once, and a cut must find its start once and its end after it. The script stops at the first
miss. --apply refuses to overwrite an existing Draft_16.tex without --force.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
SRC, DST = os.path.join(PAPER, "Draft_15.tex"), os.path.join(PAPER, "Draft_16.tex")
OUT = os.path.join(HERE, "Draft_16_batch.md")
FIGS = ["noise_seven_starts_col_d15_v2.png", "beyond_fields_d15.png"]

E = []


def rep(stage, title, old, new):
    E.append((stage, title, "rep", old, new))


def cut(stage, title, start, end, new=""):
    E.append((stage, title, "cut", (start, end), new))


# ---------------------------------------------------------------- stage 0: agreed batch
rep(0, "header",
    "% FROZEN 2026-11-20: the PhD thesis assembler copies this file by exact match. Do not edit; see Plans/Draft_14_FROZEN.md.",
    "% Draft_16 (2026-12-08): proofread and strip-down of Draft_15 (Plans/Draft_16_changes.md). The PhD thesis ports Draft_15, not this file.")
rep(0, "II-B: drop the three-robot counterpart",
    "measurements, the\nsecond-order counterpart of the three-robot minimum for a linear fit\n\\cite[Prop.~1]{10}. Each robot",
    "measurements. Each robot")
rep(0, "II-E: stack Eq. (13)",
    "\\begin{equation}\nu = -\\pi A \\sin(\\pi x_f)\\cos(\\pi y_f), \\quad\nv = \\pi A \\cos(\\pi x_f)\\sin(\\pi y_f),\n\\label{eq:dg_u}",
    "\\begin{equation}\n\\begin{aligned}\nu &= -\\pi A \\sin(\\pi x_f)\\cos(\\pi y_f), \\\\\nv &= \\pi A \\cos(\\pi x_f)\\sin(\\pi y_f),\n"
    "\\end{aligned}\n\\label{eq:dg_u}")
rep(0, "II-E: Jacobian entries as their own equation",
    "The analytical Jacobian entries are\n$u_x = -\\pi^2 A \\cos\\pi x_f \\cos\\pi y_f = -v_y$ and\n"
    "$u_y = \\pi^2 A \\sin\\pi x_f \\sin\\pi y_f = -v_x$, with subscripts denoting\npartial derivatives of the true field.",
    "The analytical Jacobian entries are\n\\begin{equation}\n\\begin{aligned}\n"
    "u_x &= -\\pi^2 A \\cos\\pi x_f \\cos\\pi y_f = -v_y, \\\\\n"
    "u_y &= \\pi^2 A \\sin\\pi x_f \\sin\\pi y_f = -v_x,\n\\end{aligned}\n\\label{eq:dg_jac}\n\\end{equation}\n"
    "with subscripts denoting partial derivatives of the true field.")
cut(0, "II-E: delete the fit check and the H_D paragraph (#3)",
    "These closed forms also check the fit.", "eigenvalue stays positive up to\nthe saddles.\n\n\n")
rep(0, "Fig. 3 smaller", "width=0.8\\columnwidth]{figures/pentagon_formation.png}",
    "width=0.6\\columnwidth]{figures/pentagon_formation.png}")
rep(0, "III-B: ripple of #3",
    "of a trench \\cite{33}, and on the benchmark the fitted eigenvectors lie\n"
    "close to the true trench directions (Section~\\ref{sec:dg_example}).",
    "of a trench \\cite{33}.")
rep(0, "II-D: hook", " A small\nratio is necessary rather than sufficient.", "")
rep(0, "III-C: isotropic points (#4) and the smooth-crest hook",
    "strain vanishes. In general such a point is isolated, so a crest is a\n"
    "smooth saddle where $\\nabla\\hat{s}_1$ vanishes and the tangent rule is\n"
    "least reliable. On the benchmark the shear strain vanishes identically, the\n"
    "isotropic points form curves, and the crest sits on one at a kink of\n"
    "$s_1$. There the tangent swaps eigenvector, and the rule follows the swap\n"
    "with no dedicated test, since $\\nabla\\hat{s}_1$ stays large on either\n"
    "side. Above the origin $u_x < 0$ and the trench follows $\\mathbf{e}_2$,\n"
    "an attracting OECS; below, $u_x > 0$ gives $\\mathbf{e}_1$, a repelling\nOECS.",
    "strain vanishes. On the benchmark the crest sits on an isotropic point, at\n"
    "a kink of $s_1$. There the tangent swaps eigenvector, and the rule follows\n"
    "the swap with no dedicated test, since $\\nabla\\hat{s}_1$ stays large on\neither side.")
rep(0, "III-C: capture-test hook",
    "$\\hat{s}_1 < 0$, so\nthe test can also pass at a smooth crest. On the benchmark",
    "$\\hat{s}_1 < 0$. On the benchmark")
cut(0, "III-D: delete the section (#5)",
    "\\subsection{Closed-Loop Behavior}", "Table~\\ref{tab:params} collects the operating points.\n\n")
rep(0, "IV-A: Table I cited here instead",
    "$\\rho = 0.075$. Trials vary only the initial heading",
    "$\\rho = 0.075$. Table~\\ref{tab:params} collects the operating points. Trials vary only the initial heading")
rep(0, "IV-B: ripple of III-D (friction ring)",
    "from it, inside the friction ring of\nSection~\\ref{sec:closed_loop}, and the $s_1$ tracker",
    "from it, and the $s_1$ tracker")
rep(0, "IV-B: ripple of III-D (gain bound)",
    "Where its gain exceeds the bound, the $s_1$ path wiggles", "The $s_1$ path wiggles")
rep(0, "Fig. 7: sparse layout", "figures/noise_seven_starts_col_d15.png",
    "figures/noise_seven_starts_col_d15_v2.png")
rep(0, "Fig. 7 caption",
    "Ticks and labels mark the noise\n    level at which retention falls to 50\\%, and each inset marks the start\n"
    "    (dot), the separatrix, and $\\mathbf{p}^*_1$ (star).",
    "Ticks mark the noise\n    level at which retention falls to 50\\%, given at lower left for each\n    tracker.")
cut(0, "IV-C: delete the noise-floor and radius paragraph (#7)",
    "The closed form of Section~\\ref{sec:sensitivity} predicts where both must",
    "has not yet set the limit.\n\n")
rep(0, "IV-C: ripple of III-D (halving g_perp)",
    " Halving $g_\\perp$, which brings the $s_1$\ntracker's gain under the bound of Section~\\ref{sec:closed_loop}\n"
    "everywhere, changes its retention by at most \\rev{1.6} points.", "")
rep(0, "IV-C: ripple of #3 (pointer)",
    "near the saddles\n(Section~\\ref{sec:dg_example}), so noise", "near the saddles,\nso noise")
rep(0, "IV-D: hook", "transport velocity, so the match is empirical\nrather than exact.", "transport velocity.")
cut(0, "IV-D: rotating-frame drift trimmed (#2)",
    "The frame's added\nvorticity $2\\Omega$ shifts", "it ends \\rev{0.140} to \\rev{0.141} away.",
    "The frame's added\nvorticity $2\\Omega$ shifts $D'$ by (\\ref{eq:D_not_objective}), and its\n"
    "transport velocity moves the fitted stagnation point that the hold aims at,\n"
    "so at $|\\Omega| = 0.18$ the $D$ tracker ends \\rev{0.140} to \\rev{0.141} from\n$\\mathbf{p}^*_1$.")
rep(0, "Fig. 9: new figure", "figures/beyond_steady_d15.png", "figures/beyond_fields_d15.png")
cut(0, "Fig. 9 caption",
    "\\caption{Each tracker rides a trench of its own field. Separatrices",
    "trench runs nearly flat below the separatrix.}",
    "\\caption{Each tracker rides a trench of its own field, colored as in\n"
    "    Fig.~\\ref{fig:dg_fields}(b, c). Bent gyre, $\\delta = 0.2$, over (a) $D$ and\n"
    "    (b) $s_1$, and the Bickley jet over (c) $D$ and (d) $s_1$: the separatrix\n"
    "    (black), the true trench of the field (dashed), and one noise-free ride of\n"
    "    its tracker (heavy) from S1 on the gyre and from B2, on the separatrix,\n"
    "    on the jet. Filled end markers reached the downstream saddle. Both\n"
    "    trenches bow past the bent separatrix, and on the jet the $s_1$ trench\n"
    "    runs nearly flat below it.}")
rep(0, "IV-E: steady panel is now Fig. 1", "(Fig.~\\ref{fig:beyond}(a))", "(Fig.~\\ref{fig:dg_fields})")
rep(0, "IV-E: delete", "Two failures have other causes. ", "")
rep(0, "V-B: delete", "Small changes to the shared start show which of these behaviors are\nreliable. ", "")
cut(0, "VI: delete the two caveat paragraphs",
    "Both trackers follow trenches of their own fields, which leave a\nseparatrix",
    "but untested in a physical flow.\n\n")

# ---------------------------------------------------------------- stages toward 10 pages
cut(1, "IV-C: delete the S6/S7 fitted-Hessian paragraph",
    "The $D$ tracker's smaller margin from S6 and S7", "without changing success.\n\n")
cut(2, "II-C: delete the opening sentence and the Formation subsubsection",
    "Three things limit the fit: the formation, the noise on each reading,", "a conic.\n\n")
cut(3, "II-C: measurement noise keeps only its model",
    " The fit is linear in the\nreadings, so the noise", "second derivative $\\rev{2.53}\\,\\sigma_{uv}/\\rho^2$.")
rep(3, "II-C: heading", "\\subsection{Estimator Sensitivity}", "\\subsection{Noise Models}")

rep(4, "IV-E becomes its own section",
    "\\subsection{Beyond the Steady Gyre}\n\\label{sec:beyond}",
    "\\section{Time-Periodic Gyre, Bent Gyre, and Bickley Jet}\n\\label{sec:beyond}")

rep(5, "II-C: restore the covariance (not the gains or the heading clause)",
    "$\\eta \\sim \\mathcal{N}(0, \\sigma_{uv}^2)$.\n\n\\subsubsection{Position Noise}",
    "$\\eta \\sim \\mathcal{N}(0, \\sigma_{uv}^2)$. The fit is linear in the\n"
    "readings, so the noise reaches the coefficients as\n"
    "$\\boldsymbol{\\Phi}^{-1}\\boldsymbol{\\eta}$, where $\\boldsymbol{\\eta}$\n"
    "stacks the noise of the six robots. It adds no bias, and its covariance is\n"
    "$\\mathrm{Cov}(\\hat{\\boldsymbol{\\theta}}) =\n"
    "\\sigma_{uv}^2(\\boldsymbol{\\Phi}^\\top\\boldsymbol{\\Phi})^{-1}$ for each of\n"
    "$\\hat{\\boldsymbol{\\theta}}_u$ and $\\hat{\\boldsymbol{\\theta}}_v$, which\n"
    "are independent.\n\n\\subsubsection{Position Noise}")

# ---------------------------------------------------------------- stage 6: one-word last lines (runts)
rep(6, "runt II-A", "row-wise gives us the $n \\times 6$", "row-wise gives the $n \\times 6$")
rep(6, "runt II-E", "denoting partial derivatives of the true field.", "denoting derivatives of the true field.")
rep(6, "runt III-A", "The simulation code and the scripts\nbehind every figure are available",
    "The simulation code and figure scripts\nare available")
rep(6, "runt III-B (ridge)", "This follows the height-ridge definition\nof a trench",
    "This is the height-ridge definition\nof a trench")
rep(6, "runt III-B (Eq. 16)", "Combining the two channels, the crest test selects", "The crest test selects")
rep(6, "runt VI future work", "derivatives on which the true $\\mathbf{H}_D$ and the transverse curvature\nof an $s_1$ trench depend.",
    "derivatives that set the true $\\mathbf{H}_D$ and the transverse curvature\nof an $s_1$ trench.")
rep(6, "runt Table II caption", "fitted $|\\hat{\\omega}|/2\\hat{r}$ along the\nride.}", "fitted $|\\hat{\\omega}|/2\\hat{r}$ on the\nride.}")

rep(7, "Fig. 1 slightly smaller (0.95 to 0.88)", "width=0.95\\columnwidth]{figures/double_gyre_fields.png}",
    "width=0.88\\columnwidth]{figures/double_gyre_fields.png}")

rep(8, "III-A: robots move over ground", "each robot follows its velocity command\nthrough the model",
    "each robot follows its velocity command\nover ground through the model")
rep(8, "Fig. 9 caption: drop the start names", "its tracker (heavy) from S1 on the gyre and from B2, on the separatrix,\n    on the jet. Filled",
    "its tracker (heavy). Filled")

rep(9, "Fig. 1 as large as fits (0.88 to 0.89)", "width=0.88\\columnwidth]{figures/double_gyre_fields.png}",
    "width=0.89\\columnwidth]{figures/double_gyre_fields.png}")
rep(9, "Fig. 3 as large as fits (0.6 to 0.7)", "width=0.6\\columnwidth]{figures/pentagon_formation.png}",
    "width=0.7\\columnwidth]{figures/pentagon_formation.png}")


def build(through):
    t = open(SRC).read()
    done = []
    for stage, title, kind, old, new in E:
        if stage > through:
            continue
        if kind == "rep":
            n = t.count(old)
            if n != 1:
                sys.exit(f"ABORT stage {stage}, {title}: matched {n} times")
            t = t.replace(old, new)
            removed = old
        else:
            start, end = old
            n = t.count(start)
            if n != 1:
                sys.exit(f"ABORT stage {stage}, {title}: start matched {n} times")
            i = t.index(start)
            j = t.find(end, i)
            if j < 0:
                sys.exit(f"ABORT stage {stage}, {title}: end not found after start")
            removed = t[i:j + len(end)]
            t = t[:i] + new + t[j + len(end):]
        done.append((stage, title, removed, new))
    return t, done


def main():
    args = sys.argv[1:]
    through = int(args[args.index("--through") + 1]) if "--through" in args else 0
    t, done = build(through)
    with open(OUT, "w") as f:
        f.write(f"# Draft_16 batch (generated by Plans/apply_draft16.py, stages 0 to {through})\n\n")
        for i, (stage, title, old, new) in enumerate(done, 1):
            f.write(f"## {i}. Stage {stage}: {title}\n\nOld:\n```latex\n{old}\n```\nNew:\n```latex\n{new}\n```\n\n")
    print(f"{len(done)} edits (stages 0 to {through}) match exactly; batch written to {os.path.basename(OUT)}")
    if "--apply" not in args:
        print("dry run: nothing written")
        return
    missing = [n for n in FIGS if not os.path.exists(os.path.join(PAPER, "figures", n))]
    if missing:
        sys.exit(f"refusing --apply: missing figures {missing}")
    if os.path.exists(DST) and "--force" not in args:
        sys.exit("refusing --apply: Draft_16.tex exists (pass --force to rebuild it from Draft_15)")
    open(DST, "w").write(t)
    print(f"wrote Draft_16.tex (stages 0 to {through})")


if __name__ == "__main__":
    main()
