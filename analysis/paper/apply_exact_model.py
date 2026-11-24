"""Queued edits to the critical points paper and letter after the 2026-11-23 rerun on the exact robot step.

    $VP analysis/paper/apply_exact_model.py              # dry run: check every match, write the batch file
    $VP analysis/paper/apply_exact_model.py --apply      # only when Chris says apply

Every number is computed from the rerun outputs (rerun_markers.py, theory_check.py, v4_numbers.json, the
revision_metrics summaries), not typed. Each edit is an exact string that must occur once in its file; the
script stops at the first edit that does not match. The dry run writes queued_exact_model_batch.md (old and
new text of every edit). --apply also copies the two regenerated figures into the paper folder.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANA = os.path.dirname(HERE)
ROOT = os.path.dirname(ANA)
sys.path.insert(0, ANA)
sys.path.insert(0, os.path.join(ANA, "simulation"))
import rerun_markers as rm  # noqa: E402
import theory_check as tc  # noqa: E402
import numpy as np  # noqa: E402

REV = os.path.join(ROOT, "Paper_Writing", "Systems Paper Revision")
PAPER = os.path.join(REV, "cwaight_systems_paper_revised", "cwaight_systems_paper_with_revisions.tex")
LETTER = os.path.join(REV, "Response_to_Reviewers.tex")
FIGS = {os.path.join(ANA, "limit_cycle", "figures", "fig_limit_cycle_column.pdf"): "fig_limit_cycle_2026.pdf",
        os.path.join(ANA, "simulation", "revision_metrics", "figures", "fig_nonlinear_triangles.pdf"):
            "fig_nonlinear_triangles_2026.pdf"}
RES = os.path.join(ANA, "simulation", "revision_metrics", "results")


def f1(x):
    return f"{x:.1f}"


def numbers():
    v = rm.values(rm.load(ANA))
    k_jury = 1 / (0.86 * 0.075)
    poles2 = np.sort(np.abs(np.roots([1, -(1 - 0.086 * 0.25), 0.086 * 0.75])))[::-1]
    v4 = json.load(open(os.path.join(ANA, "simulation", "v4_numbers.json")))
    a = 0.1 / 0.02
    rds = np.array([0.01, 0.10, 0.20, 0.30, 0.40, 0.50])          # the paper's commanded radii
    cf_max = 1000 * np.max(np.abs(tc.orbit_floor_sim(rds) - tc.r_star(rds, 0.055 + 0.02 + 0.05)))
    return dict(
        cf_max=f"{np.ceil(cf_max):.0f}",
        k_jury=f"{k_jury:.1f}", k_exact=f"{tc.k_max_exact():.1f}",
        p1=f"{poles2[0]:.2f}", p2=f"{poles2[1]:.2f}",
        alpha=f"{np.exp(-a):.3f}", alpha_L=f"{np.exp(-(0.1 - 0.055) / 0.02):.3f}",
        est_lo=f1(v["IV-A nonlinear estimate offset, successful trials (mm), min"]),
        est_hi=f1(v["IV-A nonlinear estimate offset, successful trials (mm), max"]),
        det_ok=f"{v['IV-A det sign predicts type, gyre + rot. saddle (trials)'] / 100:.0f}",
        rb_lo=f"{v['IV-B recon fields bias from 0.20 m, min (m)']:.3f}",
        rb_hi=f"{v['IV-B recon fields bias from 0.20 m, max (m)']:.3f}",
        gyre030=f"{abs(v['IV-B gyre bias at r_d 0.3 (m)']):.3f}",
        cf_med=f1(v4["closed_form"]["median_abs_mm"]),
        cov_pct=f"{np.ceil(v4['noise']['max_dev_pct']):.0f}",
        vf_lo=f1(v["VI-A hardware vortex farther than sims (cm), min"]),
        vf_hi=f1(v["VI-A hardware vortex farther than sims (cm), max"]),
        o_lo=f"{v['VI-A orbit r_d 0.01, hardware minus recon sim bias (mm), min']:.0f}",
        o_hi=f"{v['VI-A orbit r_d 0.01, hardware minus recon sim bias (mm), max']:.0f}",
        s_lo=f"{v['VI-A recon sim / hardware within-run spread, r_d >= 0.3 (%), min']:.0f}",
        s_hi=f"{v['VI-A recon sim / hardware within-run spread, r_d >= 0.3 (%), max']:.0f}",
        lc_r=f"{v['VI-B simulated limit cycle at r_d 0.10, mean radius (m)']:.3f}",
        lc_a=f"{v['VI-B simulated limit cycle at r_d 0.10, radial variation (m)']:.3f}",
        v2s_rmse=f"{v['VI-C max |RMSE V2S+oracle - Jacobian| over r_d, linear (m)']:.3f}")


def table_ii():
    """Rows of the paper's Table II (its condensed form of table_merged.py) from the new summaries."""
    S = json.load(open(os.path.join(RES, "summary.json")))
    N = json.load(open(os.path.join(RES, "nonlinear_summary.json")))
    A, O = S["sim"]["attraction"], S["sim"]["orbit"]
    cols = [A["sink"], A["vortex_nn_2026"], A["saddle_nn_2026"]] + \
        [N["attraction"][f]["success"] for f in ("gyre", "curved_saddle_irrot", "curved_saddle_rot")]

    def row(name, cells):
        return f"{name} & " + " & ".join(cells) + r" \\"

    def m4(x):
        return "$<$0.0001" if x < 5e-5 else f"{x:.4f}"

    def succ(c):
        t = [round(c[f"success_{k}cm"]) for k in (3, 4, 5)]
        return "100" if t == [100, 100, 100] else "/".join(str(x) for x in t)
    rows = {
        "bias": row("Bias (m)", [m4(c["bias"]) for c in cols]),
        "sigma": row(r"$\sigma$ (m)", [m4(c["scatter"]) for c in cols]),
        "ef": row(r"$\bar{e}_f \pm s_e$ (mm)", [f"{c['e_mean'] * 1000:.1f}$\\pm${c['e_sd'] * 1000:.1f}" for c in cols]),
        "loc": row(r"Loc.\ error (m)", [m4(c["est_ss_mean"]) for c in cols]),
        "tconv": row(r"$T_{\mathrm{conv}}$ (s)", [f"{c['t_settle_med_5cm']:.1f}" for c in cols]),
        "eu": row(r"$E_u$ (m$^2$/s)", [f"{c['E_real_mean']:.3f}" for c in cols]),
        "succ": row(r"$\le$\,3/4/5~cm (\%)", [succ(c) for c in cols]),
    }
    LIN = rm.LINEAR

    def sgn(x):
        if x is None or not np.isfinite(x):
            return "--"
        s = f"{x:+.3f}"
        return "0.000" if s in ("+0.000", "-0.000") else s.replace("-", "$-$")
    gen = open(os.path.join(ANA, "simulation", "revision_metrics", "tables", "table_sim_merged.tex")).read()
    for rd in ("0.01", "0.10", "0.20", "0.30", "0.40", "0.50"):
        line = next(l for l in gen.splitlines() if l.startswith(r"\quad " + rd))
        rows["orb" + rd] = line.replace(r"\newnum{", "").replace("} &", " &").replace(r"} \\", r" \\")
        assert sgn(np.mean([O[f][rd]["bias_w1"] for f in LIN])) in rows["orb" + rd]
    return rows


def edits():
    n = numbers()
    t = table_ii()
    P, L = PAPER, LETTER
    E = []
    E.append((P, "III-C: Eq. 13 is the exact sampled solution of Eq. 12",
r"""For digital implementation, each command is held over the control period $\Delta t$ of cycle $j$, with a fractional delay $f = L/\Delta t \in [0, 1)$, yielding
\begin{equation}\label{eq:momentum}
\begin{split}
&\bar{\mathbf{u}}_i[j] = (1-f)\,\mathbf{u}_i[j] + f\,\mathbf{u}_i[j-1],\\
&\tilde{\mathbf{v}} = \alpha\,\mathbf{v}_{r,i}[j] + (1-\alpha)\,g\,\bar{\mathbf{u}}_i[j],\\
&\mathbf{v}_{r,i}[j+1] = \tilde{\mathbf{v}}\,\min\{1,\ v_{\max}/\|\tilde{\mathbf{v}}\|\},\\
&\mathbf{p}_i[j+1] = \mathbf{p}_i[j] + \Delta t\,\mathbf{v}_{r,i}[j+1],
\end{split}
\end{equation}
where $\alpha = e^{-\Delta t/\tau}$ and the dead zone acts on $\bar{\mathbf{u}}_i$. At a 10~Hz control rate, $f = \rev{0.55}$ and $\alpha \approx \rev{0.007}$, so the robot reaches $g$ times its command within one cycle.""",
rf"""For digital implementation, each command is held over the control period $\Delta t$ of cycle $j$, so the delayed command is $\mathbf{{u}}_i[j-1]$ for the first $L$ of the period and $\mathbf{{u}}_i[j]$ for the rest. Integrating (\ref{{eq:continuous}}) over the period gives
\begin{{equation}}\label{{eq:momentum}}
\begin{{split}}
\mathbf{{v}}_{{r,i}}[j+1] &= \alpha\,\mathbf{{v}}_{{r,i}}[j] + g\,(b_1\mathbf{{u}}_i[j] + b_0\mathbf{{u}}_i[j-1]),\\
\mathbf{{p}}_i[j+1] &= \mathbf{{p}}_i[j] + c_v\mathbf{{v}}_{{r,i}}[j]\\
&\quad + g\,(c_1\mathbf{{u}}_i[j] + c_0\mathbf{{u}}_i[j-1]),
\end{{split}}
\end{{equation}}
where $\alpha = e^{{-\Delta t/\tau}}$, $\alpha_L = e^{{-(\Delta t - L)/\tau}}$, $b_1 = 1 - \alpha_L$, $b_0 = \alpha_L - \alpha$, $c_v = \tau(1 - \alpha)$, $c_1 = \Delta t - L - \tau b_1$, and $c_0 = L - \tau b_0$. Each command passes the dead zone, and its speed $g\|\mathbf{{u}}_i\|$ is capped at $v_{{\max}}$, before the delay. At a 10~Hz control rate, $\alpha \approx \rev{{{n['alpha']}}}$ and $\alpha_L \approx \rev{{{n['alpha_L']}}}$, and the robot follows a step command \rev{{0.075}}~s late."""))
    E.append((P, "III-D: the lag is treated as added delay in the Jury test",
r"""If the formation is held and the speed limit (inactive within $v_{\max}/k$ of $\hat{\mathbf{p}}^*$), the dead zone, and the lag ($\alpha \approx 0$) are neglected, the centroid follows (\ref{eq:momentum}) and its axes decouple. For each axis""",
r"""If the formation is held, the speed limit (inactive within $v_{\max}/k$ of $\hat{\mathbf{p}}^*$) and the dead zone are neglected, and the lag is treated as added delay, the centroid follows its command $L + \tau$ late and its axes decouple. With $f = (L + \tau)/\Delta t$, for each axis"""))
    E.append((P, "III-D: blend reference",
r"""is the estimate error blended over the period as in (\ref{eq:momentum}).""",
r"""is the estimate error blended over the period in the same way."""))
    E.append((P, "III-D: f Delta t is L + tau",
r"""the first condition binds; since $f\Delta t = L$, stability requires""",
r"""the first condition binds; since $f\Delta t = L + \tau$, stability requires"""))
    E.append((P, "III-D: Eq. 15", "0 < k < 1/(gL).", r"0 < k < 1/\bigl(g(L + \tau)\bigr)."))
    E.append((P, "III-D: bound, poles and the exact loop",
r"""For $g = 0.86$ and $L = 0.055$~s, the upper bound is \rev{21.1}~s$^{-1}$, and at $k = 1$~s$^{-1}$ the closed-loop poles have magnitudes \rev{0.91} and \rev{0.05}.""",
rf"""For $g = 0.86$ and $L + \tau = 0.075$~s, the upper bound is \rev{{{n['k_jury']}}}~s$^{{-1}}$ (\rev{{{n['k_exact']}}}~s$^{{-1}}$ for the exact loop of (\ref{{eq:momentum}})), and at $k = 1$~s$^{{-1}}$ the closed-loop poles have magnitudes \rev{{{n['p1']}}} and \rev{{{n['p2']}}}."""))
    E.append((P, "IV-A: covariance check (v4 E6, ideal robot)",
r"""on the analytical fields within \rev{5}\% for sides""",
rf"""on the analytical fields within \rev{{{n['cov_pct']}}}\% for sides"""))
    E.append((P, "IV-A: nonlinear estimate offset",
r"""despite the estimate staying \rev{2.6} to \rev{4.9}~mm""",
rf"""despite the estimate staying \rev{{{n['est_lo']}}} to \rev{{{n['est_hi']}}}~mm"""))
    E.append((P, "IV-A: det sign, two exceptions",
r"""The initial sign of $\det\hat{\mathbf{J}}$ determined the critical point type reached in all \rev{2000} gyre and rotational-saddle trials (Fig.~\ref{fig:nonlinear}(a)).""",
rf"""The initial sign of $\det\hat{{\mathbf{{J}}}}$ determined the critical point type reached in \rev{{{n['det_ok']}}} of \rev{{2000}} gyre and rotational-saddle trials (Fig.~\ref{{fig:nonlinear}}(a)); the other two straddled the diamond."""))
    for key, old in (("bias", r"Bias (m) & 0.0012 & 0.0031 & 0.0091 & 0.0017 & 0.0011 & 0.0012 \\"),
                     ("sigma", r"$\sigma$ (m) & 0.0226 & 0.0212 & 0.0242 & 0.0240 & 0.0224 & 0.0235 \\"),
                     ("ef", r"$\bar{e}_f \pm s_e$ (mm) & 22.6$\pm$0.9 & 20.1$\pm$7.3 & 24.7$\pm$7.5 & 23.8$\pm$3.4 & 22.1$\pm$3.5 & 23.4$\pm$2.2 \\"),
                     ("loc", r"Loc.\ error (m) & $<$0.0001 & 0.0101 & 0.0134 & 0.0043 & 0.0049 & 0.0026 \\"),
                     ("tconv", r"$T_{\mathrm{conv}}$ (s) & 2.3 & 2.4 & 2.5 & 1.9 & 2.4 & 2.1 \\"),
                     ("eu", r"$E_u$ (m$^2$/s) & 0.068 & 0.065 & 0.066 & 0.042 & 0.070 & 0.055 \\"),
                     ("succ", r"$\le$\,3/4/5~cm (\%) & 100 & 91/100/100 & 68/100/100 & 99/100/100 & 100 & 100 \\"),
                     ("orb0.01", r"\quad 0.01 & +0.042 & +0.039 & +0.034 & +0.044 & +0.042 & +0.043 \\"),
                     ("orb0.10", r"\quad 0.10 & +0.018 & +0.006 & 0.000 & +0.018 & +0.018 & +0.018 \\"),
                     ("orb0.20", r"\quad 0.20 & +0.010 & +0.038 & +0.045 & $-$0.013 & +0.011 & $-$0.005 \\"),
                     ("orb0.30", r"\quad 0.30 & +0.007 & +0.048 & +0.050 & $-$0.064 & +0.021 & $-$0.044 \\"),
                     ("orb0.40", r"\quad 0.40 & +0.005 & +0.046 & +0.043 & -- & -- & $-$0.097 \\"),
                     ("orb0.50", r"\quad 0.50 & +0.004 & +0.027 & +0.019 & -- & -- & -- \\")):
        if t[key] != old:
            E.append((P, f"Table II: {key}", old, t[key]))
    E.append((P, "IV-B: reconstructed bias range",
r"""bias lies between \rev{0.019} and \rev{0.050}~m""",
rf"""bias lies between \rev{{{n['rb_lo']}}} and \rev{{{n['rb_hi']}}}~m"""))
    E.append((P, "IV-B: gyre orbit bias at 0.3",
r"""orbited inside $r_d$, by \rev{0.064}~m""",
rf"""orbited inside $r_d$, by \rev{{{n['gyre030']}}}~m"""))
    E.append((P, "VI-A: closed form at the paper settings and across sweeps",
r"""closed form matches simulation within \rev{3}~mm at every commanded radius""",
rf"""closed form matches simulation within \rev{{{n['cf_max']}}}~mm at every commanded radius"""))
    E.append((P, "VI-A: closed form median across sweeps",
r"""it matches to a median of \rev{1.2}~mm""",
rf"""it matches to a median of \rev{{{n['cf_med']}}}~mm"""))
    E.append((P, "VI-A: hardware vortex farther than paired sims",
r"""hardware vortex ends \rev{0.4} to \rev{1.5}~cm farther""",
rf"""hardware vortex ends \rev{{{n['vf_lo']}}} to \rev{{{n['vf_hi']}}}~cm farther"""))
    E.append((P, "VI-A: orbit gap at r_d 0.01",
r"""reconstructed-field simulations by \rev{14} to \rev{19}~mm""",
rf"""reconstructed-field simulations by \rev{{{n['o_lo']}}} to \rev{{{n['o_hi']}}}~mm"""))
    E.append((P, "VI-A: share of hardware spread",
r"""reconstructed fields produce \rev{27} to \rev{63}\%""",
rf"""reconstructed fields produce \rev{{{n['s_lo']}}} to \rev{{{n['s_hi']}}}\%"""))
    E.append((P, "VI-B: simulated limit cycle",
r"""has a mean radius of \rev{0.111}~m and a radial variation of \rev{0.029}~m around the loop""",
rf"""has a mean radius of \rev{{{n['lc_r']}}}~m and a radial variation of \rev{{{n['lc_a']}}}~m around the loop"""))
    E.append((P, "VI-C: V2S with oracle against Jacobian",
r"""matched the Jacobian method within \rev{0.004}~m RMSE""",
rf"""matched the Jacobian method within \rev{{{n['v2s_rmse']}}}~m RMSE"""))
    old_v2s = open(os.path.join(ANA, "_archive_asbuilt_2026-11-16", "simulation", "revision_metrics", "tables",
                                "table_v2s.tex")).read().split("\n", 1)[1].strip()
    new_v2s = open(os.path.join(ANA, "simulation", "revision_metrics", "tables", "table_v2s.tex")).read().split("\n", 1)[1].strip()
    E.append((P, "VI-C: Table (V2S comparison), regenerated by baselines_v2s.py --table", old_v2s, new_v2s))
    E.append((P, "Conclusion: det sign",
r"""On curved fields the sign of $\det\hat{\mathbf{J}}$ on the first cycle decided which type of critical point the cluster reached.""",
rf"""On curved fields the sign of $\det\hat{{\mathbf{{J}}}}$ on the first cycle decided the type of critical point reached in \rev{{{n['det_ok']}}} of \rev{{2000}} trials."""))
    E.append((L, "Letter 1.1: nonlinear estimate offset and the det-sign quote",
r"""localized the true point to \rev{2.6} to \rev{4.9}~mm. The gyre cell holds five critical points, and on it and the rotational saddle the ``initial sign of $\det\hat{\mathbf{J}}$ determined the critical point type reached in all \rev{2000} gyre and rotational-saddle trials''""",
rf"""localized the true point to \rev{{{n['est_lo']}}} to \rev{{{n['est_hi']}}}~mm. The gyre cell holds five critical points, and on it and the rotational saddle the ``initial sign of $\det\hat{{\mathbf{{J}}}}$ determined the critical point type reached in \rev{{{n['det_ok']}}} of \rev{{2000}} gyre and rotational-saddle trials''"""))
    E.append((L, "Letter: Jury test with the lag as added delay",
r"""The Jury test on the reduced model, with the speed limit inactive near the target and the lag neglected, gives the gain condition (15).""",
r"""The Jury test on the reduced model, with the speed limit inactive near the target and the lag treated as added delay, gives the gain condition (15), and the eigenvalues of the exact sampled loop confirm it."""))
    E.append((L, "Letter: closed form quotes",
r"""``matches simulation within'' \rev{3}~mm at every radius and a median of \rev{1.2}~mm""",
rf"""``matches simulation within'' \rev{{{n['cf_max']}}}~mm at every radius and a median of \rev{{{n['cf_med']}}}~mm"""))
    return [e for e in E if e[2] != e[3]]


def main():
    apply = "--apply" in sys.argv
    E = edits()
    text = {p: open(p).read() for p in {e[0] for e in E}}
    md = ["# Queued edits: critical points paper and letter, exact robot step (2026-11-23)", "",
          "Generated by `analysis/paper/apply_exact_model.py` (dry run). Numbers come from the rerun outputs; "
          "see `analysis/RERUN_EXACT_REPORT.md`. Nothing here is applied until Chris says apply.", ""]
    for i, (p, desc, old, new) in enumerate(E, 1):
        k = text[p].count(old)
        if k != 1:
            sys.exit(f"edit {i} ({desc}): old text found {k} times in {os.path.basename(p)}; stopping")
        text[p] = text[p].replace(old, new)
        md += [f"## {i}. {desc} ({os.path.basename(p)})", "", "Old:", "```latex", old, "```", "New:", "```latex", new, "```", ""]
    md += ["## Figures", "", "Copied on apply: " + "; ".join(f"`{os.path.relpath(s, ROOT)}` to `{d}`" for s, d in FIGS.items()), ""]
    open(os.path.join(HERE, "queued_exact_model_batch.md"), "w").write("\n".join(md))
    print(f"{len(E)} edits match exactly once; batch written to queued_exact_model_batch.md")
    if not apply:
        print("dry run: nothing applied")
        return
    for p, s in text.items():
        open(p, "w").write(s)
    for src, dst in FIGS.items():
        shutil.copy(src, os.path.join(os.path.dirname(PAPER), dst))
    with open(os.path.join(HERE, "numbers_map.csv"), "a", newline="") as fh:
        import csv
        w = csv.writer(fh)
        for i, (p, desc, old, new) in enumerate(E, 1):
            w.writerow([f"round5-{i}", "rev", "", desc, "exact robot step rerun 2026-11-23",
                        "analysis/RERUN_EXACT_REPORT.md; analysis/rerun_markers.py; apply_exact_model.py"])
    print("applied to", ", ".join(os.path.basename(p) for p in text), "and copied", len(FIGS), "figures;",
          "numbers_map.csv rows round5-1 to", f"round5-{len(E)}")


if __name__ == "__main__":
    main()
