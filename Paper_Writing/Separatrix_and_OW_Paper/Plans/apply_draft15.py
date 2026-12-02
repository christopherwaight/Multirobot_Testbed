"""Draft_15: Draft_14 on the exact robot step. Queued; applied only when Chris says apply.

    python3 Paper_Writing/Separatrix_and_OW_Paper/Plans/apply_draft15.py           # dry run: check matches, write the batch
    python3 Paper_Writing/Separatrix_and_OW_Paper/Plans/apply_draft15.py --apply   # write Draft_15.tex, copy figures

Draft_14.tex is read, never written. Every edit is an exact string that must occur once; the script stops at the first
miss. Values are from the d15 runs (Plans/Draft_15_exact_model.md, "Final values"); the Table II ratio column is
computed here from experiments/unsteady_dg/outputs/path_ratio_d15_10k.csv, so --apply refuses until that file and
the d15 figures exist.
"""
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PAPER))
VF = os.path.join(ROOT, "trunk", "Python_Simulations", "Vector_Fields", "VF_Robot")
SRC, DST = os.path.join(PAPER, "Draft_14.tex"), os.path.join(PAPER, "Draft_15.tex")
OUT = os.path.join(HERE, "Draft_15_batch.md")
RATIO = os.path.join(VF, "experiments", "unsteady_dg", "outputs", "path_ratio_d15_10k.csv")
OECS = os.path.join(VF, "experiments", "outputs", "oecs")
COPY = {os.path.join(OECS, "traverse_vs_logic_c_seven_d15.png"): "traverse_vs_logic_c_seven_d15.png",
        os.path.join(OECS, "separatrix_formation_seven_d15.png"): "separatrix_formation_seven_d15.png",
        os.path.join(OECS, "objectivity_rotating_d15.png"): "objectivity_rotating_d15.png"}
WRITTEN = [os.path.join(PAPER, "figures", f) for f in ("noise_seven_starts_col_d15.png", "beyond_steady_d15.png")]


def ratios():
    """Table II ratio cells, median over starts of each trial set's median |w|/2r, two decimals."""
    if not os.path.exists(RATIO):
        return None
    import pandas as pd
    pr = pd.read_csv(RATIO)
    cell = {}
    for key, field, par in (("steady", "tp", 0.0), ("tp1", "tp", 0.1), ("tp25", "tp", 0.25),
                            ("bent1", "bent", 0.1), ("bent2", "bent", 0.2), ("bick", "bickley", 0.3)):
        v = [float(pr[(pr.field == field) & np.isclose(pr.par, par) & (pr.tracker == t)].ratio_med.median())
             for t in ("D", "s1")]
        cell[key] = rf"\rev{{{v[0]:.2f}}}/\rev{{{v[1]:.2f}}}"
    return cell


def edits(R):
    P = (lambda k: R[k]) if R else (lambda k: "PENDING")
    E = []
    add = lambda title, old, new: E.append((title, old, new))
    add("header", r"% \rev{} marks a number new or changed in Draft_14; each one is traced in",
        r"% Draft_15 (2026-12): Draft_14 rerun on the exact robot step (Plans/Draft_15_exact_model.md).""\n"
        r"% \rev{} marks a number new or changed in Draft_14; each one is traced in")
    add("III-A: the simulation steps the model exactly",
        "A\nPython simulation integrates each robot's position by explicit Euler at the\ncontrol period $\\Delta t = 0.1$~s.",
        "A\nPython simulation steps each robot's model exactly over the control period\n"
        "$\\Delta t = 0.1$~s, with each command held over the period \\cite{10}.")
    add("III-D: the loop-gain bound",
        "delay and gain of Section~\\ref{sec:arch}, the sampled loop is\n"
        "exponentially stable for loop gains below $1/(gL) = \\rev{21.1}$ per unit\n"
        "time, or \\rev{16.1} with the lag included, and as a stable linear loop it",
        "delay, lag, and gain of Section~\\ref{sec:arch}, the sampled loop is\n"
        "exponentially stable for loop gains below $1/\\bigl(g(L + \\tau)\\bigr) = \\rev{15.5}$ per unit\n"
        "time when the lag is treated as added delay, or \\rev{16.1} for the exact\n"
        "sampled loop, and as a stable linear loop it")
    add("III-D: thresholds are against the exact bound",
        "$k = 3$ at the crest and exceeds the bound only within",
        "$k = 3$ at the crest and exceeds the exact bound only within")
    add("IV-B: clean-run end distances",
        "settles \\rev{0.005} to \\rev{0.006} from it, inside the friction ring of\n"
        "Section~\\ref{sec:closed_loop}, and the $s_1$ tracker within \\rev{0.009}.",
        "settles \\rev{0.004} to \\rev{0.005} from it, inside the friction ring of\n"
        "Section~\\ref{sec:closed_loop}, and the $s_1$ tracker within \\rev{0.021}.")
    add("IV-B: s1 wiggle", "a median \\rev{0.004} from it below",
        "a median \\rev{0.004} to \\rev{0.005} from it below")
    add("IV-C: D radius ratio", "tracker's 50\\% retention level rises by a factor of \\rev{5.1} and\n\\rev{5.1} from",
        "tracker's 50\\% retention level rises by a factor of \\rev{5.2} and\n\\rev{5.1} from")
    add("IV-C: s1 radius ratio", "and the $s_1$ tracker's rises by \\rev{2.6} from",
        "and the $s_1$ tracker's rises by \\rev{2.7} from")
    add("IV-C: sigma_uv ratios",
        "retention level is \\rev{4.4} to \\rev{5.7} times the $s_1$ tracker's above\n"
        "the origin, \\rev{3.7} times at it, and \\rev{1.3} to \\rev{1.4} times from S6",
        "retention level is \\rev{4.6} to \\rev{5.9} times the $s_1$ tracker's above\n"
        "the origin, \\rev{3.8} times at it, and \\rev{1.5} to \\rev{1.6} times from S6")
    add("IV-C: sigma_p ratios", "noise the ratios are \\rev{2.6} to \\rev{4.6} and \\rev{1.4}.",
        "noise the ratios are \\rev{2.8} to \\rev{4.6} and \\rev{1.5}.")
    add("IV-C: g_perp", "changes its retention by at most \\rev{1.3} points.",
        "changes its retention by at most \\rev{1.6} points.")
    add("IV-C: reversal hazard", "step is \\rev{0.14} in the top tenth of the separatrix and\n\\rev{0.002} to \\rev{0.004} midway.",
        "step is \\rev{0.13} in the top tenth of the separatrix and\n\\rev{0.003} to \\rev{0.004} midway.")
    add("IV-C: fallback, S6 and S7",
        "$\\mathbf{p}^*_1$, against \\rev{80}\\% and \\rev{81}\\% of the rest.",
        "$\\mathbf{p}^*_1$, against \\rev{84}\\% and \\rev{82}\\% of the rest.")
    add("IV-C: fallback reaching p1*", "$y = -0.30$, and only \\rev{33}\\% and \\rev{40}\\% of those trials reach",
        "$y = -0.30$, and only \\rev{34}\\% and \\rev{42}\\% of those trials reach")
    add("IV-C: fallback, S1 and S2", "the same happens in \\rev{75}\\%\nand \\rev{85}\\% of trials",
        "the same happens in \\rev{76}\\%\nand \\rev{85}\\% of trials")
    add("IV-D: s1 offsets",
        "from the separatrix of \\rev{0.010} in the inertial frame and at most\n"
        "\\rev{0.015} in the rotating ones. No trial loses the straddle, and every\n"
        "trial holds $\\mathbf{p}^*_1$, ending \\rev{0.012} to \\rev{0.015} from it.",
        "from the separatrix of \\rev{0.012} in the inertial frame and at most\n"
        "\\rev{0.016} in the rotating ones. No trial loses the straddle, and every\n"
        "trial holds $\\mathbf{p}^*_1$, ending \\rev{0.012} to \\rev{0.018} from it.")
    add("IV-D: D offsets and straddle",
        "\\rev{0.063} at $|\\Omega| = 0.18$, where \\rev{28} to \\rev{32}\\% of trials",
        "\\rev{0.064} at $|\\Omega| = 0.18$, where \\rev{33} to \\rev{37}\\% of trials")
    add("IV-D: end distances",
        "\\rev{0.072} from $\\mathbf{p}^*_1$, against \\rev{0.012} for the $s_1$\n"
        "tracker, and at $0.18$, where the shift reaches \\rev{0.091}, beyond $\\rho$,\n"
        "it ends \\rev{0.138} away.",
        "\\rev{0.072} from $\\mathbf{p}^*_1$, against \\rev{0.012} to \\rev{0.015} for the $s_1$\n"
        "tracker, and at $0.18$, where the shift reaches \\rev{0.091}, beyond $\\rho$,\n"
        "it ends \\rev{0.140} to \\rev{0.141} away.")
    add("Table II: steady", "& 100/100 & 100/100 & 100/100 & 0/0 & \\rev{0.01}/\\rev{0.02} \\\\",
        f"& 100/100 & 100/100 & 100/100 & 0/0 & {P('steady')} \\\\")
    add("Table II: TP 0.1", "& \\rev{97}/\\rev{96} & \\rev{97}/\\rev{61} & & \\rev{3}/\\rev{4} & \\rev{0.11}/\\rev{0.07} \\\\",
        f"& \\rev{{97}}/\\rev{{96}} & \\rev{{97}}/\\rev{{61}} & & \\rev{{3}}/\\rev{{4}} & {P('tp1')} \\\\")
    add("Table II: TP 0.25", "& \\rev{40}/\\rev{62} & \\rev{12}/\\rev{15} & & \\rev{15}/\\rev{26} & \\rev{0.09}/\\rev{0.19} \\\\",
        f"& \\rev{{38}}/\\rev{{63}} & \\rev{{11}}/\\rev{{15}} & & \\rev{{15}}/\\rev{{27}} & {P('tp25')} \\\\")
    add("Table II: bent 0.1",
        "& \\rev{71}/\\rev{100} & \\rev{67}/\\rev{29} & \\rev{71}/\\rev{70} & 0/$<$1 & \\rev{0.25}/\\rev{0.33} \\\\",
        f"& \\rev{{71}}/\\rev{{100}} & \\rev{{67}}/\\rev{{25}} & \\rev{{71}}/\\rev{{66}} & 0/$<$1 & {P('bent1')} \\\\")
    add("Table II: bent 0.2",
        "& \\rev{51}/\\rev{61} & \\rev{8}/\\rev{9} & \\rev{50}/\\rev{26} & 0/\\rev{9} & \\rev{0.52}/\\rev{0.53} \\\\",
        f"& \\rev{{60}}/\\rev{{61}} & \\rev{{9}}/\\rev{{7}} & \\rev{{57}}/\\rev{{23}} & 0/\\rev{{9}} & {P('bent2')} \\\\")
    add("Table II: Bickley", "& \\rev{9}/0 & 0/0 & & \\rev{20}/0 & \\rev{0.61}/\\rev{0.62} \\\\",
        f"& \\rev{{12}}/0 & 0/0 & & \\rev{{22}}/0 & {P('bick')} \\\\")
    add("IV-E: own-trench retention", "straddle in \\rev{70}\\% of trials at $\\delta = 0.1$ instead of\n\\rev{29}\\%",
        "straddle in \\rev{66}\\% of trials at $\\delta = 0.1$ instead of\n\\rev{25}\\%")
    add("IV-E: retention by ratio band (check the bands against the ratio column)",
        "ride rises, from \\rev{97}\\% near 0.1 to \\rev{29} to \\rev{67}\\% near 0.3",
        "ride rises, from \\rev{97}\\% near 0.1 to \\rev{25} to \\rev{67}\\% near 0.3")
    add("IV-E: Bickley s1 offset", "median \\rev{0.007} from their own nearly flat trench",
        "median \\rev{0.008} from their own nearly flat trench")
    add("IV-E: D on the Bickley jet", "tracker, with no trench near much of it, succeeds in \\rev{9}\\% of",
        "tracker, with no trench near much of it, succeeds in \\rev{12}\\% of")
    add("IV-E: 'every' was 99.8 % (open item from the Draft_14 freeze)",
        "of trials, and every successful trial that loses it does so within 0.1 of",
        "of trials, and \\rev{99.8}\\% of the successful trials that lose it do so within 0.1 of")
    for old, new in (("traverse_vs_logic_c_seven_d14", "traverse_vs_logic_c_seven_d15"),
                     ("separatrix_formation_seven_d14", "separatrix_formation_seven_d15"),
                     ("noise_seven_starts_col_d14", "noise_seven_starts_col_d15"),
                     ("objectivity_rotating_d14", "objectivity_rotating_d15"),
                     ("beyond_steady_d14", "beyond_steady_d15")):
        add(f"figure {new}", f"figures/{old}.png", f"figures/{new}.png")
    return E


def main(apply):
    R = ratios()
    t = open(SRC).read()
    E = edits(R)
    for title, old, new in E:
        n = t.count(old)
        if n != 1:
            sys.exit(f"ABORT {title}: matched {n} times")
        t = t.replace(old, new)
    missing = [p for p in list(COPY) + WRITTEN if not os.path.exists(p)]
    with open(OUT, "w") as f:
        f.write("# Draft_15 batch (generated by Plans/apply_draft15.py; not applied)\n\n"
                f"Ratio column: {'computed from path_ratio_d15_10k.csv' if R else 'PENDING (path_ratio_d15_10k.csv not written yet)'}."
                f" Figures missing: {', '.join(os.path.basename(p) for p in missing) or 'none'}.\n\n")
        for i, (title, old, new) in enumerate(E, 1):
            f.write(f"## {i}. {title}\n\nOld:\n```latex\n{old}\n```\nNew:\n```latex\n{new}\n```\n\n")
    print(f"{len(E)} edits match exactly once; ratio column {'computed' if R else 'PENDING'}; "
          f"{len(missing)} figure(s) missing; batch written to {os.path.basename(OUT)}")
    if not apply:
        print("dry run: nothing written")
        return
    if R is None or missing:
        sys.exit("refusing --apply: the ratio column or a d15 figure is not ready")
    if os.path.exists(DST):
        sys.exit("refusing --apply: Draft_15.tex already exists")
    open(DST, "w").write(t)
    for src, name in COPY.items():
        shutil.copy2(src, os.path.join(PAPER, "figures", name))
    print("wrote Draft_15.tex and copied the d15 figures; next: compile, TEX_FILE, port.py SRC['sep'], re-anchor")


if __name__ == "__main__":
    main("--apply" in sys.argv)
