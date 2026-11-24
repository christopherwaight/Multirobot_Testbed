"""Old and new values of the critical points paper's simulation-derived text numbers (2026-11-23 rerun).

    python3 analysis/rerun_markers.py

Old: analysis/_archive_asbuilt_2026-11-16/ (alpha update). New: analysis/simulation/, analysis/limit_cycle/,
analysis/paper/extra_numbers.json (exact step of paper Eq. 12). Each entry states how the number is computed;
the old value reproduces the number printed in the paper, which checks the definition.
Table II (table_sim_merged.tex) and the V2S table (table_v2s.tex) are compared by rerun_compare.py.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "_archive_asbuilt_2026-11-16")
LINEAR = ["sink", "source", "vortex", "sinking_vortex", "spewing_vortex", "saddle"]
RECON = ["vortex_nn_2026", "saddle_nn_2026"]
RDS = ["0.01", "0.10", "0.20", "0.30", "0.40", "0.50"]


def load(root):
    j = lambda p: json.load(open(os.path.join(root, p)))
    return dict(S=j("simulation/revision_metrics/results/summary.json"),
                N=j("simulation/revision_metrics/results/nonlinear_summary.json"),
                B=j("simulation/revision_metrics/results/baselines_v2s_summary.json"),
                X=j("paper/extra_numbers.json"),
                LC=j("limit_cycle/outputs/limit_cycle_scan.json"),
                PA=list(csv.DictReader(open(os.path.join(root, "simulation/paired/paired_attraction_summary.csv")))),
                PO=list(csv.DictReader(open(os.path.join(root, "simulation/paired/paired_orbits_summary.csv")))))


def values(D):
    S, N, B, X, LC = D["S"], D["N"], D["B"], D["X"], D["LC"]
    att, orb = S["sim"]["attraction"], S["sim"]["orbit"]
    cls = S["classification"]["sim"]["sigma 0.02"]
    v = {}
    v["IV-A analytical success, every field and threshold (%)"] = min(
        att[f][f"success_{c}cm"] for f in LINEAR for c in (3, 4, 5))
    est = [N["attraction"][f]["success"]["est_ss_mean"] * 1000 for f in ("gyre", "curved_saddle_irrot", "curved_saddle_rot")]
    v["IV-A nonlinear estimate offset, successful trials (mm), min"] = min(est)
    v["IV-A nonlinear estimate offset, successful trials (mm), max"] = max(est)
    v["IV-A det sign predicts type, gyre + rot. saddle (trials)"] = sum(
        N["attraction"][f]["all"]["n"] * N["attraction"][f]["all"]["det_hat_sign_predicts_type"] for f in ("gyre", "curved_saddle_rot"))
    v["IV-B linear fields, max within-run sd (m)"] = max(orb[f][r]["sd_within_w1"] for f in LINEAR for r in RDS)
    rb = [orb[f][r]["bias_w1"] for f in RECON for r in RDS if float(r) >= 0.2]
    v["IV-B recon fields bias from 0.20 m, min (m)"] = min(rb)
    v["IV-B recon fields bias from 0.20 m, max (m)"] = max(rb)
    ok = [r for r in RDS if all(abs(orb[f][q]["bias_w1"]) <= 0.25 * float(q) for f in LINEAR + RECON for q in RDS if float(q) >= float(r))]
    v["IV-B practical range, analytical and recon (m)"] = float(ok[0]) if ok else float("nan")
    v["IV-B gyre bias at r_d 0.3 (m)"] = X["nonlinear_orbit_bias_rd030"]["gyre"]

    def chi_spread(form):
        out = 0.0
        for r in RDS:
            if float(r) > 0.3:
                continue
            b = [N["sweep"][f"curved_saddle_{form}_chi{c}"][r]["bias_kept"] for c in ("-1", "-0.5", "+0.5")]
            b.append(N["orbit"][f"curved_saddle_{form}"][r]["bias_kept"])
            b = [x for x in b if x is not None]
            if b:
                out = max(out, max(b) - min(b))
        return out
    v["IV-B rot. saddle radius shift over chi, r_d <= 0.3 (m)"] = chi_spread("rot")
    v["IV-B irrot. saddle radius shift over chi, r_d <= 0.3 (m)"] = chi_spread("irrot")
    acc = lambda f: cls[f]["attract"]["acc"] * 100
    v["IV-C noisy accuracy, nodes (%) min"] = min(acc(f) for f in ("sink", "source"))
    v["IV-C noisy accuracy, spirals (%) max"] = max(acc(f) for f in ("sinking_vortex", "spewing_vortex"))
    v["IV-C noisy accuracy, saddles (%)"] = min(acc(f) for f in ("saddle", "saddle_nn_2026"))
    v["IV-C noisy accuracy, vortex (%)"] = acc("vortex")
    v["IV-C recon vortex accuracy, noise-free (%)"] = X["cls_noise_free"]["vortex_nn_2026"] * 100
    v["IV-C recon vortex accuracy, noisy (%)"] = X["cls_noisy"]["vortex_nn_2026"] * 100
    v["IV-C gyre noisy accuracy, attraction target (%)"] = N["attraction"]["gyre"]["all"]["cls_target_noise"] * 100

    pa = {(r["field"], r["nr"]): r for r in D["PA"]}
    v["VI-A paired saddle 3R recon sim final error (m)"] = float(pa[("saddle", "3")]["rec_e"])
    gaps = [float(pa[("vortex", n)]["hw_e"]) - float(pa[("vortex", n)][c]) for n in ("3", "4") for c in ("lin_e", "rec_e")]
    v["VI-A hardware vortex farther than sims (cm), min"] = min(gaps) * 100
    v["VI-A hardware vortex farther than sims (cm), max"] = max(gaps) * 100
    g01 = [float(r["hw_bias"]) - float(r["rec_bias"]) for r in D["PO"] if r["rd"] == "0.01"]
    v["VI-A orbit r_d 0.01, hardware minus recon sim bias (mm), min"] = min(g01) * 1000
    v["VI-A orbit r_d 0.01, hardware minus recon sim bias (mm), max"] = max(g01) * 1000
    sp = [float(r["rec_sdw"]) / float(r["hw_sdw"]) for r in D["PO"] if float(r["rd"]) >= 0.3]
    v["VI-A recon sim / hardware within-run spread, r_d >= 0.3 (%), min"] = min(sp) * 100
    v["VI-A recon sim / hardware within-run spread, r_d >= 0.3 (%), max"] = max(sp) * 100
    v["VI-A linear sim within-run spread, r_d >= 0.3 (mm), max"] = max(float(r["lin_sdw"]) for r in D["PO"] if float(r["rd"]) >= 0.3) * 1000

    c = LC["vortex"]["sim"][2]
    v["VI-B simulated limit cycle at r_d 0.10, mean radius (m)"] = c["mean_r"]
    v["VI-B simulated limit cycle at r_d 0.10, radial variation (m)"] = c["amplitude"]

    lin = B["linear"]
    v["VI-C V2S effort / Jacobian effort, linear"] = lin["v2s"]["E_u"] / lin["jacobian"]["E_u"]
    v["VI-C max |RMSE V2S+oracle - Jacobian| over r_d, linear (m)"] = max(
        abs(lin["v2s_oracle"][f"rmse_{r}"] - lin["jacobian"][f"rmse_{r}"]) for r in ("0.10", "0.30", "0.50"))
    v["VI-C aniso node, V2S + speed est. success (%)"] = B["node_aniso"]["v2s_est"]["success"]
    v["VI-C aniso node, V2S + oracle orbits lost at 0.1 (%)"] = B["node_aniso"]["v2s_oracle"]["lost_0.10"]
    v["VI-C gyre, V2S + oracle orbits lost at 0.3 (%)"] = B["gyre"]["v2s_oracle"]["lost_0.30"]
    v["VI-C gyre, V2S + oracle orbits lost at 0.5 (%)"] = B["gyre"]["v2s_oracle"]["lost_0.50"]
    v["III-C orbit floor r_min, default gains (m)"] = X["r_min_default"]
    return v


if __name__ == "__main__":
    o, n = values(load(OLD)), values(load(HERE))
    w = max(len(k) for k in o)
    print(f"{'quantity':{w}s}  {'old':>10s}  {'new':>10s}")
    for k in o:
        flag = "" if abs(o[k] - n[k]) <= 1e-9 * max(1, abs(o[k])) else "  *"
        print(f"{k:{w}s}  {o[k]:>10.4g}  {n[k]:>10.4g}{flag}")
