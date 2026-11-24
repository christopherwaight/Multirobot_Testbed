#!/bin/sh
# Draft_14 rerun on the exact robot step (2026-11-23). _mc_common.ROBOT_2026 now steps
# the continuous model (paper Eq. 12) exactly; Draft_14's runs used the alpha update
# (ROBOT_2026_ASBUILT). Same runs and trial counts as run_overnight.sh plus the
# rotating-frame, clean-run, Fig. 6 and Fig. 9 producers. Every output carries d15
# (tags *_d15_10k, D14_SUFFIX=_d15), so the frozen _d14 files stay as they are.
# Run from the repo root:
#   WORKERS=7 nohup sh trunk/Python_Simulations/Vector_Fields/VF_Robot/experiments/draft14/run_exact_rerun.sh \
#       > trunk/Python_Simulations/Vector_Fields/VF_Robot/experiments/draft14/outputs/run_exact_rerun.log 2>&1 &
# Quick steps first. The noise sweeps checkpoint per cell; the unsteady_dg runners do
# not, so if one of those is interrupted, rerun the script and that step starts over.
cd "$(dirname "$0")/../.." || exit 1
PY=venv/bin/python3
W=${WORKERS:-7}
export D14=1 D14_SUFFIX=_d15 ROT_D14=1 ROT_WORKERS="$W" MPLBACKEND=Agg
run() { echo "== $(date '+%F %T') sweep $*"; $PY experiments/mc_sweep_noise_both_trackers.py --robot 2026 --workers "$W" "$@" || exit 1; }
step() { echo "== $(date '+%F %T') $*"; "$@" || exit 1; }

# 1. Rotating observer (IV-D, Fig. 8), 10^4 per frame
step $PY experiments/objectivity_rotating_mc.py
# 2. Mechanism diagnostics (IV-C), 10^4 per start
step $PY experiments/mc_mechanism_starts.py --trials 10000 --workers "$W"
# 3. Acquisition basin behind Fig. 5, 10^4 map starts per tracker
step $PY experiments/mc_zone_of_convergence.py --trials 10000 --headings 1000 --workers "$W" --robot 2026 --tag _d15_10k
# 4. g_perp check, 10^4 per noisy cell
step $PY experiments/draft14/pilot_gperp.py --workers "$W" --models 2026 --clean-trials 1000 --noisy-trials 10000 --out pilot_gperp_d15_10k.csv
# 5-7. Table II: time-periodic, bent (own-trench scoring), Bickley, 10^4 per start
step $PY experiments/unsteady_dg/mc_unsteady_double_gyre.py --trials 10000 --eps 0 0.1 0.25 --workers "$W" --tag d15_10k
step $PY experiments/unsteady_dg/mc_bent_double_gyre.py --trials 10000 --delta 0 0.1 0.2 --workers "$W" --tag d15_10k
step $PY experiments/unsteady_dg/mc_bickley_jet.py --trials 10000 --workers "$W" --tag d15_10k
# 8. Fig. 7: seven starts, both noise axes, 10^4 per cell
run --trials 10000 --start -0.10 0.30 --tag S1_d15_10k
run --trials 10000 --start 0.15 0.25 --tag S2_d15_10k
run --trials 10000 --start 0.0 0.35 --tag S3_d15_10k
run --trials 10000 --start 0.0 0.0 --tag S4_d15_10k
run --trials 10000 --start 0.0 -0.25 --tag S5_d15_10k
run --trials 10000 --start 0.15 -0.15 --tag S6_d15_10k
run --trials 10000 --start 0.10 -0.20 --tag S7_d15_10k
# 9. Radius sweep, S3 and S4 at rho x 2/3 and x 1.5
for R in r050 r1125; do
  run --trials 10000 --axes uv --formation config/formations/pentagon_small_$R.yaml --start 0.0 0.35 --tag S3_${R}_d15_10k
  run --trials 10000 --axes uv --formation config/formations/pentagon_small_$R.yaml --start 0.0 0.0 --tag S4_${R}_d15_10k
done
# 10. Fitted |w|/2r along the ride (Table II's last column), 10^4 per start
step $PY experiments/unsteady_dg/path_ratio.py --trials 10000 --workers "$W" --tag d15_10k

# 11. Figures (d15 names; nothing Draft_14 includes is overwritten) and summaries
D14_TAG=d15_10k $PY experiments/plot_flip_resolution_rows.py --paper --column
D14_ZONE_TAG=_d15_10k $PY experiments/main_separatrix_traverse.py
$PY experiments/main_separatrix_formation.py
$PY experiments/draft14/fig_beyond.py
$PY experiments/draft14/noise_summary.py --tag d15_10k --rtag _d15_10k > experiments/draft14/outputs/noise_summary_d15_10k.txt
$PY experiments/draft14/beyond_summary.py --tag d15_10k > experiments/draft14/outputs/beyond_summary_d15_10k.txt 2>&1
echo "== $(date '+%F %T') done"
