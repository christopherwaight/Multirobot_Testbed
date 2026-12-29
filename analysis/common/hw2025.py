"""Load the 2025 hardware attraction runs used in the paper, with p* at the OptiTrack origin.

Sets (decision 2026-11-16: no subgroup averages, no crossed-mux runs, no 2025 orbits):
  vortex 3R  2025-08-06  data_hardware_campaign_07_31_2025/Vortex/three_robot/convergence, run1..80
  saddle 3R  2025-07-31  .../Saddle/three_robot/convergence, run1..80 (43 and 64 never existed);
             extra1 -> run 43 and extra2 -> run 64 (2026 runs, Extras/HANDLING_NOTES.txt), flagged
  vortex 4R  2025-10-09  data_hardware_campaign_10_09_2025/Vortex/four_robot/convergence/
             least_squares_run1-80 (run35 is not a run log; 79 runs)
p* is the OptiTrack origin (0, 0): in 2025 the origin was placed on the critical point of the printed map
(Chris, 2026-12-29). hardware/centre_check.py finds the printed center within about 1 cm of it in every set.
Until 2026-12-29 p* was fitted to each session's own readings (centres.field_zero), which misses the center by
about 3 cm; see centre_check.py. The two 2026 extras are the exception: they are placed by the 2026 saddle center.
"""
import glob
import os
import re
import struct

import numpy as np
import scipy.io as sio

import paths
from centres import decode, field_zero

SETS = {
    ("vortex", 3): os.path.join(paths.HW2025, "Vortex", "three_robot", "convergence"),
    ("saddle", 3): os.path.join(paths.HW2025, "Saddle", "three_robot", "convergence"),
    ("vortex", 4): os.path.join(paths.HW2025OCT, "Vortex", "four_robot", "convergence", "least_squares_run1-80"),
}


def _hue_sat(S, samples, nr):
    """Hue and saturation (samples, robots) of a run. MATLAB saved them as timeseries objects, which scipy
    leaves as raw bytes; they are the file's only two double arrays of this size, hue first."""
    raw, size = S["__function_workspace__"].tobytes(), 8 * samples * nr
    tag = struct.pack("<II", 9, size)                     # MAT-file tag: type 9 (double), size in bytes
    found = [np.frombuffer(raw[k + 8:k + 8 + size], "<f8").reshape(nr, samples).T
             for k in range(0, len(raw) - size - 7, 8) if raw[k:k + 8] == tag]
    assert len(found) == 2, f"expected hue and saturation, found {len(found)} arrays"
    return found


def _runs(key):
    out = {}
    for f in glob.glob(os.path.join(SETS[key], "run*.mat")):
        n = int(re.search(r"run(\d+)\.mat$", f).group(1))
        S = sio.loadmat(f, squeeze_me=True)
        if "robot1_pose" not in S or "detected_critical_point" not in S:
            continue                                      # run35 (pacer state) and the like
        P = np.stack([S[f"robot{k}_pose"][:, :2] for k in range(1, key[1] + 1)], 1).astype(float)
        hue, sat = _hue_sat(S, len(P), key[1])
        out[n] = dict(run=n, t=np.asarray(S["tout"], float), pos=P, phat=np.asarray(S["detected_critical_point"], float),
                      hue=hue, sat=sat, source="2025", file=os.path.relpath(f, paths.ROOT))
    return out


def session_readings(runs):
    """(P, hue, sat) of every robot's readings in this session's runs (the 2026 extras left out)."""
    own = [r for r in runs.values() if r["source"] == "2025"]
    P = np.concatenate([r["pos"].reshape(-1, 2) for r in own])
    H = np.concatenate([r["hue"].ravel() for r in own])
    S = np.concatenate([r["sat"].ravel() for r in own])
    ok = np.isfinite(P).all(1) & np.isfinite(H) & np.isfinite(S)
    return P[ok], H[ok], S[ok]


def session_centre(runs):
    """p* of a 2025 session: the OptiTrack origin. The old fitted zero is kept in the info for comparison."""
    P, H, S = session_readings(runs)
    c, J, n = field_zero(P, decode(H, S), (0.0, 0.0))
    return np.zeros(2), dict(reference="OptiTrack origin", old_fitted_zero=c.tolist(), readings=n)


def extras_adapted(c25, c26=(0.8123, 0.7973), theta_deg=90.0):
    """extra1 -> run 43, extra2 -> run 64 in the 2025 saddle frame (rotate about c26, move to c25);
    extra2 starts at sample 4, where it reaches group 7's start radius."""
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    out = {}
    for name, slot, k0 in (("extra1", 43, 0), ("extra2", 64, 4)):
        S = sio.loadmat(os.path.join(paths.EXTRAS, f"{name}.mat"), squeeze_me=True,
                        variable_names=["timing", "field_cp"] + [f"pose_r{k}" for k in (1, 2, 3)])
        P = np.stack([S[f"pose_r{k}"][:, :2] for k in (1, 2, 3)], 1).astype(float)
        tf = lambda X: (X - np.asarray(c26)) @ R.T + np.asarray(c25)
        t = S["timing"][:, 0].astype(float)
        out[slot] = dict(run=slot, t=t[k0:] - t[k0], pos=tf(P[k0:]), phat=tf(np.asarray(S["field_cp"], float)[k0:]),
                         source=f"2026 {name}", file=os.path.join("Extras", f"{name}.mat"))
    return out


def load(field, nr, with_extras=True):
    """Runs dict {run number: run}, p*, and fit info."""
    key = (field, nr)
    runs = _runs(key)
    c, info = session_centre(runs)
    if with_extras and key == ("saddle", 3):
        runs.update(extras_adapted(c))
    return runs, c, info
