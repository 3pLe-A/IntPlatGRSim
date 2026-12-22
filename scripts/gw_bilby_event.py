# SPDX-License-Identifier: GPL-3.0-or-later
"""Bilby/dynesty PE on a GWOSC event with the relative-binning likelihood.

    python gw_bilby_event.py EVENT APPROXIMANT SAMPLES [mc_min mc_max dl_max]

SAMPLES: a jim run (.npz, aligned spins) or a finished Bilby run (_result.json, precessing).  Its points are scored
with the exact likelihood of APPROXIMANT; the best one becomes the relative-binning fiducial point.  The runs are
independent apart from that.  Started again, the script continues from its last checkpoint (every 30 minutes).
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import data, pe  # noqa: E402

ev, appx, jim_npz = sys.argv[1], sys.argv[2], sys.argv[3]
mc = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (20.0, 40.0)
dlmax = float(sys.argv[6]) if len(sys.argv) > 6 else 2000.0
gps, d = data.fetch(ev, ("H1", "L1"), before=8, after=4, psd_span=136)
strain = {k: v[0] for k, v in d.items()}
psds = {k: data.psd_welch(v[1]) for k, v in d.items()}
if jim_npz.endswith(".json"):
    c = json.load(open(jim_npz))["posterior"]["content"]
    keys = ("chirp_mass", "mass_ratio", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "luminosity_distance",
            "theta_jn", "psi", "phase", "ra", "dec", "geocent_time")
    cands = [{k: float(c[k][j]) for k in keys} for j in range(len(c["phase"]))]
    fid = cands[0]
else:
    s = np.load(jim_npz)
    med = {k: float(np.median(s[k])) for k in s.files}
    fid = {"chirp_mass": med["M_c"], "mass_ratio": med["q"], "a_1": abs(med.get("s1_z", 0.1)) + 1e-3,
           "a_2": abs(med.get("s2_z", 0.1)) + 1e-3, "tilt_1": 0.0 if med.get("s1_z", 0) >= 0 else np.pi,
           "tilt_2": 0.0 if med.get("s2_z", 0) >= 0 else np.pi, "phi_12": 0.0, "phi_jl": 0.0,
           "luminosity_distance": med["d_L"], "theta_jn": med["iota"], "psi": med["psi"], "phase": med["phase_c"],
           "ra": med["ra"], "dec": med["dec"], "geocent_time": gps + med["t_c"]}
    # Candidate fiducial points: jim posterior samples mapped to LAL parameters (aligned spins).
    rng = np.random.default_rng(0)
    idx = rng.choice(len(s["M_c"]), size=min(3000, len(s["M_c"])), replace=False)
    cands = []
    for j in idx:
        c = {"chirp_mass": float(s["M_c"][j]), "mass_ratio": float(s["q"][j]), "a_1": abs(float(s["s1_z"][j])),
             "a_2": abs(float(s["s2_z"][j])), "tilt_1": 0.0 if s["s1_z"][j] >= 0 else np.pi,
             "tilt_2": 0.0 if s["s2_z"][j] >= 0 else np.pi, "phi_12": 0.0, "phi_jl": 0.0,
             "luminosity_distance": float(s["d_L"][j]), "theta_jn": float(s["iota"][j]), "psi": float(s["psi"][j]),
             "phase": float(s["phase_c"][j]), "ra": float(s["ra"][j]), "dec": float(s["dec"][j]),
             "geocent_time": gps + float(s["t_c"][j])}
        for ph in (c["phase"], c["phase"] + np.pi / 2, c["phase"] + np.pi, c["phase"] + 3 * np.pi / 2):  # phase conventions differ
            cands.append(dict(c, phase=ph % (2 * np.pi)))
nlive = int(os.environ.get("BILBY_NLIVE", "1000"))
out = os.path.join(os.path.expanduser(os.environ.get("GENREL_DATA", "~/genrel-data")), "runs", f"{ev}_bilby_{appx}")
res, wall = pe.run_bilby(gps, strain, psds, out, approximant=appx, fiducial=fid, nlive=nlive, npool=int(os.environ.get("BILBY_NPOOL", os.cpu_count() or 1)), mc=mc,
                         dl_max=dlmax, label=f"{ev}_{appx}", fiducial_candidates=cands, resume=True)
post = res.posterior
summ = {"event": ev, "approximant": appx, "wall_s": wall, "n": len(post), "log_evidence": float(res.log_evidence)}
for k in ("chirp_mass", "mass_ratio", "chi_eff", "chi_p", "luminosity_distance", "ra", "dec", "theta_jn"):
    if k in post:
        summ[k] = [float(v) for v in pe.summary(post[k].values)]
json.dump(summ, open(out + "/summary.json", "w"), indent=1)
print(json.dumps(summ))
