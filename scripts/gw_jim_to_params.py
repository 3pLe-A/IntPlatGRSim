# SPDX-License-Identifier: GPL-3.0-or-later
# Posterior median of a jim run (aligned spins) -> reconstruction parameters.
import json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import data
ev, npz, out = sys.argv[1], sys.argv[2], sys.argv[3]
s = np.load(npz)
m = {k: float(np.median(s[k])) for k in s.files}
Mc, q = m["M_c"], m["q"]
M = Mc * (1 + q) ** 1.2 / q ** 0.6
m1, m2 = M / (1 + q), M * q / (1 + q)
p = {"event": ev, "title": f"{ev.split('_')[0]} reconstruction (posterior median, jim IMRPhenomXAS)",
     "m1": m1, "m2": m2, "chi1": [0.0, 0.0, m["s1_z"]], "chi2": [0.0, 0.0, m["s2_z"]], "distance": m["d_L"],
     "iota": m["iota"], "ra": m["ra"], "dec": m["dec"], "psi": m["psi"], "tc": data.event_gps(ev) + m["t_c"],
     "r_max": float(sys.argv[4]) if len(sys.argv) > 4 else 45.0, "t_window": 700.0}
json.dump(p, open(out, "w"), indent=1)
print(json.dumps(p))
