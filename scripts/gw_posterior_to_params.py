# SPDX-License-Identifier: GPL-3.0-or-later
"""Pick one self-consistent posterior sample (maximum likelihood) for the reconstruction movie.

    python gw_posterior_to_params.py EVENT BILBY_RESULT.json OUT.json [r_max] [t_window]
"""
import json
import sys

import numpy as np
import bilby

ev, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
r = bilby.result.read_in_result(path)
p = r.posterior
i = int(np.argmax(p["log_likelihood"].values))
s = p.iloc[i]
params = {
    "event": ev,
    "title": f"{ev}: reconstruction from the maximum-likelihood posterior sample (IMRPhenomXPHM PE, SEOBNRv5PHM dynamics)",
    "m1": float(s["mass_1"]), "m2": float(s["mass_2"]),
    "chi1": [float(s["spin_1x"]), float(s["spin_1y"]), float(s["spin_1z"])],
    "chi2": [float(s["spin_2x"]), float(s["spin_2y"]), float(s["spin_2z"])],
    "distance": float(s["luminosity_distance"]), "iota": float(s["iota"]), "ra": float(s["ra"]),
    "dec": float(s["dec"]), "psi": float(s["psi"]), "tc": float(s["geocent_time"]),
    "r_max": float(sys.argv[4]) if len(sys.argv) > 4 else 45.0,
    "t_window": float(sys.argv[5]) if len(sys.argv) > 5 else 700.0,
}
json.dump(params, open(out, "w"), indent=1)
print(json.dumps(params))
