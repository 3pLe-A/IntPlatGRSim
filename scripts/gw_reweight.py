# SPDX-License-Identifier: GPL-3.0-or-later
"""Move a finished Bilby posterior to more accurate waveform models without sampling again.

    python gw_reweight.py EVENT RESULT.json OUT.json [--n 2000] [--jobs 8] MODEL...

Every sample's likelihood is recomputed with the old and the new model, with arrival time, phase and
precession angle integrated out.
Prints medians and 90% intervals, the evidence ratio, and the effective number of samples."""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import data, pe  # noqa: E402

KEYS = ("mass_ratio", "chirp_mass", "dec", "ra", "theta_jn", "psi", "phase", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12",
        "phi_jl", "geocent_time", "luminosity_distance")
SHOW = ("chirp_mass", "mass_ratio", "chi_eff", "chi_p", "luminosity_distance", "theta_jn")


def setup(args, models):
    global LIKE
    import logging
    logging.getLogger("bilby").setLevel(logging.ERROR)
    warnings.simplefilter("ignore")
    LIKE = [pe.MarginalLikelihood(*args, m) for m in models]


def one(p):
    return [f(p) for f in LIKE]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("event"); a.add_argument("result"); a.add_argument("out"); a.add_argument("models", nargs="+")
    a.add_argument("--n", type=int, default=2000); a.add_argument("--jobs", type=int, default=8)
    a = a.parse_args()
    d = json.load(open(a.result))
    post, old = d["posterior"]["content"], d["posterior"]["content"]["waveform_approximant"][0]
    pick = np.random.default_rng(0).permutation(len(post["mass_ratio"]))[: a.n]
    points = [{k: float(post[k][i]) for k in KEYS} for i in pick]
    gps, raw = data.fetch(a.event, ("H1", "L1"), before=8, after=4, psd_span=136)
    args = (gps, {k: v[0] for k, v in raw.items()}, {k: data.psd_welch(v[1]) for k, v in raw.items()})
    models = [old] + a.models
    with ProcessPoolExecutor(a.jobs, initializer=setup, initargs=(args, models)) as pool:
        L = np.array(list(pool.map(one, points, chunksize=8)))
    out = {"event": a.event, "n": len(pick), "models": {}, "log_likelihood": {m: L[:, i].tolist() for i, m in enumerate(models)},
           "indices": pick.tolist()}
    for i, m in enumerate(models):
        idx, lnz, ess = pe.reweight(L[:, 0], L[:, i])
        out["models"][m] = {"ln_evidence_vs_first": lnz, "effective_samples": ess, "max_ln_likelihood": float(L[:, i].max()),
                            **{k: np.quantile(np.array(post[k])[pick][idx], [0.05, 0.5, 0.95]).tolist() for k in SHOW}}
        print(f"{m:16s} ln Z ratio {lnz:+7.2f}  effective samples {ess:6.0f}  " +
              "  ".join("%s %.3f [%.3f, %.3f]" % ((k,) + tuple(out["models"][m][k][j] for j in (1, 0, 2))) for k in SHOW), flush=True)
    json.dump(out, open(a.out, "w"))
