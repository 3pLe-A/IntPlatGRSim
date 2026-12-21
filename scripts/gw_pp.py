# SPDX-License-Identifier: GPL-3.0-or-later
"""P-P test: injections drawn from the prior, recovered with jim on the GPU.

    python gw_pp.py N OUTDIR [start_index] [--full-sky]

--full-sky also infers sky position, polarisation and arrival time, with a nested sampler.

Each injection is simulated by jim in Gaussian noise with the design PSDs of H1/L1/V1;
for every parameter we record the posterior quantile of the true value.  If the
pipeline is calibrated these quantiles are uniform: KS p-values per parameter
and a combined (Fisher) p-value are written to OUTDIR/pp.json and pp.png.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import pe  # noqa: E402

FULL = "--full-sky" in sys.argv
if FULL:
    sys.argv.remove("--full-sky")
N, outdir = int(sys.argv[1]), sys.argv[2]
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(outdir, exist_ok=True)
rng = np.random.default_rng(12345)
PARS = ["M_c", "q", "s1_z", "s2_z", "d_L", "phase_c", "iota"]
FIXED = ["t_c", "psi", "ra", "dec"]  # held at the injected values (restricted P-P; avoids sky multimodality)
if FULL:
    PARS, FIXED = PARS + FIXED, []
T0 = 1264316116.4  # an O4-era GPS time
DL = (100.0, 800.0)  # loud signals (network SNR >~ 10): the same range is used as the PE prior


def draw():
    """Sample the same prior jim uses (see pe.jim_toml), restricted to loud-enough signals."""
    p = {"M_c": rng.uniform(20, 40), "q": rng.uniform(0.125, 1.0), "s1_z": rng.uniform(-0.99, 0.99),
         "s2_z": rng.uniform(-0.99, 0.99), "d_L": 10 + (2000 ** 3 - 10 ** 3) ** (1 / 3) * rng.uniform() ** (1 / 3),
         "t_c": rng.uniform(-0.1, 0.1), "phase_c": rng.uniform(0, 2 * np.pi), "iota": np.arccos(rng.uniform(-1, 1)),
         "psi": rng.uniform(0, np.pi), "ra": rng.uniform(0, 2 * np.pi), "dec": np.arcsin(rng.uniform(-1, 1))}
    p["d_L"] = (DL[0] ** 3 + (DL[1] ** 3 - DL[0] ** 3) * rng.uniform()) ** (1 / 3)  # d_L^2 prior on DL
    return p


draws = [draw() for _ in range(N)]
results_path = f"{outdir}/pp_runs.jsonl"
for i in range(start, N):
    truth = dict(draws[i])
    inj_cfg = dict(truth)  # t_c is an offset from the trigger time, as in the prior
    run_dir = f"{outdir}/inj{i:03d}"
    cfg = pe.jim_toml(run_dir, gps=T0, approximant="IMRPhenomXAS", detectors=("H1", "L1", "V1"), injection=inj_cfg,
                      seed=1000 + i, n_chains=1000, n_training=12, n_production=6, dl_min=DL[0], dl_max=DL[1],
                      duration=8.0, fixed={k: truth[k] for k in FIXED}, n_live=2000 if FULL else None,
                      reference="injection")  # heterodyne about the injected point (standard for P-P)
    t0 = time.time()
    try:
        s, wall = pe.run_jim(cfg, run_dir)
    except Exception as e:  # noqa: BLE001
        print(f"inj {i}: failed {e!r}", flush=True)
        continue
    quant = {}
    for k in PARS:
        if k in s:
            v = truth[k] if k != "t_c" else truth["t_c"]
            quant[k] = float(np.mean(np.asarray(s[k]) < v))
    with open(results_path, "a") as f:
        f.write(json.dumps({"i": i, "truth": truth, "quantiles": quant, "wall_s": wall}) + "\n")
    print(f"inj {i}: {wall:.0f} s, quantiles {np.round(list(quant.values()), 2)}", flush=True)

# Summary
from scipy import stats  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rows = [json.loads(l) for l in open(results_path)]
n = len(rows)
pvals = {}
fig, ax = plt.subplots(figsize=(6.5, 6.5))
xs = np.linspace(0, 1, 201)
for k in PARS:
    q = np.array([r["quantiles"][k] for r in rows if k in r["quantiles"]])
    if len(q) < 3:
        continue
    pvals[k] = float(stats.kstest(q, "uniform").pvalue)
    ax.plot(xs, [np.mean(q <= x) for x in xs], label=f"{k} (p={pvals[k]:.2f})")
lo, hi = stats.binom.interval(0.9, n, xs)
ax.fill_between(xs, lo / n, hi / n, color="0.85", label="90% band")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
combined = float(stats.combine_pvalues(list(pvals.values()))[1])
ax.set_title(f"P-P test, {n} injections (jim, IMRPhenomXAS; {'all parameters free' if FULL else 'sky, psi, t_c fixed'}), combined p = {combined:.3f}", fontsize=9)
ax.set_xlabel("credible level")
ax.set_ylabel("fraction of injections within it")
ax.legend(fontsize=7)
fig.savefig(f"{outdir}/pp.png", dpi=120)
json.dump({"n": n, "pvalues": pvals, "combined_pvalue": combined,
           "mean_wall_s": float(np.mean([r["wall_s"] for r in rows]))}, open(f"{outdir}/pp.json", "w"), indent=1)
print("P-P:", n, "injections, combined p =", combined, pvals)
