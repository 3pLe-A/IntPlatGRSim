# SPDX-License-Identifier: GPL-3.0-or-later
# Summarise a (possibly partial) P-P run: KS p-values, combined p, P-P plot.
import json, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
outdir = sys.argv[1]
PARS = ["M_c", "q", "s1_z", "s2_z", "d_L", "phase_c", "iota"]
rows = [json.loads(l) for l in open(f"{outdir}/pp_runs.jsonl")]
n = len(rows)
xs = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(6.5, 6.5))
lo, hi = stats.binom.interval(0.9, n, xs)
ax.fill_between(xs, lo / n, hi / n, color="0.85", label="90% band")
pv = {}
for k in PARS:
    q = np.array([r["quantiles"][k] for r in rows if k in r["quantiles"]])
    pv[k] = float(stats.kstest(q, "uniform").pvalue)
    ax.plot(xs, [np.mean(q <= x) for x in xs], label=f"{k} (p={pv[k]:.2f})")
comb = float(stats.combine_pvalues(list(pv.values()))[1])
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("credible level"); ax.set_ylabel("fraction of injections within it")
ax.set_title(f"P-P test: {n} injections (jim, IMRPhenomXAS; sky, psi, t_c fixed)\ncombined p = {comb:.3f}", fontsize=9)
ax.legend(fontsize=8)
fig.savefig(f"{outdir}/pp.png", dpi=120)
res = {"n": n, "pvalues": pv, "combined_pvalue": comb, "mean_wall_s": float(np.mean([r["wall_s"] for r in rows]))}
json.dump(res, open(f"{outdir}/pp.json", "w"), indent=1)
print(json.dumps(res))
