# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare our posteriors (jim and/or Bilby) with the published LVK samples.

    python gw_compare.py EVENT LVK_FILE OUTDIR run1.npz[:label] [run2.json|npz[:label] ...]

Writes OUTDIR/EVENT_comparison.json, EVENT_corner.png and EVENT_skymap.png.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from genrel.gw import pe  # noqa: E402

event, lvk_file, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
PARS = ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance"]
LABELS = {"chirp_mass": r"$\mathcal{M}_\mathrm{det}\,[M_\odot]$", "mass_ratio": "$q$", "chi_eff": r"$\chi_\mathrm{eff}$",
          "luminosity_distance": "$d_L$ [Mpc]"}


def load_ours(spec):
    path, _, label = spec.partition(":")
    if path.endswith(".npz"):
        s = np.load(path)
        q = s["q"] if "q" in s.files else None
        out = {"chirp_mass": s["M_c"], "mass_ratio": q, "luminosity_distance": s["d_L"], "ra": s["ra"], "dec": s["dec"]}
        if "s1_z" in s.files:
            out["chi_eff"] = (s["s1_z"] + q * s["s2_z"]) / (1 + q)
        elif "s1_x" in s.files:
            out["chi_eff"] = (s["s1_z"] + q * s["s2_z"]) / (1 + q)
        return label or os.path.basename(os.path.dirname(path)), out
    # Bilby result JSON
    import bilby
    r = bilby.result.read_in_result(path)
    p = r.posterior
    return label or r.label, {k: p[k].values for k in PARS + ["ra", "dec"] if k in p}


lab, lvk, all_labels = pe.published_samples(lvk_file)
L = {k: np.asarray(lvk[k]) for k in PARS + ["ra", "dec"] if k in lvk.dtype.names}
runs = [load_ours(a) for a in sys.argv[4:]]
report = {"event": event, "lvk_label": lab, "lvk_available_labels": all_labels, "parameters": {}}
for p in PARS:
    if p not in L:
        continue
    med, lo, hi = pe.summary(L[p])
    row = {"LVK": [med, lo, hi]}
    for name, s in runs:
        if s.get(p) is None:
            continue
        m, a, b = pe.summary(s[p])
        row[name] = [m, a, b, bool(med - lo <= m <= med + hi)]  # our median inside the LVK 90% interval?
    report["parameters"][p] = row
# 90% sky areas
try:
    report["sky_area_90_deg2"] = {"LVK": pe.sky_area_90(L["ra"], L["dec"])[0]}
    for name, s in runs:
        report["sky_area_90_deg2"][name] = pe.sky_area_90(np.asarray(s["ra"]), np.asarray(s["dec"]))[0]
except Exception as e:  # noqa: BLE001
    report["sky_area_error"] = repr(e)
json.dump(report, open(f"{outdir}/{event}_comparison.json", "w"), indent=1, default=float)
print(json.dumps(report, indent=1, default=float))

# Corner plot overlay
import corner  # noqa: E402

keys = [p for p in PARS if p in L]
fig = corner.corner(np.column_stack([L[k] for k in keys]), labels=[LABELS[k] for k in keys], color="0.35",
                    levels=(0.5, 0.9), plot_datapoints=False, fill_contours=False, smooth=1.0, hist_kwargs={"density": True})
colors = ["tab:orange", "tab:blue", "tab:green", "tab:red"]
for (name, s), c in zip(runs, colors):
    if all(s.get(k) is not None for k in keys):
        corner.corner(np.column_stack([s[k] for k in keys]), fig=fig, color=c, levels=(0.5, 0.9), plot_datapoints=False,
                      smooth=1.0, hist_kwargs={"density": True})
handles = [plt.Line2D([], [], color="0.35", label=f"LVK {lab}")] + [
    plt.Line2D([], [], color=c, label=name) for (name, _), c in zip(runs, colors)]
fig.legend(handles=handles, loc="upper right", fontsize=11)
fig.suptitle(f"{event}: genrel runs vs published LVK posterior", fontsize=13)
fig.savefig(f"{outdir}/{event}_corner.png", dpi=110)

# Sky map (Mollweide, samples)
fig = plt.figure(figsize=(10, 5.5))
ax = fig.add_subplot(111, projection="mollweide")
ax.grid(True, alpha=0.3)


def wrap(ra):
    return np.where(ra > np.pi, ra - 2 * np.pi, ra)


for (name, s), c in zip(runs, colors):
    ax.scatter(-wrap(np.asarray(s["ra"])[::5]), np.asarray(s["dec"])[::5], s=2, alpha=0.12, color=c, label=name)
ax.scatter(-wrap(L["ra"][::10]), L["dec"][::10], s=1, alpha=0.5, color="k", label=f"LVK {lab}")  # on top
ax.set_title(f"{event} sky localisation (posterior samples; RA increasing to the left)")
leg = ax.legend(loc="lower right", markerscale=8, fontsize=9)
for h in leg.legend_handles:
    h.set_alpha(1)
fig.savefig(f"{outdir}/{event}_skymap.png", dpi=120)
