# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie: linear perturbation modes entering the horizon (CLASS, conformal Newtonian gauge).
Usage: cosmo_modes_movie.py OUTDIR [--still]"""
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from cosmo_style import *
from genrel import PerturbationOptions, Perturbations, Background

out = sys.argv[1]
T0 = 0.5
K = [0.002, 0.02, 0.1, 0.4]
p = params()
o = PerturbationOptions()
o.cmb, o.kmax, o.k_output, o.gauge = False, 1.0, K, "newtonian"
# CLASS's radiation-streaming approximation stays on: a truncated photon hierarchy would reflect
# power back to low multipoles after k * dtau ~ 2 l_max = 80, so it must start before that.
o.extra = {"perturbations_sampling_stepsize": "0.02", "l_max_g": "40", "l_max_ur": "40", "l_max_pol_g": "40",
           "radiation_streaming_trigger_tau_over_tau_k": "70", "start_small_k_at_tau_c_over_tau_h": "1e-5",
           "start_large_k_at_tau_h_over_tau_k": "1e-3"}
r = Perturbations(p, o)
modes = []
for m in r.modes():  # CLASS samples smooth stretches sparsely: monotone interpolation in log(tau)
    m = {n: np.array(v) for n, v in m.items()}
    x, keep = np.unique(np.log(m["tau [Mpc]"]), return_index=True)
    g = np.unique(np.r_[x, np.linspace(np.log(T0), x[-1], 4000)])
    g = g[g >= max(x[0], np.log(T0))]
    modes.append({n: PchipInterpolator(x, v[keep])(g) for n, v in m.items()} | {"tau [Mpc]": np.exp(g)})
bg = Background(p)
a_eq = p.Or / p.Om
tau_eq, tau_dec, tau0 = bg.eta_of_a(a_eq), bg.eta_of_a(1 / (1 + r.z_star())), bg.eta_of_a(1.0)
print("tau_eq, tau_*, tau_0 [Mpc]:", tau_eq, tau_dec, tau0, "\ncolumns:", list(modes[0]))
LAB = [("delta_cdm", "cold dark matter", C[0]), ("delta_b", "baryons", C[1]), ("delta_g", "photons", C[2])]
fig, ax = plt.subplots(2, 4, figsize=(19.2, 10.8), dpi=100, sharex=True, sharey="row", height_ratios=[2.3, 1])
fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.08, wspace=0.07, hspace=0.08)
fig.text(0.06, 0.945, "How fluctuations grow once they enter the horizon", fontsize=25)
fig.text(0.06, 0.905, "Linear perturbations from CLASS, conformal Newtonian gauge, initial curvature perturbation = 1. Lighter background: inside the horizon (kτ > 1)",
         fontsize=14, color=MUTED)
clock = fig.text(0.985, 0.945, "", fontsize=19, ha="right")
epoch = fig.text(0.985, 0.905, "", fontsize=14, ha="right", color=MUTED)
L, H = [], []
for i, (k, m) in enumerate(zip(K, modes)):
    t = m["tau [Mpc]"]
    for row in (0, 1):
        A = ax[row, i]
        A.axvspan(1 / k, tau0 * 1.5, color="#262626", lw=0)
        for x in (tau_eq, tau_dec):
            A.axvline(x, color=MUTED, lw=1, ls=(0, (4, 4)))
        A.set_xscale("log")
        A.set_xlim(T0, tau0 * 1.5)
    ax[0, i].set_title(f"k = {k:g} / Mpc   (wavelength {2*np.pi/k:,.0f} Mpc)", loc="left", pad=8, fontsize=13.5)
    ax[0, i].set_yscale("log")
    ax[0, i].set_ylim(1e-2, 3e5)
    ax[1, i].set_ylim(-0.25, 0.8)
    ax[1, i].set_xlabel("conformal time [Mpc]")
    for c, n, col in LAB:
        L.append((ax[0, i].plot([], [], color=col, label=n)[0], t, abs(m[c])))
        H.append(ax[0, i].plot([], [], "o", ms=8, color=col, mec=BG, mew=2)[0])
    L.append((ax[1, i].plot([], [], color=C[3])[0], t, m["phi"]))
    H.append(ax[1, i].plot([], [], "o", ms=8, color=C[3], mec=BG, mew=2)[0])
ax[0, 0].set_ylabel("density contrast |δ|")
ax[1, 0].set_ylabel("potential Φ")
ax[0, 0].legend(loc="upper left", fontsize=12, bbox_to_anchor=(0, 1.0))
ax[0, 1].text(tau_eq * 0.9, 1.4e-2, "equality", rotation=90, ha="right", va="bottom", fontsize=11, color=MUTED)
ax[0, 1].text(tau_dec * 1.12, 1.4e-2, "decoupling", rotation=90, ha="left", va="bottom", fontsize=11, color=MUTED)


def draw(tau):
    for (ln, t, y), h in zip(L, H):
        j = np.searchsorted(t, tau)
        ln.set_data(t[:j], y[:j])
        if j:
            h.set_data([t[j - 1]], [y[j - 1]])
    a = bg.a_of_eta(tau) if hasattr(bg, "a_of_eta") else np.exp(np.interp(np.log(tau), LT, LA))
    clock.set_text(f"z = {max(1/a-1, 0):,.1f}" if a > 0.01 else f"z = {1/a-1:,.0f}")
    epoch.set_text("radiation dominated" if tau < tau_eq else "matter dominated, plasma still opaque" if tau < tau_dec
                   else "after decoupling: baryons fall into the dark-matter wells" if tau < tau0 * 0.75 else "dark energy takes over")


LA = np.linspace(np.log(1e-7), 0, 600)
LT = np.log([bg.eta_of_a(float(np.exp(x))) for x in LA])
draw(tau0)
fig.savefig(out + "/cosmo_modes.png")
if "--still" not in sys.argv:
    w = writer()
    with w.saving(fig, out + "/cosmo_modes.mp4", dpi=100):
        for tau in np.r_[np.geomspace(T0, tau0, 480), np.full(60, tau0)]:
            draw(tau)
            w.grab_frame()
