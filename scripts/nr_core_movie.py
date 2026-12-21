# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie: a stellar core collapses, bounces at nuclear density and launches a shock.
Left: density and velocity in a slice.  Right: profiles with and without neutrinos.
Usage: nr_core_movie.py WITHOUT.npz WITH.npz OUTDIR [--still]   (inputs from nr_core_run.py)"""
import sys

import numpy as np

from cosmo_style import *  # noqa: F403
from genrel import nr

U = nr.UNITS; ms, km = U.time_s * 1e3, U.length_cm / 1e5
runs = [np.load(f) for f in sys.argv[1:3]]; out = sys.argv[3]
names = ("no neutrinos", "with neutrinos"); cols = (C[0], C[1])
b = [d["t"][np.argmax(d["rho"][:, 0] > 1e14 / U.density)] for d in runs]   # bounce: centre first passes 1e14 g/cm^3
assert all(x > 0 for x in b), "a run never reached nuclear density"
print("bounce at", [round(float(x) * ms, 2) for x in b], "ms")
L = 1700.0  # km shown in the slice
g = np.linspace(-L, L, 700); rr = np.hypot(*np.meshgrid(g, g))

fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
A = fig.add_axes([0.0, 0.0, 1080 / 1920, 1]); A.axis("off")
im = A.imshow(np.zeros((700, 700)), extent=(-L, L, -L, L), cmap="berlin", vmin=-0.1, vmax=0.1)
A.text(-0.95 * L, 0.9 * L, "Gas velocity in a slice, with neutrinos", fontsize=18)
A.text(-0.95 * L, 0.84 * L, "blue: falling in    red: moving out    (scale \u00b10.1 c)", fontsize=13)
A.plot([-0.95 * L, -0.95 * L + 500], [-0.93 * L] * 2, color="white", lw=3); A.text(-0.95 * L, -0.9 * L, "500 km", fontsize=13)
X = 0.60
fig.text(X, 0.93, "A stellar core collapses and bounces", fontsize=24)
fig.text(X, 0.885, "Einstein's equations with relativistic gas, spherical, simplified neutrinos", fontsize=13, color=MUTED)
txt = fig.text(X, 0.845, "", fontsize=14)
box = lambda y: fig.add_axes([X + 0.035, y, 0.345, 0.205])
P, Q, H = box(0.60), box(0.345), box(0.09)
for a in (P, Q): a.set_xscale("log"); a.set_xlim(1, 3000)
P.set_yscale("log"); P.set_ylim(1e6, 1e15); P.set_ylabel("density  g/cm\u00b3")
Q.set_ylim(-0.3, 0.2); Q.set_ylabel("velocity / c"); Q.set_xlabel("radius  km")
H.set_ylabel("central density  g/cm\u00b3"); H.set_yscale("log"); H.set_xlabel("time after bounce  ms")
lp, lq = [], []
for d, t0, n, c in zip(runs, b, names, cols):
    lp += P.plot([], [], color=c, label=n); lq += Q.plot([], [], color=c)
    H.plot((d["t"] - t0) * ms, d["rho"][:, 0] * U.density, color=c)
P.legend(loc="upper right", frameon=False)
now = H.axvline(0, color=MUTED, ls=":")
t1 = min(50.0, *((d["t"][-1] - x) * ms for d, x in zip(runs, b))); H.set_xlim(-20, t1)


def draw(tau):
    """tau: time after bounce, ms."""
    for i, (d, t0) in enumerate(zip(runs, b)):
        t = t0 + tau / ms; k = int(np.clip(np.searchsorted(d["t"], t), 1, len(d["t"]) - 1))
        f = np.clip((t - d["t"][k - 1]) / (d["t"][k] - d["t"][k - 1]), 0, 1)
        rho, v = ((1 - f) * d[q][k - 1] + f * d[q][k] for q in ("rho", "v"))
        ok = rho > 1e-10 * rho[0]
        lp[i].set_data(d["r"] * km, rho * U.density); lq[i].set_data(d["r"][ok] * km, v[ok])
    im.set_data(np.interp(rr, d["r"][ok] * km, v[ok], right=0)); now.set_xdata([tau] * 2)
    txt.set_text(f"{abs(tau):.1f} ms {'before' if tau < 0 else 'after'} the bounce     centre {rho[0] * U.density:.1e} g/cm\u00b3")


if "--still" in sys.argv:
    for i, tau in enumerate((-5, 0.5, 12, 40)):
        draw(tau); fig.savefig(f"{out}/nr_core_{i}.png")
else:
    w = writer()
    print("rendering to", out)
    with w.saving(fig, out + "/nr_core.mp4", dpi=100):
        for tau in np.r_[np.linspace(-15, -1, 60), np.linspace(-1, 3, 100), np.linspace(3, t1, 300)]:
            draw(float(tau)); w.grab_frame()
