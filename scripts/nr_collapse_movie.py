# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie: a star with pressure, evolved with Einstein's equations until a black hole forms.
Left: GPU ray-traced view through the numerical spacetime.  Right: the numerical solution itself.
Usage: nr_collapse_movie.py OUTDIR [--still]"""
import sys

import numpy as np

from cosmo_style import *  # noqa: F403
from genrel import _core as core
from genrel import nr

out, U = sys.argv[1], nr.UNITS
star = nr.tov(nr.Eos.polytrope(100.0, 2.0), 5e-3)   # just beyond the maximum mass
sim = nr.evolve(star.on_grid(1200, r_max=6 * star.R), 400, 800, velocity=lambda r: -0.01 * np.sin(np.pi * np.minimum(r / star.R, 1)))
M, ms, km = float(sim.m[-1, -1]), U.time_s * 1e3, U.length_cm / 1e5
print(f"M = {star.M:.4f}, R = {star.R * km:.2f} km, {sim.status} at t = {sim.t[-1] * ms:.3f} ms, lapse {sim.alpha[-1, 0]:.1e}")
spec = sim.metric_spec(nt=1200, nr=900, surface=0.999)
D = 60 * M
cam = core.camera_at(spec, D, 80, 0, 26, 1080, 1080)
sc = core.SceneSpec(); sc.sky = 1; sc.exposure = 1.6; sc.fp32 = True; sc.r_far = 2 * D

fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
A = fig.add_axes([0, 0, 1080 / 1920, 1]); A.axis("off")
im = A.imshow(np.zeros((1080, 1080, 3)))
A.text(40, 70, "What a distant observer sees", color="white", fontsize=18)
A.text(40, 108, "light traced through the numerical spacetime", color="#bbbbbb", fontsize=13)
X = 0.60
fig.text(X, 0.93, "A star with pressure collapses to a black hole", fontsize=24)
fig.text(X, 0.885, f"Einstein's equations with relativistic gas, spherical.  {star.M:.2f} solar masses, radius {star.R * km:.1f} km",
         fontsize=13, color=MUTED)
txt = fig.text(X, 0.845, "", fontsize=14)
box = lambda y, **k: fig.add_axes([X + 0.035, y, 0.345, 0.205])
r = sim.r * km
P, Q, S = box(0.60), box(0.345), box(0.09)
for a in (P, Q, S): a.set_xlim(0, 2 * star.R * km)
P.set_ylabel("density  g/cm³"); P.set_yscale("log"); P.set_ylim(1e12, 1e17)
Q.set_ylabel("lapse  |  2m/r"); Q.set_ylim(0, 1.05)
S.set_ylabel("velocity / c"); S.set_ylim(-1, 0.1); S.set_xlabel("areal radius  km")
l1, = P.plot([], [], color=C[1]); l2, = Q.plot([], [], color=C[0]); l3, = Q.plot([], [], color=C[2 % len(C)]); l4, = S.plot([], [], color=C[1])
Q.text(0.97, 0.64, "lapse: rate of clocks", color=C[0], ha="right", transform=Q.transAxes, fontsize=12)
Q.text(0.97, 0.52, "2m/r: 1 means a horizon", color=C[2 % len(C)], ha="right", transform=Q.transAxes, fontsize=12)
marks = [a.axvline(0, color=MUTED, lw=1, ls=":") for a in (P, Q, S)]
R = sim.shell_radius(0.999)
flight = D + 2 * M * np.log(D / (2 * M) - 1) - (star.R + 2 * M * np.log(star.R / (2 * M) - 1))


def draw(t):
    """t: time at the star; the observer's picture is of light that arrives one flight time later."""
    cam.pos = [t + flight] + list(cam.pos)[1:]
    d = core.raytrace(spec, cam, sc)
    im.set_data(np.clip(1 - np.exp(-np.maximum(0, d["rgb"])), 0, 1) ** (1 / 2.2))
    k = min(np.searchsorted(sim.t, t), len(sim.t) - 1)
    l1.set_data(r, sim.rho[k] * U.density); l2.set_data(r, sim.alpha[k]); l3.set_data(r, 2 * sim.m[k] / sim.r)
    ok = sim.rho[k] > 1e-7 * sim.rho[k, 0]; l4.set_data(r[ok], sim.v[k][ok])
    for m in marks: m.set_xdata([R[k] * km] * 2)
    g = float(d["redshift"][540, 540])
    txt.set_text(f"t = {t * ms:.3f} ms     redshift 1 + z = {1 / g if g > 0 else float('nan'):.3g}     surface at {R[k] / M:.2f} GM/c²")
    return int((d["cls"] == 2).sum()), int((d["cls"] == 3).sum()), g


T = sim.t[-1]
if "--still" in sys.argv:
    for i, f in enumerate((0.0, 0.8, 0.93, 1.0)):
        print(f, draw(f * T)); fig.savefig(f"{out}/nr_collapse_{i}.png")
else:
    w = writer()
    with w.saving(fig, out + "/nr_collapse.mp4", dpi=100):
        for t in np.r_[np.linspace(0, 0.75 * T, 120), np.linspace(0.752 * T, T, 270)]:
            draw(float(t)); w.grab_frame()
        for _ in range(75):  # hold: the computed spacetime ends here
            w.grab_frame()
