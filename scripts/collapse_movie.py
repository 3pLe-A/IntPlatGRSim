# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie: a ball of dust collapses to a black hole (exact Oppenheimer-Snyder solution).
Left: GPU ray-traced view of a distant observer.  Right: spacetime diagram with light cones.
Usage: collapse_movie.py OUTDIR [--still]"""
import sys
import numpy as np
from cosmo_style import *
from genrel import _core as c

out = sys.argv[1]
S = c.MetricSpec("oppenheimer_snyder", 1.0); S.T0 = 0.0
cam = c.camera_at(S, 60, 90, 0, 42, 1080, 1080)
o = c.SceneSpec(); o.fp32 = True; o.sky = 1; o.exposure = 1.6
surf = lambda T: np.cbrt(4.5 * np.maximum(0, -T) ** 2)
s2 = 4 / 3; k = np.cbrt(s2) + 2 / (3 * np.cbrt(s2**2))
eh = lambda T: np.where(T > -s2, 2.0, np.maximum(0, 3 * np.cbrt(T * T) * (k - np.cbrt(np.abs(T)))))
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
A = fig.add_axes([0, 0, 1080 / 1920, 1]); A.axis("off")
im = A.imshow(np.zeros((1080, 1080, 3)))
A.text(40, 70, "What a distant observer sees", color="white", fontsize=18)
A.text(40, 108, "ray traced, camera at 60 M, star surface at 6000 K", color="#bbbbbb", fontsize=13)
X = 0.60
fig.text(X, 0.93, "Collapse of a star to a black hole", fontsize=25)
fig.text(X, 0.855, "Oppenheimer–Snyder: exact general relativity for a ball of dust.\nNo pressure, no rotation; a real star needs relativistic hydrodynamics.", fontsize=13, color=MUTED, linespacing=1.5)
txt = fig.text(X, 0.79, "", fontsize=15, va="center")
D = fig.add_axes([X + 0.035, 0.08, 0.345, 0.63]); D.set(xlim=(0, 12), ylim=(-12, 8), xlabel="radius r / M", ylabel="proper time of the infalling dust  T / M")
T = np.linspace(-12, 0, 800); D.fill_betweenx(T, 0, surf(T), color=C[1], alpha=0.35, lw=0); D.plot(surf(T), T, color=C[1])
TT = np.linspace(-k**3, 8, 800); D.plot(eh(TT), TT, color=C[0]); D.fill_betweenx(TT, 0, eh(TT), color=C[0], alpha=0.18, lw=0)
D.plot([0, 0], [0, 8], color="#eb6263", lw=6)
D.text(6.6, -9.5, "star", color=INK); D.text(2.25, 5.6, "event horizon", color=INK); D.text(0.25, 1.2, "singularity", color=INK, fontsize=12)
for r, t in ((10, -3), (6, -3), (4, 3), (2, 3), (1, 3), (8, 4), (1.0, -8), (2.0, -4)):  # light cones: dr/dT = -v +- 1
    v = (2 / 3) * r / -t if t < 0 and r < surf(t) else np.sqrt(2 / r)
    for sg in (1, -1): D.plot([r, r + 0.7 * (sg - v)], [t, t + 0.7], color=INK, lw=1.2)
look, = D.plot([], [], "o", ms=10, color="#ffffff", mec=BG, mew=2)


def draw(t):
    cam.pos = [t] + list(cam.pos)[1:]
    d = c.raytrace(S, cam, o); m = d["cls"] == 2; g = float(d["redshift"][540, 540]); r = float(d["r_hit"][540, 540])
    L = 1 - np.exp(-np.maximum(0, d["rgb"])); im.set_data(np.clip(L, 0, 1) ** (1 / 2.2))
    if m[540, 540]:
        te = -np.sqrt(r**3 / 4.5); look.set_data([r], [te])
        txt.set_text(f"observer time {t - 30:.1f} M;  light left the star at r = {r:.4f} M\n"
                     f"redshift 1 + z = {1/g:,.3g}      brightness × {g**4:.1e}")
    return m.sum(), g, r


if "--still" in sys.argv:
    for i, t in enumerate((40.0, 62.0, 70.0, 90.0)):
        print(t, draw(t)); fig.savefig(f"{out}/collapse_{i}.png")
else:
    w = writer()
    with w.saving(fig, out + "/star_collapse.mp4", dpi=100):
        for t in np.r_[np.linspace(30, 58, 170), np.linspace(58.1, 80, 220), np.linspace(80.2, 100, 60)]: draw(float(t)); w.grab_frame()
    fig.savefig(out + "/star_collapse.png")
