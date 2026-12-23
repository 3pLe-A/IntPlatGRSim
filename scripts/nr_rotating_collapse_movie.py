# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie of a rotating neutron star collapsing to a black hole, computed by AthenaK (extern/athenak/rotating_star.athinput).
Left: density in the equatorial plane, with dots carried by the matter.  Middle: density in a plane through the axis.  White line: horizon.
Usage: nr_rotating_collapse_movie.py RUN_DIR OUTDIR [--still TIME] [--pictures N]     (units of the run: G = c = M_sun = 1)"""
import glob
import sys
from contextlib import nullcontext

import numpy as np
from matplotlib.colors import LogNorm
from numpy.polynomial.legendre import legval

from cosmo_style import *  # noqa: F403
from nr_merger_movie import read_slice

KM, MS = 1.476625, 4.925491e-3  # one solar mass as a length and as a time


def gather(blocks, x, y):
    """Values [variable, point] of the finest cell around each point (blocks run from coarse to fine)."""
    out = np.zeros((blocks[0][4].shape[0] if blocks[0][4].ndim == 3 else 1, x.size))
    for x0, x1, y0, y1, d in blocks:
        d = d if d.ndim == 3 else d[None]
        k = np.flatnonzero((x >= x0) & (x < x1) & (y >= y0) & (y < y1))
        if k.size:
            out[:, k] = d[:, ((y[k] - y0) / (y1 - y0) * d.shape[1]).astype(int), ((x[k] - x0) / (x1 - x0) * d.shape[2]).astype(int)]
    return out


def picture(blocks, g):
    X, Y = np.meshgrid(g, g)
    return gather(blocks, X.ravel(), Y.ravel()).reshape(-1, g.size, g.size)


def horizons(run):
    """{time: r(theta)} from the axisymmetric part of the horizon finder's coefficients."""
    out = {}
    for f in glob.glob(f"{run}/**/*shape*", recursive=True):
        t = None
        for line in open(f):
            if line.startswith("#"):
                t = float(line.split("Time =")[1])
            elif line.strip():
                a = np.array(line.split(), float)
                c = np.array([a[n * n] * np.sqrt((2 * n + 1) / (4 * np.pi)) for n in range(int(round(np.sqrt(a.size))))])
                out[t] = c
    return out


FLUID = ("velx", "vely", "velz")
METRIC = ("z4c_chi", "z4c_gxx", "z4c_gxy", "z4c_gyy", "z4c_alpha", "z4c_betax", "z4c_betay")


def velocity(fl, me, p):
    """dx/dt of the matter at the points p (2, n) of the equatorial plane."""
    ux, uy, _ = gather(fl, *p)
    chi, gxx, gxy, gyy, al, bx, by = gather(me, *p)
    chi = np.maximum(chi, 1e-6)
    W = np.sqrt(1 + (gxx * ux * ux + 2 * gxy * ux * uy + gyy * uy * uy) / chi)
    return np.array([al * ux / W - bx, al * uy / W - by])


if __name__ == "__main__":
    run, out = sys.argv[1:3]
    names = {k: sorted(glob.glob(f"{run}/bin/*.{k}.*.bin")) for k in ("fluid_xy", "fluid_xz", "metric_xy")}
    n = min(map(len, names.values()))
    n = min(n, int(sys.argv[sys.argv.index("--pictures") + 1])) if "--pictures" in sys.argv else n
    hist = np.loadtxt(f"{run}/rotstar.user.hst")
    hor = horizons(run)
    ht = np.array(sorted(hor))
    R = 11.0
    g = np.linspace(-R, R, 860)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ext, lo, hi = (-R * KM, R * KM) * 2, 1e8, 3e15
    axes, ims, rims = [], [], []
    for i, title in enumerate(("seen from above: the equatorial plane", "seen from the side: a plane through the axis")):
        A = fig.add_axes([0.035 + 0.468 * i, 0.235, 860 / 1920 * 0.84, 860 / 1080 * 0.84])
        A.grid(False); A.set_title(title, loc="left"); A.set_xlabel("km"); A.set_xlim(ext[:2]); A.set_ylim(ext[:2])
        ims.append(A.imshow(np.full((2, 2), lo), extent=ext, origin="lower", cmap="inferno", norm=LogNorm(lo, hi), interpolation="bilinear"))
        rims.append(A.fill([], [], facecolor="black", edgecolor="white", lw=2, zorder=5)[0])
        axes.append(A)
    cb = fig.colorbar(ims[0], cax=fig.add_axes([0.915, 0.235, 0.012, 0.669])); cb.set_label("density  g/cm³")
    fig.text(0.035, 0.955, "A spinning neutron star collapses to a black hole", fontsize=24)
    txt = fig.text(0.965, 0.955, "", fontsize=20, ha="right")
    B = fig.add_axes([0.06, 0.07, 0.355, 0.095]); D = fig.add_axes([0.53, 0.07, 0.355, 0.095])
    B.set_title("highest density  g/cm³", loc="left", fontsize=13); D.set_title("slowest clock (1 = far away)", loc="left", fontsize=13)
    rho = 6.17714e17  # G = c = M_sun = 1 -> g/cm^3
    tm = hist[:, 0] * MS
    B.plot(tm, hist[:, 2] * rho, color=GRID); D.plot(tm, hist[:, 3], color=GRID); B.set_yscale("log")
    lb, = B.plot([], [], color=C[1]); ld, = D.plot([], [], color=C[0])
    for a in (B, D):
        a.set_xlim(0, (n - 1) * MS); a.set_xlabel("time  ms", labelpad=1, fontsize=12); a.tick_params(labelsize=11)
        if hor:
            a.axvline(ht[0] * MS, color=MUTED, lw=1, ls="--")
    # dots on circles, only where there is matter
    pts = np.concatenate([[q * np.cos(f), q * np.sin(f)] for q, m in ((2, 6), (4, 12), (6, 18), (7.2, 24))
                          for f in [np.arange(m) * 2 * np.pi / m]], axis=1)
    dots, = axes[0].plot([], [], "o", ms=5, color="white", mec="black", mew=0.6, zorder=4)

    def frame(k):
        T, bl = read_slice(names["fluid_xy"][k], "dens", *FLUID)
        T2, side = read_slice(names["fluid_xz"][k], "dens")
        T3, me = read_slice(names["metric_xy"][k], *METRIC)
        assert abs(T - T2) + abs(T - T3) < 1e-6
        return T, bl, side, me

    def density(bl, side):  # logarithm of the density in both planes
        s = picture(side, g)[0]
        s = np.where(g[:, None] >= 0, s, s[::-1])
        return [np.log(np.maximum(q * rho, lo)) for q in (picture([(*b[:4], b[4][:1]) for b in bl], g)[0], s)]

    def draw(T, both, p):
        for im, q in zip(ims, both):
            im.set_data(np.exp(q))
        rad = np.zeros(p.shape[1])
        hole = len(ht) and T >= ht[0]
        if hole:
            f = np.linspace(0, 2 * np.pi, 241)
            c = np.array([np.interp(T, ht, q) for q in np.array([hor[t] for t in ht]).T])
            q = legval(np.cos(f), c)
            rims[1].set_xy(np.c_[q * np.sin(f), q * np.cos(f)] * KM)
            e = legval(0.0, c); rad += e
            rims[0].set_xy(np.c_[e * np.cos(f), e * np.sin(f)] * KM)
        v = np.hypot(*p) > rad
        dots.set_data(p[0, v] * KM, p[1, v] * KM)
        i = hist[:, 0] <= T + 1e-6
        lb.set_data(tm[i], hist[i, 2] * rho); ld.set_data(tm[i], hist[i, 3])
        txt.set_text(f"{T * MS:.3f} ms" + ("   black hole" if hole else ""))

    only = float(sys.argv[sys.argv.index("--still") + 1]) if "--still" in sys.argv else None
    w = writer()
    ctx = w.saving(fig, f"{out}/nr_rotating_collapse.mp4", dpi=100) if only is None else nullcontext()
    with ctx:
        prev = None
        for k in range(n):
            T, bl, side, me = frame(k)
            new = density(bl, side)
            if prev is not None:  # carry the dots: 8 small midpoint steps, velocity blended in time
                T0, b0, m0, old = prev
                h = (T - T0) / 8
                vel = lambda p, a: (1 - a) * velocity([(*b[:4], b[4][1:]) for b in b0], m0, p) + a * velocity([(*b[:4], b[4][1:]) for b in bl], me, p)
                for j in range(1, 9):
                    q = pts + 0.5 * h * vel(pts, (j - 1) / 8)
                    pts = pts + h * vel(q, (j - 0.5) / 8)
                    if only is None and j % 2 == 0:  # four pictures for every saved state
                        draw(T0 + j * h, [(1 - j / 8) * u + j / 8 * v for u, v in zip(old, new)], pts)
                        w.grab_frame()
            prev = (T, bl, me, new)
            if only is not None and T >= only:
                draw(T, new, pts); fig.savefig(f"{out}/nr_rotating_collapse_still.png"); break
    print(f"{n} pictures" if only is None else f"still at t = {T}")
