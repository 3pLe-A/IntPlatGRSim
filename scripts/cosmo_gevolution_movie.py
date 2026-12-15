# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie and checks from a gevolution run: density, potential and frame-dragging field B_i.
Usage: cosmo_gevolution_movie.py RUNDIR OUTDIR [--still] [--check ELLIPTIC_RUN PARABOLIC_RUN]"""
import glob, json, re, sys
import h5py
import numpy as np
from cosmo_style import *
from genrel import PerturbationOptions, Perturbations

run, out = sys.argv[1], sys.argv[2]
cfg = dict(re.match(r"\s*(.+?)\s*=\s*(.*)", l).groups() for l in open(run + "/settings.ini") if "=" in l)
box, n = float(cfg["boxsize"]), int(cfg["Ngrid"])
zs = [float(x) for x in cfg["snapshot redshifts"].split(",")]
zpk = [float(x) for x in cfg["Pk redshifts"].split(",")]
p = params()
h = p.H0 / 100
pk = lambda r, i, q: np.loadtxt(f"{r}/output/pk{i:03d}_{q}.dat")


def rebin(d, nb=28, kmax=None):
    """k [h/Mpc] and mode-weighted dimensionless power in log bins."""
    d = d[d[:, 4] > 0]
    e = np.geomspace(d[0, 0] * 0.99, kmax or d[-1, 0], nb + 1)
    r = [(np.average(s[:, 0], weights=s[:, 4]), np.average(s[:, 1], weights=s[:, 4])) for a, b in zip(e[:-1], e[1:])
         if len(s := d[(d[:, 0] >= a) & (d[:, 0] < b)])]
    return np.array(r).T


# --- checks -------------------------------------------------------------------------------
o = PerturbationOptions()
o.cmb, o.kmax, o.zmax, o.nonlinear, o.extra = False, 20.0, 35.0, "", {}
lin = Perturbations(p, o)
o2 = PerturbationOptions()
o2.cmb, o2.kmax, o2.zmax, o2.nonlinear, o2.extra = False, 20.0, 3.5, "hmcode", {"hmcode_version": "2020"}
nl = Perturbations(p, o2)
D2 = lambda r, k, z, f=False: (k * h) ** 3 * np.array(r.pk(list(k * h), z, f)) / (2 * np.pi**2)
kny = np.pi * n / box
res = {"box_Mpc_h": box, "ngrid": n}
for i, z in enumerate(zpk):
    k, d = rebin(pk(run, i, "delta"))
    m = (k > 3 * 2 * np.pi / box) & (k < kny / 4)
    r = d[m] / D2(nl if z <= 3 else lin, k[m], z, z <= 3)
    kb, b = rebin(pk(run, i, "B"))
    kp, f = rebin(pk(run, i, "phi"))
    q = kb < kny / 2
    at = lambda x, y, k0: float(np.exp(np.interp(np.log(k0), np.log(x), np.log(y))))
    res[f"z{z:g}"] = {"delta_over_theory_mean": float(r.mean()), "delta_over_theory_range": [float(r.min()), float(r.max())],
                      "sqrt(B/phi)_range": [float(np.sqrt(b / f)[q].min()), float(np.sqrt(b / f)[q].max())],
                      # Fig. 2 of arXiv:1509.01699 plots 2 pi^2 times the dimensionless power written by the code.
                      "2pi2P_at_k0.1_0.5": {q_: [2 * np.pi**2 * at(*c_, k0) for k0 in (0.1, 0.5)] for q_, c_ in (("B", (kb, b)), ("phi", (kp, f)))},
                      "B_peak_power": float(b[q].max()), "B_peak_k_h_Mpc": float(kb[q][b[q].argmax()])}
if "--check" in sys.argv:
    j = sys.argv.index("--check")
    c = {}
    for i, z in enumerate(zpk):
        (k, a), (_, b) = (rebin(pk(x, i, "B"), 16) for x in sys.argv[j + 1: j + 3])
        q = k < k[-1] / 4
        c[f"z{z:g}"] = [float((b / a)[q].min()), float((b / a)[q].max())]
    res["B_evolved_over_constraint"] = c
print(json.dumps(res, indent=1))
json.dump(res, open(out + "/gevolution_checks.json", "w"), indent=1)

# --- movie --------------------------------------------------------------------------------
idx = [i for i in range(len(zs)) if glob.glob(f"{run}/output/snap{i:03d}_B.h5")]
assert len(idx) == len(zs), f"{len(idx)} of {len(zs)} snapshots found"


def load(i):
    with h5py.File(f"{run}/output/snap{i:03d}_T00.h5") as f:  # average of a 5 Mpc/h deep slab for the density
        w = max(1, round(5 * n / box))
        t = f["data"][:w].mean(0)
    with h5py.File(f"{run}/output/snap{i:03d}_phi.h5") as f:
        ph = f["data"][w // 2]
    with h5py.File(f"{run}/output/snap{i:03d}_B.h5") as f:
        b = f["data"][w // 2]
    return np.log10(t / t.mean()), ph * 1e5, np.sqrt((b**2).sum(-1)) * 1e8, b[..., 2] * 1e8, b[..., 1] * 1e8


S = [load(i) for i in idx]
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
fig.text(0.035, 0.945, "Relativistic structure formation with frame dragging", fontsize=25)
fig.text(0.035, 0.908, f"gevolution: general-relativistic N-body simulation, {n}³ grid and particles, box {box/h:.0f} Mpc (comoving). "
         "One slice through the box.", fontsize=14, color=MUTED)
zt = fig.text(0.975, 0.945, "", fontsize=20, ha="right")
v = [(-0.8, 1.6, "inferno"), (-6, 6, "RdBu_r"), (0, np.percentile(S[-1][2], 99.5), "magma")]
T = ["Matter density  log₁₀(ρ / mean)", "Gravitational potential  Φ × 10⁵", "Frame-dragging field  |B| × 10⁸"]
I, L = [], box / h
for j in range(3):
    A = fig.add_axes([0.035 + 0.32 * j, 0.335, 0.30, 0.533])
    I.append(A.imshow(S[0][j], origin="lower", extent=[0, L, 0, L], cmap=v[j][2], vmin=v[j][0], vmax=v[j][1], interpolation="bicubic"))
    A.set_title(T[j], loc="left")
    A.axis("off")
    c = fig.colorbar(I[-1], cax=fig.add_axes([0.035 + 0.32 * j, 0.318, 0.30, 0.01]), orientation="horizontal")
    c.outline.set_visible(False)
    if j == 0:
        A.plot([15, 115], [14, 14], color="white", lw=3)
        A.text(15, 20, "100 Mpc", color="white", fontsize=12)
    if j == 2:
        st = max(1, n // 32)
        g = (np.arange(0, n, st) + 0.5) * L / n
        Q = A.quiver(g, g, S[-1][3][::st, ::st], S[-1][4][::st, ::st], color="#efefef", alpha=0.8, width=0.0022, scale=v[2][1] * 22, pivot="mid")
for j, (q, name) in enumerate((("delta", "Density contrast"), ("phi", "Potential Φ"), ("B", "Frame dragging B"))):
    A = fig.add_axes([0.065 + 0.32 * j, 0.065, 0.265, 0.185])
    A.set(xscale="log", yscale="log", xlim=(2 * np.pi / box * h * 0.95, kny * h))
    ramp = ["#1b64be", "#2370cd", "#338ced", "#84b9f3", "#cce3fd"]
    for i, z in enumerate(zpk):
        k, y = rebin(pk(run, i, q), kmax=kny)
        A.plot(k * h, y, color=ramp[i], label=f"z = {z:g}")
    A.set_title(name + ": power Δ²(k)", loc="left", fontsize=13)
    A.set_xlabel("k [1/Mpc]", fontsize=12, labelpad=0)
    A.tick_params(labelsize=11)
    if j == 0:
        A.legend(fontsize=10, ncol=2, loc="lower right", handlelength=1.2)


def draw(x):
    i = min(int(x), len(S) - 2)
    u = x - i
    f = [(1 - u) * a + u * b for a, b in zip(S[i], S[i + 1])]
    for im, y in zip(I, f[:3]):
        im.set_data(y)
    Q.set_UVC(f[3][::st, ::st], f[4][::st, ::st])
    z = np.exp((1 - u) * np.log1p(zs[i]) + u * np.log1p(zs[i + 1])) - 1
    zt.set_text(f"redshift z = {max(z, 0):.1f}")


draw(len(S) - 1)
fig.savefig(out + "/gevolution_frame_dragging.png")
if "--still" not in sys.argv:
    w = writer()
    with w.saving(fig, out + "/gevolution_frame_dragging.mp4", dpi=100):
        for x in np.r_[np.linspace(0, len(S) - 1, 360), np.full(60, len(S) - 1)]:
            draw(x)
            w.grab_frame()
