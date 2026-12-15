# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure formation in second-order Lagrangian perturbation theory (GPU), z = 50 -> 0.
A perturbative approximation, not an N-body simulation.
Usage: cosmo_lpt_movie.py OUTDIR [--n 512] [--box 400] [--depth 20] [--trunc 0] [--frames 360] [--still]"""
import argparse, os, subprocess, tempfile
import numpy as np
from cosmo_style import *
from genrel import Background, PerturbationOptions, Perturbations

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--box", type=float, default=400.0)     # comoving Mpc
ap.add_argument("--depth", type=float, default=20.0)
ap.add_argument("--trunc", type=float, default=0.35)    # 1/Mpc, truncated LPT; 0 = full power
ap.add_argument("--frames", type=int, default=360)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--name", default="cosmo_structure_2lpt")
ap.add_argument("--still", action="store_true")
a = ap.parse_args()
p = params()
o = PerturbationOptions()
o.cmb, o.kmax, o.zmax, o.nonlinear, o.extra = False, 30.0, 5.0, "hmcode", {"hmcode_version": "2020"}
r = Perturbations(p, o)
bg = Background(p)
k = np.geomspace(1e-4, 29, 600)
P0 = np.array(r.pk(list(k), 0.0))
z = np.array([50, 10, 3, 1, 0.0]) if a.still else np.geomspace(51, 1, a.frames) - 1
z = np.clip(z, 0, None)
D = np.array([r.growth_D(float(x)) for x in z])
Omz = p.Om * (1 + z) ** 3 / np.array([bg.E(float(1 / (1 + x))) ** 2 for x in z])
D2 = -3 / 7 * D**2 * Omz ** (-1 / 143)
NP, SUB = 2 * a.n, 2  # pixel size = sub-lattice spacing
tmp = tempfile.mkdtemp(dir=os.path.expanduser("~"), prefix=".genrel_lpt_")
try:
    with open(tmp + "/in.txt", "w") as f:
        print(a.n, a.box, a.seed, NP, a.depth, a.trunc, 0, SUB, a.depth / 10, len(k), file=f)
        for x, y in zip(k, P0):
            print(f"{x:.10g} {y:.10g}", file=f)
        print(len(z), file=f)
        for q in zip(z, D, D2):
            print("%.10g %.10g %.10g" % q, file=f)
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "genrel_lpt")
    subprocess.run([exe, tmp + "/in.txt", tmp + "/o"], check=True)
    img = np.fromfile(tmp + "/o.f32", np.float32).reshape(len(z), NP, NP)
    pk = np.loadtxt(tmp + "/o.pk")
finally:
    subprocess.run(["rm", "-r", "--", tmp])
assert np.isfinite(img).all() and abs(img[0].mean() - 1) < 0.05, "bad projection"
kny = np.pi * a.n / a.box
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
A = fig.add_axes([0, 0, 1080 / 1920, 1])
A.axis("off")
view = lambda i: np.log10(np.maximum(img[i], 1e-3))
im = A.imshow(view(-1), origin="lower", cmap="inferno", vmin=-1.0, vmax=1.3, interpolation="bilinear")
A.plot([60, 60 + 100 / a.box * NP], [50, 50], color="white", lw=3)
A.text(60, 64, "100 Mpc (comoving)", color="white", fontsize=14)
X = 0.60
fig.text(X, 0.93, "Growth of cosmic structure", fontsize=25)
zt = fig.text(X, 0.865, "", fontsize=20)
fig.text(X, 0.76, f"Second-order Lagrangian perturbation theory (2LPT)\n{a.n}³ = {a.n**3/1e6:.0f} million particles, box {a.box:g} Mpc, "
         f"slab {a.depth:g} Mpc deep\nAn approximation, not an N-body simulation: particles stream\nthrough each other after crossing, "
         "so dense haloes stay blurred" + (f"\nTruncated 2LPT: initial waves smoothed above k = {a.trunc:g} / Mpc" if a.trunc else ""),
         fontsize=13, color=MUTED, va="center", linespacing=1.5)
S = fig.add_axes([X + 0.045, 0.09, 0.335, 0.52])
S.set(xscale="log", yscale="log", xlim=(2 * np.pi / a.box, kny), ylim=(1e-3, 1e5), xlabel="wavenumber k [1/Mpc]")
S.set_title("Matter power spectrum P(k)  [Mpc³]", loc="left")
ll, = S.plot([], [], color=C[0], label="linear theory (CLASS)")
ln, = S.plot([], [], color=C[2], ls=(0, (5, 3)), label="nonlinear fit (HMcode), z < 5")
lm, = S.plot([], [], "o", ms=6, color=C[1], label="these particles")
S.legend(loc="lower left", fontsize=12)


def draw(i):
    im.set_data(view(i))
    zt.set_text(f"redshift z = {z[i]:.1f}   ·   {bg.t_of_a(float(1/(1+z[i]))) * MPC:.2f} billion years")
    ll.set_data(k, P0 * D[i] ** 2)
    ln.set_data(k, r.pk(list(k), float(z[i]), True)) if z[i] < 5 else ln.set_data([], [])
    m = pk[pk[:, 0] == i]
    lm.set_data(m[:, 1], m[:, 2])


from genrel import MPC_TO_GYR as MPC
for i in ([0, len(z) - 1] if not a.still else range(len(z))):  # low-k check against linear theory
    m = pk[(pk[:, 0] == i) & (pk[:, 1] < 0.1) & (pk[:, 3] > 20)]
    lin = np.exp(np.interp(np.log(m[:, 1]), np.log(k), np.log(P0))) * D[i] ** 2
    x = (m[:, 2] / lin - 1) * np.sqrt(m[:, 3] / 2)
    print(f"z={z[i]:6.2f}  P/P_lin (k<0.1): {np.average(m[:,2]/lin, weights=m[:,3]):.3f}   chi2/bins {(x**2).sum():.1f}/{len(x)}")
if a.still:
    for i in range(len(z)):
        draw(i)
        fig.savefig(f"{a.out}/{a.name}_z{z[i]:g}.png")
else:
    w = writer()
    with w.saving(fig, f"{a.out}/{a.name}.mp4", dpi=100):
        for i in list(range(len(z))) + [len(z) - 1] * 60:
            draw(i)
            w.grab_frame()
    fig.savefig(f"{a.out}/{a.name}.png")
