# SPDX-License-Identifier: GPL-3.0-or-later
"""One Gaussian realisation of the CMB sky from genrel/CLASS spectra (healpy).
Simulated, not observed data.  Usage: cosmo_cmb_sky.py OUTDIR [SEED]"""
import json, sys
import numpy as np
import healpy as hp
from cosmo_style import *
from genrel import PerturbationOptions, Perturbations

out, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2018
p = params()
o = PerturbationOptions()
o.lmax, o.matter, o.extra = 3000, False, {}
cl = {k: np.array(v) for k, v in Perturbations(p, o).cl(True).items()}
u2 = (p.Tcmb * 1e6) ** 2
LMAX, NSIDE, FWHM = 2500, 1024, np.radians(5 / 60)
full = {x: np.r_[0, 0, cl[x] * u2][: LMAX + 1] for x in ("tt", "ee", "bb", "te")}
ell = np.arange(LMAX + 1)
np.random.seed(seed)
alm = hp.synalm([full["tt"], full["ee"], full["bb"], full["te"]], lmax=LMAX, new=True)
I, Q, U = hp.alm2map(alm, NSIDE, lmax=LMAX, fwhm=FWHM, pol=True)
hp.write_map(out + "/cmb_sky_iqu.fits", [I, Q, U], overwrite=True, column_units="uK", dtype=np.float32)
got = hp.anafast([I, Q, U], lmax=2000, pol=True)  # TT EE BB TE ...
bT, bE = hp.gauss_beam(FWHM, lmax=2000), hp.gauss_beam(FWHM, lmax=2000, pol=True)[:, 1]
est = {"tt": got[0] / bT**2, "ee": got[1] / bE**2, "te": got[3] / (bT * bE)}
edges = np.unique(np.r_[2, 3, 4, 5, 7, 10, 15, 22, np.arange(30, 2001, 40)]).astype(int)
stat = {}
for x in est:  # chi^2 of the binned map spectrum against the input, cosmic variance only
    chi, n = 0, 0
    for a, b in zip(edges[7:-1], edges[8:]):
        L = ell[a:b]
        w = 2 * L + 1.0
        var = (full["tt"][L] * full["ee"][L] + full["te"][L] ** 2) if x == "te" else 2 * full[x][L] ** 2
        d = (w * (est[x][L] - full[x][L])).sum() / w.sum()
        chi += d * d / ((w * var).sum() / w.sum() ** 2)
        n += 1
    stat[x] = {"chi2": float(chi), "bins": n}
stat["rms_T_uK"] = float(I.std())
print(json.dumps(stat))
json.dump(stat, open(out + "/cmb_sky.json", "w"))

def sticks(q, u):
    """Plot-frame direction (north up, east left) of the polarisation; COSMO angle runs from south towards east."""
    psi = 0.5 * np.arctan2(u, q)
    return -np.sin(psi), -np.cos(psi)


def check_sticks():
    """Pure E modes around a point must be purely radial or tangential there (never at 45 degrees)."""
    v = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256))))
    e = hp.map2alm(np.exp(-0.5 * (np.arccos(np.clip(v[0], -1, 1)) / np.radians(2)) ** 2), lmax=400)
    _, q, u = hp.alm2map([0 * e, e, 0 * e], 256, lmax=400, pol=True)
    t = np.linspace(0, 2 * np.pi, 37)
    x, y = 3 * np.cos(t), 3 * np.sin(t)  # degrees; east (longitude) is -x
    f = lambda m: hp.get_interp_val(m, np.radians(90 - y), np.radians(-x) % (2 * np.pi))
    dx, dy = sticks(f(q), f(u))
    c2 = 2 * (dx * np.cos(t) + dy * np.sin(t)) ** 2 - 1  # cos(2 * angle to the radius)
    assert abs(c2).min() > 0.98 and abs(c2.mean()) > 0.98, f"polarisation angle convention is wrong: {c2}"


check_sticks()
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
fig.text(0.03, 0.945, "Simulated microwave background sky", fontsize=25)
fig.text(0.03, 0.91, f"One Gaussian random realisation of the computed spectra (seed {seed}, 5′ beam). Not observed data.",
         fontsize=14, color=MUTED)
moll = hp.mollview(I, return_projected_map=True, xsize=1600, fig=99)
plt.close(99)
A = fig.add_axes([0.02, 0.43, 0.6, 0.46])
A.imshow(moll, origin="lower", extent=[-2, 2, -1, 1], cmap="RdBu_r", vmin=-300, vmax=300)
A.axis("off")
A.text(-2, 0.95, "Temperature, whole sky", fontsize=15)
cax = fig.add_axes([0.49, 0.46, 0.12, 0.012])
cb = fig.colorbar(A.images[0], cax=cax, orientation="horizontal", ticks=[-300, 0, 300])
cb.outline.set_visible(False)
cax.set_title("μK", fontsize=12, color=MUTED)
# 8 x 4 degree patch at the equator, tangent-plane grid (north up, east left)
P = fig.add_axes([0.05, 0.06, 0.55, 0.33])
W, Hh = 8.0, 3.6
xx, yy = np.meshgrid(np.linspace(-W / 2, W / 2, 1100), np.linspace(-Hh / 2, Hh / 2, 495))
at = lambda m, x, y: hp.get_interp_val(m, np.radians(90 - y), np.radians(-x) % (2 * np.pi))
P.imshow(at(I, xx, yy), origin="lower", extent=[-W / 2, W / 2, -Hh / 2, Hh / 2], cmap="RdBu_r", vmin=-300, vmax=300, aspect="equal")
Qs, Us = hp.alm2map(alm, NSIDE, lmax=LMAX, fwhm=np.radians(0.2), pol=True)[1:]
gx, gy = np.meshgrid(np.arange(-W / 2 + 0.06, W / 2, 0.12), np.arange(-Hh / 2 + 0.06, Hh / 2, 0.12))
q, u = at(Qs, gx, gy), at(Us, gx, gy)
(sx, sy), amp = sticks(q, u), np.hypot(q, u)  # headless: the overall sign is irrelevant
s = amp / np.percentile(amp, 98) * 0.11
P.quiver(gx, gy, sx * s, sy * s, pivot="mid", headwidth=0, headlength=0, headaxislength=0, angles="xy",
         scale_units="xy", scale=1, width=0.0011, color="#111111")
P.grid(False)
P.set_title("8° patch with polarisation direction (lines; length = strength, smoothed to 12′)", loc="left", fontsize=14)
P.set_xlabel("degrees")
D = ell * (ell + 1) / 2 / np.pi
for i, (x, name) in enumerate((("tt", "Temperature TT"), ("te", "Cross-correlation TE"), ("ee", "E-mode polarisation EE"))):
    S = fig.add_axes([0.68, 0.70 - 0.305 * i, 0.3, 0.22])
    m = [(ell[a:b].mean(), np.average(D[a:b] * est[x][a:b], weights=2 * ell[a:b] + 1)) for a, b in zip(edges[:-1], edges[1:])]
    S.plot(*np.array(m).T, "o", ms=5, color=C[1], label="measured from this map")
    S.plot(ell[2:2001], (D * full[x])[2:2001], color=C[0], label="computed (CLASS)")
    S.set_title(name + "  [μK²]", loc="left")
    if i == 0:
        S.legend(fontsize=12)
    if i == 2:
        S.set_xlabel("multipole ℓ")
fig.savefig(out + "/cmb_sky.png")
