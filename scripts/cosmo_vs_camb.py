# SPDX-License-Identifier: GPL-3.0-or-later
"""CLASS (through genrel) against CAMB for one shared cosmology.

CAMB is used here only as a separately installed test tool; genrel does not link or ship it.
Usage: cosmo_vs_camb.py OUTDIR [CLASS_PRECISION_FILE]
"""
import json, os, sys, time
import numpy as np
import camb
from genrel import _core as c

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
prec = {}
if len(sys.argv) > 2:
    for line in open(sys.argv[2]):
        line = line.split("#")[0]
        if "=" in line:
            k, v = line.split("=", 1)
            prec[k.strip()] = v.strip()
YHE, LMAX = 0.2454, 2500
p = (getattr(c, "CosmoParams", None) or c.Params)()
p.set_radiation_from_Tcmb()
h = p.H0 / 100


def run_class(**extra):
    o = c.PerturbationOptions()
    o.lmax, o.kmax, o.zmax = 3500, 10.0, 3.0
    o.nonlinear = extra.pop("nonlinear", "")
    o.extra = {"YHe": str(YHE), **extra}
    t = time.time()
    r = c.Perturbations(p, o)
    return r, time.time() - t


def run_camb(nl=None):
    q = camb.CAMBparams()
    q.set_cosmology(H0=p.H0, ombh2=p.Obh2, omch2=p.Om * h * h - p.Obh2, mnu=0, omk=0, tau=p.tau_reio,
                    nnu=p.Neff, YHe=YHE, TCMB=p.Tcmb)
    q.InitPower.set_params(As=p.As, ns=p.ns)
    q.set_accuracy(AccuracyBoost=2, lSampleBoost=2, lAccuracyBoost=2)
    q.set_for_lmax(4500, lens_potential_accuracy=4)
    q.set_matter_power(redshifts=[2.0, 1.0, 0.0], kmax=20.0)
    q.NonLinear = camb.model.NonLinear_pk if nl else camb.model.NonLinear_none
    if nl:
        q.NonLinearModel.set_params(halofit_version=nl)
    t = time.time()
    return camb.get_results(q), time.time() - t


res = {}
cb, tc = run_camb()
res["camb_version"], res["class_version"], res["camb_s"] = camb.__version__, c.Perturbations.class_version(), tc
tot = cb.get_lensed_scalar_cls(CMB_unit=None, lmax=LMAX, raw_cl=True)
pp = cb.get_lens_potential_cls(lmax=LMAX, CMB_unit=None, raw_cl=True)[:, 0]
k = np.geomspace(1e-4, 1.0, 400) * h  # 1/Mpc
runs = {"default": {}, "recfast": {"recombination": "recfast"}}
if prec:
    runs["high"] = prec
    runs["high_recfast"] = {**prec, "recombination": "recfast"}
store = {}
for name, ex in runs.items():
    try:
        r, t = run_class(**ex)
    except RuntimeError as e:
        res[name] = {"error": str(e)[:400]}
        continue
    s = {a: np.array(b) for a, b in r.cl(True).items()}
    m = s["ell"] <= LMAX
    L = s["ell"][m].astype(int)
    d = {"wall_s": t}
    ratio = {x: s[x][m] / y[L] - 1 for x, y in (("tt", tot[:, 0]), ("ee", tot[:, 1]), ("bb", tot[:, 2]))}
    ratio["pp"] = s["pp"][m] / pp[L] - 1  # raw_cl=True: no [l(l+1)]^2 factor
    ratio["te_corr"] = (s["te"][m] - tot[L, 3]) / np.sqrt(tot[L, 0] * tot[L, 1])  # TE crosses zero
    for x, v in ratio.items():
        d[x] = {"max_l30_2500": float(abs(v[L >= 30]).max()), "max_l2_29": float(abs(v[L < 30]).max()),
                "rms": float(np.sqrt((v**2).mean()))}
    P = cb.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False)
    for z in (0.0, 1.0, 2.0):
        v = np.array(r.pk(list(k), z)) / P.P(z, k) - 1
        d[f"pk_z{z:g}"] = {"max": float(abs(v).max()), "rms": float(np.sqrt((v**2).mean()))}
        store[f"{name}_pk{z:g}"] = v
    d["sigma8"] = [r.sigma8(), float(cb.get_sigma8_0())]
    d["fsigma8_0"] = [r.growth_f(0) * r.sigma8(), float(cb.get_fsigma8()[-1])]
    der = cb.get_derived_params()
    d["theta_star_100"] = [r.theta_star_100(), der["thetastar"]]
    d["rdrag"] = [r.rs_drag(), der["rdrag"]]
    d["zstar"] = [r.z_star(), der["zstar"]]
    res[name] = d
    store.update({f"{name}_{a}": b for a, b in ratio.items()})
for cl, cm in (("halofit", "takahashi"), ("hmcode", "mead2020")):
    ex = {"hmcode_version": "2020"} if cl == "hmcode" else {}
    try:
        r, _ = run_class(nonlinear=cl, **ex)
        P = run_camb(cm)[0].get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False)
        res["nl_" + cl] = {f"z{z:g}": float(abs(np.array(r.pk(list(k), z, True)) / P.P(z, k) - 1).max())
                           for z in (0.0, 1.0)}
    except RuntimeError as e:
        res["nl_" + cl] = {"error": str(e)[:400]}
np.savez(out + "/class_vs_camb.npz", ell=L, k=k, **store)
json.dump(res, open(out + "/class_vs_camb.json", "w"), indent=1)
print(json.dumps(res, indent=1))
