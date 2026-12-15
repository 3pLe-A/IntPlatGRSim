# SPDX-License-Identifier: GPL-3.0-or-later
"""Recover extreme injections with jim on the GPU: threshold SNR, SNR 300, parameters at the prior edge."""
import json, os, sys
import numpy as np
from genrel.gw import pe, waveforms as w, detectors as det
from common import rec

T0 = 1264316116.4; IF = ("H1", "L1", "V1")


def snr(p):
    m1 = p["M_c"] * (1 + p["q"])**.2 * p["q"]**-.6
    b = w.Binary(m1=m1, m2=m1 * p["q"], chi1=(0, 0, p["s1_z"]), chi2=(0, 0, p["s2_z"]), distance=p["d_L"], iota=p["iota"], phase=p["phase_c"], ra=p["ra"], dec=p["dec"], psi=p["psi"], tc=T0)
    _, s = w.project(b, *w.polarizations(b, "IMRPhenomXPHM", 4096, 20.0), IF, 4096, 8.0); return float(np.sqrt(sum(det.optimal_snr(v, 4096, k)**2 for k, v in s.items())))


base = dict(M_c=28.0, q=0.8, s1_z=0.3, s2_z=-0.2, d_L=400.0, t_c=0.0, phase_c=1.0, iota=0.6, psi=0.5, ra=1.2, dec=0.4)
CASES = {"threshold SNR 8": (dict(), 8), "SNR 30": (dict(), 30), "SNR 300": (dict(), 300), "edge of the prior: q = 0.13, spins +-0.98": (dict(q=0.13, s1_z=0.98, s2_z=-0.98), 30)}
for i, (nm, (k, target)) in enumerate(CASES.items()):
    if len(sys.argv) > 1 and str(i) not in sys.argv[1:]: continue
    p = {**base, **k}; p["d_L"] *= snr(p) / target; d = os.path.expanduser(f"~/genrel-data/stress/recovery{i}")
    fixed = {q: p[q] for q in ("t_c", "psi", "ra", "dec")}
    try: s, wall = pe.run_jim(pe.jim_toml(d, gps=T0, approximant="IMRPhenomXAS", detectors=IF, injection=p, seed=77 + i, n_chains=1000, n_training=12, n_production=6, dl_min=max(1.0, p["d_L"] / 5), dl_max=p["d_L"] * 4, duration=8.0, fixed=fixed, reference="injection"), d)
    except Exception as e: rec(nm, 1, 0, 0, "failed: " + str(e)[:200]); continue
    for q in ("M_c", "q", "d_L"):
        lo, md, hi = np.quantile(s[q], [.05, .5, .95]); pct = float((s[q] < p[q]).mean())
        rec(f"{nm}: {q} true value inside the 99.8% range", 0 if 0.001 < pct < 0.999 else 1, 0, 0, f"true {p[q]:.4g}, recovered {md:.4g} [{lo:.4g}, {hi:.4g}], quantile {pct:.3f}")
    ce = (s["s1_z"] + s["q"] * s["s2_z"]) / (1 + s["q"]); tr = (p["s1_z"] + p["q"] * p["s2_z"]) / (1 + p["q"]); pct = float((ce < tr).mean())
    rec(f"{nm}: chi_eff", 0 if 0.001 < pct < 0.999 else 1, 0, 0, f"true {tr:.3f}, recovered {np.median(ce):.3f} +- {ce.std():.3f}, quantile {pct:.3f}; {wall/60:.1f} min")
