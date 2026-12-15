# SPDX-License-Identifier: GPL-3.0-or-later
"""Gravitational waves at and beyond the limits of the models, and of the detector pipeline."""
import math, time, warnings
import numpy as np
import lal
import lalsimulation as ls
from genrel.gw import waveforms as w, detectors as det
from common import rec, must_raise, guard
from dataclasses import replace

TS = lal.MTSUN_SI


def B(**k): return w.Binary(**{**dict(m1=36, m2=29, iota=0.5, distance=400.0), **k})


def invalid():
    for nm, k in {"negative mass": dict(m1=-30), "zero mass": dict(m2=0.0), "spin 1.2": dict(chi1=(0, 0, 1.2)), "distance 0": dict(distance=0.0),
                  "distance < 0": dict(distance=-100.0), "NaN mass": dict(m1=float("nan")), "tilted spin of size 1.3": dict(chi1=(0.9, 0.9, 0.3))}.items():
        for ap in ("IMRPhenomXPHM", "SEOBNRv5PHM"): must_raise(f"{ap}: {nm}", lambda: np.abs(w.polarizations(B(**k), ap)[1]).max())
    for ap in ("IMRPhenomXPHM", "SEOBNRv5PHM", "NRSur7dq4"):
        kw = dict(f_min=20.0) if ap != "NRSur7dq4" else dict(f_min=0)
        must_raise(f"{ap}: eccentricity 0.4 refused or used", lambda: "IGNORED: identical to e = 0" if np.array_equal(w.polarizations(B(ecc=0.4), ap, **kw)[1], w.polarizations(B(), ap, **kw)[1]) else (_ for _ in ()).throw(ValueError("used")))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); w.polarizations(B(m1=1.0, m2=1.0), "IMRPhenomXPHM", 4096, 100.0)
    rec("2 Msun system sampled at 4096 Hz (merger at ~9 kHz is above Nyquist): warns", 0 if W else 1, 0, 0)


def extremes():
    """Do independent models still agree?  Mismatch (aLIGO design noise) between families."""
    cases = {"GW150914-like": dict(), "q = 1/20": dict(m1=80, m2=4), "q = 1/100": dict(m1=100, m2=1), "q = 1/1000": dict(m1=1000, m2=1),
             "spins +0.99": dict(chi1=(0, 0, .99), chi2=(0, 0, .99)), "spins -0.99": dict(chi1=(0, 0, -.99), chi2=(0, 0, -.99)),
             "M = 1000 Msun": dict(m1=520, m2=480), "strong precession": dict(chi1=(.9, 0, 0), chi2=(-.6, .6, 0)), "q = 1/8, chi1 = (.8,0,-.4)": dict(m1=64, m2=8, chi1=(.8, 0, -.4))}
    for nm, k in cases.items():
        b = B(**k); M = b.m1 + b.m2; fm = min(20.0, 1 / (math.pi * M * TS) * 0.02); out = {}
        for ap in ("IMRPhenomXPHM", "SEOBNRv5PHM", "IMRPhenomTPHM", "NRSur7dq4"):
            t0 = time.time()
            try:
                f = 0.0 if ap == "NRSur7dq4" else fm
                t, p, c = w.polarizations(replace(b, f_ref=max(fm, 20.0) if ap != "NRSur7dq4" else 0.0) if ap != "NRSur7dq4" else replace(b, f_ref=0.0), ap, 4096, f); out[ap] = p
                bad = not np.isfinite(p).all(); rec(f"{nm}: {ap}", "NaN output" if bad else f"{len(p)/4096:.2f} s, peak {np.abs(p).max():.2e}", note=f"{time.time()-t0:.1f}s")
            except Exception as e: rec(f"{nm}: {ap}", "refused: " + str(e)[:110].replace("\n", " "))
        ks = [a for a in out if a != "NRSur7dq4"]
        for i in range(len(ks)):
            for j in range(i):
                rec(f"  mismatch {ks[j]} / {ks[i]}", float(w.mismatch(out[ks[j]], out[ks[i]], 4096, fmin=max(20.0, fm * 1.2))))


def odd_cases():
    """Are the large mismatches real model differences or conventions?  Optimise over phase and polarisation too."""
    def best(b, A, Bm, full):
        s = None
        t, p, c = w.polarizations(b, A, 4096, 20.0); m = 1.0
        for ph in (np.arange(0, 2 * np.pi, np.pi / 8) if full else [0.0]):
            _, p2, c2 = w.polarizations(replace(b, phase=ph), Bm, 4096, 20.0)
            for k in (np.arange(0, np.pi / 2, np.pi / 8) if full else [0.0]): m = min(m, w.mismatch(p, np.cos(2 * k) * p2 + np.sin(2 * k) * c2, 4096))
        return float(m)
    b = B(chi1=(0, 0, -.99), chi2=(0, 0, -.99))
    for z in (-0.5, -0.8, -0.9, -0.95, -0.99):
        q = replace(b, chi1=(0, 0, z), chi2=(0, 0, z)); rec(f"aligned spins {z}: mismatch with SEOBNRv5PHM of IMRPhenomXAS / XPHM / TPHM", " / ".join(f"{best(q, 'SEOBNRv5PHM', m, False):.4f}" for m in ("IMRPhenomXAS", "IMRPhenomXPHM", "IMRPhenomTPHM")))
    for iota in (0.0, 0.5, 1.5): rec(f"  spins -0.99, inclination {iota}: XPHM vs SEOBNRv5PHM", best(replace(b, iota=iota), "SEOBNRv5PHM", "IMRPhenomXPHM", False))
    for nm, k in {"strong precession": dict(chi1=(.9, 0, 0), chi2=(-.6, .6, 0)), "q = 1/8, chi1 = (.8, 0, -.4)": dict(m1=64, m2=8, chi1=(.8, 0, -.4))}.items():
        q = B(**k)
        for A, C in (("SEOBNRv5PHM", "IMRPhenomXPHM"), ("SEOBNRv5PHM", "IMRPhenomTPHM")): rec(f"{nm}: {A} vs {C}, mismatch fixed / optimised over phase and polarisation", f"{best(q, A, C, False):.4f} / {best(q, A, C, True):.4f}")


def energy_balance():
    """E radiated in the modes vs M_i - M_f from an independent remnant fit."""
    from genrel.gw.animate import remnant
    for nm, k in {"equal mass, no spin": dict(m1=30, m2=30), "q = 1/4": dict(m1=48, m2=12), "spins +0.8": dict(m1=30, m2=30, chi1=(0, 0, .8), chi2=(0, 0, .8)), "spins -0.8": dict(m1=30, m2=30, chi1=(0, 0, -.8), chi2=(0, 0, -.8))}.items():
        b = B(**k); M = b.m1 + b.m2; nu = b.m1 * b.m2 / M**2; fm = 12.0
        for ap in ("SEOBNRv5PHM", "IMRPhenomTPHM"):
            t, h = w.modes(b, ap, 8192, fm, 4); R = b.distance * 1e6 * lal.PC_SI / (M * lal.MRSUN_SI); tm = t / (M * TS) if ap != "SEOBNRv5PHM" or t[-1] < 1e2 else t
            E = J = 0.0
            for (l, m), v in h.items():
                d = np.gradient(v * R, tm); E += np.trapezoid(np.abs(d)**2, tm) / (16 * math.pi); J += m * np.trapezoid(np.imag(np.conj(v * R) * d) * -1 if False else np.imag(v * R * np.conj(d)), tm) / (16 * math.pi)
            x = (math.pi * M * TS * fm)**(2 / 3); Eb = nu / 2 * x * (1 - x * (9 + nu) / 12)  # radiated before the waveform starts (PN)
            mf, cf = remnant(b.m2 / b.m1, b.chi1, b.chi2)
            rec(f"{nm}, {ap}: energy radiated / (1 - M_f)", float((E + Eb) / (1 - mf)), 1.0, 0.03, f"E_rad = {E:.4f} + {Eb:.4f} M, modes {len(h)}")


def projection():
    """Sub-sample interpolation, Earth rotation during long signals, truncated signals."""
    b = B(m1=1.5, m2=1.4, iota=0.3, ra=1.0, dec=0.3)
    fs = 4096
    for f in (100, 500, 1000, 1500):
        t = np.arange(-4 * fs, fs // 2) / fs; s = np.sin(2 * np.pi * f * t) * np.exp(-(t + 1.0)**2 / .05)
        bb = replace(b, tc=1126259462.4); g, o = w.project(bb, t, s, 0 * s, ("H1",), fs); fp, _ = det.antenna("H1", bb.ra, bb.dec, bb.psi, bb.tc)
        # exact amplitude of the shifted pulse
        dt = np.interp(g, g[::2048], [det.delay("H1", bb.ra, bb.dec, q) for q in g[::2048]]); fp = np.interp(g, g[::2048], [det.antenna("H1", bb.ra, bb.dec, bb.psi, q)[0] for q in g[::2048]]); x = g - bb.tc - dt; ex = fp * np.sin(2 * np.pi * f * x) * np.exp(-(x + 1.0)**2 / .05)
        rec(f"resampling error of project() at {f} Hz (relative L2)", float(np.linalg.norm(o["H1"] - ex) / np.linalg.norm(ex)), 0, 1e-3)
    d = [det.delay("H1", b.ra, b.dec, b.tc - T) - det.delay("H1", b.ra, b.dec, b.tc) for T in (8, 100, 1000)]
    F = [np.subtract(det.antenna("H1", b.ra, b.dec, b.psi, b.tc - T), det.antenna("H1", b.ra, b.dec, b.psi, b.tc)) for T in (8, 100, 1000)]
    for T, x, y in zip((8, 100, 1000), d, F): rec(f"detector motion ignored {T} s before merger: arrival-time error [ms] / antenna change", f"{x*1e3:.3f} / {np.abs(y).max():.4f}", note=f"phase error at 30 Hz {2*math.pi*30*x:.3f} rad")
    t, p, c = w.polarizations(b, "IMRPhenomXPHM", fs, 30.0)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            g, o = w.project(b, t, p, c, ("H1",), fs); rec(f"binary neutron star signal of {len(t)/fs:.0f} s in the default 8 s window", "silently cut" if not W else "cut with a warning")
        except ValueError as e: rec("long signal in a short window", "refused: " + str(e)[:80])


def long_inspiral():
    """10^4 cycles: do independent families keep phase over a whole neutron-star inspiral?"""
    b = B(m1=1.5, m2=1.4, distance=40.0)
    for f in (30.0, 15.0):
        o = {}
        for ap in ("IMRPhenomXPHM", "SEOBNRv5PHM", "IMRPhenomTPHM"):
            t0 = time.time()
            try:
                t, p, c = w.polarizations(b, ap, 16384, f); ph = np.unwrap(np.angle(p - 1j * c)); o[ap] = (t, p); rec(f"BNS from {f:g} Hz, {ap}: cycles", float(abs(ph[-1] - ph[0]) / 2 / math.pi), note=f"{len(t)/16384:.0f} s of signal, {time.time()-t0:.1f}s")
            except Exception as e: rec(f"BNS from {f:g} Hz, {ap}", "refused: " + str(e)[:100])
        if "SEOBNRv5PHM" in o and "IMRPhenomXPHM" in o: rec(f"  mismatch XPHM/SEOBNRv5PHM from {f:g} Hz", float(w.mismatch(o["IMRPhenomXPHM"][1], o["SEOBNRv5PHM"][1], 16384, fmin=f * 1.1)))


def systematic_bias():
    """Inject a numerical-relativity surrogate, recover with simpler models (noise-free maximum overlap)."""
    from scipy.optimize import minimize
    for nm, k in {"equal, aligned 0.3": dict(m1=40, m2=34, chi1=(0, 0, .3), chi2=(0, 0, .3), iota=0.4), "q = 1/4, precessing, inclined": dict(m1=60, m2=15, chi1=(.7, 0, .2), iota=1.3)}.items():
        b = B(**k); t, s, _ = w.polarizations(replace(b, f_ref=0.0), "NRSur7dq4", 4096, 0.0); s = s * np.r_[np.hanning(1600)[:800], np.ones(len(s) - 800)]
        def mm(x, ap):
            mc, q, ce = x
            if not (0.06 < q <= 1 and abs(ce) < .98 and mc > 5): return 1.0
            m1 = mc * (1 + q)**.2 * q**-.6
            try: h = w.polarizations(B(m1=m1, m2=q * m1, chi1=(0, 0, ce), chi2=(0, 0, ce), iota=b.iota), ap, 4096, 18.0)[1]
            except Exception: return 1.0
            return w.mismatch(s, h, 4096, fmin=30.0)
        for ap in ("IMRPhenomXAS", "IMRPhenomXPHM"):
            r = min((minimize(mm, [b.mchirp * f, q0, b.chi_eff], args=(ap,), method="Nelder-Mead", options=dict(maxiter=150, xatol=1e-3, fatol=1e-6, initial_simplex=[[b.mchirp*f, q0, b.chi_eff], [b.mchirp*f*1.03, q0, b.chi_eff], [b.mchirp*f, q0*.85, b.chi_eff], [b.mchirp*f, q0, b.chi_eff+.15]])) for f, q0 in ((1, b.q), (1.02, min(1, b.q * 1.4)))), key=lambda r: r.fun)
            rho = math.sqrt(3 / (2 * max(r.fun, 1e-9)))
            rec(f"{nm}: NRSur injected, {ap} recovered: best mismatch", float(r.fun), note=f"Mc {b.mchirp:.2f} -> {r.x[0]:.2f}, q {b.q:.2f} -> {r.x[1]:.2f}, chi_eff {b.chi_eff:.2f} -> {r.x[2]:.2f}; model error exceeds noise above SNR ~ {rho:.0f}")


def noise_and_glitches():
    fs, T = 4096, 16; b = B(); t, p, c = w.polarizations(b, "IMRPhenomXPHM", fs, 20.0)
    h = np.zeros(T * fs); n = min(len(p), 8 * fs); h[10 * fs - n:10 * fs] = p[-n:]
    s0 = det.optimal_snr(h, fs, "H1")
    for snr in (4, 8, 30, 1000):
        r = [det.matched_filter_snr(det.colored_noise("H1", T, fs, i) + h * snr / s0, h, fs, "H1") for i in range(12)]
        rec(f"injected SNR {snr}: matched-filter SNR over 12 noise draws, mean", float(np.mean(r)), snr, max(1.0, .01 * snr) if snr >= 8 else None, f"spread {np.std(r):.2f}")
    r = [det.matched_filter_snr(det.colored_noise("H1", T, fs, 100 + i), h, fs, "H1") for i in range(40)]
    rec("pure noise: loudest trigger in 40 x 16 s", float(max(r)), note="an SNR-4 signal is not distinguishable")
    x = (np.arange(T * fs) - 6 * fs) / fs; g = np.sin(2 * np.pi * 150 * x) * np.exp(-(x / .01)**2)
    g *= 100 / det.optimal_snr(g, fs, "H1"); rec("no signal, one SNR-100 sine-Gaussian glitch: matched-filter SNR", det.matched_filter_snr(det.colored_noise("H1", T, fs, 7) + g, h, fs, "H1"), note="no chi^2 veto exists: a glitch passes as a signal")


def cosmology_consistency():
    """Source masses depend on the redshift: the LVK/Bilby cosmology vs genrel's own."""
    import bilby
    from scipy.optimize import brentq
    try:
        import genrel; bg = genrel.Background() if genrel._core else None
    except Exception: bg = None
    C = bilby.gw.cosmology.get_cosmology(); rec("Bilby default cosmology", f"{C.name}, H0 = {C.H0.value}, Om = {C.Om0:.4f}", note="genrel: H0 = 67.66, Om = 0.3111 (Planck 2018)")
    from astropy.cosmology import FlatLambdaCDM
    G = FlatLambdaCDM(67.66, 0.3111, Tcmb0=2.7255)
    for dl in (400.0, 2000.0, 10000.0):
        z = [brentq(lambda z: c.luminosity_distance(z).value - dl, 1e-5, 10) for c in (C, G)]
        rec(f"d_L = {dl:g} Mpc: z = {z[1]:.4f}, source-mass shift from the cosmology mismatch", float((1 + z[0]) / (1 + z[1]) - 1), 0, 2e-3)


def ringdown():
    from genrel.gw.animate import qnm_220
    rec("QNM 220 at chi = 0 (Leaver: 0.373672 - 0.088962i)", abs(qnm_220([0, 0, 0]) - (0.3736717 - 0.0889623j)), 0, 1e-6)
    rec("QNM 220 at chi = 0.998: M omega", str(np.round(qnm_220([0, 0, .998]), 5)), note="limit m Omega_H -> 1 with vanishing damping at chi -> 1")
    for x in (0.9999, 1.0, 1.2): must_raise(f"QNM at chi = {x}", lambda: (_ for _ in ()).throw(ValueError("finite, fine: " + str(np.round(qnm_220([0, 0, x]), 5)))) if x < 1 and np.isfinite(qnm_220([0, 0, x])) else qnm_220([0, 0, x]))


if __name__ == "__main__":
    import sys
    for f in (odd_cases, invalid, projection, energy_balance, extremes, noise_and_glitches, ringdown, cosmology_consistency, long_inspiral, systematic_bias):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: guard(f)
