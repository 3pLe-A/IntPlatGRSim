# SPDX-License-Identifier: GPL-3.0-or-later
"""Extreme universes against independent quadrature (mpmath/scipy), analytic solutions, CLASS and CAMB."""
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from genrel import _core as c
from common import rec, must_raise, guard

G = c.MPC_TO_GYR


def P(**k):
    p = c.CosmoParams()
    for q, v in k.items(): setattr(p, q, v)
    return p


def E2(p, a):
    x = -3 * (1 + p.w0 + p.wa) * math.log(a) - 3 * p.wa * (1 - a)
    return p.Or / a**4 + p.Om / a**3 + p.Ok / a**2 + p.Ode * (math.exp(x) if x < 700 else float("inf"))


def Iq(f, a, b):  # quadrature in ln a
    return quad(lambda u: f(math.exp(u)), math.log(a), math.log(b), epsabs=0, epsrel=1e-12, limit=2000)[0]


MODELS = {
    "LCDM": {}, "EdS": dict(Om=1.0, Or=0.0), "open Ok=+0.3": dict(Ok=0.3), "closed Ok=-0.3": dict(Ok=-0.3),
    "phantom w=-1.5": dict(w0=-1.5), "w0=-1.5 wa=+1": dict(w0=-1.5, wa=1.0), "w=-0.5": dict(w0=-0.5), "w0=-0.9 wa=-0.5": dict(w0=-0.9, wa=-0.5),
    "radiation only": dict(Om=0.0, Or=1.0), "Milne-like": dict(Om=1e-6, Or=0.0, Ok=1 - 1e-6), "Ode=10 bounce?": dict(Om=0.1, Ok=-9.1, Or=0.0),
    "negative Lambda": dict(Om=0.3, Or=0.0, Ok=0.9, w0=-1.0), "recollapse Om=2": dict(Om=2.0, Or=0.0, Ok=-1.0), "H0=1": dict(H0=1.0), "H0=1000": dict(H0=1000.0)}


def ages():
    for nm, k in MODELS.items():
        p = P(**k)
        bad = min(E2(p, a) for a in np.geomspace(1e-9, 1, 4000)) <= 0
        try: b = c.Background(p)
        except Exception as e:
            rec(f"{nm}: background", "refused: " + str(e)[:90], note="history before today is unphysical" if bad else "BUT its past is perfectly physical"); continue
        h = p.H0 / 299792.458
        t = Iq(lambda a: 1 / math.sqrt(E2(p, a)), 1e-12, 1.0) / h
        rec(f"{nm}: age, relative to independent quadrature", b.age() / t, 1.0, 1e-9, f"{b.age_Gyr():.4g} Gyr")
        for z in (1e-4, 1.0, 1100.0, 1e6, 1e9):
            chi = Iq(lambda a: 1 / (a * math.sqrt(E2(p, a))), 1 / (1 + z), 1.0) / h
            rec(f"  comoving distance to z = {z:g}", b.comoving_distance(z) / chi, 1.0, 1e-8)
        w = max(abs(b.a_of_t(b.t_of_a(a)) / a - 1) for a in (1e-12, 1e-9, 1e-4, 0.5, 1.0, 0.98 * min(b.a_max(), 3.0))); rec("  a(t(a)) round trip", w, 0, 1e-9)


def future():
    for nm in ("LCDM", "phantom w=-1.5", "w0=-1.5 wa=+1", "w=-0.5", "w0=-0.9 wa=-0.5", "open Ok=+0.3"):
        p = P(**MODELS[nm]); h = p.H0 / 299792.458
        try: b = c.Background(p)
        except Exception as e: rec(f"{nm}: future", "refused: " + str(e)[:90]); continue
        hi = [1e3]; f = lambda a: 1 / (a * math.sqrt(E2(p, a)))
        vals = [Iq(f, 1.0, A) / h for A in (1e3, 1e6, 1e9, 1e12, 1e30)]
        conv = abs(vals[3] / vals[2] - 1) < 1e-2
        ev = b.event_horizon(1.0)
        if conv: rec(f"{nm}: event horizon today [Mpc]", ev, vals[4], 1e-6 * vals[4])
        else: rec(f"{nm}: event horizon is infinite", 0 if math.isinf(ev) else 1, 0, 0, f"genrel says {ev:.5g}; integral to a = 1e3, 1e6, 1e9, 1e12: {['%.4g' % v for v in vals]}")
        t = Iq(lambda a: 1 / math.sqrt(E2(p, a)), 1.0, 900.0) / h
        rec(f"{nm}: t(a=900) - t(1)", (b.t_of_a(900.0) - b.age()) / t, 1.0, 1e-8)
        must_raise(f"{nm}: t(a = 1e6) outside the table refused or right", lambda: None if abs((b.t_of_a(1e6) - b.age()) / (Iq(lambda a: 1 / math.sqrt(E2(p, a)), 1.0, 1e6) / h) - 1) > 1e-3 else (_ for _ in ()).throw(ValueError("value is right")))
    p = P(w0=-1.5, Or=0.0); h = p.H0 / 299792.458
    trip = Iq(lambda a: 1 / math.sqrt(E2(p, a)), 1.0, 1e12) / h; approx = 2 / (3 * 0.5 * h * math.sqrt(1 - p.Om))
    rem = 999.0 ** -0.75 / (0.75 * h * math.sqrt(p.Ode)) / trip
    rec("big rip time, w = -1.5: genrel t(a=999) + analytic remainder vs full integral", (c.Background(p).t_of_a(999.0) - c.Background(p).age()) / trip + rem, 1.0, 1e-6, f"{trip*G:.2f} Gyr; Caldwell estimate {approx*G:.2f}")


def analytic():
    b = c.Background(P(Om=1.0, Or=0.0)); h = 67.66 / 299792.458
    rec("EdS age = 2/(3 H0)", b.age() * h, 2 / 3, 1e-12)
    rec("EdS a(t) at t = 100 t0", b.a_of_t(100 * b.age()), 100 ** (2 / 3), 1e-9)
    p = P(Om=2.0, Or=0.0, Ok=-1.0); tc = math.pi * 2.0 / (2 * (2 - 1) ** 1.5) / h
    try:
        b = c.Background(p); rec("closed dust Om = 2: age", b.age() * h, math.pi / 2 - 1, 1e-10)
        rec("  turns around at a = Om/(Om - 1)", b.a_turnaround(), 2.0, 1e-9)
        ta = b.a_max(); th = math.acos(1 - ta); rec(f"  t at a = {ta:.3f} vs cycloid", b.t_of_a(ta) * h, th - math.sin(th), 1e-8)
    except Exception as e: rec("closed dust Om = 2 (recollapses at a = 2): usable up to today", 1, 0, 0, str(e)[:100] + f"; exact age {0.5708/h*G:.2f} Gyr, crunch at {tc*G:.2f} Gyr")
    # de Sitter limit of H
    b = c.Background(P()); rec("H(a = 1000)/H_Lambda", b.H(1000.0) / (h * math.sqrt(P().Ode)), 1.0, 1e-8)


def nonsense():
    for nm, k in {"H0 = 0": dict(H0=0.0), "H0 < 0": dict(H0=-70.0), "Om NaN": dict(Om=float("nan")), "Om < 0": dict(Om=-0.1), "Or < 0": dict(Or=-1e-3), "w0 = inf": dict(w0=float("inf"))}.items():
        must_raise(nm, lambda: c.Background(P(**k)).age())
    b = c.Background(P())
    for nm, f in {"t_of_a(0)": lambda: b.t_of_a(0.0), "t_of_a(-1)": lambda: b.t_of_a(-1.0), "a_of_t(-1)": lambda: b.a_of_t(-1.0), "distance to z = -2": lambda: b.comoving_distance(-2.0), "distance to z = NaN": lambda: b.comoving_distance(float("nan"))}.items():
        must_raise(nm, f)


def flrw_geodesics():
    """Redshift of light along a full geodesic, 1 + z = a0/a_e, in curved extreme universes."""
    for nm in ("LCDM", "open Ok=+0.3", "closed Ok=-0.3", "w0=-1.5 wa=+1"):
        p = P(**MODELS[nm]); b = c.Background(p); S = c.MetricSpec("flrw"); S.cosmo = p
        for z in (3.0, 1000.0):
            te, t0 = b.t_of_a(1 / (1 + z)), b.age(); S.t_min, S.t_max = te * 0.5, t0
            y = c.state_from_velocity(S, [0.1, 0, 0], [1, 0, 0], 0.0, te)
            o = c.IntegratorConfig(); o.t_max = t0; o.max_samples = 2; o.dt_sample = t0 - te; o.r_escape = 1e9; o.hmax = 50.0; o.h0 = 1e-3; o.rtol = 1e-12; o.atol = 1e-14
            tr, _ = c.integrate(S, [y], o, [], [0.0], "cpu"); s = tr[0].states
            if len(s) < 2: rec(f"{nm}: light from z = {z:g}", 1, 0, 0, tr[0].status + " no arrival sample"); continue
            rec(f"{nm}: redshift of light emitted at z = {z:g}", float(s[0, 4] / s[-1, 4]), 1 + z, 1e-6 * (1 + z), tr[0].status)
            rec(f"  comoving radius reached vs S_k", float(s[-1, 1]), b.transverse_comoving_distance(z), 1e-3 * b.transverse_comoving_distance(z))


def class_extremes():
    """genrel vs CLASS background, and CLASS's verdict on extreme perturbation inputs."""
    def O(**k):
        o = c.PerturbationOptions(); o.cmb = o.matter = False
        for q, v in k.items(): setattr(o, q, v)
        return o
    for nm in ("open Ok=+0.3", "closed Ok=-0.3", "phantom w=-1.5", "w0=-1.5 wa=+1", "w=-0.5", "H0=1000"):
        p = P(**MODELS[nm]); p.set_radiation_from_Tcmb()
        try: r = c.Perturbations(p, O()); b = c.Background(p)
        except Exception as e: rec(f"CLASS, {nm}", "refused: " + str(e)[-150:]); continue
        w = max(abs(r.H(z) / b.H(1 / (1 + z)) - 1) for z in (0.1, 1, 10, 1000)); d = max(abs(r.angular_diameter_distance(z) / b.angular_diameter_distance(z) - 1) for z in (0.1, 1, 10, 1000))
        rec(f"{nm}: genrel vs CLASS, H", w, 0, 1e-5); rec(f"{nm}: genrel vs CLASS, D_A", d, 0, 1e-5)
    for nm, k, e in (("A_s = 1e-7 (fluctuations 50x too large)", dict(As=1e-7), {}), ("N_eff = 10", dict(Neff=10.0), {}), ("no baryons to speak of", dict(Obh2=1e-5), {}),
                     ("n_s = 3", dict(ns=3.0), {}), ("tau = 2", dict(tau_reio=2.0), {}), ("sum m_nu = 1 eV", {}, {"N_ur": "0.00641", "N_ncdm": "3", "m_ncdm": "0.333,0.333,0.333"})):
        p = P(**k); p.set_radiation_from_Tcmb()
        try: r = c.Perturbations(p, O(matter=True, kmax=5.0, extra=e)); s8 = r.sigma8(); rec(f"{nm}: sigma8", s8, note="linear theory is invalid when sigma8 >> 1; genrel gives no warning" if s8 > 2 else "")
        except Exception as ex: rec(f"{nm}", "refused: " + str(ex)[-160:])


def sachs_wolfe():
    """The 6.8% slope of the 'plateau': is it the physics or the code?  Compare with the exact projection integral."""
    from scipy.special import spherical_jn
    p = P(ns=1.0); p.set_radiation_from_Tcmb()
    o = c.PerturbationOptions(); o.matter = False; o.lmax = 200
    o.extra = {"output": "tCl", "lensing": "no", "temperature contributions": "tsw", "reio_parametrization": "reio_none", "tau_reio": "-"}
    r = c.Perturbations(p, o); cl = r.cl(False); L = np.array(cl["ell"]); D = L * (L + 1) * np.array(cl["tt"]); D /= D[0]
    # transfer function of the Sachs-Wolfe source at recombination from the same code
    o2 = c.PerturbationOptions(); o2.cmb = False; o2.matter = True; o2.kmax = 0.2; o2.transfers = True; o2.zmax = 1085.0; o2.gauge = "newtonian"; o2.extra = {"reio_parametrization": "reio_none", "tau_reio": "-"}
    r2 = c.Perturbations(p, o2); t = r2.transfer(1080.0); h = p.H0 / 100; k = np.array(t["k (h/Mpc)"]) * h; S = np.array(t["d_g"]) / 4 + np.array(t["psi"])
    b = c.Background(p); chi = b.comoving_distance(r2.z_star()); kk = np.geomspace(k[0], 0.05, 60000); Sk = np.interp(np.log(kk), np.log(k), S)
    I = np.array([np.trapezoid((Sk * spherical_jn(int(l), kk * chi))**2, np.log(kk)) * l * (l + 1) for l in L[:9]]); I /= I[0]
    rec("SW-only spectrum shape l = 2..10, CLASS vs direct projection of the source: max difference", float(abs(D[:9] - I).max()), 0, 2e-2, f"CLASS {np.round(D[:9],3)}, direct {np.round(I,3)}")
    S0 = np.full_like(kk, S[0]); I0 = np.array([np.trapezoid((S0 * spherical_jn(int(l), kk * chi))**2, np.log(kk)) * l * (l + 1) for l in L[:9]]); I0 /= I0[0]
    rec("  same integral with a constant source (textbook plateau): spread over l = 2..10", float(np.ptp(I0)), 0, 1e-2)


if __name__ == "__main__":
    import sys
    for f in (nonsense, analytic, ages, future, flrw_geodesics, class_extremes, sachs_wolfe):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: guard(f)
