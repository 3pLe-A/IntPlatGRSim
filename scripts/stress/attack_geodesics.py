# SPDX-License-Identifier: GPL-3.0-or-later
"""Extreme geodesics: near-extremal and over-spun holes, long runs, instabilities, limits of every metric."""
import math
import numpy as np
import genrel as g
from genrel import _core as c
from common import rec, must_raise, guard

pi = math.pi


def spec(name="kerr", M=1.0, a=0.0, **k):
    s = c.MetricSpec(name, M, a)
    for q, v in k.items(): setattr(s, q, v)
    return s


def cfg(t=1e4, n=200, rtol=1e-10, atol=1e-12, **k):
    o = c.IntegratorConfig(); o.t_max = t; o.rtol = rtol; o.atol = atol; o.max_samples = n; o.dt_sample = t / max(1, n - 1); o.r_escape = 1e5
    for q, v in k.items(): setattr(o, q, v)
    return o


def run(s, y, o, dev="cpu", mu2=None):
    tr, sec = c.integrate(s, [list(map(float, v)) for v in y], o, [], mu2 or [1.0] * len(y), dev)
    return tr, sec


def EL(a, r, pro=True):
    s = 1 if pro else -1; v = r ** -0.5
    d = math.sqrt(1 - 3 * v * v + 2 * s * a * v**3)
    return (1 - 2 * v * v + s * a * v**3) / d, s * math.sqrt(r) * (1 - 2 * s * a * v**3 + a * a * v**4) / d


def overspin():
    for a in (1.0000001, 1.1, 5.0):
        must_raise(f"Kerr a = {a}: naked singularity refused by integrate", lambda: run(spec(a=a), [[0, 10, 0, 0, -1, -0.5, 0.2, 0]], cfg(100))[0][0].status)
        must_raise(f"Kerr a = {a}: refused by state_from_constants", lambda: c.state_from_constants(spec(a=a), 0.95, 3.0, 0.0, 1.0, 10.0, pi / 2))
    cam = c.camera_at(spec(a=1.1), 30, 80, 0, 25, 64, 36)
    must_raise("Kerr a = 1.1: refused by raytrace", lambda: c.raytrace(spec(a=1.1), cam)["cls"].mean())
    must_raise("M = 0 hole", lambda: run(spec("schwarzschild", 0.0), [[0, 10, 0, 0, -1, 0, 0.2, 0]], cfg(100))[0][0].status)
    must_raise("M = -1 hole", lambda: run(spec("schwarzschild", -1.0), [[0, 10, 0, 0, -1, 0, 0.2, 0]], cfg(100))[0][0].status)


def extremal():
    for a in (0.99, 0.9999, 0.9999999, 1.0):
        r = c.kerr.isco(1.0, a); rec(f"ISCO formula vs numeric, a = {a}", c.kerr.isco_numeric(1.0, a), r, 1e-3 * r)
        rr = r * 1.05
        E, L = EL(a, rr)
        y = c.state_from_constants(spec(a=a), E, L, 0.0, 1.0, rr, pi / 2)
        tr, _ = run(spec(a=a), [y], cfg(1e4, 400))
        s = tr[0].states; rad = np.sqrt(np.maximum(0, s[:, 1]**2 + s[:, 2]**2 - a * a))
        rec(f"circular orbit at 1.05 ISCO (r = {rr:.5f}), a = {a}: radius drift over 1e4 M", float(abs(rad / rr - 1).max()), 0, 1e-5, tr[0].status)
        Om = 1 / (rr**1.5 + a)  # many orbits per sample: compare the phase modulo 2 pi
        w = np.arctan2(s[:, 2], s[:, 1]) - np.arctan2(s[0, 2], s[0, 1]) - Om * (s[:, 0] - s[0, 0])
        rec(f"  orbital phase error [rad], a = {a}", float(abs(np.angle(np.exp(1j * w))).max()), 0, 1e-2)


def long_term():
    """Inclined eccentric Kerr orbit for 1e6 M, several tolerances; reference = tightest run."""
    a, p, e, inc = 0.9, 8.0, 0.5, 0.9
    E, L, Q = c.kerr.constants_from_pei(1.0, a, p, e, inc)
    S = spec(a=a); y = c.state_from_constants(S, E, L, Q, 1.0, p / (1 - e) * 0.999, pi / 2, 0.0, -1, 1)
    T = 1e6; res = {}
    tols = [1e-6, 1e-8, 1e-10, 1e-12, 1e-13]
    for rt in tols:
        tr, sec = run(S, [y], cfg(T, 1001, rt, rt * 1e-2))
        s = tr[0].states; I = np.array([c.invariants(S, list(v)) for v in s]); res[rt] = s
        d = abs(I - I[0]).max(0)
        n = len(s); half = abs(I[n // 2] - I[0]); full = abs(I[-1] - I[0])
        rec(f"1e6 M Kerr orbit rtol {rt:g}: |dH|, |dE|, |dLz|, |dQ|", f"{d[0]:.1e} {d[1]:.1e} {d[2]:.1e} {d[3]:.1e}", note=f"{tr[0].steps} steps {sec:.1f}s, {tr[0].status}, n={n}, dH growth half->full x{full[0]/max(half[0],1e-300):.1f}")
    for rt in tols[:-1]:
        m = min(len(res[rt]), len(res[1e-13])); dd = np.linalg.norm(res[rt][:m, 1:4] - res[1e-13][:m, 1:4], axis=1)
        rec(f"  position error vs rtol 1e-13 after 1e6 M, rtol {rt:g} [M]", float(dd[-1]), note=f"max {dd.max():.2e}; first > 1 M at t = {res[rt][:m,0][dd > 1][0] if (dd > 1).any() else 'never'}")
    rec("long run at default rtol 1e-10 keeps |dH| < 1e-6", float(abs(np.array([c.invariants(S, list(v))[0] for v in res[1e-10]]) + 0.5).max()), 0, 1e-6)


def lyapunov():
    """Growth rate of a displaced circular photon orbit vs the analytic Lyapunov exponent."""
    for a, pro in ((0.0, True), (0.5, True), (0.5, False), (0.9, True), (0.99, True)):
        r0 = c.kerr.photon_orbit(1.0, a, pro)
        sd = math.sqrt(max(0, r0 * r0 - 2 * r0 + a * a)) * (1 if pro else -1)
        b = (r0 * r0 + a * a + a * sd) / (a + sd)
        D = r0**2 - 2 * r0 + a * a; P = r0**2 + a * a - a * b; K = (b - a)**2
        R2 = 8 * r0**2 + 4 * P - 2 * K  # d2R/dr2 at E = 1, L = b, Q = 0, mu = 0
        tdot = (r0**2 + a * a) * P / D + a * (b - a)
        lam = math.sqrt(R2 / 2) / tdot
        S = spec(a=a)
        eps = 1e-9
        y = c.state_from_constants(S, 1.0, b, 0.0, 0.0, r0 * (1 + eps), pi / 2)
        tr, _ = run(S, [y], cfg(400, 4001, 1e-13, 1e-15), mu2=[0.0])
        s = tr[0].states; rad = np.sqrt(np.maximum(0, s[:, 1]**2 + s[:, 2]**2 - a * a)); d = abs(rad - r0) / r0
        m = (d > 1e-6) & (d < 1e-3); m &= np.arange(len(d)) < (np.argmax(d > 1e-3) or len(d))
        k = np.polyfit(s[m, 0], np.log(d[m]), 1)[0] if m.sum() > 5 else float("nan")
        rec(f"photon-orbit Lyapunov exponent, a = {a} {'pro' if pro else 'retro'}grade, relative", float(k / lam), 1.0, 5e-3, f"lambda = {lam:.6f}")


def ultra_relativistic():
    """Deflection of a massive particle with gamma -> inf must approach the photon's."""
    S = spec("schwarzschild"); b = 6.0; x0 = 1e6; out = {}
    def defl(gam):
        v = 1.0 if gam is None else math.sqrt(1 - 1 / gam**2)
        # flat asymptotics corrected by exact constants: E = gamma, L = b p
        E = 1.0 if gam is None else gam; mu = 0.0 if gam is None else 1.0
        y = c.state_from_constants(S, E, b * E * v, 0.0, mu, x0, pi / 2, 0.0, -1)
        o = cfg(3e6, 2, 1e-12, 1e-14, r_escape=x0, hmax=1e9 if gam is None else 1e9); o.h0 = 1e-3 / E
        tr, _ = run(S, [y], o, mu2=[mu]); s = tr[0].states[-1]
        # asymptotic angle: add the remaining flat-space sweep asin(b/r) at the (arbitrary) last radius
        rr = math.hypot(s[1], s[2])
        return (math.atan2(s[2], s[1]) + math.asin(b / rr)) % (2 * pi), tr[0].status, tr[0].steps
    ph = defl(None)
    rec("photon deflection run ends by escaping", ph[1], note=f"{ph[2]} steps")
    for gam in (10, 1e3, 1e6, 1e9):
        d = defl(gam)
        ex = 0.6 / gam**2  # O(1/gamma^2) correction, order-one coefficient
        rec(f"gamma = {gam:g}: |angle - photon angle|", float(abs(d[0] - ph[0])), 0, max(10 * ex, 1e-7), f"{d[1]}, {d[2]} steps")


def scale_invariance():
    """The same physics with lengths in other units: M = 1 and M = 1e6 must give the same orbit."""
    ref = None
    for M in (1e-6, 1.0, 1e3, 1e6):
        a = 0.7 * M; r = 10 * M
        S = spec(a=a, M=M); E, L = EL(0.7, 10.0)
        y = c.state_from_constants(S, E, L * M, 0.0, 1.0, r, pi / 2)
        tr, sec = run(S, [y], cfg(2000 * M, 50, max_steps=2_000_000, r_escape=1e3 * M))
        s = tr[0].states; f = s[-1, 1:4] / M
        if M == 1.0: ref = f
        rec(f"M = {M:g}: status / steps / final t/M", f"{tr[0].status} / {tr[0].steps} / {s[-1,0]/M:.1f}", note=f"{sec:.2f}s")
        rec(f"M = {M:g}: radius error after 2000 M (units of M)", float(abs(math.sqrt(max(0, f[0]**2 + f[1]**2 - 0.49)) - 10)), 0, 1e-6)


def axis_ring_horizon():
    S = spec(a=0.9)
    y = c.state_from_constants(S, 0.95, 0.0, 9.0, 1.0, 10.0, 1.2)  # L = 0: passes over the pole
    tr, _ = run(S, [y], cfg(5000, 500)); I = np.array([c.invariants(S, list(v)) for v in tr[0].states])
    rec("polar orbit through the spin axis: max |dH|", float(abs(I[:, 0] + 0.5).max()), 0, 1e-8, tr[0].status)
    rec("  max |dQ|", float(abs(I[:, 3] - I[0, 3]).max()), 0, 1e-5)
    must_raise("state exactly on the axis with L != 0", lambda: c.state_from_constants(S, 0.95, 1.0, 4.0, 1.0, 10.0, 0.0))
    ya = c.state_from_constants(S, 0.95, 0.0, 9.0, 1.0, 10.0, 1e-12)
    rec("state 1e-12 from the axis: H", float(c.invariants(S, ya)[0]), -0.5, 1e-6)
    # through the horizon to the ring singularity (horizon stop disabled)
    y = c.state_from_constants(S, 1.0, 0.0, 0.0, 1.0, 5.0, pi / 2, 0.0, -1)
    o = cfg(200, 200, horizon_factor=0.0, max_steps=200000); tr, sec = run(S, [y], o); s = tr[0].states[-1]
    rec("infall in the equatorial plane with horizon stop off", tr[0].status, note=f"ends at cylindrical R = {math.hypot(s[1], s[2]):.4f} (ring at 0.9), {tr[0].steps} steps, {sec:.2f}s, H = {c.invariants(S, list(s))[0]:.3g}")
    y = c.state_from_constants(S, 1.0, 0.0, 0.0, 1.0, 5.0, 0.3, 0.0, -1)
    tr, sec = run(S, [y], o); s = tr[0].states[-1]
    rec("infall off the plane, through the ring's disk (r -> 0)", tr[0].status, note=f"last (x,y,z) = {np.round(s[1:4],4)}, {tr[0].steps} steps, H = {c.invariants(S, list(s))[0]:.3g}")
    P = spec("schwarzschild"); y = c.state_from_constants(P, 1.0, 0.0, 0.0, 1.0, 1.5, pi / 2, 0.0, -1)
    tr, _ = run(P, [y], cfg(50)); rec("start inside the horizon", tr[0].status, note=f"{tr[0].steps} steps")


def horizon_throat():
    """Equatorial orbits deep in the near-extremal throat."""
    a = 1 - 1e-7; rh = 1 + math.sqrt(1 - a * a); r = c.kerr.isco(1.0, a) * 1.001
    E, L = EL(a, r); S = spec(a=a)
    y = c.state_from_constants(S, E, L, 0.0, 1.0, r, pi / 2)
    tr, _ = run(S, [y], cfg(1e4, 400)); s = tr[0].states
    rec(f"throat orbit a = 1 - 1e-7, r = {r:.5f}, r_h = {rh:.5f}: status", tr[0].status)
    rec("  H after 1e4 M", float(c.invariants(S, list(s[-1]))[0]), -0.5, 1e-7)
    rec("  K-S radius drift", float(abs(np.sqrt(np.maximum(0, s[:, 1]**2 + s[:, 2]**2 - a * a)) - r).max()), 0, 1e-4)


def separatrix():
    """Whirls near the separatrix grow as -ln(p - p_s)."""
    a, e = 0.0, 0.5; ps = c.kerr.separatrix(1.0, a, e, 0.0)
    rec("Schwarzschild separatrix p_s = 6 + 2e", ps, 6 + 2 * e, 1e-9)
    S = spec("schwarzschild"); N = []
    for d in (1e-2, 1e-4, 1e-5, 3e-6, 1e-6, 1e-8):  # the barrier margin scales as d^2, so 1e-6 needs 1e-12 accuracy
        E2 = ((ps + d - 2)**2 - 4 * e * e) / ((ps + d) * (ps + d - 3 - e * e)); L = (ps + d) / math.sqrt(ps + d - 3 - e * e)
        y = c.state_from_constants(S, math.sqrt(E2), L, 0.0, 1.0, (ps + d) / (1 - e) * (1 - 1e-12), pi / 2, 0.0, -1)
        tr, _ = run(S, [y], cfg(3000, 30001, 1e-13, 1e-15)); s = tr[0].states
        r = np.hypot(s[:, 1], s[:, 2]); ph = np.unwrap(np.arctan2(s[:, 2], s[:, 1]))
        k = int(np.argmax((r[2:-2] > r[1:-3]) & (r[2:-2] > r[3:-1]) & (np.arange(len(r) - 4) > 50))) + 2  # next apoapsis
        # exact: dphi = 2 int_0^pi dchi / sqrt(1 - 2(3 + e cos chi)/p)
        from scipy.integrate import quad
        ex = 2 * quad(lambda x: 1 / math.sqrt((ps + d - 6 - 2 * e) / (ps + d) + 2 * e * (1 - math.cos(x)) / (ps + d)), 0, pi, limit=500, points=[1e-4, 1e-3, 1e-2, .1])[0]
        rec(f"radial period azimuth at p_s + {d:g} [orbits]", float((ph[k] - ph[0]) / 2 / pi), ex / 2 / pi, 2e-2, tr[0].status)


def sds_star_kasner():
    for x in (0.5, 0.99, 0.9999, 1.0, 1.1):
        S = spec("schwarzschild_de_sitter", Lambda=x / 9)
        f = lambda: run(S, [c.state_from_velocity(S, [(3 / S.Lambda) ** (1 / 3), 0, 0], [0, 0.0, 0.0], 1.0)], cfg(50, 50))[0][0].status
        if x >= 1: must_raise(f"SdS with 9 Lambda M^2 = {x} (no static region)", f)
        else:
            try: rec(f"SdS 9 Lambda M^2 = {x}: particle at rest at the static radius", f())
            except Exception as e: rec(f"SdS 9 Lambda M^2 = {x}", 1, 0, 0, str(e)[:100])
    S = spec("schwarzschild_de_sitter", Lambda=-0.1)
    y = c.state_from_velocity(S, [10, 0, 0], [0, 0.0, 0.0], 1.0); tr, _ = run(S, [y], cfg(50, 200))
    rec("Schwarzschild-anti-de Sitter (Lambda < 0): particle from rest falls in", tr[0].status, note=f"H = {c.invariants(S, list(tr[0].states[-1]))[0]:.6f}")
    for R in (9 / 4 * 1.001, 2.25, 2.2, 1.9, -1.0, 0.0):
        S = spec("constant_density_star", R=R)
        f = lambda: run(S, [c.state_from_velocity(S, [8, 0, 0], [0, 0.0, 0.0], 1.0)], cfg(500, 500))[0][0]
        if R <= 2.25: must_raise(f"star with R = {R} M (<= 9M/4, Buchdahl)", lambda: f().status)
        else:
            t = f(); I = np.array([c.invariants(S, list(v)) for v in t.states])
            rec(f"star at R = {R:.5f} M: radial plunge through the centre, max |dH|", float(abs(I[:, 0] + .5).max()), 0, 1e-6, t.status + f", {t.steps} steps")
    S = spec("constant_density_star", R=4.0)
    y = c.state_from_velocity(S, [8, 0, 0], [0, 0.01, 0.0], 1.0); tr, _ = run(S, [y], cfg(1e5, 2000)); I = np.array([c.invariants(S, list(v)) for v in tr[0].states])
    rec("1e5 M of orbits crossing a star's surface: max |dH|", float(abs(I[:, 0] + .5).max()), 0, 1e-6, f"{tr[0].status}, {tr[0].steps} steps")
    S = spec("kasner"); S.kasner = [0.5, 0.5, 0.5]
    must_raise("Kasner exponents that violate the vacuum conditions", lambda: run(S, [c.state_from_velocity(S, [0, 0, 0], [.1, .1, 0], 1.0, 1.0)], cfg(50))[0][0].status)


def bad_input():
    S = spec(); nan, inf = float("nan"), float("inf"); ok = [0, 10, 0, 0, -1, 0, 0.2, 0]
    must_raise("NaN in the initial state", lambda: run(S, [[0, nan, 0, 0, -1, 0, 0, 0]], cfg(10))[0][0].status)
    must_raise("Inf in the initial state", lambda: run(S, [[0, inf, 0, 0, -1, 0, 0, 0]], cfg(10))[0][0].status)
    st = run(S, [[0, 0, 0, 0, -1, 0, 0, 0]], cfg(10))[0][0].status; rec("state at r = 0 ends with status 'failed'", 0 if st == "failed" else 1, 0, 0, st)
    must_raise("state with 7 components", lambda: run(S, [[0] * 7], cfg(10)))
    must_raise("invariants() with 3 numbers", lambda: c.invariants(S, [1.0, 2.0, 3.0]))
    must_raise("unknown device name", lambda: run(S, [ok], cfg(10), dev="tpu"))
    must_raise("unknown metric", lambda: run(spec("wormhole"), [ok], cfg(10)))
    must_raise("rtol = 0 and atol = 0", lambda: run(S, [ok], cfg(10, 10, 0.0, 0.0))[0][0].status)
    must_raise("negative rtol", lambda: run(S, [ok], cfg(10, 10, -1e-6))[0][0].status)
    must_raise("NaN t_max", lambda: run(S, [ok], cfg(10, 10, t_max=nan, max_steps=10000))[0][0].status)
    must_raise("dt_sample = 0", lambda: run(S, [ok], cfg(10, 10, dt_sample=0.0))[0][0].states[:3, 0])
    must_raise("negative max_samples", lambda: run(S, [ok], cfg(10, 10, max_samples=-5))[0][0].status)
    must_raise("superluminal velocity", lambda: c.state_from_velocity(spec("schwarzschild"), [10, 0, 0], [2, 0, 0], 1.0))
    must_raise("E^2 below the potential", lambda: c.state_from_constants(S, 0.1, 10.0, 0.0, 1.0, 20.0, pi / 2))
    tr, _ = run(S, [], cfg(10)); rec("empty batch returns an empty list", len(tr), 0, 0)
    must_raise("read a missing file", lambda: c.read_trajectories("/nonexistent.h5"))
    open("/tmp/junk.h5", "wb").write(b"not hdf5" * 100)
    must_raise("read a junk file", lambda: c.read_trajectories("/tmp/junk.h5"))
    must_raise("write to an unwritable path", lambda: c.write_trajectories("/proc/x.h5", S, []))


def bad_memory():
    must_raise("invariants() with no numbers (segfaults if unchecked)", lambda: c.invariants(spec(), []))


def very_long():
    """1e7 M: growth law of the errors, and whether orbits stay what they are."""
    for nm, a, p, e, inc in (("bound e = 0.5, a = 0.9, inclined", 0.9, 8.0, 0.5, 0.9), ("near-extremal a = 0.998, e = 0.1", 0.998, 4.0, 0.1, 0.3), ("wide e = 0.9", 0.5, 40.0, 0.9, 0.5)):
        S = spec(a=a); E, L, Q = c.kerr.constants_from_pei(1.0, a, p, e, inc)
        y = c.state_from_constants(S, E, L, Q, 1.0, p / (1 - e) * 0.999, pi / 2, 0.0, -1, 1)
        for rt in (1e-10, 1e-12):
            tr, sec = run(S, [y], cfg(1e7, 1001, rt, rt * 1e-2, max_steps=2_000_000_000)); s = tr[0].states
            I = np.array([c.invariants(S, list(v)) for v in s]); d = np.abs(I - I[0]); n = len(s)
            pw = math.log10(max(d[n - 1, 0], 1e-18) / max(d[n // 10, 0], 1e-18)) if n > 10 else float("nan")
            rec(f"1e7 M, {nm}, rtol {rt:g}", tr[0].status, note=f"{tr[0].steps} steps {sec:.0f}s; |dH| {d[-1,0]:.1e} |dE| {d[-1,1]:.1e} |dLz| {d[-1,2]:.1e} |dQ| {d[-1,3]:.1e}; |dH| grows as t^{pw:.2f}")


def star_convergence():
    """Is the energy error of surface-crossing orbits ordinary Runge-Kutta drift (shrinks with the tolerance)?"""
    for nm, S, x, v in (("star, crosses the surface", spec("constant_density_star", R=4.0), 8, 0.01), ("star, stays outside", spec("constant_density_star", R=4.0), 12, 0.28),
                        ("throat a = 1-1e-7", spec(a=1 - 1e-7), None, None)):
        for rt in (1e-8, 1e-10, 1e-12, 1e-13):
            if x: y = c.state_from_velocity(S, [x, 0, 0], [0, v, 0], 1.0); T = 1e5
            else:
                a = S.a; r = c.kerr.isco(1.0, a) * 1.001; E, L = EL(a, r); y = c.state_from_constants(S, E, L, 0.0, 1.0, r, pi / 2); T = 1e4
            tr, _ = run(S, [y], cfg(T, 500, rt, rt * 1e-2)); I = np.array([c.invariants(S, list(q)) for q in tr[0].states])
            rec(f"{nm}: max |dH| over {T:g} M at rtol {rt:g}", float(abs(I[:, 0] + .5).max()), note=f"{tr[0].steps} steps, {tr[0].status}")


def flrw_unset():
    must_raise("flrw without a time range (segfaults if unchecked)", lambda: run(spec("flrw"), [[1.0, 0, 0, 0, -1, 0, 0, 0]], cfg(10))[0][0].status)


def determinism():
    rng = np.random.default_rng(1); S = spec(a=0.9); Y = []
    while len(Y) < 2000:
        try: Y.append(c.state_from_constants(S, 0.97, float(rng.uniform(2.5, 4)), float(rng.uniform(0, 5)), 1.0, float(rng.uniform(8, 20)), pi / 2))
        except ValueError: pass
    o = cfg(2000, 20)
    A, _ = run(S, Y, o, "gpu"); B, _ = run(S, Y, o, "gpu"); C, _ = run(S, Y, o, "cpu")
    eq = all(np.array_equal(p.states, q.states) for p, q in zip(A, B)); rec("2000 orbits twice on the GPU: bit-identical", 0 if eq else 1, 0, 0)
    same = sum(p.status == q.status for p, q in zip(A, C)); rec("same final status on CPU and GPU", same, len(Y), 0)
    d = [np.linalg.norm(p.states[-1, 1:4] - q.states[-1, 1:4]) for p, q in zip(A, C) if p.status == q.status == "time_limit"]
    rec("CPU vs GPU position after 2000 M: median, 99.9%, max [M]", f"{np.median(d):.1e}, {np.quantile(d,.999):.1e}, {max(d):.1e}", note=f"{len(d)} bound orbits")


if __name__ == "__main__":
    import sys
    allf = [bad_memory, flrw_unset, star_convergence, bad_input, overspin, extremal, horizon_throat, axis_ring_horizon, sds_star_kasner, lyapunov, separatrix, ultra_relativistic, scale_invariance, determinism, long_term, very_long]
    for f in allf:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: guard(f)
