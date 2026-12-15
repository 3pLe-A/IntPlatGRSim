# SPDX-License-Identifier: GPL-3.0-or-later
"""Ray tracer at its limits: extremal shadows, inclinations, far cameras, horizons, photon subrings, big frames."""
import math
import numpy as np
from genrel import _core as c
from common import rec, must_raise, guard


def spec(name="kerr", a=0.0, **k):
    s = c.MetricSpec(name, 1.0, a)
    for q, v in k.items(): setattr(s, q, v)
    return s


def shoot(S, r=1000, inc=90, fov=1.0, w=512, h=512, fp32=False, disk=False, **k):
    o = c.SceneSpec(); o.fp32 = fp32; o.disk = disk; o.sky = 0
    for q, v in k.items(): setattr(o, q, v)
    return c.raytrace(S, c.camera_at(S, r, inc, 0, fov, w, h), o)


def shadow_kerr_analytic(a, inc, n=2000000):
    """Critical curve (alpha, beta) of the Kerr shadow from spherical photon orbits (Bardeen 1973)."""
    i = math.radians(inc); rs = np.linspace(c.kerr.photon_orbit(1.0, a, True), c.kerr.photon_orbit(1.0, a, False), n)[1:-1]
    xi = (rs**2 * (3 - rs) - a * a * (rs + 1)) / (a * (rs - 1)); eta = rs**3 * (4 * a * a - rs * (rs - 3)**2) / (a * (rs - 1))**2
    al = -xi / math.sin(i); b2 = eta + a * a * math.cos(i)**2 - xi**2 / math.tan(i)**2; m = b2 >= 0
    return al[m], np.sqrt(b2[m])


def shadows():
    for a, inc in ((0.5, 90), (0.9, 45), (0.998, 90), (0.9999, 90), (0.9999999, 90), (1.0, 90), (0.9, 1)):
        r = 1e4; hw = 8.0; fov = 2 * math.degrees(math.atan(hw / r)); n = 1024
        d = shoot(spec(a=a), r, inc, fov, n, n); m = d["cls"] == 0
        al, be = shadow_kerr_analytic(a, inc); area = 2 * abs(np.trapezoid(be, al)); px = (2 * hw / n)**2
        rec(f"shadow area a = {a}, i = {inc} deg, relative to Bardeen", float(m.sum() * px / area), 1.0, 5e-3, f"failed pixels {int((d['cls']==3).sum())}, {d['seconds']:.2f}s")
        row = m.any(0); w = row.sum() * 2 * hw / n
        rec(f"  width [M]", float(w), float(al.max() - al.min()), 0.04)


def extremal_steps():
    """Near a = 1 rays linger by the horizon: do the failed pixels vanish with a larger step budget?"""
    for n in (20000, 100000, 400000):
        d = shoot(spec(a=0.9999999), 1e4, 90, 2 * math.degrees(math.atan(8e-4)), 512, 512, max_steps=n); al, be = shadow_kerr_analytic(0.9999999, 90)
        rec(f"a = 0.9999999, max_steps {n}: shadow area / Bardeen", float((d["cls"] == 0).sum() * (16 / 512)**2 / (2 * abs(np.trapezoid(be, al)))), note=f"failed pixels {int((d['cls']==3).sum())}, {d['seconds']:.1f}s")


def extremal_disk():
    for a in (0.0, 0.998, 0.9999, 1.0, -0.9):
        d = shoot(spec(a=a), 50, 75, 40, 320, 180, disk=True); m = d["cls"] == 2
        rec(f"disk image a = {a}: non-finite colours", int((~np.isfinite(d["rgb"])).sum()), 0, 0, f"disk px {int(m.sum())}, inner edge {float(d['r_hit'][m].min()) if m.any() else float('nan'):.3f} vs ISCO {c.kerr.isco(1.0, a):.3f}, failed {int((d['cls']==3).sum())}")


def camera_places():
    S = spec(a=0.9)
    for r in (2.5, 1.9, 1.5, 1.44, 1.2):
        try:
            d = shoot(S, r, 90, 120, 160, 90); f = [(d["cls"] == k).mean() for k in range(4)]
            rec(f"camera at r = {r} (horizon 1.436, ergosphere 2): horizon/sky/failed", f"{f[0]:.3f}/{f[1]:.3f}/{f[3]:.3f}")
        except Exception as e: rec(f"camera at r = {r}", f"refused: {e}")
    cam = c.camera_at(S, 1.7, 90, 0, 60, 32, 18); cam.u = [1, 0, 0, 0]
    must_raise("static observer demanded inside the ergosphere", lambda: c.raytrace(S, cam)["cls"].mean())
    cam = c.camera_at(S, 20, 90, 0, 60, 32, 18); cam.look = [0, 0, 1]; cam.up = [0, 0, 1]
    must_raise("camera looking along its own 'up' vector", lambda: c.raytrace(S, cam)["cls"].mean())
    for w, h in ((0, 10), (-5, 10), (70000, 70000)):
        cam = c.camera_at(S, 20, 90, 0, 60, w, h); must_raise(f"image size {w} x {h}", lambda: c.raytrace(S, cam)["cls"].shape)
    for f in (0.0, 180.0, 270.0, float("nan")):
        cam = c.camera_at(S, 20, 90, 0, f, 32, 18); must_raise(f"field of view {f} deg", lambda: c.raytrace(S, cam)["cls"].mean())


def fp32_range():
    """Where single precision stops being usable: shadow area from a camera ever farther away."""
    S = spec("schwarzschild"); ref = math.pi * 27
    for r in (100, 1e3, 1e4, 1e5, 1e6):
        fov = 2 * math.degrees(math.atan(8 / r)); out = []
        for f in (True, False):
            d = shoot(S, r, 90, fov, 512, 512, fp32=f); out.append(((d["cls"] == 0).sum() * (16 / 512)**2 / ref / (1 - 2 / r), int((d["cls"] == 3).sum())))
        rec(f"camera at {r:g} M: shadow area / exact, FP32", float(out[0][0]), 1.0, 1e-2, f"failed px {out[0][1]}")
        rec(f"camera at {r:g} M: shadow area / exact, FP64", float(out[1][0]), 1.0, 1e-2, f"failed px {out[1][1]}")


def subrings():
    """Successive photon subrings shrink by exp(-pi) (Schwarzschild): rays that wind n half-orbits."""
    import genrel
    S = spec("schwarzschild"); bc = math.sqrt(27)
    o = c.IntegratorConfig(); o.rtol = 1e-13; o.atol = 1e-15; o.t_max = 1e4; o.r_escape = 1e3; o.max_samples = 2; o.dt_sample = 1e9
    def sweep(x):  # azimuth swept by a photon with b = bc (1 + x)
        b = bc * (1 + x); y = c.state_from_constants(S, 1.0, b, 0.0, 0.0, 1000.0, math.pi / 2, 0.0, -1)
        oo = c.IntegratorConfig(); oo.rtol = 1e-13; oo.atol = 1e-15; oo.t_max = 1e4; oo.r_escape = 1e3; oo.max_samples = 24000; oo.dt_sample = 0.1
        s = c.integrate(S, [y], oo, [], [0.0], "cpu")[0][0].states; return abs(np.unwrap(np.arctan2(s[:, 2], s[:, 1]))[-1])
    xs = [10.0**-k for k in range(2, 12)]; A = [sweep(x) for x in xs]
    for k in range(len(xs) - 1):
        rec(f"deflection gained when (b/b_c - 1) goes {xs[k]:g} -> {xs[k+1]:g} [rad]", float(A[k + 1] - A[k]), math.log(10), 2e-2 if k else 5e-2)
    ratio = math.exp(-math.pi); rec("subring width ratio implied by the measured slope", float(math.exp(-math.pi * math.log(10) / np.mean(np.diff(A[2:8])))), ratio, 1e-3 * ratio * 5, "exp(-pi)")


def big_frames():
    S = spec(a=0.94)
    for w, h in ((3840, 2160), (7680, 4320), (15360, 8640)):
        try:
            d = shoot(S, 50, 80, 40, w, h, fp32=True, disk=True); rec(f"{w} x {h} frame: rays per second", float(w * h / d["seconds"]), note=f"{d['seconds']:.2f}s, failed px {int((d['cls']==3).sum())}")
        except Exception as e: rec(f"{w} x {h} frame", "refused: " + str(e)[:120])


if __name__ == "__main__":
    import sys
    for f in (extremal_steps, extremal_disk, shadows, camera_places, fp32_range, subrings, big_frames):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: guard(f)
