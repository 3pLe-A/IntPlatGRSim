# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic solver: disguised metrics, contradictory assumptions, extreme matter."""
import math, time
import sage.all as sg
from genrel.symbolic import SPHERICAL, Assumptions, build, certify, identify, solve
from common import rec, must_raise, guard

t, r, th, ph, x, y, z = sg.var("t r th ph x y z"); M, Q, L = sg.var("M Q Lambda")
CART = "t:(0,+oo) x:(0,+oo) y z"


def sph(a, b, off=0, R2=None):
    R2 = r**2 if R2 is None else R2
    return [[a, off, 0, 0], [off, b, 0, 0], [0, 0, R2, 0], [0, 0, 0, R2 * sg.sin(th)**2]]


def disguises():
    F = 1 - 2 * M / r
    iso = 1 + M / (2 * r)
    C = {"Schwarzschild, Painleve-Gullstrand": (sph(-F, sg.SR(1), sg.sqrt(2 * M / r)), "Schwarzschild"),
         "Schwarzschild, ingoing Eddington-Finkelstein": (sph(-F, sg.SR(0), sg.SR(1)), "Schwarzschild"),
         "Schwarzschild, Kerr-Schild time": (sph(-F, 1 + 2 * M / r, 2 * M / r), "Schwarzschild"),
         "Schwarzschild, isotropic radius": (sph(-((1 - M / (2 * r)) / iso)**2, iso**4, 0, r**2 * iso**4), "Schwarzschild"),
         "Schwarzschild, r = 3 R": (sph(-(1 - 2 * M / (3 * r)), 9 / (1 - 2 * M / (3 * r)), 0, 9 * r**2), "Schwarzschild"),
         "Reissner-Nordstrom, ingoing null": (sph(-(1 - 2 * M / r + Q**2 / r**2), sg.SR(0), sg.SR(1)), "Reissner-Nordstrom"),
         "de Sitter, flat slicing, spherical": (sph(sg.SR(-1), sg.exp(2 * t / 5), 0, r**2 * sg.exp(2 * t / 5)), "de Sitter"),
         "flat space, Milne slicing": (sph(sg.SR(-1), t**2 / (1 + r**2), 0, t**2 * r**2), "Minkowski"),
         "anti-de Sitter": (sph(-(1 + r**2 / 4), 1 / (1 + r**2 / 4)), "de Sitter")}
    for nm, (g, want) in C.items():
        t0 = time.time()
        try: got = identify(g, "spherical", SPHERICAL if "r >" not in nm else SPHERICAL)
        except Exception as e: rec(nm, 1, 0, 0, f"crashed: {type(e).__name__} {str(e)[:90]}"); continue
        rec(nm, 0 if got and want in got[0][0] and not (want == "Schwarzschild" and "Sitter" in got[0][0]) else 1, 0, 0, f"identified as {got[:1]} in {time.time()-t0:.1f}s")
    rind = [[-x**2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    try: got = identify(rind, "any", CART); rec("flat space, Rindler", 0 if got and got[0][0] == "Minkowski" else 1, 0, 0, str(got))
    except Exception as e: rec("flat space, Rindler", 1, 0, 0, f"{type(e).__name__} {str(e)[:90]}")


def impossible():
    """No solution exists: the solver must say so."""
    for nm, k in {"empty closed universe without Lambda (a'^2 = -1)": dict(symmetry="flrw", matter="vacuum", k=1),
                  "Maxwell field in an isotropic universe": dict(symmetry="flrw", matter="maxwell"),
                  "static dust ball": dict(symmetry="static_spherical", matter="dust")}.items():
        try:
            s = solve(build(Assumptions(**k))); rec(nm, 1 if s.certified or s.method not in ("equations only", "no solution") else 0, 0, 0, f"method '{s.method}', certified {s.certified}; {s.notes[-1:] }")
        except (ValueError, NotImplementedError) as e: rec(nm, 0, 0, 0, "refused: " + str(e)[:100])
        except Exception as e: rec(nm, 1, 0, 0, f"crashed: {type(e).__name__} {str(e)[:100]}")


def extreme_matter():
    for nm, w in {"stiff fluid w = 1": 1, "phantom w = -4/3": sg.QQ(-4) / 3, "cosmic strings w = -1/3": sg.QQ(-1) / 3, "vacuum energy w = -1": -1, "super-stiff w = 5": 5}.items():
        try:
            s = solve(build(Assumptions("flrw", "perfect_fluid", w=w))); a = [v for k, v in s.substitutions.items() if str(k).startswith("a")]
            rec(nm, 0 if s.certified else 1, 0, 0, f"{s.method}: a = {a}" + ("; expanding branch is A (t_rip - t)^n" if w < -1 else ""))
        except Exception as e: rec(nm, 1, 0, 0, f"crashed: {type(e).__name__} {str(e)[:100]}")


def given_metrics():
    """Kerr and Kerr-Newman supplied by the user: is the Einstein tensor right?"""
    a = sg.var("a"); Man = sg.Manifold(4, "K", structure="Lorentzian"); X = Man.chart(r"t r:(0,+oo) th:(0,pi) ph:(0,2*pi)"); g = Man.metric("g"); T, R, H, P = X[:]
    for nm, q2 in (("Kerr", 0), ("Kerr-Newman", Q**2)):
        t0 = time.time(); S = R**2 + a**2 * sg.cos(H)**2; w = 2 * M * R - q2; D = R**2 - w + a**2
        g[0, 0] = -(1 - w / S); g[0, 3] = -a * w * sg.sin(H)**2 / S; g[1, 1] = S / D; g[2, 2] = S; g[3, 3] = (R**2 + a**2 + a**2 * w * sg.sin(H)**2 / S) * sg.sin(H)**2
        Ric = g.ricci(); tr = g.ricci_scalar().expr().simplify_full()
        zero = all(Ric[i, j].expr().simplify_full().is_zero() for i in range(4) for j in range(i, 4))
        rec(f"{nm}: Ricci scalar vanishes", 0 if tr.is_zero() else 1, 0, 0, f"Ricci tensor zero: {zero} (expected {q2 == 0}), {time.time()-t0:.1f}s")


def buchdahl():
    for R in (3.0, 2.3, 2.26, 2.2501, 2.25, 2.2):
        rho = 1 / (4 * math.pi * R**3 / 3)
        try:
            s = solve(build(Assumptions("static_spherical", "perfect_fluid", density="constant", parameters={"R": R, "rho0": rho})))
            if s.method == "no solution": rec(f"star R = {R} M", 0 if R <= 2.25 else 1, 0, 0, s.notes[-1][:110]); continue
            pc = float(s.numeric["p"][0]); b = math.sqrt(1 - 2 / R); ex = rho * (1 - b) / (3 * b - 1) if 3 * b > 1 else float("nan")
            if R > 2.25: rec(f"star R = {R} M: central pressure / exact", pc / ex, 1.0, 1e-3, f"p_c/rho = {ex/rho:.4g}, certified {s.certified}")
            else: rec(f"star R = {R} M, beyond Buchdahl", 1, 0, 0, f"ACCEPTED: {s.method}, certified {s.certified}, p_c = {pc}")
        except (ValueError, RuntimeError) as e: rec(f"star R = {R} M", 0 if R <= 2.25 else 1, 0, 0, "refused: " + str(e)[:100])
        except Exception as e: rec(f"star R = {R} M", 1, 0, 0, f"crashed: {type(e).__name__}: {str(e)[:100]}")


if __name__ == "__main__":
    import sys
    for f in (disguises, impossible, extreme_matter, buchdahl, given_metrics):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: guard(f)
