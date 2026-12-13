# SPDX-License-Identifier: GPL-3.0-or-later
"""Curvature invariants and matching against a catalogue of known solutions.

A metric is recognised by its scalar invariants evaluated as functions of an
invariantly defined coordinate (the areal radius for spherical symmetry, proper
time for homogeneous cosmologies), so a known solution written in new
coordinates is not reported as new."""
from __future__ import annotations

import sage.all as sg


def invariants(g_components, coord_spec, simplify=True):
    """Ricci scalar R, Ric_ab Ric^ab, Kretschmann K = R_abcd R^abcd and the Weyl
    square C^2 = K - 2 Ric^2 + R^2/3 for a 4x4 metric component matrix."""
    sg.forget()
    M = sg.Manifold(4, "Mi", structure="Lorentzian")
    X = M.chart(coord_spec)
    g = M.metric("gi")
    for a in range(4):
        for b in range(4):
            if not sg.SR(g_components[a][b]).is_zero() and a <= b:
                g[a, b] = g_components[a][b]
    Riem = g.riemann()
    K = (Riem.down(g)["_abcd"] * Riem.up(g)["^abcd"]).expr()
    Ric = g.ricci()
    Ric2 = (Ric["_ab"] * Ric.up(g)["^ab"]).expr()
    R = g.ricci_scalar().expr()
    out = {"R": R, "Ric2": Ric2, "K": K}
    out["Weyl2"] = K - 2 * Ric2 + R**2 / 3
    if simplify:
        out = {k: v.simplify_full() for k, v in out.items()}
    return out


SPHERICAL = r"t r:(0,+oo) th:(0,pi):\theta ph:(0,2*pi):\phi"


def _static_spherical(A, B=None):
    """-A dt^2 + B dr^2 + r^2 dOmega^2 with B = 1/A by default."""
    t, r, th, ph = sg.var("t r th ph")
    B = 1 / A if B is None else B
    return [[-A, 0, 0, 0], [0, B, 0, 0], [0, 0, r**2, 0], [0, 0, 0, (r * sg.sin(th)) ** 2]]


# Which of (R, Ric_ab Ric^ab, Weyl^2) vanish identically for generic parameters.
# Used to discard catalogue entries before any expensive comparison.
ZERO_PATTERN = {
    "Minkowski": (True, True, True),
    "Schwarzschild": (True, True, False),
    "Reissner-Nordstrom": (True, False, False),
    "de Sitter": (False, False, True),
    "Schwarzschild-de Sitter": (False, False, False),
    "Reissner-Nordstrom-de Sitter": (False, False, False),
    "Schwarzschild interior (constant density)": (False, False, True),
    "FLRW dust (Einstein-de Sitter)": (False, False, True),
    "FLRW radiation": (True, False, True),
    "de Sitter (flat slicing)": (False, False, True),
    "Kasner": (True, True, False),
}
_CACHE = {}


def catalogue():
    """Known solutions: name -> (family, metric components, coordinate spec, free parameters)."""
    t, r, th, ph = sg.var("t r th ph")
    M, Q, Lam, R0, rho0 = sg.var("M_c Q_c Lambda_c R_c rho_c")
    a0 = sg.var("a_c")
    entries = {
        "Minkowski": ("spherical", _static_spherical(sg.SR(1)), SPHERICAL, []),
        "Schwarzschild": ("spherical", _static_spherical(1 - 2 * M / r), SPHERICAL, [M]),
        "Reissner-Nordstrom": ("spherical", _static_spherical(1 - 2 * M / r + Q**2 / r**2), SPHERICAL, [M, Q]),
        "de Sitter": ("spherical", _static_spherical(1 - Lam * r**2 / 3), SPHERICAL, [Lam]),
        "Schwarzschild-de Sitter": ("spherical", _static_spherical(1 - 2 * M / r - Lam * r**2 / 3), SPHERICAL, [M, Lam]),
        "Reissner-Nordstrom-de Sitter": ("spherical", _static_spherical(1 - 2 * M / r + Q**2 / r**2 - Lam * r**2 / 3),
                                          SPHERICAL, [M, Q, Lam]),
        "Schwarzschild interior (constant density)": (
            "spherical",
            _static_spherical((sg.SR(3) / 2 * sg.sqrt(1 - 8 * sg.pi * rho0 * R0**2 / 3)
                               - sg.SR(1) / 2 * sg.sqrt(1 - 8 * sg.pi * rho0 * r**2 / 3)) ** 2,
                              1 / (1 - 8 * sg.pi * rho0 * r**2 / 3)),
            SPHERICAL, [rho0, R0]),
    }
    # Homogeneous cosmologies, in proper time t.
    x, y, z = sg.var("x y z")
    CART = "t:(0,+oo) x y z"
    flat = lambda a: [[-1, 0, 0, 0], [0, a**2, 0, 0], [0, 0, a**2, 0], [0, 0, 0, a**2]]
    entries["FLRW dust (Einstein-de Sitter)"] = ("homogeneous", flat(a0 * t ** (sg.SR(2) / 3)), CART, [a0])
    entries["FLRW radiation"] = ("homogeneous", flat(a0 * t ** (sg.SR(1) / 2)), CART, [a0])
    entries["de Sitter (flat slicing)"] = ("homogeneous", flat(sg.exp(sg.sqrt(Lam / 3) * t)), CART, [Lam])
    p1, p2 = sg.var("p1_c p2_c")
    p3 = 1 - p1 - p2
    entries["Kasner"] = ("homogeneous", [[-1, 0, 0, 0], [0, t ** (2 * p1), 0, 0], [0, 0, t ** (2 * p2), 0],
                                         [0, 0, 0, t ** (2 * p3)]], CART, [p1, p2])
    return entries


def identify(g_components, family, coord_spec, samples=(2.7, 3.9, 5.3, 7.1), verbose=False, timeout=30):
    """Returns a list of (name, parameter values) whose invariants match.

    family: "spherical" (coordinate r must be the areal radius) or
            "homogeneous" (coordinate t must be proper time)."""
    inv = invariants(g_components, coord_spec)
    pattern = tuple(inv[k].is_zero() for k in ("R", "Ric2", "Weyl2"))
    var = sg.var("r") if family == "spherical" else sg.var("t")
    matches = []
    for name, (fam, comps, spec, params) in catalogue().items():
        if fam != family:
            continue
        zp = ZERO_PATTERN[name]
        # A special case of a catalogue entry may have extra zeros (e.g. Q = 0), never fewer.
        if any(cz and not z for cz, z in zip(zp, pattern)):
            continue
        if name not in _CACHE:
            try:
                sg.alarm(timeout)
                _CACHE[name] = invariants(comps, spec)
            except (Exception, KeyboardInterrupt):
                _CACHE[name] = None  # too expensive to simplify; skip this entry
            finally:
                sg.cancel_alarm()
        cinv = _CACHE[name]
        if cinv is None:
            continue
        try:
            sg.alarm(timeout)
            diffs = [(inv[k] - cinv[k]).simplify_full() for k in ("R", "Ric2", "K")]
        except (Exception, KeyboardInterrupt):
            continue
        finally:
            sg.cancel_alarm()
        if not params:
            if all(d.is_zero() for d in diffs):
                matches.append((name, {}))
            continue
        # Fix the catalogue parameters from sampled values of the invariants, then
        # require the differences to vanish identically.
        # Interleave the invariants so the first few equations constrain every parameter.
        eqs = []
        for smp in samples:
            for d in diffs:
                if d.is_zero():
                    continue
                e = d.subs({var: smp})
                if not e.is_zero():
                    eqs.append(e == 0)
        if not eqs:
            matches.append((name, {}))
            continue
        try:
            sg.alarm(timeout)
            sols = sg.solve(eqs[: len(params) + 2], *params, solution_dict=True)
        except (Exception, KeyboardInterrupt):
            sols = []
        finally:
            sg.cancel_alarm()
        # Invariants fix parameters only up to sign (e.g. K ~ M^2); prefer real, non-negative values.
        def badness(sol):
            vals = [str(v) for v in sol.values()]
            return sum(v.startswith("-") for v in vals) + 10 * sum("I" in v for v in vals)
        for sol in sorted(sols, key=badness):
            if all((d.subs(sol)).simplify_full().is_zero() for d in diffs):
                matches.append((name, sol))
                break
        if verbose:
            print(name, sols)
    return matches
