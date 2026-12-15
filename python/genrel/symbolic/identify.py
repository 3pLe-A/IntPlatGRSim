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


def _static_invariants(g, r):
    """invariants() for diag(-A, B, r^2, r^2 sin^2) from the orthonormal-frame curvature components.

    Writing A'/A and A''/A first keeps nested roots (stellar interiors) cheap to simplify."""
    A, f = -sg.SR(g[0][0]), 1 / sg.SR(g[1][1])
    simp = lambda e: e.simplify_full().canonicalize_radical().simplify_full()
    h = simp(sg.diff(A, r) / (2 * A))                                  # Phi'
    trtr = simp(f * (sg.diff(h, r) + h**2) + sg.diff(f, r) * h / 2)    # -R^tr_tr
    tata = simp(f * h / r)                                             # -R^t(theta)_t(theta)
    rara = simp(-sg.diff(f, r) / (2 * r))                              # R^r(theta)_r(theta)
    abab = simp((1 - f) / r**2)                                        # R^(theta phi)_(theta phi)
    Rtt, Rrr, Rth = -trtr - 2 * tata, -trtr + 2 * rara, -tata + rara + abab
    out = {"R": Rtt + Rrr + 2 * Rth, "Ric2": Rtt**2 + Rrr**2 + 2 * Rth**2,
           "K": 4 * trtr**2 + 8 * tata**2 + 8 * rara**2 + 4 * abab**2}
    out["Weyl2"] = out["K"] - 2 * out["Ric2"] + out["R"] ** 2 / 3
    return {k: simp(v) for k, v in out.items()}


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


def _radial_gradient(g, r):
    """Powers of r in |grad r|^2 = g^rr (r the areal radius), as {exponent: coefficient}, or None.

    This scalar is 1 - 2M/r + Q^2/r^2 - Lambda r^2/3 for the Schwarzschild/Reissner-Nordstrom/de Sitter
    family, so the parameters follow linearly, without solving equations."""
    g = [[sg.SR(c) for c in row] for row in g]
    f = (g[0][0] / (g[0][0] * g[1][1] - g[0][1] ** 2)).simplify_full().expand()
    out = {}
    for c, n in f.coefficients(r):
        if c.has(r):
            return f, None
        out[n] = c.simplify_full()
    return f, {n: c for n, c in out.items() if not c.is_zero()}


def _fit(name, params, inv, f, powers):
    """Catalogue parameters implied by the invariants, or None if the entry cannot match."""
    r, t = sg.var("r t")
    if name == "Kasner":  # K = -16 p1 p2 p3 / t^4 with p1 + p2 + p3 = 1 and p1 p2 + p2 p3 + p3 p1 = 0
        e3 = (-inv["K"] * t**4 / 16).simplify_full()
        if e3.variables():
            return None
        x = sg.polygen(sg.QQbar)
        roots = sorted((x**3 - x**2 - sg.QQbar(e3)).roots(multiplicities=False, ring=sg.AA))
        p = roots if len(roots) == 3 else [roots[0], roots[-1]]
        return {params[0]: sg.SR(p[0]), params[1]: sg.SR(p[1])}
    if name == "de Sitter (flat slicing)":
        Lam = (inv["R"] / 4).simplify_full()
        return None if Lam.has(t) else {params[0]: Lam}
    if f is None:
        return {}  # the scale factor's amplitude is a coordinate choice and does not enter the invariants
    if powers is None or not (powers.get(0, sg.SR(0)) - 1).is_zero():
        return None
    found = {"M_c": -powers.get(-1, sg.SR(0)) / 2, "Lambda_c": -3 * powers.get(2, sg.SR(0))}
    Q2 = powers.get(-2, sg.SR(0))
    if set(powers) - {0, -1, -2, 2} or (Q2.is_constant() and Q2 < 0):
        return None
    found["Q_c"] = sg.sqrt(Q2).canonicalize_radical()
    names = {str(q) for q in params}
    if any(k not in names and not v.is_zero() for k, v in found.items()):
        return None
    return {q: found[str(q)] for q in params}


def _fit_interior(A, powers):
    """(rho, R) of a constant-density star from A = -g_tt and |grad r|^2 = u^2 = 1 - 8 pi rho r^2/3.

    In terms of u the interior solution is A = const (3s - u)^2, with s the value of u at the surface;
    this determines the whole metric, so no curvature has to be simplified."""
    if powers is None or set(powers) != {0, 2} or not (powers[0] - 1).is_zero():
        return None
    c, r, u = -powers[2], sg.var("r"), sg.var("u_i")
    Au = A.subs({r: sg.sqrt((1 - u**2) / c)}).canonicalize_radical().simplify_full().expand()
    if not Au.is_polynomial(u):
        return None
    k = {n: q for q, n in Au.coefficients(u)}
    if set(k) != {0, 1, 2}:
        return None  # A = u^2 is de Sitter, constant A the Einstein universe: neither is a star
    s = (-k[1] / (6 * k[2])).simplify_full()
    if not (k[0] / k[2] - 9 * s**2).simplify_full().canonicalize_radical().is_zero():
        return None
    return (3 * c / (8 * sg.pi)).simplify_full(), sg.sqrt((1 - s**2) / c).simplify_full()


def identify(g_components, family, coord_spec, verbose=False):
    """Returns a list of (name, parameter values) whose invariants match, simplest entries first.

    family: "spherical" (coordinate r must be the areal radius) or
            "homogeneous" (coordinate t must be proper time).
    Parameters are read off in closed form and then checked against R, Ric_ab Ric^ab and the
    Kretschmann scalar, so the result does not depend on time limits or machine load."""
    r = sg.var("r")
    off_diagonal = any(not sg.SR(g_components[a][b]).is_zero() for a in range(4) for b in range(4) if a != b)
    static = family == "spherical" and not off_diagonal and not any(
        sg.SR(g_components[a][a]).has(sg.var("t")) for a in range(4))
    f, powers = _radial_gradient(g_components, r) if family == "spherical" else (None, None)
    if static:
        star = _fit_interior(-sg.SR(g_components[0][0]), powers)
        if star:
            name = "Schwarzschild interior (constant density)"
            return [(name, dict(zip(catalogue()[name][3], star)))]
    inv = _static_invariants(g_components, r) if static else invariants(g_components, coord_spec)
    pattern = tuple(inv[k].is_zero() for k in ("R", "Ric2", "Weyl2"))
    matches = []
    for name, (fam, comps, spec, params) in catalogue().items():
        if fam != family or name.startswith("Schwarzschild interior"):  # handled above
            continue
        # A special case of a catalogue entry may have extra zeros (e.g. Q = 0), never fewer.
        if any(cz and not z for cz, z in zip(ZERO_PATTERN[name], pattern)):
            continue
        fit = _fit(name, params, inv, f, powers)
        if verbose:
            print(name, fit)
        if fit is None:
            continue
        if name == "Kasner":  # vacuum (pattern) with K t^4 constant; K fixes the exponents
            matches.append((name, fit))
            continue
        if name not in _CACHE:
            _CACHE[name] = invariants(comps, spec)
        if all((inv[k] - _CACHE[name][k].subs(fit)).simplify_full().is_zero() for k in ("R", "Ric2", "K")):
            matches.append((name, fit))
    return matches
