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


def _fit(name, params, inv):
    """Catalogue parameters of a homogeneous entry implied by the invariants, or None."""
    t = sg.var("t")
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
    return {}  # the scale factor's amplitude is a coordinate choice and does not enter the invariants


def _simp(e):
    return sg.SR(e).simplify_full().canonicalize_radical().simplify_full()


def _spherical_family(g, inv):
    """(M, Q^2, Lambda) if the spherical metric g, in any t-r coordinates, is Reissner-Nordstrom-de Sitter.

    The areal radius rho = sqrt(g_theta_theta) and |grad rho|^2 are scalars, and
    |grad rho|^2 = 1 - 2M/rho + Q^2/rho^2 - Lambda rho^2/3 is linear in the parameters: three sample
    points fix them, then the identity and all curvature invariants must hold everywhere."""
    t, r = sg.var("t r")
    G = [[sg.SR(c) for c in row] for row in g]
    rho = _simp(sg.sqrt(G[2][2]))
    det = G[0][0] * G[1][1] - G[0][1] ** 2
    rt, rr = sg.diff(rho, t), sg.diff(rho, r)
    f = _simp((G[1][1] * rt**2 - 2 * G[0][1] * rt * rr + G[0][0] * rr**2) / det)
    rows, rhs = [], []
    for x, y in ((2, 1), (3, 2), (5, 3)):
        at = {r: sg.QQ(x), t: sg.QQ(y)}
        p = _simp(rho.subs(at))
        rows.append([-2 / p, 1 / p**2, -p**2 / 3])
        rhs.append(_simp(f.subs(at)) - 1)
    A = sg.matrix(sg.SR, rows)
    if _simp(A.det()).is_zero():
        return None
    M, Q2, Lam = (_simp(v) for v in A.solve_right(sg.vector(sg.SR, rhs)))
    if not _simp(f - (1 - 2 * M / rho + Q2 / rho**2 - Lam * rho**2 / 3)).is_zero():
        return None
    want = {"R": 4 * Lam, "Ric2": 4 * Lam**2 + 4 * Q2**2 / rho**8,
            "K": 48 * M**2 / rho**6 - 96 * M * Q2 / rho**7 + 56 * Q2**2 / rho**8 + 8 * Lam**2 / 3}
    if not all(_simp(inv[k] - v).is_zero() for k, v in want.items()):
        return None
    return M, Q2, Lam


def _constant_curvature(g_components, coord_spec):
    """Curvature constant C if R_abcd = C (g_ac g_bd - g_ad g_bc) exactly, else None."""
    sg.forget()
    Mf = sg.Manifold(4, "Mc", structure="Lorentzian")
    Mf.chart(coord_spec)
    g = Mf.metric("gc")
    for a in range(4):
        for b in range(a, 4):
            if not sg.SR(g_components[a][b]).is_zero():
                g[a, b] = g_components[a][b]
    Riem = g.riemann().down(g)
    C = _simp(g.ricci_scalar().expr() / 12)
    G = lambda a, b: g[a, b].expr()
    if C.variables() and any(C.has(x) for x in Mf.default_chart()[:]):
        return None
    for a in range(4):
        for b in range(a + 1, 4):
            for c in range(4):
                for d in range(c + 1, 4):
                    if not _simp(Riem[a, b, c, d].expr() - C * (G(a, c) * G(b, d) - G(a, d) * G(b, c))).is_zero():
                        return None
    return C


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
    """Returns a list of (name, parameter values) that match, simplest entries first.

    family: "spherical"   coordinates (t, r, theta, phi) with any t-r block and any radial coordinate;
            "homogeneous" t is proper time;
            "any"         only flat and constant-curvature spacetimes are recognised.
    Parameters are read off in closed form and then checked against scalar invariants, so the
    result does not depend on coordinates, time limits or machine load."""
    if family not in ("spherical", "homogeneous", "any"):
        raise ValueError("family must be 'spherical', 'homogeneous' or 'any'")
    Lam_c, M_c, Q_c = sg.var("Lambda_c M_c Q_c")
    if family == "any":
        C = _constant_curvature(g_components, coord_spec)
        if C is None:
            return []
        return [("Minkowski", {})] if C.is_zero() else [("de Sitter", {Lam_c: 3 * C})]
    r, th = sg.var("r th")
    g = [[sg.SR(c) for c in row] for row in g_components]
    if family == "spherical":
        if any(not g[a][b].is_zero() for a in (0, 1) for b in (2, 3)) or not g[2][3].is_zero() or \
                not _simp(g[3][3] - g[2][2] * sg.sin(th) ** 2).is_zero():
            raise ValueError("family 'spherical' needs a t-r block plus rho^2 (d theta^2 + sin^2 theta d phi^2)")
        static = g[0][1].is_zero() and (g[2][2] - r**2).is_zero() and not any(g[a][a].has(sg.var("t")) for a in (0, 1))
        if static:
            f, powers = _radial_gradient(g_components, r)
            star = _fit_interior(-g[0][0], powers)
            if star:
                name = "Schwarzschild interior (constant density)"
                return [(name, dict(zip(catalogue()[name][3], star)))]
        inv = _static_invariants(g_components, r) if static else invariants(g_components, coord_spec)
        fit = _spherical_family(g, inv)
        if fit is None:
            return []
        M, Q2, Lam = fit
        if Q2.is_constant() and Q2 < 0:
            return []
        value = {"M_c": M, "Q_c": sg.sqrt(Q2).canonicalize_radical(), "Lambda_c": Lam}
        out = []
        for name in ("Minkowski", "Schwarzschild", "Reissner-Nordstrom", "de Sitter", "Schwarzschild-de Sitter",
                     "Reissner-Nordstrom-de Sitter"):
            params = {str(q): q for q in catalogue()[name][3]}
            if all(v.is_zero() for k, v in value.items() if k not in params):
                out.append((name, {q: value[k] for k, q in params.items()}))
        return out
    inv = invariants(g_components, coord_spec)
    pattern = tuple(inv[k].is_zero() for k in ("R", "Ric2", "Weyl2"))
    matches = []
    for name, (fam, comps, spec, params) in catalogue().items():
        # A special case of a catalogue entry may have extra zeros, never fewer.
        if fam != family or any(cz and not z for cz, z in zip(ZERO_PATTERN[name], pattern)):
            continue
        fit = _fit(name, params, inv)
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
