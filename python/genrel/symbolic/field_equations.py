# SPDX-License-Identifier: GPL-3.0-or-later
"""Metric ansatz, stress-energy tensor and Einstein equations with SageManifolds.

    E_ab = G_ab + Lambda g_ab - 8 pi T_ab      (G = c = 1)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sage.all as sg

from .spec import Assumptions


@dataclass
class Problem:
    assumptions: Assumptions
    manifold: object
    chart: object
    coords: tuple
    metric: object                 # SageManifolds pseudo-Riemannian metric
    g: list                        # 4x4 component expressions
    unknowns: dict                 # name -> symbolic function expression, e.g. {"m": m(r)}
    symbols: dict                  # name -> symbolic constant, e.g. {"Lambda": Lambda}
    T: list = field(default_factory=list)   # 4x4 stress-energy components (lower indices)
    E: list = field(default_factory=list)   # 4x4 Einstein-equation components (lower indices)

    def equations(self, simplify=True):
        """Independent non-trivial components E_ab = 0 (a <= b)."""
        out = []
        for a in range(4):
            for b in range(a, 4):
                e = self.E[a][b]
                if simplify:
                    e = e.simplify_full()
                if not e.is_zero():
                    out.append(((a, b), e))
        return out

    def mixed_T(self, a, b):
        """T^a_b = g^{ac} T_cb."""
        gi = sg.matrix(sg.SR, self.g).inverse()
        return sg.SR(sum(gi[a, c] * self.T[c][b] for c in range(4))).simplify_full()

    def mixed(self, a, b):
        """E^a_b = g^{ac} E_cb."""
        gi = sg.matrix(sg.SR, self.g).inverse()
        return sum(gi[a, c] * self.E[c][b] for c in range(4)).simplify_full()


def _metric_from_components(name, coord_spec, comps):
    M = sg.Manifold(4, name, structure="Lorentzian")
    X = M.chart(coord_spec)
    g = M.metric("g")
    coords = X[:]
    for (a, b), v in comps.items():
        g[a, b] = v
    return M, X, coords, g


def build(assumptions: Assumptions) -> Problem:
    """Builds the metric ansatz, T_ab and E_ab for the given assumptions."""
    sg.forget()  # charts declare coordinate ranges as global assumptions; start clean
    A = assumptions
    sym = {}
    Lam = sg.var("Lambda") if A.cosmological_constant else 0
    if A.cosmological_constant:
        sym["Lambda"] = Lam

    if A.symmetry == "static_spherical":
        t, r, th, ph = sg.var("t r th ph")
        Phi = sg.function("Phi")(r)
        m = sg.function("m")(r)
        comps = {(0, 0): -sg.exp(2 * Phi), (1, 1): 1 / (1 - 2 * m / r), (2, 2): r**2, (3, 3): (r * sg.sin(th)) ** 2}
        Mf, X, coords, g = _metric_from_components(
            "M", r"t r:(0,+oo) th:(0,pi):\theta ph:(0,2*pi):\phi", comps)
        t, r, th, ph = coords
        unknowns = {"Phi": Phi, "m": m}
    elif A.symmetry == "flrw":
        t, r, th, ph = sg.var("t r th ph")
        a = sg.function("a")(t)
        k = A.k
        comps = {(0, 0): -1, (1, 1): a**2 / (1 - k * r**2), (2, 2): a**2 * r**2, (3, 3): (a * r * sg.sin(th)) ** 2}
        rng = "r:(0,1)" if k == 1 else "r:(0,+oo)"
        Mf, X, coords, g = _metric_from_components(
            "M", rf"t:(0,+oo) {rng} th:(0,pi):\theta ph:(0,2*pi):\phi", comps)
        unknowns = {"a": a}
    elif A.symmetry == "bianchi_I":
        t, x, y, z = sg.var("t x y z")
        a1, a2, a3 = (sg.function(f"a{i}")(t) for i in (1, 2, 3))
        comps = {(0, 0): -1, (1, 1): a1**2, (2, 2): a2**2, (3, 3): a3**2}
        Mf, X, coords, g = _metric_from_components("M", "t:(0,+oo) x y z", comps)
        unknowns = {"a1": a1, "a2": a2, "a3": a3}
    elif A.symmetry == "ltb":
        t, r, th, ph = sg.var("t r th ph")
        R = sg.function("R")(t, r)
        En = sg.function("E")(r)
        comps = {(0, 0): -1, (1, 1): sg.diff(R, r) ** 2 / (1 + 2 * En), (2, 2): R**2, (3, 3): (R * sg.sin(th)) ** 2}
        Mf, X, coords, g = _metric_from_components(
            "M", r"t r:(0,+oo) th:(0,pi):\theta ph:(0,2*pi):\phi", comps)
        unknowns = {"R": R, "E": En}
    elif A.symmetry == "stationary_axisymmetric":
        # Lewis–Papapetrou form in Weyl coordinates (rho, z).
        t, rho, z, ph = sg.var("t rho z ph")
        f = sg.function("f")(rho, z)
        om = sg.function("omega")(rho, z)
        ga = sg.function("gamma")(rho, z)
        comps = {(0, 0): -f, (0, 3): f * om, (3, 3): -f * om**2 + rho**2 / f,
                 (1, 1): sg.exp(2 * ga) / f, (2, 2): sg.exp(2 * ga) / f}
        Mf, X, coords, g = _metric_from_components("M", r"t rho:(0,+oo) z ph:(0,2*pi):\phi", comps)
        unknowns = {"f": f, "omega": om, "gamma": ga}
    else:
        raise ValueError(f"symmetry {A.symmetry!r} depends on time and has no closed-form ansatz: use genrel.symbolic.evolve()")

    gm = [[g[a, b].expr() for b in range(4)] for a in range(4)]
    T = stress_energy(A, coords, gm, unknowns, sym)
    Ric = g.ricci()
    Rs = g.ricci_scalar().expr()
    E = [[(Ric[a, b].expr() - Rs * gm[a][b] / 2 + Lam * gm[a][b] - 8 * sg.pi * T[a][b]) for b in range(4)]
         for a in range(4)]
    return Problem(A, Mf, X, tuple(coords), g, gm, unknowns, sym, T, E)


def stress_energy(A, coords, gm, unknowns, sym):
    """T_ab for the matter model, comoving with the symmetry's time direction."""
    zero = [[sg.SR(0)] * 4 for _ in range(4)]
    if A.matter == "vacuum":
        return zero
    G = sg.matrix(sg.SR, gm)
    Gi = G.inverse()
    t = coords[0]
    if A.matter in ("perfect_fluid", "dust"):
        if A.symmetry == "static_spherical":
            r = coords[1]
            rho = sg.var("rho0") if A.density == "constant" else sg.function("rho")(r)
            p = sg.function("p")(r) if A.matter == "perfect_fluid" else 0
            unknowns.update({"p": p} if A.matter == "perfect_fluid" else {})
            if A.density == "constant":
                sym["rho0"] = rho
            else:
                unknowns["rho"] = rho
        elif A.symmetry == "ltb":
            rho = sg.function("rho")(t, coords[1])
            p = 0
            unknowns["rho"] = rho
        else:
            rho = sg.function("rho")(t)
            unknowns["rho"] = rho
            if A.matter == "dust":
                w = 0
            elif A.w is None:
                w = sg.var("w")
                sym["w"] = w
            else:
                w = sg.SR(A.w) if not isinstance(A.w, str) else sg.SR(A.w)
            p = w * rho
        # u_a = -sqrt(-g_tt) dt  (static or comoving observers)
        u = [-sg.sqrt(-gm[0][0]), 0, 0, 0]
        return [[(rho + p) * u[a] * u[b] + p * gm[a][b] for b in range(4)] for a in range(4)]
    if A.matter == "maxwell":
        if A.symmetry != "static_spherical":
            raise NotImplementedError("Maxwell field implemented for static spherical symmetry")
        r = coords[1]
        Q = sg.var("Q")
        sym["Q"] = Q
        # Radial electric field that solves Maxwell's equations identically:
        # F_tr = Q sqrt(-g_tt g_rr) / r^2.
        F = sg.matrix(sg.SR, 4, 4)
        F[0, 1] = Q * sg.sqrt(-gm[0][0] * gm[1][1]) / r**2
        F[1, 0] = -F[0, 1]
        Fup = Gi * F * Gi
        F2 = sum(F[a, b] * Fup[a, b] for a in range(4) for b in range(4))
        return [[(sum(F[a, c] * Gi[c, d] * F[b, d] for c in range(4) for d in range(4)) - gm[a][b] * F2 / 4) / (4 * sg.pi)
                 for b in range(4)] for a in range(4)]
    if A.matter == "scalar_field":
        phi = sg.function("phi")(t)
        V = sg.function("V")
        unknowns["phi"] = phi
        dphi = [sg.diff(phi, c) for c in coords]
        kin = sum(Gi[a, b] * dphi[a] * dphi[b] for a in range(4) for b in range(4))
        return [[dphi[a] * dphi[b] - gm[a][b] * (kin / 2 + V(phi)) for b in range(4)] for a in range(4)]
    raise ValueError(A.matter)


def maxwell_divergence(problem: Problem):
    """nabla_a F^{ab} for the static spherical Maxwell ansatz (should vanish)."""
    g = problem.metric
    r = problem.coords[1]
    gm = problem.g
    Q = problem.symbols["Q"]
    F = sg.matrix(sg.SR, 4, 4)
    F[0, 1] = Q * sg.sqrt(-gm[0][0] * gm[1][1]) / r**2
    F[1, 0] = -F[0, 1]
    Gi = sg.matrix(sg.SR, gm).inverse()
    Fup = Gi * F * Gi
    sqrtg = sg.sqrt(-sg.matrix(sg.SR, gm).det())
    return [sum(sg.diff(sqrtg * Fup[a, b], problem.coords[a]) for a in range(4)).simplify_full() / sqrtg
            for b in range(4)]
