# SPDX-License-Identifier: GPL-3.0-or-later
"""From the field equations to a time-dependent numerical solver (spherical symmetry).

The metric ansatz is  ds^2 = -e^{2 Phi(t,r)} dt^2 + dr^2 / (1 - 2 m(t,r)/r) + r^2 dOmega^2, and matter is any
sum of spherical stresses.  In the frame of the observers at rest in r, each has
    energy density E, radial momentum density S, radial pressure P, tangential pressure T.
`derive()` solves G_ab + Lambda g_ab = 8 pi T_ab and nabla_a T^ab = 0 for
    m_r, Phi_r, m_t,   dE/dt, dS/dt
with SageManifolds, checks that the remaining Einstein equation then holds identically, and brings the
matter equations to the balance form used by the finite-volume solver (A = e^Phi sqrt(1 - 2m/r)):
    dE/dt + r^-2 d_r(r^2 A S) = src_E,     dS/dt + r^-2 d_r(r^2 A P) = src_S.
`write_header()` emits the results as include/genrel/spherical_terms.hpp, which the solver compiles."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sage.all as sg
import sympy

HEADER = Path(__file__).resolve().parents[3] / "include" / "genrel" / "spherical_terms.hpp"


@dataclass
class EvolutionSystem:
    dm_dr: object
    dphi_dr: object
    dm_dt: object
    src_E: object
    src_S: object        # without the tangential pressure
    src_S_tangential: object
    remaining: object    # the angular Einstein equation after substitution; must be 0


def derive() -> EvolutionSystem:
    sg.forget()
    t, r, th, ph = sg.var("t r th ph")
    f = {n: sg.function(n)(t, r) for n in ("Phi", "m", "E", "S", "P", "T")}
    Phi, m, E, S, P, T = f.values()
    M = sg.Manifold(4, "M", structure="Lorentzian")
    X = M.chart(r"t r:(0,+oo) th:(0,pi):\theta ph:(0,2*pi):\phi")
    t, r, th, ph = X[:]
    Lam = sg.var("Lambda", domain="real")
    al, X2 = sg.exp(Phi), 1 / (1 - 2 * m / r)
    g = M.metric("g")
    diag = [-al**2, X2, r**2, (r * sg.sin(th)) ** 2]
    for i, v in enumerate(diag):
        g[i, i] = v
    # T_ab from the frame components: n_a = (-alpha, 0, 0, 0), s_a = (0, X, 0, 0)
    Xr = sg.sqrt(X2)
    low = {(0, 0): E * al**2, (0, 1): -S * al * Xr, (1, 1): P * X2, (2, 2): T * diag[2], (3, 3): T * diag[3]}
    Tab = M.sym_bilin_form_field("T")
    for (a, b), v in low.items():
        Tab[a, b] = v
    G = g.ricci() - g.ricci_scalar() / 2 * g
    eq = lambda a, b: (G[a, b].expr() + Lam * g[a, b].expr() - 8 * sg.pi * Tab[a, b].expr())

    mr, mt, pr = (sg.var(n) for n in ("mr_", "mt_", "pr_"))
    dm_dr = sg.solve(eq(0, 0).subs({sg.diff(m, r): mr}) == 0, mr)[0].rhs().simplify_full()
    dm_dt = sg.solve(eq(0, 1).subs({sg.diff(m, t): mt}) == 0, mt)[0].rhs().simplify_full()
    dphi = sg.solve(eq(1, 1).subs({sg.diff(Phi, r): pr}) == 0, pr)[0].rhs().simplify_full()

    # nabla_a T^a_b, solved for the time derivatives of E and S
    div = _divergence(g, Tab)
    Et, St = sg.var("Et_ St_")
    d = [div[b].subs({sg.diff(E, t): Et, sg.diff(S, t): St}) for b in (0, 1)]
    sol = sg.solve([d[0] == 0, d[1] == 0], Et, St, solution_dict=True)[0]
    on_shell = {sg.diff(m, r): dm_dr, sg.diff(m, t): dm_dt, sg.diff(Phi, r): dphi}

    # The equations above hold for the total stress.  For one component of it (e_, s_, p_, q_) the
    # geometry still follows the total, so the derivatives of the metric keep E, S, P.
    comp = {n: sg.function(n)(t, r) for n in ("e", "s", "p", "q")}
    swap = {E: comp["e"], S: comp["s"], P: comp["p"], T: comp["q"],
            sg.diff(S, r): sg.diff(comp["s"], r), sg.diff(P, r): sg.diff(comp["p"], r)}
    A = al / Xr
    out = []
    for lhs, flux in ((sol[Et], comp["s"]), (sol[St], comp["p"])):
        src = lhs.subs(swap) + sg.diff(r**2 * A * flux, r) / r**2
        out.append(src.subs(on_shell))
    src_E, src_S = out
    # Remaining Einstein equation: needs second derivatives, all fixed by the system above.
    ang = eq(2, 2)
    second = {sg.diff(Phi, r, r): sg.diff(dphi, r), sg.diff(m, t, t): sg.diff(dm_dt, t), sg.diff(m, r, r): sg.diff(dm_dr, r)}
    ang = ang.subs(second).subs({sg.diff(E, t): sol[Et], sg.diff(S, t): sol[St]}).subs(on_shell)
    names = {Phi: sg.var("Phi_"), m: sg.var("m_"), E: sg.var("E_"), S: sg.var("S_"), P: sg.var("P_"), T: sg.var("T_"),
             comp["e"]: sg.var("e_"), comp["s"]: sg.var("s_"), comp["p"]: sg.var("p_"), comp["q"]: sg.var("q_")}
    flat = lambda e: _clean(sg.SR(e).subs(names))
    src_S = flat(src_S)
    q = sympy.Symbol("q_")
    tang = sympy.simplify(sympy.diff(src_S, q))
    return EvolutionSystem(flat(dm_dr), flat(dphi), flat(dm_dt), flat(src_E), sympy.simplify(src_S - tang * q),
                           tang, flat(ang))


def _divergence(g, Tab):
    """nabla_a T^a_b as expressions."""
    D = g.connection()(Tab)          # D[a, b, c] = nabla_c T_ab
    gi = g.inverse()
    return [sum((gi[a, a] * D[a, b, a]).expr() for a in range(4)) for b in range(4)]


def _clean(e):
    """Sage -> sympy, with alpha = e^Phi and X = (1 - 2m/r)^(-1/2) as the variables."""
    e = sympy.sympify(sg.SR(e)._sympy_())
    s = {str(v): v for v in e.free_symbols}
    al, X, r = sympy.symbols("alpha X r", positive=True)
    m = s.get("m_", sympy.Symbol("m_"))
    e = e.subs(s.get("Phi_", sympy.Symbol("Phi_")), sympy.log(al)).subs(s.get("r", r), r)
    e = sympy.simplify(e.subs(m, r / 2 * (1 - 1 / X**2)))
    # keep m where it reads better than X: 1 - 1/X^2 = 2 m / r
    return sympy.simplify(e)


ARGS = ("r", "alpha", "X", "E", "S", "P", "e", "s", "p", "Lambda")


def _cpp(e) -> str:
    from .codegen import _Printer

    names = {sympy.Symbol(n + "_"): sympy.Symbol(n) for n in "ESPTespq"}
    return _Printer().doprint(sympy.expand(e.subs(names)))


def header_text(sys: EvolutionSystem) -> str:
    fn = lambda name, e, doc: (f"// {doc}\nKOKKOS_INLINE_FUNCTION double {name}(const Point& q) {{\n"
                               f"  const auto& [r, alpha, X, E, S, P, e, s, p, Lambda] = q;\n"
                               f"  return {_cpp(e)};\n}}\n")
    body = "\n".join((
        fn("dm_dr", sys.dm_dr, "Hamiltonian constraint: d m / d r"),
        fn("dphi_dr", sys.dphi_dr, "polar slicing condition: d ln(alpha) / d r"),
        fn("dm_dt", sys.dm_dt, "momentum constraint: d m / d t (used as a check)"),
        fn("source_E", sys.src_E, "source of the energy equation of one matter component"),
        fn("source_S", sys.src_S, "source of its momentum equation, without the tangential pressure"),
        fn("tangential", sys.src_S_tangential, "coefficient of the tangential pressure in the momentum source"),
    ))
    return f"""// SPDX-License-Identifier: GPL-3.0-or-later
// Generated by genrel.symbolic.evolution from the Einstein equations -- do not edit.
// ds^2 = -alpha^2 dt^2 + X^2 dr^2 + r^2 dOmega^2,  X^-2 = 1 - 2 m / r
#pragma once
#include "genrel/dual.hpp"

namespace genrel::spherical {{

// E, S, P: total energy density, radial momentum density and radial pressure (they shape the metric);
// e, s, p: the same for the matter component being evolved.
struct Point {{
  double r, alpha, X, E, S, P, e, s, p, Lambda;
}};

{body}
}}  // namespace genrel::spherical
"""


def write_header(path=HEADER) -> str:
    sys = derive()
    if sys.remaining != 0:
        raise ArithmeticError(f"the angular Einstein equation is not satisfied: {sys.remaining}")
    Path(path).write_text(header_text(sys))
    return str(path)


if __name__ == "__main__":
    print(write_header())
