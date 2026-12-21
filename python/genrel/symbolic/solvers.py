# SPDX-License-Identifier: GPL-3.0-or-later
"""Solve the reduced Einstein equations: closed form first, numerics otherwise,
then certify by substituting back."""
from __future__ import annotations

from dataclasses import dataclass, field

import sage.all as sg

from .field_equations import Problem


@dataclass
class Solution:
    problem: Problem
    method: str                       # "closed form", "closed form (ansatz)", "numeric", "equations only", "no solution"
    substitutions: dict               # unknown function expr -> solved expr
    metric: list                      # 4x4 solved metric components
    parameters: dict = field(default_factory=dict)  # free constants of the solution
    residual: object = None           # list of simplified E_ab (symbolic) or max |E_ab| (numeric)
    certified: bool = False
    notes: list = field(default_factory=list)
    numeric: dict = field(default_factory=dict)     # tables for numerical solutions

    def summary(self) -> str:
        lines = [f"method: {self.method}", f"certified: {self.certified}"]
        for k, v in self.substitutions.items():
            lines.append(f"  {k} = {v}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


def _subst_functions(expr, subs):
    """Substitutes unknown functions (and their derivatives) by explicit expressions."""
    for fexpr, val in subs.items():
        op = fexpr.operator()
        args = fexpr.operands()
        lam = sg.function(str(op))
        # substitute_function needs a callable symbolic function of the same arguments
        expr = expr.substitute_function(op, sg.symbolic_expression(val).function(*args))
    return expr


def certify(problem: Problem, subs: dict, extra: dict | None = None):
    """Substitutes the solution into every E_ab and simplifies. Returns (ok, residuals)."""
    res = []
    for a in range(4):
        for b in range(a, 4):
            e = _subst_functions(problem.E[a][b], subs)
            if extra:
                e = e.subs(extra)
            e = e.simplify_full()
            if not e.is_zero():
                e = e.canonicalize_radical().simplify_full()
            res.append(((a, b), e))
    ok = all(e.is_zero() for _, e in res)
    return ok, res


def _solved_metric(problem, subs, extra=None):
    out = []
    for a in range(4):
        row = []
        for b in range(4):
            e = _subst_functions(sg.SR(problem.g[a][b]), subs)
            if extra:
                e = e.subs(extra)
            row.append(e.simplify_full())
        out.append(row)
    return out


def solve(problem: Problem) -> Solution:
    s = problem.assumptions.symmetry
    if s == "static_spherical":
        return _solve_static_spherical(problem)
    if s == "flrw":
        return _solve_flrw(problem)
    if s == "bianchi_I":
        return _solve_bianchi_I(problem)
    if s == "ltb":
        return _solve_ltb(problem)
    return Solution(problem, "equations only", {}, problem.g,
                    notes=["no automatic solver for this symmetry; use certify() on a candidate"])


# --- static, spherically symmetric -----------------------------------------
def _solve_static_spherical(P: Problem) -> Solution:
    A = P.assumptions
    t, r, th, ph = P.coords
    m, Phi = P.unknowns["m"], P.unknowns["Phi"]
    Mass = sg.var("M")
    notes = []
    if A.matter == "dust":
        return Solution(P, "no solution", {}, P.g, notes=["pressureless matter cannot support itself: a static dust ball does not exist"])
    # E^t_t involves m only (Hamiltonian constraint): a linear first-order ODE.
    Ett = P.mixed(0, 0)
    if A.matter == "perfect_fluid" and A.density != "constant":
        return Solution(P, "equations only", {}, P.g, notes=["free density profile: supply rho(r) or density='constant'"])
    msol = sg.desolve(Ett == 0, m, ivar=r)
    C = [v for v in msol.variables() if str(v).startswith("_C")]
    regular_centre = A.matter == "perfect_fluid"
    msol = msol.subs({C[0]: 0 if regular_centre else Mass}) if C else msol
    msol = msol.simplify_full()
    subs = {m: msol}
    # If T^t_t = T^r_r (vacuum, Lambda, Maxwell) then (Phi + 1/2 ln(1 - 2m/r))' = 0.
    diff_tr = _subst_functions(P.mixed_T(0, 0) - P.mixed_T(1, 1), subs).simplify_full()
    params = {"M": Mass} if not regular_centre else {}
    params.update(P.symbols)
    if diff_tr.is_zero():
        subs[Phi] = (sg.log(1 - 2 * msol / r) / 2).simplify_full()
        ok, res = certify(P, subs)
        notes.append("T^t_t = T^r_r, so g_tt g_rr = -1 (time normalised at infinity)")
        return Solution(P, "closed form", subs, _solved_metric(P, subs), params, res, ok, notes)
    # Perfect fluid of constant density: TOV for p(r), then Phi from E^r_r.
    return _solve_constant_density_star(P, subs, msol)


def _solve_constant_density_star(P: Problem, subs, msol):
    """Interior of a constant-density star with surface radius R (p(R) = 0).

    The TOV equation is a Riccati equation; Sage's desolve does not return the
    closed form, so the solution is obtained numerically (scipy, prototyping) and
    certified numerically.  identify() then recognises the Schwarzschild interior."""
    import numpy as np
    from scipy.integrate import solve_ivp

    t, r, th, ph = P.coords
    rho0 = P.symbols["rho0"]
    vals = {k: v for k, v in P.assumptions.parameters.items()}
    if "R" not in vals or "rho0" not in vals:
        return Solution(P, "equations only", subs, P.g,
                        notes=["constant-density star: give parameters R (surface) and rho0 for the numeric solution"])
    R, rho = float(vals["R"]), float(vals["rho0"])
    Mtot = 4 * np.pi * rho * R**3 / 3
    if not (R > 0 and rho > 0):
        raise ValueError("constant-density star: R and rho0 must be positive")
    if R <= 2.25 * Mtot:
        return Solution(P, "no solution", {P.unknowns["m"]: msol}, P.g, {"R": R, "rho0": rho, "M": Mtot},
                        notes=[f"R = {R / Mtot:.4f} M is at or below the Buchdahl limit 9M/4: the central pressure diverges and no static star exists"])
    m_num = lambda x: 4 * np.pi * rho * x**3 / 3

    def rhs(x, y):
        p, Phi = y
        mm = m_num(x)
        dPhi = (mm + 4 * np.pi * x**3 * p) / (x * (x - 2 * mm))
        return [-(rho + p) * dPhi, dPhi]

    Phi_R = 0.5 * np.log(1 - 2 * Mtot / R)
    rs = np.linspace(R, 1e-6 * R, 4001)
    sol = solve_ivp(rhs, (R, 1e-6 * R), [0.0, Phi_R], t_eval=rs, rtol=1e-12, atol=1e-14, method="DOP853")
    r_tab, p_tab, Phi_tab = sol.t[::-1], sol.y[0][::-1], sol.y[1][::-1]
    # Numerical certificate: evaluate E^theta_theta (the remaining equation) with spline derivatives.
    from scipy.interpolate import CubicSpline

    Ps, Fs = CubicSpline(r_tab, p_tab), CubicSpline(r_tab, Phi_tab)
    p_f, Phi_f = P.unknowns["p"], P.unknowns["Phi"]
    Eth = P.mixed(2, 2)
    Eth = _subst_functions(Eth, {P.unknowns["m"]: msol}).subs({rho0: rho})
    d1Phi, d2Phi, d1p = sg.var("d1Phi d2Phi d1p")
    Eth = Eth.subs({sg.diff(Phi_f, r, 2): d2Phi}).subs({sg.diff(Phi_f, r): d1Phi}).subs({sg.diff(p_f, r): d1p})
    fE = sg.fast_callable(Eth.substitute_function(p_f.operator(), sg.function("pp")).subs(
        {sg.function("pp")(r): sg.var("pv")}), vars=[r, sg.var("pv"), d1Phi, d2Phi, d1p], domain=float)
    xs = np.linspace(0.05 * R, 0.95 * R, 50)
    resid = max(abs(fE(x, float(Ps(x)), float(Fs(x, 1)), float(Fs(x, 2)), float(Ps(x, 1)))) for x in xs)
    scale = 8 * np.pi * (rho + p_tab.max())  # near the Buchdahl limit the pressure dominates
    notes = [f"TOV integrated inward from p(R) = 0 with DOP853; max |E^theta_theta| / (8 pi (rho0 + p_c)) = {resid / scale:.2e}"]
    return Solution(P, "numeric", {P.unknowns["m"]: msol}, P.g, {"R": R, "rho0": rho, "M": Mtot}, resid / scale,
                    resid / scale < 1e-6, notes, {"r": r_tab, "p": p_tab, "Phi": Phi_tab})


# --- FLRW --------------------------------------------------------------------
def _solve_flrw(P: Problem) -> Solution:
    A = P.assumptions
    t = P.coords[0]
    a = P.unknowns["a"]
    notes = []
    subs = {}
    extra = {}
    params = dict(P.symbols)
    if A.matter == "scalar_field":
        return Solution(P, "equations only", {}, P.g, params,
                        notes=["Friedmann + Klein-Gordon system; integrate numerically for a chosen V(phi)"])
    Lam = P.symbols.get("Lambda", 0)
    k = A.k
    if A.matter in ("perfect_fluid", "dust"):
        rho = P.unknowns["rho"]
        w = 0 if A.matter == "dust" else (P.symbols.get("w") if A.w is None else sg.SR(A.w))
        # Energy conservation (contracted Bianchi identity): rho' + 3 (a'/a)(1 + w) rho = 0.
        rsol = sg.desolve(sg.diff(rho, t) + 3 * (1 + w) * sg.diff(a, t) / a * rho == 0, rho, ivar=t)
        C = [v for v in rsol.variables() if str(v).startswith("_C")]
        rho0 = sg.var("rho0")
        params["rho0"] = rho0
        rsol = (rho0 * a ** (-3 * (1 + w))) if C else rsol
        subs[rho] = rsol
        notes.append(f"energy conservation: rho = rho0 a^(-3(1+w)), w = {w}")
    else:
        rho0, w = 0, None
    # Closed forms by ansatz.
    candidates = []
    clock = t
    if A.matter in ("perfect_fluid", "dust") and Lam == 0 and k == 0 and w is not None and w != -1:
        n = 2 / (3 * (1 + w))
        Acoef = sg.var("A_c")
        if sg.SR(w).is_numeric() and w < -1:  # phantom matter: n < 0, so the expanding branch runs into a big rip
            t_rip = sg.var("t_rip")
            left = sg.var("s_left", domain="positive")
            sg.assume(t_rip > t, rho0 > 0, left > 0)
            clock = t_rip - left  # the amplitude is constant in time, and Maxima solves for it only in terms of the time left
            params["t_rip"] = t_rip
            notes.append("expanding branch, a big rip at t = t_rip; its time reverse a = A t^n contracts")
            candidates.append(("power law a = A (t_rip - t)^n, n = 2/(3(1+w))", Acoef * (t_rip - t)**n, Acoef))
        else:
            candidates.append(("power law a = A t^n, n = 2/(3(1+w))", Acoef * t**n, Acoef))
    if A.matter in ("perfect_fluid", "dust") and Lam == 0 and k == 0 and w == -1:
        candidates.append(("exponential a = exp(sqrt(8 pi rho0/3) t)", sg.exp(sg.sqrt(8 * sg.pi * rho0 / 3) * t), None))
    if A.matter == "vacuum" and not A.cosmological_constant and k == 1:
        return Solution(P, "no solution", {}, P.g, params,
                        notes=["the Friedmann constraint reads a'^2 = -1: an empty closed universe without Lambda does not exist"])
    if A.matter == "vacuum" and A.cosmological_constant:
        H = sg.sqrt(Lam / 3)
        form = {0: sg.exp(H * t), 1: sg.cosh(H * t) / H, -1: sg.sinh(H * t) / H}[k]
        candidates.append((f"de Sitter a = {form}", form, None))
    if A.matter == "vacuum" and not A.cosmological_constant and k == -1:
        candidates.append(("Milne a = t", t, None))
    if A.matter == "vacuum" and not A.cosmological_constant and k == 0:
        candidates.append(("static a = 1", sg.SR(1), None))
    for desc, aexpr, free in candidates:
        trial = dict(subs)
        trial = {kk: _subst_functions(sg.SR(v), {a: aexpr}) for kk, v in trial.items()}
        trial[a] = aexpr
        if free is not None:
            # Fix the amplitude from the Friedmann constraint E_tt = 0.
            Ett = _subst_functions(P.E[0][0], trial).subs({t: clock}).simplify_full()
            sols = sg.solve(Ett == 0, free)
            sols = [s for s in sols if not s.rhs().is_zero()]
            if not sols:
                continue
            val = sols[-1].rhs()
            trial = {kk: sg.SR(v).subs({free: val}) for kk, v in trial.items()}
            desc += f", A = {val}"
        ok, res = certify(P, trial)
        if ok:
            notes.append(desc)
            return Solution(P, "closed form (ansatz)", trial, _solved_metric(P, trial), params, res, True, notes)
    # Otherwise: numerical background from the C++ Friedmann solver.
    notes.append("no closed form found; use genrel.Background for a(t) (C++, ΛCDM with curvature and CPL dark energy)")
    return Solution(P, "numeric", subs, P.g, params, None, False, notes)


def friedmann_equations(P: Problem):
    """Returns (E^t_t, E^r_r) after imposing energy conservation: the Friedmann and
    acceleration equations."""
    sol = _solve_flrw(P) if "rho" in P.unknowns else None
    subs = {k: v for k, v in (sol.substitutions.items() if sol else []) if str(k).startswith("rho")}
    return _subst_functions(P.mixed(0, 0), subs).simplify_full(), _subst_functions(P.mixed(1, 1), subs).simplify_full()


# --- Bianchi I -----------------------------------------------------------------
def _solve_bianchi_I(P: Problem) -> Solution:
    t = P.coords[0]
    if P.assumptions.matter != "vacuum" or P.assumptions.cosmological_constant:
        return Solution(P, "equations only", {}, P.g, notes=["only the vacuum (Kasner) case is solved in closed form"])
    p1, p2, p3 = sg.var("p1 p2 p3")
    subs = {P.unknowns["a1"]: t**p1, P.unknowns["a2"]: t**p2, P.unknowns["a3"]: t**p3}
    eqs = []
    for a in range(4):
        for b in range(a, 4):
            e = (_subst_functions(P.E[a][b], subs) * t**2).simplify_full()
            e = e.subs({t**(2 * p1): 1, t**(2 * p2): 1, t**(2 * p3): 1}).simplify_full()
            if not e.is_zero():
                eqs.append(e)
    # The power-law ansatz reduces E_ab = 0 to polynomial conditions on the exponents.
    sum_rule = p1 + p2 + p3 - 1
    sq_rule = p1**2 + p2**2 + p3**2 - 1
    reduced = [sg.SR(e).subs({p3: 1 - p1 - p2}).simplify_full() for e in eqs]
    sq = sq_rule.subs({p3: 1 - p1 - p2}).expand()
    consistent = all((e.expand() / sq).simplify_full().is_constant() or e.is_zero() for e in reduced)
    notes = ["Kasner conditions: p1 + p2 + p3 = 1 and p1^2 + p2^2 + p3^2 = 1",
             f"power-law ansatz gives {len(eqs)} polynomial equations; all proportional to the Kasner conditions: {consistent}"]
    vals = P.assumptions.parameters.get("p", [-sg.QQ(1) / 3, sg.QQ(2) / 3, sg.QQ(2) / 3])
    final = {k: sg.SR(v).subs({p1: vals[0], p2: vals[1], p3: vals[2]}) for k, v in subs.items()}
    ok, res = certify(P, final)
    return Solution(P, "closed form (ansatz)", final, _solved_metric(P, final),
                    {"p": vals, "conditions": [sum_rule, sq_rule], "equations": eqs}, res, ok and consistent, notes)


# --- Lemaitre–Tolman–Bondi dust ----------------------------------------------------
def _solve_ltb(P: Problem) -> Solution:
    """Parabolic (E = 0) LTB dust: R = (9 m(r)/2)^(1/3) (t - t_B(r))^(2/3),
    rho = m'(r) / (4 pi R^2 R') with free mass function m(r) and bang time t_B(r)."""
    t, r = P.coords[0], P.coords[1]
    if P.assumptions.matter != "dust":
        return Solution(P, "equations only", {}, P.g, notes=["LTB is solved for dust"])
    mf = sg.function("mass")(r)
    tB = sg.function("t_B")(r)
    Rsol = (sg.SR(9) / 2 * mf) ** (sg.SR(1) / 3) * (t - tB) ** (sg.SR(2) / 3)
    subs = {P.unknowns["R"]: Rsol, P.unknowns["E"]: sg.SR(0)}
    rho = (sg.diff(mf, r) / (4 * sg.pi * Rsol**2 * sg.diff(Rsol, r)))
    subs[P.unknowns["rho"]] = rho
    ok, res = certify(P, subs)
    return Solution(P, "closed form", subs, _solved_metric(P, subs), {"mass": mf, "t_B": tB}, res, ok,
                    ["parabolic LTB: dR/dt^2 = 2 m(r)/R with E(r) = 0; m(r) and t_B(r) free"])
