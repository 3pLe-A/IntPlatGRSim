# SPDX-License-Identifier: GPL-3.0-or-later
"""Einstein equations from assumptions: derivation, certification, identification."""
import pytest

sg = pytest.importorskip("sage.all")
from genrel.symbolic import SPHERICAL, Assumptions, build, friedmann_equations, identify, maxwell_divergence, solve

CART = "t:(0,+oo) x y z"


def names(matches):
    return [n for n, _ in matches]


def test_schwarzschild_from_static_vacuum():
    s = solve(build(Assumptions("static_spherical", "vacuum")))
    assert s.method == "closed form" and s.certified
    r, M = sg.var("r M")
    assert (s.metric[0][0] + (1 - 2 * M / r)).simplify_full().is_zero()
    assert names(identify(s.metric, "spherical", SPHERICAL))[0] == "Schwarzschild"


def test_reissner_nordstrom_from_maxwell():
    P = build(Assumptions("static_spherical", "maxwell"))
    s = solve(P)
    assert s.certified
    r, M, Q = sg.var("r M Q")
    assert (s.metric[0][0] + (1 - 2 * M / r + Q**2 / r**2)).simplify_full().is_zero()
    assert names(identify(s.metric, "spherical", SPHERICAL))[0] == "Reissner-Nordstrom"
    from genrel.symbolic.solvers import _subst_functions
    div = [_subst_functions(d, s.substitutions).simplify_full() for d in maxwell_divergence(P)]
    assert all(d.is_zero() for d in div)  # the field solves Maxwell's equations


def test_de_sitter_family_from_lambda_vacuum():
    s = solve(build(Assumptions("static_spherical", "vacuum", cosmological_constant=True)))
    assert s.certified
    assert names(identify(s.metric, "spherical", SPHERICAL))[0] == "Schwarzschild-de Sitter"
    # M = 0 is de Sitter
    dS = [[sg.SR(c).subs({sg.var("M"): 0}) for c in row] for row in s.metric]
    assert "de Sitter" in names(identify(dS, "spherical", SPHERICAL))


def test_friedmann_equations():
    P = build(Assumptions("flrw", "perfect_fluid", cosmological_constant=True, k=1, w=0))
    Ett, Err = friedmann_equations(P)
    t = sg.var("t")
    a = P.unknowns["a"]
    Lam, rho0 = sg.var("Lambda rho0")
    rho = rho0 / a**3
    friedmann = -(3 * (sg.diff(a, t) ** 2 + 1) / a**2 - Lam - 8 * sg.pi * rho)   # E^t_t = -(...)
    assert (Ett - friedmann).simplify_full().is_zero()
    accel = -(2 * sg.diff(a, t, 2) / a + (sg.diff(a, t) ** 2 + 1) / a**2 - Lam)  # p = 0
    assert (Err - accel).simplify_full().is_zero()


@pytest.mark.parametrize("w,n", [(0, sg.QQ(2) / 3), (sg.QQ(1) / 3, sg.QQ(1) / 2)])
def test_power_law_cosmologies(w, n):
    s = solve(build(Assumptions("flrw", "perfect_fluid", w=w)))
    assert s.certified and s.method.startswith("closed form")
    t = sg.var("t")
    a = list(s.substitutions.values())[-1]
    assert (sg.log(a).diff(t) * t - n).simplify_full().is_zero()      # a ~ t^n exactly


def test_de_sitter_and_milne_cosmologies():
    s = solve(build(Assumptions("flrw", "vacuum", cosmological_constant=True)))
    assert s.certified
    assert "de Sitter (flat slicing)" in names(identify(s.metric[:1] + [[0, sg.SR(s.metric[1][1]), 0, 0],
                                                                       [0, 0, s.metric[1][1], 0],
                                                                       [0, 0, 0, s.metric[1][1]]], "homogeneous", CART))
    milne = solve(build(Assumptions("flrw", "vacuum", k=-1)))
    assert milne.certified
    # Milne is flat spacetime in expanding coordinates: all invariants vanish.
    from genrel.symbolic import invariants
    inv = invariants(milne.metric, r"t:(0,+oo) r:(0,+oo) th:(0,pi):\theta ph:(0,2*pi):\phi")
    assert all(v.is_zero() for v in inv.values())


def test_kasner_sum_rules():
    s = solve(build(Assumptions("bianchi_I", "vacuum")))
    assert s.certified
    p1, p2, p3 = sg.var("p1 p2 p3")
    conds = s.parameters["conditions"]
    assert (conds[0] - (p1 + p2 + p3 - 1)).is_zero() and (conds[1] - (p1**2 + p2**2 + p3**2 - 1)).is_zero()
    assert "Kasner" in names(identify(s.metric, "homogeneous", CART))


def test_schwarzschild_interior_satisfies_tov():
    s = solve(build(Assumptions("static_spherical", "perfect_fluid", density="constant",
                                parameters={"R": 5.0, "rho0": 1.0 / (4 * 3.141592653589793 * 5.0**3 / 3) * 1.0})))
    assert s.method == "numeric" and s.certified
    import numpy as np
    r, p = s.numeric["r"], s.numeric["p"]
    rho, R = s.parameters["rho0"], s.parameters["R"]
    M = s.parameters["M"]
    exact = rho * (np.sqrt(1 - 2 * M * r**2 / R**3) - np.sqrt(1 - 2 * M / R)) / (
        3 * np.sqrt(1 - 2 * M / R) - np.sqrt(1 - 2 * M * r**2 / R**3))
    assert np.max(np.abs(p - exact)) / np.max(exact) < 1e-8


def test_ltb_parabolic_dust():
    s = solve(build(Assumptions("ltb", "dust")))
    assert s.certified


def test_identify_reads_parameters_and_rejects_impostors():
    r, th, M, rho, R = sg.var("r th M rho R")
    sph = lambda A, B: [[-A, 0, 0, 0], [0, B, 0, 0], [0, 0, r**2, 0], [0, 0, 0, (r * sg.sin(th)) ** 2]]
    A = 1 - 6 / r + 4 / r**2 - sg.SR(3) / 100 * r**2
    [(name, fit)] = identify(sph(A, 1 / A), "spherical", SPHERICAL)
    assert name == "Reissner-Nordstrom-de Sitter"
    assert {str(k): v for k, v in fit.items()} == {"M_c": 3, "Q_c": 2, "Lambda_c": sg.QQ(9) / 100}
    # the right g_rr with a wrong g_tt must not be called Schwarzschild
    assert identify(sph(sg.SR(1), 1 / (1 - 2 * M / r)), "spherical", SPHERICAL) == []
    # constant-density star with rho = 1/100, R = 2
    q = sg.SR(1) / 100
    u, s = sg.sqrt(1 - 8 * sg.pi * q * r**2 / 3), sg.sqrt(1 - 8 * sg.pi * q * 4 / 3)
    [(name, fit)] = identify(sph((3 * s / 2 - u / 2) ** 2, 1 / u**2), "spherical", SPHERICAL)
    assert name.startswith("Schwarzschild interior")
    assert {str(k): float(v) for k, v in fit.items()} == pytest.approx({"rho_c": 0.01, "R_c": 2.0})


def test_static_invariants_agree_with_the_tensor_calculation():
    from genrel.symbolic.identify import _static_invariants, _static_spherical, invariants
    r = sg.var("r")
    g = _static_spherical((1 + r**2 / 7) ** 2, 1 + r / 5)  # no symmetry between g_tt and g_rr, not a solution
    a, b = _static_invariants(g, r), invariants(g, SPHERICAL)
    for k in ("R", "Ric2", "K", "Weyl2"):
        assert (a[k] - b[k]).simplify_full().is_zero()


def test_disguised_metrics_are_recognised():
    t, r, th, M = sg.var("t r th M")
    sph = lambda a, b, off, R2: [[a, off, 0, 0], [off, b, 0, 0], [0, 0, R2, 0], [0, 0, 0, R2 * sg.sin(th) ** 2]]
    u = 1 + M / (2 * r)
    iso = sph(-((1 - M / (2 * r)) / u) ** 2, u**4, 0, r**2 * u**4)
    [(name, fit)] = identify(iso, "spherical", SPHERICAL)[:1]
    assert name == "Schwarzschild" and (list(fit.values())[0] - M).is_zero()
    milne = sph(sg.SR(-1), t**2 / (1 + r**2), 0, t**2 * r**2)
    assert names(identify(milne, "spherical", SPHERICAL))[0] == "Minkowski"
    flat_ds = sph(sg.SR(-1), sg.exp(2 * t / 5), 0, r**2 * sg.exp(2 * t / 5))
    assert names(identify(flat_ds, "spherical", SPHERICAL))[0] == "de Sitter"
    x = sg.var("x")
    rindler = [[-x**2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert names(identify(rindler, "any", "t x:(0,+oo) y z")) == ["Minkowski"]
    with pytest.raises(ValueError):
        identify(rindler, "spherical", SPHERICAL)


def test_impossible_assumptions_have_no_solution():
    import math

    for a in (Assumptions("flrw", "vacuum", k=1), Assumptions("static_spherical", "dust"),
              Assumptions("static_spherical", "perfect_fluid", density="constant",
                          parameters={"R": 2.2, "rho0": 3 / (4 * math.pi * 2.2**3)})):
        s = solve(build(a))
        assert s.method == "no solution" and not s.certified and s.notes
    for k in (1, -1):
        s = solve(build(Assumptions("flrw", "vacuum", cosmological_constant=True, k=k)))
        assert s.certified
    assert solve(build(Assumptions("flrw", "perfect_fluid", w=-1))).certified


def test_time_dependent_symmetry_points_to_evolve():
    with pytest.raises(ValueError, match="evolve"):
        build(Assumptions("dynamic_spherical", "perfect_fluid"))


def test_phantom_matter_expands_to_a_big_rip():
    for w in (sg.QQ(-4) / 3, sg.QQ(-3) / 2):
        s = solve(build(Assumptions("flrw", "perfect_fluid", w=w)))
        assert s.certified and s.method.startswith("closed form")
        a = list(s.substitutions.values())[-1]
        t, t_rip = sg.var("t t_rip")
        n = 2 / (3 * (1 + w))
        assert (sg.log(a).diff(t) * (t_rip - t) + n).simplify_full().is_zero()      # a ~ (t_rip - t)^n with n < 0: expands
