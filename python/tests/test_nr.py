# SPDX-License-Identifier: GPL-3.0-or-later
"""The numerical Einstein + fluid solver against exact solutions."""
import numpy as np
import pytest
from scipy.optimize import brentq

nr = pytest.importorskip("genrel.nr")
from genrel.collapse import DustCollapse  # noqa: E402

POLY = nr.Eos.polytrope(100.0, 2.0)


def exact_shock_tube(left, right, g, xi):
    """Exact relativistic Riemann problem (Marti & Mueller 1994), rarefaction to the left, shock to the right."""
    (rl, pl), (rr, pr) = left, right
    h = lambda r, p: 1 + g / (g - 1) * p / r
    cs = lambda r, p: np.sqrt(g * p / (r * h(r, p)))
    s = np.sqrt(g - 1)

    def fan(p):
        r = rl * (p / pl) ** (1 / g)
        c0, c = cs(rl, pl), cs(r, p)
        A = ((s + c0) / (s - c0) * (s - c) / (s + c)) ** (2 / s)
        return (A - 1) / (A + 1), r

    def shock(p):
        # Taub adiabat for the post-shock enthalpy
        b = (g - 1) * (pr - p) / (g * p)
        hr = h(rr, pr)
        a, bb, cc = 1 + b, -b, hr * (pr - p) / rr - hr**2
        H = (-bb + np.sqrt(bb * bb - 4 * a * cc)) / (2 * a)
        r = g * p / ((g - 1) * (H - 1))
        j = np.sqrt((p - pr) / (hr / rr - H / r))
        V = j * np.sqrt(j * j + rr**2) / (rr**2 + j * j)
        v = (p - pr) / np.sqrt(1 - V * V) / j / (hr + (p - pr) / rr)
        return v, r, V

    ps = brentq(lambda p: fan(p)[0] - shock(p)[0], pr * (1 + 1e-9), pl * (1 - 1e-9), xtol=1e-14)
    vs, r3, (_, r4, V) = *fan(ps), shock(ps)
    c0, c3 = cs(rl, pl), cs(r3, ps)
    head, tail = -c0, (vs - c3) / (1 - vs * c3)
    out = np.empty((3, len(xi)))
    for i, x in enumerate(xi):
        if x < head: out[:, i] = rl, 0, pl
        elif x < tail:
            p = brentq(lambda p: (lambda v, r: (v - cs(r, p)) / (1 - v * cs(r, p)) - x)(*fan(p)), ps, pl)
            v, r = fan(p); out[:, i] = r, v, p
        elif x < vs: out[:, i] = r3, vs, ps
        elif x < V: out[:, i] = r4, vs, ps
        else: out[:, i] = rr, 0, pr
    return out


def shock_error(N):
    left, right, g = (10.0, 13.33), (1.0, 1e-3), 5 / 3
    f = np.linspace(1e5, 1e5 + 1, N + 1)   # a thin shell this large is a plane
    x = nr.centroids(f) - 1e5 - 0.5
    rho, p = (np.where(x < 0, a, b) for a, b in zip(left, right))
    ini = nr.Initial(nr.Eos.polytrope(1, g), f, rho, p / ((g - 1) * rho), 0 * x)
    s = nr.evolve(ini, 0.4, 1, gravity=False, reflect_inner=False)
    ex = exact_shock_tube(left, right, g, x / 0.4)
    return [np.mean(np.abs(a - b)) for a, b in zip((s.rho[-1], s.v[-1], s.p[-1]), ex)], s, x


def test_relativistic_shock_tube():
    e1, _, _ = shock_error(200)
    e2, s, x = shock_error(800)
    k = (x > 0.24) & (x < 0.28)                                  # inside the star region of the exact solution
    assert exact_shock_tube((10.0, 13.33), (1.0, 1e-3), 5 / 3, [0.65])[1, 0] == pytest.approx(0.714, abs=0.001)  # textbook
    assert s.v[-1][k].mean() == pytest.approx(0.7136, abs=0.002)
    assert all(b < 0.4 * a for a, b in zip(e1, e2))              # a 4 times finer grid; jumps allow first order, 1/4
    assert e2[1] < 0.01


def test_tov_star_known_model():
    s = nr.tov(POLY, 1.28e-3)      # the standard test star of numerical relativity
    assert s.M == pytest.approx(1.4002, abs=2e-4) and s.R == pytest.approx(9.586, abs=2e-3)


def test_star_stays_in_equilibrium_and_converges():
    s = nr.tov(POLY, 1.28e-3)
    err = []
    for N in (200, 800):
        o = nr.evolve(s.on_grid(N, r_max=30), 300, 3)
        h = o.history
        assert o.status == "running" and h["mass"][0] == pytest.approx(s.M, rel=20 / N**2 * 10)
        assert np.ptp(h["mass"]) < 1e-8 and np.ptp(h["baryon_mass"]) / h["baryon_mass"][0] < 1e-7
        err.append(np.max(np.abs(h["rho_c"] / 1.28e-3 - 1)))
    assert err[1] < 0.001 and err[1] < 0.35 * err[0]


def test_dust_collapse_matches_oppenheimer_snyder():
    ex, err = DustCollapse(10.0), []
    for N in (400, 800):
        o = nr.evolve(nr.uniform_dust(1.0, 10.0, N), 200, 100)
        assert o.horizon_formed
        eta = np.linspace(0, 3.0, 4000)
        h = o.history
        rho = np.interp(h["tau_center"], ex.tau(eta), ex.density(eta))
        use = rho < 30 * rho[0]
        err.append(np.max(np.abs(h["rho_c"] / rho - 1)[use]))
        assert np.ptp(h["mass"]) < 1e-9
    assert err[1] < 0.02 and err[1] < 0.7 * err[0]


def test_impossible_input_is_refused():
    with pytest.raises(ValueError):
        nr.uniform_dust(1.0, 2.0)
    i = nr.uniform_dust(1.0, 10.0, 100)
    i.rho = i.rho * 6
    with pytest.raises(ValueError):
        nr.evolve(i, 1.0)
    with pytest.raises(ValueError):
        nr.evolve(nr.uniform_dust(), -1.0)


def test_oscillation_frequency():
    """Fundamental radial mode of the standard star: 1442-1450 Hz in the literature (Font et al. 2002)."""
    s = nr.tov(POLY, 1.28e-3)
    o = nr.evolve(s.on_grid(300, r_max=30), 2500, 1, velocity=lambda r: -0.005 * np.sin(np.pi * np.minimum(r / s.R, 1)))
    t = np.linspace(0, 2500, 8192)
    y = np.interp(t, o.history["t"], o.history["rho_c"])
    y = (y - np.polyval(np.polyfit(t, y, 2), t)) * np.hanning(len(t))
    f = np.fft.rfftfreq(16 * len(t), t[1]) / nr.UNITS.time_s
    p = np.abs(np.fft.rfft(y, 16 * len(t)))
    k = (f > 700) & (f < 2500)
    assert f[k][np.argmax(p[k])] == pytest.approx(1446, abs=25)


def test_unstable_star_becomes_a_black_hole():
    s = nr.tov(POLY, 8e-3)                    # beyond the maximum mass: any inward push grows
    o = nr.evolve(s.on_grid(400, r_max=20), 400, 50, velocity=lambda r: -0.01 * np.sin(np.pi * np.minimum(r / s.R, 1)))
    h = o.history
    assert o.horizon_formed and h["alpha_c"][-1] < 0.01
    assert h["r_compact"][-1] == pytest.approx(2 * s.M, rel=0.08)   # all of the star ends up inside
    assert np.ptp(h["mass"]) < 1e-5


def test_unused_einstein_equations_hold():
    s, err = nr.tov(POLY, 1.28e-3), []
    for N in (200, 400):
        dt = 400 / N
        o = nr.evolve(s.on_grid(N, r_max=30), 41, times=[40 - dt, 40, 40 + dt], pressure_factor=0.95)
        r, mom, ang = o.einstein_residual(1)
        k = (r > 1) & (r < 0.8 * s.R)
        err.append([np.sqrt(np.mean(x[k] ** 2)) for x in (mom, ang)])
    assert err[1][0] < 1e-3 and err[1][1] < 1e-4
    assert err[1][0] < 0.35 * err[0][0] and err[1][1] < 0.35 * err[0][1]   # second order


def test_misner_sharp_equation_of_motion():
    """Eq. (1.12) of Misner & Sharp, Phys. Rev. 136, B571 (1964), written for coordinates that move with the fluid:
    D_t U = -Gamma D_r p / (e + p) - (m + 4 pi r^3 p) / r^2, and D_t m = -4 pi r^2 p U.  The solver uses neither form."""
    s, err = nr.tov(POLY, 1.28e-3), []
    for N in (200, 400):
        dt = 200 / N
        o = nr.evolve(s.on_grid(N, r_max=30), 18, times=[15 - dt, 15, 15 + dt], pressure_factor=0.8)
        r, W = o.r, 1 / np.sqrt(1 - o.v**2)
        U, G, al, X = W * o.v / o.X, (W / o.X)[1], o.alpha[1], o.X[1]
        w, v, p = W[1], o.v[1], o.p[1]
        t_ = lambda y: (y[2] - y[0]) / (2 * dt)
        r_ = lambda y: np.gradient(y[1], r)
        Dt, Dr = (lambda y: w * (t_(y) / al + v / X * r_(y))), (lambda y: w * (v / al * t_(y) + r_(y) / X))
        k = (r > 1) & (r < 0.7 * s.R)
        push = -G * Dr(o.p) / (o.rho[1] * (1 + o.eps_th[1]) + p)
        pull = -(o.m[1] + 4 * np.pi * r**3 * p) / r**2
        work = -4 * np.pi * r**2 * p * U[1]
        rms = lambda y: np.sqrt(np.mean(y[k] ** 2))
        err.append((rms(Dt(U) - push - pull) / rms(pull), rms(Dt(o.m) - work) / rms(work)))
        assert rms(push + pull) > 0.05 * rms(pull)      # the star really is out of balance
    print(err)
    assert err[1][0] < 5e-3 and err[1][1] < 1e-2
    assert err[1][0] < 0.4 * err[0][0] and err[1][1] < 0.4 * err[0][1]


def _still_gas(N, r_max, rho, T=1e-9, g=5 / 3):
    f = np.linspace(0, r_max, N + 1)
    r = nr.centroids(f)
    return nr.Initial(nr.Eos.polytrope(1, g), f, rho(r), np.full(N, T / (g - 1)), np.zeros(N)), r


def test_radiation_diffusion():
    """A pulse in a scattering medium spreads as the exact Gaussian with D = 1 / (3 kappa)."""
    k, t0, t = 100.0, 20.0, 40.0
    ini, r = _still_gas(200, 3, lambda r: np.ones_like(r))
    pulse = lambda t: 1e-8 * (t0 / t) ** 1.5 * np.exp(-r**2 * 3 * k / (4 * t))
    ini.E_rad, ini.F_rad = pulse(t0), pulse(t0) * r / (2 * t0)
    o = nr.evolve(ini, t - t0, 1, radiation=nr.Radiation(0.0, 0.0, k), gravity=False)
    assert np.max(np.abs(o.E_rad[-1] - pulse(t))) < 0.01 * pulse(t)[0]


def test_luminosity_of_a_hot_sphere():
    """Homogeneous sphere, 10 optical depths in radius.  The two-moment closure is an approximation: it gives
    7% less light than the exact transfer solution at a sharp edge, whatever the resolution."""
    T, a, k = 1e-9, 1e20, 10.0
    ini, r = _still_gas(400, 5, lambda r: np.where(r < 1, 1.0, 1e-9), T)
    o = nr.evolve(ini, 30, 1, radiation=nr.Radiation(a, k), gravity=False, atmosphere=1e-9)
    L = 4 * np.pi * r**2 * o.F_rad[-1]
    exact = np.pi * a * T**4 * (1 - 1 / (2 * k * k) + (1 / k + 1 / (2 * k * k)) * np.exp(-2 * k))
    assert np.ptp(L[r > 2]) < 0.005 * L[-1]           # steady outside
    assert o.E_rad[-1][0] == pytest.approx(a * T**4, rel=1e-3)
    assert L[-1] == pytest.approx(exact, rel=0.08)


def test_star_that_radiates_loses_exactly_that_mass():
    s = nr.tov(POLY, 1.28e-3)
    o = nr.evolve(s.on_grid(200, r_max=30), 200, 20, radiation=nr.Radiation(100.0, 300.0, 0, 0), history_every=1)
    h = o.history
    lost = np.trapezoid(h["luminosity"], h["t"])
    assert lost > 1e-4 and h["mass"][0] - h["mass"][-1] == pytest.approx(lost, rel=0.01)


def test_solver_terms_are_the_ones_derived_symbolically():
    pytest.importorskip("sage.all")
    from genrel.symbolic import evolution as ev

    assert ev.HEADER.read_text() == ev.header_text(ev.derive())


def test_user_assumptions_to_numerical_solution():
    pytest.importorskip("sage.all")
    from genrel.symbolic import Assumptions, evolve

    system, sim = evolve(Assumptions("dynamic_spherical", "dust", parameters=dict(M=1.0, R0=8.0, t_end=100, N=200)))
    assert system.remaining == 0 and sim.horizon_formed
    for bad in (dict(rho_c=1e-3), dict(rho_c=1e-3, K=100, Gamma=2, speed=1)):
        with pytest.raises(ValueError):
            evolve(Assumptions("dynamic_spherical", "perfect_fluid", parameters=bad))


def test_orbit_and_light_in_a_numerical_spacetime():
    """Outside a collapsing dust ball the numerical metric must act like Schwarzschild's (Birkhoff)."""
    core = pytest.importorskip("genrel._core")
    o = nr.evolve(nr.uniform_dust(1.0, 8.0, 800, r_max=40), 60, 200)
    spec = o.metric_spec()
    x, v = [14.0, 0.0, 0.0], [0.0, 0.33, 0.0]
    cfg = core.IntegratorConfig()
    cfg.t_max, cfg.dt_sample, cfg.max_samples = 60.0, 1.0, 100
    (y,), _ = core.integrate(spec, [core.state_from_velocity(spec, x, v)], cfg)
    # the same orbit from the areal-coordinate Schwarzschild geodesic equations
    from scipy.integrate import solve_ivp

    f0 = 1 - 2 / 14
    ut = 1 / np.sqrt(f0 - 0.33**2)
    E, L = f0 * ut, 14 * 0.33 * ut
    rhs = lambda t, s: [s[1] * (1 - 2 / s[0]) / E, (-1 / s[0]**2 + L * L * (1 / s[0]**3 - 3 / s[0]**4)) * (1 - 2 / s[0]) / E,
                        L / s[0]**2 * (1 - 2 / s[0]) / E]
    s = solve_ivp(rhs, (0, 60), [14, 0, 0], rtol=1e-11, atol=1e-13, dense_output=True).sol
    S = np.array(y.states)
    t, r = S[:, 0], np.hypot(S[:, 1], S[:, 2])
    k = t < 59
    assert k.sum() > 30 and np.max(np.abs(r[k] - s(t[k])[0])) < 2e-3
