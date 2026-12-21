# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions from the stress campaign: impossible input is refused, limits give the right physics."""
import math

import numpy as np
import pytest

import genrel
from genrel import _core as c


def spec(name="kerr", M=1.0, a=0.0, **k):
    s = c.MetricSpec(name, M, a)
    for q, v in k.items():
        setattr(s, q, v)
    return s


def cfg(t=10.0, **k):
    o = c.IntegratorConfig()
    o.t_max, o.max_samples, o.dt_sample = t, 2, t
    for q, v in k.items():
        setattr(o, q, v)
    return o


OK = [0, 10, 0, 0, -1, 0, 0.2, 0]


@pytest.mark.parametrize("s", [spec(a=1.1), spec(a=-1.0000001), spec(M=0.0), spec("schwarzschild", -1.0), spec(a=float("nan")),
                               spec("constant_density_star", R=2.25), spec("constant_density_star", R=float("nan")),
                               spec("schwarzschild_de_sitter", Lambda=1 / 9), spec("kasner", kasner=[0.5, 0.5, 0.5]), spec("flrw")])
def test_impossible_spacetimes_are_refused(s):
    with pytest.raises(ValueError):
        c.integrate(s, [OK], cfg(), [], [1.0], "cpu")
    if s.name in ("kerr", "schwarzschild"):
        with pytest.raises(ValueError):
            c.state_from_constants(s, 0.95, 3.0, 0.0, 1.0, 10.0, math.pi / 2)


@pytest.mark.parametrize("state", [[float("nan")] + OK[1:], [0, float("inf")] + OK[2:], OK[:7], []])
def test_bad_states_are_refused(state):
    with pytest.raises(ValueError):
        c.integrate(spec(), [state], cfg(), [], [1.0], "cpu")
    if len(state) != 8:
        with pytest.raises(ValueError):
            c.invariants(spec(), state)


@pytest.mark.parametrize("k", [dict(rtol=0.0), dict(rtol=-1.0), dict(t=float("nan")), dict(dt_sample=0.0), dict(max_samples=-1), dict(hmax=0.0)])
def test_bad_integrator_settings_are_refused(k):
    with pytest.raises(ValueError):
        c.integrate(spec(), [OK], cfg(**k), [], [1.0], "cpu")
    with pytest.raises(ValueError):
        c.integrate(spec(), [OK], cfg(), [], [1.0], "tpu")


def test_step_count_does_not_depend_on_the_unit_of_length():
    n = []
    for M in (1.0, 1e3, 1e6):
        s = spec(M=M, a=0.7 * M)
        E, L, _ = c.kerr.constants_from_pei(1.0, 0.7, 10.0, 0.2, 0.0)
        y = c.state_from_constants(s, E, L * M, 0.0, 1.0, 10.0 * M, math.pi / 2)
        tr, _ = c.integrate(s, [y], cfg(1000 * M, r_escape=1e3 * M), [], [1.0], "cpu")
        assert tr[0].status == "time_limit"
        n.append(tr[0].steps)
    assert max(n) < 1.3 * min(n)


def test_prograde_means_positive_angular_momentum_for_either_spin():
    assert c.kerr.isco(1.0, -0.9, True) == pytest.approx(c.kerr.isco(1.0, 0.9, False))
    assert c.kerr.isco(1.0, -0.9, True) == pytest.approx(c.kerr.isco_numeric(1.0, -0.9, True), rel=1e-4)


@pytest.mark.parametrize("a", [1.0, -0.9, -1.0])
def test_disk_images_are_finite_at_extreme_spin(a):
    s, o = spec(a=a), c.SceneSpec()
    d = c.raytrace(s, c.camera_at(s, 50, 75, 0, 40, 64, 36), o)
    m = d["cls"] == 2
    assert np.isfinite(d["rgb"]).all() and m.any() and (d["redshift"][m] > 0).all()


@pytest.mark.parametrize("k", [dict(width=0), dict(fov_deg=180.0), dict(fov_deg=float("nan")), dict(up=[-1, 0, 0])])
def test_impossible_cameras_are_refused(k):
    s = spec(a=0.5)
    cam = c.camera_at(s, 20, 90, 0, 30, 16, 9)
    for q, v in k.items():
        setattr(cam, q, v)
    with pytest.raises(ValueError):
        c.raytrace(s, cam)


def cosmo(**k):
    p = genrel.CosmoParams()
    for q, v in k.items():
        setattr(p, q, v)
    return p


def test_event_horizon_for_other_dark_energies():
    from scipy.integrate import quad

    p = cosmo(w0=-0.5)
    b, h = genrel.Background(p), p.H0 / 299792.458
    E = lambda a: math.sqrt(p.Or / a**4 + p.Om / a**3 + p.Ode * a**-1.5)
    ref = quad(lambda u: math.exp(-u) / E(math.exp(u)), 0, 120, epsrel=1e-11, limit=500)[0] / h
    assert b.event_horizon(1.0) == pytest.approx(ref, rel=1e-7)
    assert math.isinf(genrel.Background(cosmo(w0=-0.9, wa=-0.5)).event_horizon(1.0))  # dark energy decays away
    assert math.isinf(genrel.Background(cosmo(Om=1.0, Or=0.0)).event_horizon(1.0))


def test_recollapsing_dust_follows_the_cycloid():
    p = cosmo(Om=2.0, Or=0.0, Ok=-1.0)
    b, h = genrel.Background(p), p.H0 / 299792.458
    assert b.a_turnaround() == pytest.approx(2.0, rel=1e-9)
    assert b.age() * h == pytest.approx(math.pi / 2 - 1, rel=1e-10)
    with pytest.raises(IndexError):
        b.t_of_a(2.5)


def test_background_domain():
    b = genrel.Background(cosmo(Om=1.0, Or=0.0))
    assert b.a_of_t(b.t_of_a(1e-13)) == pytest.approx(1e-13, rel=1e-9)  # before the table, no radiation
    for f in (lambda: b.t_of_a(-1.0), lambda: b.t_of_a(0.0), lambda: b.a_of_t(-1.0), lambda: b.comoving_distance(-2.0), lambda: b.t_of_a(float("nan"))):
        with pytest.raises(IndexError):
            f()
    for k in (dict(H0=-70.0), dict(H0=0.0), dict(Om=float("nan")), dict(w0=float("inf"))):
        with pytest.raises(ValueError):
            genrel.Background(cosmo(**k))


def test_calls_after_finalize_raise_instead_of_aborting():
    import subprocess
    import sys

    code = ("from genrel import _core as c\nc.finalize()\nn = 0\n"
            "for f in (lambda: c.integrate(c.MetricSpec('kerr'), [[0,10,0,0,-1,0,.2,0]], c.IntegratorConfig()),"
            " lambda: c.raytrace(c.MetricSpec('kerr'), c.CameraSpec()), c.initialize):\n"
            "    try: f()\n    except RuntimeError: n += 1\nassert n == 3")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_long_orbits_stay_in_phase():
    """Conserving H and L_z in every step: compare the position after 10^5 M with a run at rtol 1e-13."""
    S = genrel.MetricSpec("kerr", 1.0, 0.9)
    y = genrel.state_from_constants(S, *genrel.kerr.constants_from_pei(1, 0.9, 10.0, 0.3, 0.4), 1.0, 10.0, np.pi / 2)
    end = {}
    for rtol, project in ((1e-13, False), (1e-13, True), (1e-10, False), (1e-10, True)):
        c = genrel.IntegratorConfig()
        c.t_max, c.dt_sample, c.max_samples, c.rtol, c.atol, c.project = 1e5, 1e4, 12, rtol, rtol * 1e-2, project
        end[rtol, project] = genrel.integrate(S, [y], c)[0][0].states[10, 1:4]
    err = lambda k: np.linalg.norm(end[k] - end[1e-13, True])
    assert err((1e-13, False)) < 1e-5
    assert err((1e-10, True)) < 0.1 * err((1e-10, False)) and err((1e-10, True)) < 1e-4


def test_orbits_through_a_star_keep_their_energy():
    """The integrator stops on the surface, where the density jumps, instead of stepping across it."""
    S = genrel.MetricSpec("constant_density_star", 1.0)
    S.R = 4.0
    y = genrel.state_from_velocity(S, [8, 0, 0], [0, 0.01, 0], 1.0)
    end = {}
    for rtol in (1e-9, 1e-10, 1e-13):
        c = genrel.IntegratorConfig()
        c.t_max, c.dt_sample, c.max_samples, c.rtol, c.atol, c.project = 1e4, 1e3, 12, rtol, rtol * 1e-2, False
        s = genrel.integrate(S, [y], c)[0][0].states
        assert max(abs(genrel.invariants(S, list(x))[0] + 0.5) for x in s) < 20 * rtol * 1e2
        end[rtol] = s[10, 1:4]
    e9, e10 = (np.linalg.norm(end[t] - end[1e-13]) for t in (1e-9, 1e-10))
    assert e10 < 0.3 * e9 and e10 < 1e-3


def test_light_crosses_the_equator_of_a_closed_universe():
    p = c.CosmoParams()
    p.Ok = -0.3
    b = c.Background(p)
    k = 0.3 * (p.H0 / 299792.458) ** 2
    te, t0 = b.t_of_a(1 / 1001), b.age()
    chi = b.comoving_distance(1000.0)
    assert np.sqrt(k) * chi > np.pi / 2  # beyond the equator
    s = spec("flrw", 0.0)
    s.cosmo, s.t_min, s.t_max, s.stereographic = p, te / 2, t0, True
    y = c.state_from_velocity(s, [0, 0, 0], [1, 0, 0], 0.0, te)
    o = cfg(t0, dt_sample=t0 - te, r_escape=1e9, hmax=50.0, h0=1e-3, rtol=1e-12, atol=1e-14)
    x = c.integrate(s, [y], o, [], [0.0])[0][0].states
    assert x[0, 4] / x[-1, 4] == pytest.approx(1001, rel=1e-6)
    assert 2 * np.arctan(np.sqrt(k) * x[-1, 1] / 2) / np.sqrt(k) == pytest.approx(chi, rel=1e-5)
