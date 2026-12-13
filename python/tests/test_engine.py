# SPDX-License-Identifier: GPL-3.0-or-later
"""The C++ engine through the Python bindings."""
import math

import numpy as np
import pytest

genrel = pytest.importorskip("genrel")
if genrel._core is None:
    pytest.skip("genrel._core not built", allow_module_level=True)

astropy = pytest.importorskip("astropy")
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM, LambdaCDM

REL = 1e-6


def _ours(H0, Om, Or, Ok=0.0):
    p = genrel.CosmoParams()
    p.H0, p.Om, p.Or, p.Ok = H0, Om, Or, Ok
    return genrel.Background(p)


@pytest.mark.parametrize("z", [0.1, 0.5, 1.0, 3.0, 10.0])
def test_flat_lcdm_vs_astropy(z):
    ref = FlatLambdaCDM(H0=67.66, Om0=0.3111, Tcmb0=2.7255, Neff=3.046, m_nu=0 * u.eV)
    bg = _ours(67.66, 0.3111, ref.Ogamma0 + ref.Onu0)
    assert bg.age_Gyr() == pytest.approx(ref.age(0).to(u.Gyr).value, rel=REL)
    assert bg.comoving_distance(z) == pytest.approx(ref.comoving_distance(z).to(u.Mpc).value, rel=REL)
    assert bg.luminosity_distance(z) == pytest.approx(ref.luminosity_distance(z).to(u.Mpc).value, rel=REL)
    assert bg.angular_diameter_distance(z) == pytest.approx(ref.angular_diameter_distance(z).to(u.Mpc).value, rel=REL)
    assert bg.lookback(z) * genrel.MPC_TO_GYR == pytest.approx(ref.lookback_time(z).to(u.Gyr).value, rel=REL)
    assert bg.H(1 / (1 + z)) * 299792.458 == pytest.approx(ref.H(z).value, rel=REL)


@pytest.mark.parametrize("Ode", [0.6, 0.75])  # open and closed
def test_curved_lcdm_vs_astropy(Ode):
    ref = LambdaCDM(H0=70, Om0=0.3, Ode0=Ode, Tcmb0=0)
    bg = _ours(70, 0.3, 0.0, Ok=1 - 0.3 - Ode)
    for z in (0.5, 2.0):
        assert bg.transverse_comoving_distance(z) == pytest.approx(
            ref.comoving_transverse_distance(z).to(u.Mpc).value, rel=REL)
    assert bg.age_Gyr() == pytest.approx(ref.age(0).to(u.Gyr).value, rel=REL)


def test_geodesic_redshift_matches_scale_factor():
    spec = genrel.MetricSpec("flrw", 0.0, 0.0)
    bg = genrel.Background(spec.cosmo)
    z, t0 = 2.0, bg.age()
    te = bg.t_of_a(1 / (1 + z))
    spec.t_min, spec.t_max = 0.5 * te, 1.2 * t0
    chi = bg.comoving_distance(z)
    y0 = genrel.state_from_velocity(spec, [chi, 0, 0], [-1, 0, 0], 0.0, te)
    cfg = genrel.IntegratorConfig()
    cfg.dt_sample = (t0 - te) / 500
    cfg.max_samples = 502
    cfg.t_max = t0 + 1.5 * cfg.dt_sample
    cfg.hmax, cfg.r_escape, cfg.rtol, cfg.atol = 20, 1e7, 1e-12, 1e-12
    (tr,), sec = genrel.integrate(spec, [y0], cfg, mu2=[0.0])
    s = tr.states
    assert s[500, 0] == pytest.approx(t0, rel=1e-12)
    assert abs(s[500, 1]) / chi < 1e-7                      # arrives at the observer today
    assert s[0, 4] / s[500, 4] == pytest.approx(1 + z, rel=1e-9)  # E_emit / E_obs = 1 + z


def test_kerr_isco_and_orbit():
    assert genrel.kerr.isco(1, 0.0) == pytest.approx(6.0)
    assert genrel.kerr.isco_numeric(1, 0.9) == pytest.approx(genrel.kerr.isco(1, 0.9), rel=1e-8)
    spec = genrel.MetricSpec("kerr", 1.0, 0.9)
    E, L, Q = genrel.kerr.constants_from_pei(1, 0.9, 8.0, 0.3, 0.5)
    y0 = genrel.state_from_constants(spec, E, L, Q, 1.0, 8.0, math.pi / 2)
    cfg = genrel.IntegratorConfig()
    cfg.t_max, cfg.dt_sample, cfg.max_samples = 2000, 1.0, 2002
    cfg.rtol, cfg.atol = 1e-12, 1e-14
    (tr,), _ = genrel.integrate(spec, [y0], cfg)
    inv = np.array([genrel.invariants(spec, list(y)) for y in tr.states[::50]])
    assert np.max(np.abs(inv[:, 0] + 0.5)) < 1e-9
    assert np.max(np.abs(inv[:, 3] - Q)) / Q < 1e-8


def test_hdf5_roundtrip(tmp_path):
    spec = genrel.MetricSpec("schwarzschild", 1.0, 0.0)
    y0 = genrel.state_from_velocity(spec, [20, 0, 0], [0, 0.2, 0], 1.0)
    cfg = genrel.IntegratorConfig()
    cfg.t_max, cfg.dt_sample, cfg.max_samples = 100, 1.0, 102
    trs, _ = genrel.integrate(spec, [y0], cfg, labels=["orbit"])
    path = str(tmp_path / "x.h5")
    genrel.write_trajectories(path, spec, trs, "test", "roundtrip")
    spec2, trs2, title = genrel.read_trajectories(path)
    assert title == "roundtrip" and spec2.name == "schwarzschild"
    assert np.array_equal(trs2[0].states, trs[0].states)


def test_raytrace_schwarzschild_shadow_size():
    spec = genrel.MetricSpec("schwarzschild", 1.0, 0.0)
    cam = genrel.camera_at(spec, 30.0, 90.0, 0.0, 40.0, 401, 401)
    sc = genrel.SceneSpec()
    sc.disk = False
    img = genrel.raytrace(spec, cam, sc)
    row = img["cls"][200]
    width = (row == 0).sum()                      # captured pixels across the centre row
    tan_half = math.tan(math.radians(20.0))
    alpha = math.asin(math.sqrt(27.0) / 30 * math.sqrt(1 - 2 / 30.0))
    expect = 2 * math.tan(alpha) / tan_half * 401 / 2
    assert abs(width - expect) <= 2               # within a pixel on each side
