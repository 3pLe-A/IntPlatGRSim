# SPDX-License-Identifier: GPL-3.0-or-later
"""Forward model checks for genrel.gw (runs in the GW conda env)."""
import os

import numpy as np
import pytest

lal = pytest.importorskip("lal")
pytest.importorskip("lalsimulation")
from genrel.gw import detectors as det, waveforms as wf

os.environ.setdefault("LAL_DATA_PATH", os.path.expanduser("~/genrel-deps/lal_data"))
MSUN_S = 4.925490947641267e-06  # G Msun / c^3
MPC_M = 3.0856775814913673e22


def test_antenna_patterns_match_lal():
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(300):
        ra, dec, psi = rng.uniform(0, 2 * np.pi), np.arcsin(rng.uniform(-1, 1)), rng.uniform(0, np.pi)
        gps = 1.2e9 + rng.uniform(0, 1e6)
        for ifo in ("H1", "L1", "V1", "K1"):
            a, b = det.antenna(ifo, ra, dec, psi, gps), det.antenna_independent(ifo, ra, dec, psi, gps)
            worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
    assert worst < 1e-6  # LAL stores the response tensor in single precision


def test_light_travel_delays():
    # H1-L1 baseline is 10.0 ms; any delay difference must be within it.
    rng = np.random.default_rng(4)
    for _ in range(200):
        ra, dec = rng.uniform(0, 2 * np.pi), np.arcsin(rng.uniform(-1, 1))
        d = det.delay("H1", ra, dec, 1.2e9) - det.delay("L1", ra, dec, 1.2e9)
        assert abs(d) <= 0.0101


def _sxs_peak():
    sxs = pytest.importorskip("sxs")
    h = sxs.load("SXS:BBH:1132").h
    return float(np.max(np.abs(h.data[:, h.index(2, 2)])))


@pytest.mark.parametrize("appx", ["SEOBNRv5PHM", "NRSur7dq4", "IMRPhenomTPHM"])
def test_peak_h22_vs_sxs(appx):
    """q = 1, non-spinning: peak |r h22 / M| of each model vs the SXS:BBH:1132 simulation."""
    ref = _sxs_peak()
    M, D = 60.0, 100.0
    b = wf.Binary(m1=M / 2, m2=M / 2, distance=D, iota=0.0, phase=0.0)
    t, hlm = wf.modes(b, appx, 4096 * 2, 20.0)
    peak = np.max(np.abs(hlm[(2, 2)])) * D * MPC_M / (M * MSUN_S * 299792458.0)
    print(f"{appx}: peak |r h22/M| = {peak:.4f} (SXS {ref:.4f})")
    assert abs(peak / ref - 1) < 0.02


def test_model_mismatches_gw150914_like():
    b = wf.Binary(m1=38, m2=31, chi1=(0.2, 0.1, 0.25), chi2=(-0.1, 0.2, 0.1), distance=440, iota=2.6)
    out = {}
    for appx in ("IMRPhenomXPHM", "SEOBNRv5PHM", "NRSur7dq4"):
        t, hp, hc = wf.polarizations(b, appx, 4096, 20.0)
        out[appx] = hp
    mm = {f"{a} vs {c}": wf.mismatch(out[a], out[c], 4096) for a, c in
          (("IMRPhenomXPHM", "SEOBNRv5PHM"), ("IMRPhenomXPHM", "NRSur7dq4"), ("SEOBNRv5PHM", "NRSur7dq4"))}
    print(mm)
    assert all(v < 0.05 for v in mm.values())  # state-of-the-art models agree to a few percent


def test_noise_psd_and_snr():
    srate, T = 2048, 64.0
    n = det.colored_noise("H1", T, srate, seed=1)
    from scipy.signal import welch
    f, P = welch(n, fs=srate, nperseg=4 * srate)
    sel = (f > 30) & (f < 500)
    ratio = np.median(P[sel] / det.psd("H1", f[sel]))
    assert abs(ratio - 1) < 0.05
    b = wf.Binary(distance=1000.0, iota=0.4)
    t, hp, hc = wf.polarizations(b, "IMRPhenomXPHM", srate, 20.0)
    grid, h = wf.project(b, t, hp, hc, ("H1",), srate, duration=T, post=4.0)
    rho = det.optimal_snr(h["H1"], srate, "H1")
    mf = det.matched_filter_snr(h["H1"] + n, h["H1"], srate, "H1")
    print(f"optimal SNR {rho:.2f}, matched-filter SNR in noise {mf:.2f}")
    assert abs(mf - rho) < 3.5  # fluctuates by ~1 sigma around the optimal value


def test_eccentricity_is_never_ignored():
    import pytest
    from dataclasses import replace
    b = wf.Binary(m1=36, m2=29, ecc=0.3)
    for ap in ("IMRPhenomXPHM", "SEOBNRv5PHM", "NRSur7dq4"):
        with pytest.raises(ValueError, match="eccentricity"):
            wf.polarizations(b, ap)
    e, c = (wf.polarizations(x, "SEOBNRv5EHM")[1] for x in (b, replace(b, ecc=0.0)))
    assert wf.mismatch(e, c, 4096) > 0.05  # eccentricity visibly changes the signal


def test_projection_is_band_limited_and_warns_when_cutting():
    import pytest
    fs, b = 4096, wf.Binary()
    t = np.arange(-4 * fs, fs // 2) / fs
    for f in (500.0, 1500.0):
        pulse = lambda x: np.sin(2 * np.pi * f * x) * np.exp(-((x + 1.0) ** 2) / 0.05)
        g, o = wf.project(b, t, pulse(t), 0 * t, ("H1",), fs)
        x = g - b.tc - np.array([det.delay("H1", b.ra, b.dec, s) for s in g[:: fs // 4]]).repeat(fs // 4)
        fp = det.antenna("H1", b.ra, b.dec, b.psi, b.tc - 1.0)[0]
        assert np.linalg.norm(o["H1"] - fp * pulse(x)) < 2e-3 * np.linalg.norm(o["H1"])
    with pytest.warns(RuntimeWarning, match="raise duration"):
        wf.project(b, np.arange(-60 * fs, fs) / fs, np.ones(61 * fs), np.ones(61 * fs), ("H1",), fs)
    with pytest.warns(RuntimeWarning, match="Nyquist"):
        wf.polarizations(wf.Binary(m1=1.4, m2=1.4), "IMRPhenomXPHM", 4096, 200.0)


def test_glitch_is_not_a_signal():
    fs, T = 4096, 16
    t, hp, _ = wf.polarizations(wf.Binary(), "IMRPhenomXPHM", fs, 20.0)
    h = np.zeros(T * fs)
    n = min(len(hp), 8 * fs)
    h[10 * fs - n:10 * fs] = hp[-n:]
    s0 = det.optimal_snr(h, fs, "H1")
    x = (np.arange(T * fs) - 6 * fs) / fs
    g = np.sin(2 * np.pi * 150 * x) * np.exp(-(x / 0.01) ** 2)
    g *= 100 / det.optimal_snr(g, fs, "H1")
    chi2 = []
    for seed in range(12):
        noise = det.colored_noise("H1", T, fs, seed)
        a = det.trigger(noise + 20 * h / s0, h, fs, "H1")
        b = det.trigger(noise + g, h, fs, "H1")
        chi2.append(a["chi2"])
        assert a["snr_reweighted"] > 0.85 * a["snr"] and abs(a["snr"] - 20) < 4
        assert b["snr"] > 30 and b["snr_reweighted"] < 8  # the plain SNR alone would call this a detection
        assert a["snr"] == pytest.approx(det.matched_filter_snr(noise + 20 * h / s0, h, fs, "H1"), rel=1e-9)
    # chi2 per degree of freedom: mean 1, standard deviation sqrt(2 / 30) for a signal in Gaussian noise
    assert abs(np.mean(chi2) - 1) < 4 * np.sqrt(2 / 30 / 12)


def test_tides_follow_the_leading_order_phase():
    """Tides advance the phase by -(39/2) Lambda_tilde x^5 * 3/(128 eta) x^-5/2 (Flanagan & Hinderer)."""
    b = wf.Binary(1.4, 1.4, iota=0.0, distance=100, f_ref=40.0)
    with pytest.raises(ValueError):
        wf.polarizations(wf.Binary(1.4, 1.4, lambda1=400, lambda2=400), "IMRPhenomXPHM", 8192, 40)
    with pytest.raises(ValueError):
        wf.polarizations(wf.Binary(1.4, 1.4, lambda1=-1), "IMRPhenomXP_NRTidalv3", 8192, 40)
    with pytest.warns(RuntimeWarning, match="-0.8"):
        wf._check(wf.Binary(30, 30, chi1=(0, 0, -0.9)), "IMRPhenomXPHM", 4096)
    phase = {}
    f = np.linspace(40.0, 120.0, 200)
    import lalsimulation as ls
    for lam in (0.0, 400.0):
        c = wf.Binary(1.4, 1.4, distance=100, iota=0.0, f_ref=40.0, lambda1=lam, lambda2=lam)
        h, _ = ls.SimInspiralChooseFDWaveform(
            1.4 * lal.MSUN_SI, 1.4 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, 100e6 * lal.PC_SI, 0, 0, 0, 0, 0, 1 / 256, 30.0, 2048.0,
            40.0, wf._lal_dict(c), ls.GetApproximantFromString("IMRPhenomXP_NRTidalv3"))
        ff = np.arange(h.data.length) * h.deltaF
        on = (ff > 35) & (ff < 125)
        phase[lam] = np.interp(f, ff[on], np.unwrap(np.angle(h.data.data[on])))
    d = phase[400.0] - phase[0.0]
    x = (np.pi * 2.8 * MSUN_S * f) ** (2 / 3)
    lo = 3 / (128 * 0.25) * 39 / 2 * 400 * x ** 2.5
    # a time and a phase shift are free
    A = np.vstack([np.ones_like(f), f]).T
    fit = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    ratio = np.dot(fit(d), fit(lo)) / np.dot(fit(lo), fit(lo))
    assert 0.8 < abs(ratio) < 1.4


def test_model_error_and_combination():
    e = wf.model_error(wf.Binary(), ("IMRPhenomXPHM", "IMRPhenomTPHM", "NoSuchModel"))
    assert 0 < e["worst"] < 0.02 and e["snr_limit"] > 10 and list(e["failed"]) == ["NoSuchModel"]
    from genrel.gw.pe import combine_models
    rng = np.random.default_rng(1)
    s = {"good": rng.normal(0, 1, (4000, 1)), "bad": rng.normal(3, 1, (4000, 1))}
    lnz = {"good": 0.0, "bad": 0.0}
    same = {k: np.full((4000, 2), 0.01) for k in s}
    x, p, ess = combine_models(s, lnz, same)
    assert p["good"] == pytest.approx(0.5) and ess == pytest.approx(8000)
    better = {k: np.tile([0.001, 0.01], (4000, 1)) for k in s}
    x, p, _ = combine_models(s, lnz, better)
    assert p["good"] == pytest.approx(1 / (1 + 1e-4)) and abs(x.mean()) < 0.1
    # evidence still counts: e^12 against 10^4
    _, p, _ = combine_models(s, {"good": 0.0, "bad": 12.0}, better)
    assert p["bad"] == pytest.approx(np.exp(12) / (np.exp(12) + 1e4), rel=1e-6)


def test_reweighting_moves_samples_to_the_new_model():
    """Samples of N(0, 1) turned into N(0.5, 0.8): mean, width, evidence and effective number are known exactly."""
    from genrel.gw import pe
    x = np.random.default_rng(1).standard_normal(200000)
    old, new = -x**2 / 2, -((x - 0.5) ** 2) / (2 * 0.8**2)
    keep, lnz, ess = pe.reweight(old, new)
    assert np.mean(x[keep]) == pytest.approx(0.5, abs=0.01) and np.std(x[keep]) == pytest.approx(0.8, abs=0.01)
    assert lnz == pytest.approx(np.log(0.8), abs=0.01)
    r = np.exp(new - old)
    assert ess == pytest.approx(r.sum() ** 2 / (r**2).sum(), rel=1e-9) and 0.5 * x.size < ess < x.size
    with pytest.raises(ValueError):
        pe.reweight(old, np.full(x.size, -np.inf))


def test_marginal_likelihood_ignores_the_conventions():
    """Shifting a signal's phase or time by a grid step must not change the likelihood; the true point must win."""
    pytest.importorskip("bilby")
    from gwpy.frequencyseries import FrequencySeries
    from gwpy.timeseries import TimeSeries

    from genrel.gw import pe
    gps = 1126259462.0
    rng = np.random.default_rng(2)
    strain = {i: TimeSeries(rng.normal(0, 1e-23 * np.sqrt(2048), 8 * 4096), t0=gps - 4, sample_rate=4096, name=i) for i in ("H1", "L1")}
    psds = {i: FrequencySeries(np.full(8193, 1e-46), df=0.25) for i in strain}
    p = dict(chirp_mass=30.0, mass_ratio=0.8, a_1=0.3, a_2=0.1, tilt_1=0.5, tilt_2=1.0, phi_12=0.3, phi_jl=0.4, theta_jn=0.6,
             luminosity_distance=400.0, ra=1.0, dec=0.3, psi=0.5, phase=1.0, geocent_time=gps)
    L = pe.MarginalLikelihood(gps, strain, psds, "IMRPhenomXPHM", n_phase=4, n_azimuth=2)
    for ifo in L.ifos:
        ifo.strain_data.frequency_domain_strain = ifo.get_detector_response(L.wg.frequency_domain_strain(p), p)
    best = L(p)
    assert best > 50
    assert L(dict(p, phase=1.0 + np.pi / 2)) == pytest.approx(best, abs=1e-6)
    assert L(dict(p, phi_jl=0.4 + np.pi)) == pytest.approx(best, abs=1e-6)
    assert L(dict(p, geocent_time=gps + 0.005)) == pytest.approx(best, abs=0.2)
    assert L(dict(p, chirp_mass=33.0)) < best - 5
