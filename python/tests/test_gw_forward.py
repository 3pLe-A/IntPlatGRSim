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
