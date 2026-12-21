# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact-binary waveforms from established models (no re-implementation):

* IMRPhenomXPHM, NRSur7dq4, SEOBNRv4PHM ... through LALSimulation (GPL-2+);
* SEOBNRv5PHM through pySEOBNR (GPL-3);
* spin-weighted spherical harmonics from LAL.

Masses are detector-frame solar masses, distances in Mpc, angles in radians.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import lal
import lalsimulation as lalsim

from . import detectors as det


@dataclass
class Binary:
    m1: float = 36.0
    m2: float = 29.0
    chi1: tuple = (0.0, 0.0, 0.0)
    chi2: tuple = (0.0, 0.0, 0.0)
    distance: float = 410.0       # Mpc (luminosity)
    iota: float = 2.7             # inclination of L (at f_ref) to the line of sight
    phase: float = 0.0
    ra: float = 1.95
    dec: float = -1.27
    psi: float = 0.8
    tc: float = 1126259462.4      # GPS time of the merger at the geocentre
    ecc: float = 0.0
    f_ref: float = 20.0
    lambda1: float = 0.0          # tidal deformability of body 1 (0 for a black hole)
    lambda2: float = 0.0

    @property
    def mchirp(self):
        return (self.m1 * self.m2) ** 0.6 / (self.m1 + self.m2) ** 0.2

    @property
    def q(self):
        return min(self.m1, self.m2) / max(self.m1, self.m2)

    @property
    def chi_eff(self):
        return (self.m1 * self.chi1[2] + self.m2 * self.chi2[2]) / (self.m1 + self.m2)


def _check(b: Binary, approximant, srate):
    """Refuse parameters the model would silently ignore; warn when the merger cannot be sampled."""
    if not 0 <= b.ecc < 1:
        raise ValueError("eccentricity must satisfy 0 <= e < 1")
    if b.ecc and approximant not in ECCENTRIC:
        raise ValueError(f"{approximant} is a quasi-circular model and would ignore the eccentricity e = {b.ecc}; "
                         f"use one of {ECCENTRIC}")
    if min(b.lambda1, b.lambda2) < 0:
        raise ValueError("tidal deformabilities must be >= 0")
    if (b.lambda1 or b.lambda2) and approximant not in TIDAL:
        raise ValueError(f"{approximant} would ignore the tidal deformability; use one of {TIDAL}")
    if approximant.startswith("IMRPhenomX") and min(b.chi1[2], b.chi2[2]) < -0.8:
        warnings.warn(f"{approximant} drifts from other models for aligned spins below -0.8 (mismatch up to 8%); "
                      "SEOBNRv5PHM and IMRPhenomTPHM agree with each other there", RuntimeWarning, stacklevel=3)
    if b.q < 0.05 and not approximant.startswith("EccentricFD"):
        warnings.warn(f"mass ratio 1/{1 / b.q:.0f}: no comparable-mass model is calibrated to numerical relativity here; "
                      "models differ by 10-19% at 1/100", RuntimeWarning, stacklevel=3)
    f_ring = 0.085 / ((b.m1 + b.m2) * lal.MTSUN_SI)  # ~ (2,2) ringdown of a remnant with spin 0.7
    if f_ring > srate / 2:
        warnings.warn(f"the merger-ringdown (~{f_ring:.0f} Hz) lies above the Nyquist frequency {srate / 2:.0f} Hz "
                      "and is missing from the waveform; raise srate", RuntimeWarning, stacklevel=3)


# Models that really use Binary.ecc (the eccentricity at f_min, with zero relativistic anomaly).
ECCENTRIC = ("SEOBNRv5EHM",)
# Models that use lambda1 and lambda2 (neutron stars).
TIDAL = ("IMRPhenomXP_NRTidalv3", "IMRPhenomXAS_NRTidalv3", "IMRPhenomXP_NRTidalv2", "IMRPhenomD_NRTidalv2")


def _lal_dict(b: Binary):
    pars = lal.CreateDict()
    if b.lambda1 or b.lambda2:
        lalsim.SimInspiralWaveformParamsInsertTidalLambda1(pars, b.lambda1)
        lalsim.SimInspiralWaveformParamsInsertTidalLambda2(pars, b.lambda2)
    return pars


def _seob_params(b: Binary, approximant, srate, f_min):
    extra = {"eccentricity": b.ecc, "rel_anomaly": 0.0} if approximant in ECCENTRIC else {}
    return extra | {
        "mass1": b.m1, "mass2": b.m2,
        "spin1x": b.chi1[0], "spin1y": b.chi1[1], "spin1z": b.chi1[2],
        "spin2x": b.chi2[0], "spin2y": b.chi2[1], "spin2z": b.chi2[2],
        "distance": b.distance, "inclination": b.iota, "phi_ref": b.phase,
        "f22_start": f_min, "f_ref": b.f_ref, "deltaT": 1.0 / srate, "approximant": approximant,
    }


def polarizations(b: Binary, approximant="IMRPhenomXPHM", srate=4096, f_min=20.0):
    """Time-domain (t, h+, hx) in the source frame; t = 0 at the waveform peak."""
    _check(b, approximant, srate)
    if approximant.startswith("SEOBNRv5"):
        from pyseobnr.generate_waveform import GenerateWaveform
        hp, hc = GenerateWaveform(_seob_params(b, approximant, srate, f_min)).generate_td_polarizations()
    else:
        pars = _lal_dict(b)
        hp, hc = lalsim.SimInspiralChooseTDWaveform(
            b.m1 * lal.MSUN_SI, b.m2 * lal.MSUN_SI, *b.chi1, *b.chi2, b.distance * 1e6 * lal.PC_SI, b.iota, b.phase,
            0.0, b.ecc, 0.0, 1.0 / srate, f_min, b.f_ref, pars, lalsim.GetApproximantFromString(approximant))
    t = float(hp.epoch) + np.arange(hp.data.length) * hp.deltaT
    return t, hp.data.data.copy(), hc.data.data.copy()


def modes(b: Binary, approximant="IMRPhenomXPHM", srate=4096, f_min=20.0, lmax=4):
    """Dict {(l, m): complex h_lm(t)} at distance b.distance, plus the time array.
    h+ - i hx = sum_lm h_lm  -2Y_lm(iota, pi/2 - phase)."""
    _check(b, approximant, srate)
    if approximant.startswith("SEOBNRv5"):
        from pyseobnr.generate_waveform import GenerateWaveform
        gen = GenerateWaveform(_seob_params(b, approximant, srate, f_min))
        t, hlm = gen.generate_td_modes()
        return np.asarray(t), {k: np.asarray(v) for k, v in hlm.items()}
    pars = _lal_dict(b)
    hl = lalsim.SimInspiralChooseTDModes(
        b.phase, 1.0 / srate, b.m1 * lal.MSUN_SI, b.m2 * lal.MSUN_SI, *b.chi1, *b.chi2, f_min, b.f_ref,
        b.distance * 1e6 * lal.PC_SI, pars, lmax, lalsim.GetApproximantFromString(approximant))
    out = {}
    node = hl
    t = None
    while node is not None:
        ts = node.mode
        out[(node.l, node.m)] = ts.data.data.copy()
        if t is None:
            t = float(ts.epoch) + np.arange(ts.data.length) * ts.deltaT
        node = node.next
    return t, out


def sum_modes(hlm: dict, theta, phi):
    """h+ - i hx from modes on the sphere."""
    h = 0
    for (l, m), v in hlm.items():
        h = h + v * lal.SpinWeightedSphericalHarmonic(theta, phi, -2, l, m)
    return h


def project(b: Binary, t, hp, hc, ifos=("H1", "L1", "V1", "K1"), srate=4096, duration=8.0, post=2.0):
    """Detector strains on a common GPS grid [tc - duration + post, tc + post).

    The antenna pattern and light-travel delay follow the Earth's rotation through the signal.
    The waveform is resampled band-limited (8x FFT upsampling, then a cubic spline), because
    linear interpolation loses 2% at 500 Hz and 18% at 1500 Hz for 4096 Hz data."""
    from scipy.interpolate import CubicSpline
    from scipy.signal import resample
    n = int(duration * srate)
    grid = b.tc - duration + post + np.arange(n) / srate
    lost = np.hypot(hp, hc)[t < post - duration - 0.03]
    if lost.size and lost.max() > 1e-3 * np.hypot(hp, hc).max():
        warnings.warn(f"the signal starts {-t[0]:.1f} s before merger but the window keeps only {duration - post:.1f} s; "
                      "raise duration to keep all of it", RuntimeWarning, stacklevel=2)
    keep = t > post - duration - 1.0  # nothing earlier can reach the window
    t, hp, hc = t[keep], hp[keep], hc[keep]
    step, pad, up = t[1] - t[0], 64, 8
    m = len(t) + 2 * pad
    tu = t[0] - pad * step + np.arange(m * up) * step / up
    sp, sc = (CubicSpline(tu, resample(np.pad(h, pad), m * up)) for h in (hp, hc))
    nodes = np.linspace(grid[0], grid[-1], max(4, int(duration / 10) + 4))  # smooth over 10 s
    out = {}
    for ifo in ifos:
        dt = CubicSpline(nodes, [det.delay(ifo, b.ra, b.dec, x) for x in nodes])(grid)
        F = CubicSpline(nodes, [det.antenna(ifo, b.ra, b.dec, b.psi, x) for x in nodes])(grid)
        x = grid - b.tc - dt
        on = (x >= t[0]) & (x <= t[-1])
        s = np.zeros(n)
        s[on] = F[on, 0] * sp(x[on]) + F[on, 1] * sc(x[on])
        out[ifo] = s
    return grid, out


def mismatch(h1, h2, srate, ifo="H1", fmin=20.0):
    """1 - max overlap over relative time and phase (noise weighted)."""
    n = max(len(h1), len(h2))
    n = 1 << int(np.ceil(np.log2(n)))
    f = np.fft.rfftfreq(n, 1 / srate)
    S = det.psd(ifo, f)
    m = (f >= fmin) & np.isfinite(S)
    a, c = np.fft.rfft(h1, n) / srate, np.fft.rfft(h2, n) / srate
    df = f[1] - f[0]
    na = np.sqrt(4 * df * np.sum(np.abs(a[m]) ** 2 / S[m]))
    nc = np.sqrt(4 * df * np.sum(np.abs(c[m]) ** 2 / S[m]))
    Z = np.zeros(n, complex)
    Z[: f.size][m] = a[m] * np.conj(c[m]) / S[m]
    z = 4 * df * np.fft.ifft(Z) * n
    return float(1 - np.max(np.abs(z)) / (na * nc))


def aligned_mismatch(b: Binary, reference, model, srate=4096, f_min=20.0, ifo="H1", tries=6):
    """Mismatch of `model` with `reference` for the signal one detector sees, minimised over time, phase,
    polarisation and the azimuth of the in-plane spins: models define these angles differently, so differences in
    them are not errors.  Compared from 1.3 f_min up, because each model switches on differently near f_min."""
    from dataclasses import replace

    from scipy.optimize import minimize

    def signal(name, phase, azimuth, kappa):
        turn = lambda c: (c[0] * np.cos(azimuth) - c[1] * np.sin(azimuth), c[0] * np.sin(azimuth) + c[1] * np.cos(azimuth), c[2])
        _, hp, hc = polarizations(replace(b, phase=b.phase + phase, chi1=turn(b.chi1), chi2=turn(b.chi2)), name, srate, f_min)
        return hp * np.cos(kappa) + hc * np.sin(kappa)

    ref = signal(reference, 0.0, 0.0, 0.0)
    precessing = np.hypot(*b.chi1[:2]) + np.hypot(*b.chi2[:2]) > 1e-6
    cost = lambda x: mismatch(ref, signal(model, x[0], x[1] if precessing else 0.0, x[-1]), srate, ifo, 1.3 * f_min)
    rng = np.random.default_rng(0)
    starts = [np.zeros(3 if precessing else 2)] + [rng.uniform(0, 2 * np.pi, 3 if precessing else 2) for _ in range(4 * tries)]
    best = sorted(starts, key=cost)[:2]
    step = lambda x: np.vstack([x, x + 0.4 * np.eye(len(x))])
    return min(minimize(cost, x, method="Nelder-Mead", options=dict(initial_simplex=step(x), xatol=1e-2, fatol=1e-5,
                                                                   maxfev=100)).fun for x in best)


def model_error(b: Binary, models=("IMRPhenomXPHM", "SEOBNRv5PHM", "NRSur7dq4", "IMRPhenomTPHM"), srate=4096, f_min=20.0,
                ifo="H1", n_parameters=8):
    """How far the models disagree for this binary, and the SNR above which that matters.

    Returns {"mismatch": {(a, b): value}, "worst": value, "snr_limit": value, "failed": {model: reason}}.  Two models
    can be told apart, and so bias an analysis, once SNR^2 > D / (2 mismatch) for D parameters (Chatziioannou et al.,
    Phys. Rev. D 95, 104004).  For the size of the disagreement see `aligned_mismatch`."""
    h, failed = {}, {}
    for name in models:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                polarizations(b, name, srate, f_min)
            h[name] = True
        except Exception as e:  # models refuse parameters outside their range
            failed[name] = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
    names = list(h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mm = {(p, q): aligned_mismatch(b, p, q, srate, f_min, ifo) for i, p in enumerate(names) for q in names[i + 1:]}
    worst = max(mm.values()) if mm else float("nan")
    return {"mismatch": mm, "worst": worst, "snr_limit": float(np.sqrt(n_parameters / (2 * worst))) if mm else 0.0,
            "failed": failed}
