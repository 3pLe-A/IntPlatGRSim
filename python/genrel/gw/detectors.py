# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground-based detector network: antenna patterns, light-travel delays, PSDs,
coloured Gaussian noise and SNRs.  Uses LAL (GPL-2+) for detector geometry and
the T1800545 O4 design sensitivity curves."""
from __future__ import annotations

import numpy as np
import lal
import lalsimulation as lalsim

DETECTORS = {
    "H1": lal.LHO_4K_DETECTOR,
    "L1": lal.LLO_4K_DETECTOR,
    "V1": lal.VIRGO_DETECTOR,
    "K1": lal.KAGRA_DETECTOR,
}

# O4 design sensitivities (LIGO-T1800545): aLIGO 160-190 Mpc, AdV O4, KAGRA 80 Mpc.
PSD_FUNCS = {
    "H1": lalsim.SimNoisePSDaLIGO175MpcT1800545,
    "L1": lalsim.SimNoisePSDaLIGO175MpcT1800545,
    "V1": lalsim.SimNoisePSDAdVO4T1800545,
    "K1": lalsim.SimNoisePSDKAGRA80MpcT1800545,
}


def detector(name):
    return lal.CachedDetectors[DETECTORS[name]]


def antenna(name, ra, dec, psi, gps):
    """(F+, Fx) from LAL."""
    gmst = lal.GreenwichMeanSiderealTime(gps)
    return lal.ComputeDetAMResponse(detector(name).response, ra, dec, psi, gmst)


def antenna_independent(name, ra, dec, psi, gps):
    """(F+, Fx) from the arm directions only: D = (x x - y y)/2, F_A = D : e_A.
    An independent check of the LAL response tensor."""
    d = detector(name).frDetector
    lat, lon = d.vertexLatitudeRadians, d.vertexLongitudeRadians
    # local east/north/up at the vertex
    e = np.array([-np.sin(lon), np.cos(lon), 0.0])
    n = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    u = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

    def arm(az, alt):  # azimuth measured from north towards east
        return np.cos(alt) * (np.sin(az) * e + np.cos(az) * n) + np.sin(alt) * u

    x = arm(d.xArmAzimuthRadians, d.xArmAltitudeRadians)
    y = arm(d.yArmAzimuthRadians, d.yArmAltitudeRadians)
    D = 0.5 * (np.outer(x, x) - np.outer(y, y))
    gmst = lal.GreenwichMeanSiderealTime(gps)
    gha = gmst - ra  # Greenwich hour angle; wave-frame axes as in XLALComputeDetAMResponse
    cp, sp, cg, sg, cd, sd = np.cos(psi), np.sin(psi), np.cos(gha), np.sin(gha), np.cos(dec), np.sin(dec)
    X = np.array([-cp * sg - sp * cg * sd, -cp * cg + sp * sg * sd, sp * cd])
    Y = np.array([sp * sg - cp * cg * sd, sp * cg + cp * sg * sd, cp * cd])
    ep = np.outer(X, X) - np.outer(Y, Y)
    ec = np.outer(X, Y) + np.outer(Y, X)
    return float(np.sum(D * ep)), float(np.sum(D * ec))


def delay(name, ra, dec, gps):
    """Arrival time at the detector minus arrival at the geocentre (s)."""
    return lal.TimeDelayFromEarthCenter(detector(name).location, ra, dec, gps)


_PSD_CACHE = {}


def _psd_table(name, df=0.0625, fmax=4096.0, flow=5.0):
    """The T1800545 curves fill a whole REAL8FrequencySeries; cache one fine table."""
    if name not in _PSD_CACHE:
        n = int(fmax / df) + 1
        series = lal.CreateREAL8FrequencySeries(name, 0, 0.0, df, lal.DimensionlessUnit, n)
        PSD_FUNCS[name](series, flow)
        f = np.arange(n) * df
        v = series.data.data.copy()
        v[(f < flow) | (v <= 0)] = np.inf
        _PSD_CACHE[name] = (f, v)
    return _PSD_CACHE[name]


def psd(name, f):
    f = np.atleast_1d(np.asarray(f, float))
    ft, vt = _psd_table(name)
    out = np.full(f.shape, np.inf)
    ok = (f > 5.0) & (f <= ft[-1])
    fin = np.isfinite(vt)
    out[ok] = np.exp(np.interp(f[ok], ft[fin], np.log(vt[fin])))
    return out


def colored_noise(name, duration, srate, seed=None):
    """Stationary Gaussian noise with the detector's design PSD (time domain)."""
    rng = np.random.default_rng(seed)
    n = int(duration * srate)
    f = np.fft.rfftfreq(n, 1 / srate)
    S = psd(name, f)
    S[~np.isfinite(S)] = 0.0
    df = f[1] - f[0]
    amp = np.sqrt(S / (4 * df))
    nf = amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    nf[0] = 0
    return np.fft.irfft(nf, n) * srate


def inner(a_f, b_f, S, df, fmin=20.0, f=None):
    """Noise-weighted inner product 4 Re sum a b* / S df on one-sided spectra."""
    m = (f >= fmin) & np.isfinite(S) & (S > 0)
    return 4 * df * np.real(np.sum(a_f[m] * np.conj(b_f[m]) / S[m]))


def optimal_snr(h_t, srate, name, fmin=20.0):
    n = len(h_t)
    f = np.fft.rfftfreq(n, 1 / srate)
    hf = np.fft.rfft(h_t) / srate
    return np.sqrt(inner(hf, hf, psd(name, f), f[1] - f[0], fmin, f))


def matched_filter_snr(data_t, template_t, srate, name, fmin=20.0):
    """Peak matched-filter SNR over time and phase (template normalised).
    A loud glitch also gives a large value: use `trigger` to tell the two apart."""
    return trigger(data_t, template_t, srate, name, fmin, bins=1)["snr"]


def trigger(data_t, template_t, srate, name, fmin=20.0, bins=16):
    """Matched filter with Allen's chi-squared test (Phys. Rev. D 71, 062001).

    The template is cut into `bins` frequency bands that should contribute equally.  A real signal does that;
    a glitch puts its power elsewhere.  Returns the SNR, chi2 per degree of freedom (about 1 for a signal in
    Gaussian noise) and the reweighted SNR, which falls quickly when chi2 is large."""
    n = len(data_t)
    f = np.fft.rfftfreq(n, 1 / srate)
    S = psd(name, f)
    m = (f >= fmin) & np.isfinite(S) & (S > 0)
    d, h = np.fft.rfft(data_t) / srate, np.fft.rfft(template_t, n) / srate
    df = f[1] - f[0]
    power = np.zeros(f.size)
    power[m] = 4 * df * np.abs(h[m]) ** 2 / S[m]
    sig2 = power.sum()
    if not sig2 > 0:
        raise ValueError(f"the template has no power above {fmin} Hz")
    part = np.minimum((np.cumsum(power) / sig2 * bins).astype(int), bins - 1)
    frac = np.bincount(part, power, bins) / sig2  # bands hold whole frequency bins, so not exactly 1/bins
    z = np.zeros((bins, n), complex)
    for k in range(bins):
        on = m & (part == k)
        Z = np.zeros(n, complex)
        Z[: f.size][on] = d[on] * np.conj(h[on]) / S[on]
        z[k] = 4 * df * np.fft.ifft(Z) * n / np.sqrt(sig2)
    total = z.sum(0)
    k = int(np.argmax(np.abs(total)))
    snr = float(np.abs(total[k]))
    chi2 = float(np.sum(np.abs(z[:, k] - frac * total[k]) ** 2 / np.maximum(frac, 1e-300))) if bins > 1 else 0.0
    r = chi2 / max(2 * bins - 2, 1)
    return {"snr": snr, "chi2": r, "snr_reweighted": snr if r <= 1 else snr / ((1 + r ** 3) / 2) ** (1 / 6),
            "index": k}
