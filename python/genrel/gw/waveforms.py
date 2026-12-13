# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact-binary waveforms from established models (no re-implementation):

* IMRPhenomXPHM, NRSur7dq4, SEOBNRv4PHM ... through LALSimulation (GPL-2+);
* SEOBNRv5PHM through pySEOBNR (GPL-3);
* spin-weighted spherical harmonics from LAL.

Masses are detector-frame solar masses, distances in Mpc, angles in radians.
"""
from __future__ import annotations

from dataclasses import dataclass, field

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

    @property
    def mchirp(self):
        return (self.m1 * self.m2) ** 0.6 / (self.m1 + self.m2) ** 0.2

    @property
    def q(self):
        return min(self.m1, self.m2) / max(self.m1, self.m2)

    @property
    def chi_eff(self):
        return (self.m1 * self.chi1[2] + self.m2 * self.chi2[2]) / (self.m1 + self.m2)


def _seob_params(b: Binary, approximant, srate, f_min):
    return {
        "mass1": b.m1, "mass2": b.m2,
        "spin1x": b.chi1[0], "spin1y": b.chi1[1], "spin1z": b.chi1[2],
        "spin2x": b.chi2[0], "spin2y": b.chi2[1], "spin2z": b.chi2[2],
        "distance": b.distance, "inclination": b.iota, "phi_ref": b.phase,
        "f22_start": f_min, "f_ref": b.f_ref, "deltaT": 1.0 / srate, "approximant": approximant,
    }


def polarizations(b: Binary, approximant="IMRPhenomXPHM", srate=4096, f_min=20.0):
    """Time-domain (t, h+, hx) in the source frame; t = 0 at the waveform peak."""
    if approximant.startswith("SEOBNRv5"):
        from pyseobnr.generate_waveform import GenerateWaveform
        hp, hc = GenerateWaveform(_seob_params(b, approximant, srate, f_min)).generate_td_polarizations()
    else:
        pars = lal.CreateDict()
        hp, hc = lalsim.SimInspiralChooseTDWaveform(
            b.m1 * lal.MSUN_SI, b.m2 * lal.MSUN_SI, *b.chi1, *b.chi2, b.distance * 1e6 * lal.PC_SI, b.iota, b.phase,
            0.0, b.ecc, 0.0, 1.0 / srate, f_min, b.f_ref, pars, lalsim.GetApproximantFromString(approximant))
    t = float(hp.epoch) + np.arange(hp.data.length) * hp.deltaT
    return t, hp.data.data.copy(), hc.data.data.copy()


def modes(b: Binary, approximant="IMRPhenomXPHM", srate=4096, f_min=20.0, lmax=4):
    """Dict {(l, m): complex h_lm(t)} at distance b.distance, plus the time array.
    h+ - i hx = sum_lm h_lm  -2Y_lm(iota, pi/2 - phase)."""
    if approximant.startswith("SEOBNRv5"):
        from pyseobnr.generate_waveform import GenerateWaveform
        gen = GenerateWaveform(_seob_params(b, approximant, srate, f_min))
        t, hlm = gen.generate_td_modes()
        return np.asarray(t), {k: np.asarray(v) for k, v in hlm.items()}
    pars = lal.CreateDict()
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
    Applies antenna patterns at the arrival time and the light-travel delay."""
    n = int(duration * srate)
    grid = b.tc - duration + post + np.arange(n) / srate
    out = {}
    for ifo in ifos:
        dt = det.delay(ifo, b.ra, b.dec, b.tc)
        fp, fc = det.antenna(ifo, b.ra, b.dec, b.psi, b.tc)
        h = fp * hp + fc * hc
        out[ifo] = np.interp(grid - (b.tc + dt), t, h, left=0.0, right=0.0)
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
