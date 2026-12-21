# SPDX-License-Identifier: GPL-3.0-or-later
"""genrel.gw: gravitational-wave source <-> detector.

Forward: waveform models (LALSimulation, pySEOBNR, NRSur via LAL), projection
onto H1/L1/V1/K1, design-PSD noise and SNRs.  Inverse: GWOSC data, whitening,
Q-transforms, and Bayesian parameter estimation (Bilby/dynesty on CPU, jim/ripple
with JAX on the GPU).  Heavy lifting stays in LAL C code or JAX kernels.
"""
from . import detectors
from .detectors import antenna, colored_noise, delay, matched_filter_snr, optimal_snr, psd, trigger
from .waveforms import Binary, mismatch, model_error, modes, polarizations, project, sum_modes

__all__ = ["detectors", "antenna", "colored_noise", "delay", "matched_filter_snr", "optimal_snr", "psd", "trigger", "Binary",
           "mismatch", "model_error", "modes", "polarizations", "project", "sum_modes"]
