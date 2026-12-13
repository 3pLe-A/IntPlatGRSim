# SPDX-License-Identifier: GPL-3.0-or-later
"""Open strain data from GWOSC (gwpy/gwosc, GPL-3/MIT): fetch, PSD, whiten, Q-transform."""
from __future__ import annotations

import numpy as np


def event_gps(event: str) -> float:
    from gwosc.datasets import event_gps as _gps
    return float(_gps(event))


def fetch(event: str, ifos=("H1", "L1"), before=16.0, after=16.0, srate=4096, psd_span=128.0):
    """Strain around the event plus a longer stretch for the PSD.
    Returns {ifo: (TimeSeries analysis, TimeSeries psd_data)}."""
    from gwpy.timeseries import TimeSeries
    gps = event_gps(event)
    out = {}
    for ifo in ifos:
        long = TimeSeries.fetch_open_data(ifo, gps - psd_span, gps + after, sample_rate=srate, cache=True)
        out[ifo] = (long.crop(gps - before, gps + after), long.crop(gps - psd_span, gps - before - 2))
    return gps, out


def psd_welch(ts, fftlength=4.0):
    return ts.psd(fftlength=fftlength, overlap=fftlength / 2, method="median", window=("tukey", 0.1))


def whiten(ts, psd_data=None, flow=30.0, fhigh=350.0):
    asd = psd_welch(psd_data) ** 0.5 if psd_data is not None else None
    w = ts.whiten(fftlength=4, overlap=2, asd=asd) if asd is not None else ts.whiten(4, 2)
    return w.bandpass(flow, fhigh)


def qtransform_png(ts, gps, path, window=(-0.4, 0.15), qrange=(4, 64), title=""):
    import matplotlib
    matplotlib.use("Agg")
    q = ts.q_transform(outseg=(gps + window[0], gps + window[1]), qrange=qrange, frange=(20, 512))
    plot = q.plot(figsize=(9, 4))
    ax = plot.gca()
    ax.set_yscale("log")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_epoch(gps)
    ax.colorbar(label="Normalized energy", clim=(0, 25))
    if title:
        ax.set_title(title)
    plot.savefig(path, dpi=130)
    return path
