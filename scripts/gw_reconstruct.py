# SPDX-License-Identifier: GPL-3.0-or-later
"""Reconstruct a binary black hole from posterior parameters and write a movie file.

    python gw_reconstruct.py params.json out.h5

params.json: {"event": "...", "m1": .., "m2": .. (detector frame, Msun), "chi1": [x,y,z], "chi2": [x,y,z],
              "distance": Mpc, "iota": rad, "ra": rad, "dec": rad, "psi": rad, "tc": GPS, "t_window": M}
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import animate, data as gwdata, detectors as det, waveforms as wf  # noqa: E402

MSUN_S = 4.925490947641267e-06
P = json.load(open(sys.argv[1]))
out = sys.argv[2]
m1, m2 = float(P["m1"]), float(P["m2"])
M = m1 + m2
q = m1 / m2 if m1 >= m2 else m2 / m1
chi1, chi2 = np.array(P["chi1"], float), np.array(P["chi2"], float)
f_start = 15.0
omega0 = np.pi * f_start * M * MSUN_S  # orbital frequency at f_22 = f_start

from pyseobnr.generate_waveform import generate_modes_opt  # noqa: E402

t_m, modes_s, model = generate_modes_opt(q, chi1, chi2, omega0, approximant="SEOBNRv5PHM", debug=True)
modes = {tuple(int(x) for x in k.split(",")): np.asarray(v) for k, v in modes_s.items()}
t_m = np.asarray(t_m)  # units of M, peak of |h22| near 0
dyn = model.dynamics
t_dyn = dyn[:, 0] + t_m[0] - dyn[0, 0]  # same clock as the modes
r_dyn, phi_dyn = dyn[:, 1], dyn[:, 2]
full = model.dyn_full_EOB
t_full = full["t"] + t_m[0] - dyn[0, 0]
LN, nh = np.asarray(full["L_N"]), np.asarray(full["n_hat"])
pn = model.pn_dynamics
t_pn = pn[:, 0] + t_m[0] - dyn[0, 0]
mA, mB = model.m_1, model.m_2  # mass fractions, mA >= mB
t_merge = float(t_dyn[-1])
mf, chif_mag = float(model.final_mass), float(model.final_spin)
chif = chif_mag * np.asarray(model.Jfhat_attach, float)

# Positions: r(t) n(t); between coarse n samples rotate about L_N by the fine orbital phase.
tw = float(P.get("t_window", 700.0))
times = np.linspace(max(t_dyn[0], t_merge - tw), t_m[-1] - 5, 1500)
phi_f = np.interp(times, t_dyn, phi_dyn)
r_f = np.interp(times, t_dyn, r_dyn)
pos = np.zeros((len(times), 3))
for i, t in enumerate(times):
    tt = min(t, t_full[-1])
    k = min(max(np.searchsorted(t_full, tt) - 1, 0), len(t_full) - 2)
    n0, L0 = nh[k] / np.linalg.norm(nh[k]), LN[k] / np.linalg.norm(LN[k])
    dphi = np.interp(tt, t_dyn, phi_dyn) - np.interp(t_full[k], t_dyn, phi_dyn)
    n = n0 * np.cos(dphi) + np.cross(L0, n0) * np.sin(dphi)  # Rodrigues (n0 perpendicular to L0)
    pos[i] = r_f[i] * n
pos1, pos2 = mB * pos, -mA * pos  # centre of mass at the origin; body 1 is the heavier
chi1_t = np.array([np.interp(np.minimum(times, t_pn[-1]), t_pn, pn[:, 4 + j]) for j in range(3)]).T
chi2_t = np.array([np.interp(np.minimum(times, t_pn[-1]), t_pn, pn[:, 7 + j]) for j in range(3)]).T

# Ringdown check: late-time frequency of h22 vs the Kerr QNM of the remnant.
h22 = modes[(2, 2)]
sel = (t_m > 15) & (t_m < 45)
om_rd = float(np.median(np.abs(np.gradient(np.unwrap(np.angle(h22[sel])), t_m[sel]))))
om_qnm = animate.qnm_220(chif).real / mf
print(f"remnant Mf = {mf:.4f} M, chi_f = {chif_mag:.4f}; ringdown omega_22 = {om_rd:.4f}/M, "
      f"Kerr QNM 220 = {om_qnm:.4f}/M ({100 * (om_rd / om_qnm - 1):+.2f}%)")

# Inset: whitened H1 data with the whitened best-fit model (seconds relative to merger at H1).
inset = None
if P.get("event"):
    gps, d = gwdata.fetch(P["event"], ("H1",), before=4, after=2, psd_span=64)
    strain, psd_data = d["H1"]
    white = gwdata.whiten(strain, psd_data, 30, 350)
    b = wf.Binary(m1=m1, m2=m2, chi1=tuple(chi1), chi2=tuple(chi2), distance=float(P["distance"]),
                  iota=float(P["iota"]), ra=float(P["ra"]), dec=float(P["dec"]), psi=float(P["psi"]), tc=float(P["tc"]))
    th, hp, hc = wf.polarizations(b, "IMRPhenomXPHM", 4096, 15.0)
    grid, h = wf.project(b, th, hp, hc, ("H1",), 4096, duration=6.0, post=2.0)
    from gwpy.timeseries import TimeSeries
    model_ts = TimeSeries(h["H1"], t0=grid[0], sample_rate=4096)
    model_w = gwdata.whiten(strain.inject(model_ts) - strain, psd_data, 30, 350) if hasattr(strain, "inject") else None
    tc_h1 = float(P["tc"]) + det.delay("H1", float(P["ra"]), float(P["dec"]), float(P["tc"]))
    w = white.crop(tc_h1 - 0.25, tc_h1 + 0.06)
    tt = w.times.value - tc_h1
    mod = np.zeros_like(tt)
    if model_w is not None:
        mod = np.interp(w.times.value, model_w.times.value, model_w.value)
    inset = {"t": tt, "data": w.value, "model": mod, "t_unit": M * MSUN_S, "t_ref": 0.0,
             "label": f"{P['event']}  H1 WHITENED STRAIN (GREY) AND RECONSTRUCTED SIGNAL (ORANGE)"}

if P.get("forward"):
    # Forward model: the same source projected onto H1, L1, V1 and K1 (noise-free strain, in units of 1e-21).
    b = wf.Binary(m1=m1, m2=m2, chi1=tuple(chi1), chi2=tuple(chi2), distance=float(P["distance"]),
                  iota=float(P["iota"]), ra=float(P["ra"]), dec=float(P["dec"]), psi=float(P["psi"]), tc=float(P["tc"]))
    th, hp, hc = wf.polarizations(b, "SEOBNRv5PHM", 4096, 15.0)
    ifos = ("H1", "L1", "V1", "K1")
    grid, h = wf.project(b, th, hp, hc, ifos, 4096, duration=8.0, post=1.0)
    snr = {i: det.optimal_snr(h[i], 4096, i) for i in ifos}
    sel = (grid > b.tc - 0.35) & (grid < b.tc + 0.06)
    inset = {"t": grid[sel] - b.tc, "curves": [h[i][sel] * 1e21 for i in ifos],
             "curve_names": [f"{i} SNR {snr[i]:.0f}" for i in ifos], "t_unit": M * MSUN_S, "t_ref": 0.0,
             "label": "STRAIN IN EACH DETECTOR (ANTENNA PATTERN + LIGHT-TRAVEL DELAY), O4 DESIGN SNRS"}
    print("optimal SNRs:", {k: round(v, 1) for k, v in snr.items()})

title = P.get("title", f"{P.get('event', 'binary')} reconstruction: SEOBNRv5PHM dynamics, h_lm strain field")
animate.write_reconstruction(out, title=title, times=times, pos1=pos1, pos2=pos2, m1=mA, m2=mB, chi1_t=chi1_t,
                             chi2_t=chi2_t, t_merge=t_merge, mf=mf, chif=chif, modes_t=t_m, modes=modes, inset=inset,
                             r_max=float(P.get("r_max", 45.0)))
print("wrote", out, "frames span", times[0], "to", times[-1], "M; merger at", t_merge)
