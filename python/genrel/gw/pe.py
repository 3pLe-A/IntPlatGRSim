# SPDX-License-Identifier: GPL-3.0-or-later
"""Bayesian parameter estimation: jim (JAX + ripple, GPU) and Bilby (dynesty, CPU).

Both run on the same GWOSC data; results are compared with the published LVK
posterior samples (PESummary HDF5 files from Zenodo).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

GW_PY = os.environ.get("GENREL_GW_PYTHON", os.path.dirname(sys.executable))  # folder holding jim-run


# ---------------------------------------------------------------- jim (GPU)
def jim_toml(outdir, *, gps=None, approximant="IMRPhenomXAS", detectors=("H1", "L1"), mc=(20.0, 40.0),
             dl_max=2000.0, dl_min=10.0, duration=4.0, psd_duration=128.0, f_min=20.0, f_max=896.0, injection=None, seed=0,
             n_chains=1000, n_training=20, n_production=10, precessing=False, sampling_frequency=2048.0,
             chain_batch_size=0, reference="optimizer", fixed=None, n_live=None):
    """TOML config for `jim-run` (GWOSC data or an injection).

    n_live : use the nested sampler (acceptance walk) with this many live points instead of flowMC.  It finds
             separate sky positions, which flowMC's chains can miss."""
    det = "[" + ", ".join(f'"{d}"' for d in detectors) + "]"
    if injection is None:
        data = f'''[data]
type = "gwosc"
detectors = {det}
trigger_time = {gps!r}
duration = {duration}
post_trigger_duration = 2.0
psd_duration = {psd_duration}
'''
        tc = gps
    else:
        inj = ", ".join(f"{k} = {float(v)!r}" for k, v in injection.items())
        data = f'''[data]
type = "injection"
detectors = {det}
trigger_time = {float(gps)!r}
duration = {duration}
sampling_frequency = {sampling_frequency}
injection_parameters = {{ {inj} }}
noise_seed = {seed}
'''
        tc = float(gps)
    fixed = fixed or {}
    spins = ('s1 = { type = "uniform_sphere" }\ns2 = { type = "uniform_sphere" }\n' if precessing else
             's1_z = { type = "uniform", min = -0.99, max = 0.99 }\ns2_z = { type = "uniform", min = -0.99, max = 0.99 }\n')
    fixed_block = ("fixed_parameters = { " + ", ".join(f"{k} = {float(v)!r}" for k, v in fixed.items()) + " }\n"
                   if fixed else "")
    # Keep the prior on arrival time at the Earth's centre; jim would move the same limits to one detector.
    sampling = "[sampling]\ndetector_frame_time = false\n\n" if n_live else ""
    sampler = (f'type = "blackjax-ns-aw"\nn_live = {n_live}' if n_live else
               f'type = "flowmc"\nn_chains = {n_chains}\nn_training_loops = {n_training}\n'
               f'n_production_loops = {n_production}\nchain_batch_size = {chain_batch_size}')
    text = f'''seed = {seed}
{data}
[waveform]
approximant = "{approximant}"
f_ref = 20.0

[prior]
M_c = {{ type = "uniform", min = {mc[0]}, max = {mc[1]} }}
q = {{ type = "uniform", min = 0.125, max = 1.0 }}
{spins}d_L = {{ type = "power_law", min = {dl_min}, max = {dl_max}, alpha = 2.0 }}
t_c = {{ type = "uniform", min = -0.1, max = 0.1 }}
phase_c = {{ type = "uniform", min = 0.0, max = 6.283185307179586 }}
iota = {{ type = "sine" }}
psi = {{ type = "uniform", min = 0.0, max = 3.141592653589793 }}
ra = {{ type = "uniform", min = 0.0, max = 6.283185307179586 }}
dec = {{ type = "cosine" }}

[likelihood]
f_min = {f_min}
f_max = {f_max}
{fixed_block}
[likelihood.heterodyne]
reference_parameters = {{ type = "{reference}" }}

{sampling}[sampler]
{sampler}

[output]
dir = "{outdir}"
save_corner = true
n_samples = 20000
overwrite = true
'''
    # Parameters held fixed are removed from the prior.
    keep = [l for l in text.splitlines() if not any(l.startswith(f"{k} = {{") for k in fixed)]
    return "\n".join(keep) + "\n"


def run_jim(cfg_text, outdir):
    """Writes the config, runs jim-run, returns (samples dict, wall seconds)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = outdir / "config.toml"
    cfg.write_text(cfg_text)
    t0 = time.time()
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false",
               JAX_COMPILATION_CACHE_DIR=os.path.join(os.path.expanduser(os.environ.get("GENREL_DATA", "~/genrel-data")), "jax_cache"),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="1")  # compile once, reuse for every run
    with open(outdir.parent / (outdir.name + ".log"), "w") as log:  # jim clears outdir on overwrite
        subprocess.run([f"{GW_PY}/jim-run", str(cfg)], check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    wall = time.time() - t0
    s = np.load(outdir / "samples.npz")
    return {k: s[k] for k in s.files}, wall


# ---------------------------------------------------------------- published posteriors
def published_samples(path, label=None):
    """Posterior samples from an LVK PESummary release; returns (label, structured array)."""
    import h5py
    with h5py.File(path, "r") as f:
        labels = [k for k in f.keys() if isinstance(f[k], h5py.Group) and "posterior_samples" in f[k]]
        if label is None:
            for pref in ("C00:Mixed", "C01:Mixed", "C00:IMRPhenomXPHM-SpinTaylor", "C01:IMRPhenomXPHM"):
                if pref in labels:
                    label = pref
                    break
            else:
                label = labels[0]
        return label, f[label]["posterior_samples"][()], labels


def summary(x, q=(0.05, 0.5, 0.95)):
    lo, med, hi = np.quantile(x, q)
    return med, med - lo, hi - med


def sky_area_90(ra, dec, nmax=5000):
    """90% credible sky area (deg^2) from samples (ligo.skymap clustered KDE)."""
    from ligo.skymap.kde import Clustered2DSkyKDE
    from ligo.skymap import postprocess
    from astropy.table import Table
    idx = np.random.default_rng(0).choice(len(ra), min(nmax, len(ra)), replace=False)
    kde = Clustered2DSkyKDE(np.column_stack([ra[idx], dec[idx]]), jobs=8)
    hpmap = kde.as_healpix(top_nside=64)
    prob = np.asarray(hpmap["PROBDENSITY"])
    import astropy_healpix as ah
    level, ipix = ah.uniq_to_level_ipix(hpmap["UNIQ"])
    area = ah.nside_to_pixel_area(ah.level_to_nside(level)).to_value("deg2")
    p = prob * area * (np.pi / 180) ** 2
    order = np.argsort(prob)[::-1]
    c = np.cumsum(p[order])
    return float(np.sum(area[order][c <= 0.9 * c[-1]])), hpmap


# ---------------------------------------------------------------- Bilby (CPU)
def run_bilby(event_gps, strain, psds, outdir, approximant="IMRPhenomXPHM", fiducial=None, nlive=1000, npool=20,
              mc=(20.0, 40.0), dl_max=2000.0, duration=4.0, f_min=20.0, f_max=896.0, label="bilby",
              fiducial_candidates=None, resume=False):
    """dynesty run with the relative-binning likelihood around `fiducial` (e.g. jim's
    maximum-likelihood point).  resume=True continues from a checkpoint in outdir, if there is one.  strain/psds: {ifo: gwpy TimeSeries / FrequencySeries}."""
    import bilby
    srate = 2048 if f_max <= 896 else 4096
    ifos = bilby.gw.detector.InterferometerList(list(strain))
    start = event_gps + 2 - duration
    for ifo in ifos:
        ts = strain[ifo.name].crop(start, start + duration).resample(srate)
        ifo.set_strain_data_from_gwpy_timeseries(ts)
        ps = psds[ifo.name]
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
            frequency_array=ps.frequencies.value, psd_array=ps.value)
        ifo.minimum_frequency, ifo.maximum_frequency = f_min, f_max
    priors = bilby.gw.prior.BBHPriorDict()
    priors["chirp_mass"] = bilby.core.prior.Uniform(mc[0], mc[1], name="chirp_mass")
    priors["mass_ratio"] = bilby.core.prior.Uniform(0.125, 1.0, name="mass_ratio")
    priors["luminosity_distance"] = bilby.core.prior.PowerLaw(2, 10, dl_max, name="luminosity_distance")
    priors["geocent_time"] = bilby.core.prior.Uniform(event_gps - 0.1, event_gps + 0.1, name="geocent_time")
    for k in ("mass_1", "mass_2"):
        priors.pop(k, None)
    wfa = dict(waveform_approximant=approximant, reference_frequency=20.0, minimum_frequency=f_min)
    conv = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters
    if fiducial_candidates:
        # Score candidate points (e.g. jim posterior samples) with the full, exact LAL likelihood and
        # use the best as the relative-binning fiducial: relative binning is only accurate near it.
        wg_full = bilby.gw.WaveformGenerator(duration=duration, sampling_frequency=srate,
                                             frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
                                             parameter_conversion=conv, waveform_arguments=wfa)
        full = bilby.gw.likelihood.GravitationalWaveTransient(ifos, wg_full)
        best, best_ll = None, -np.inf
        for cand in fiducial_candidates:
            full.parameters.update(cand)
            ll = full.log_likelihood_ratio()
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = dict(cand), ll
        print(f"fiducial chosen from {len(fiducial_candidates)} candidates: log L ratio = {best_ll:.1f}", flush=True)
        fiducial = best
    if fiducial is not None:
        wg = bilby.gw.WaveformGenerator(
            duration=duration, sampling_frequency=srate,
            frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_relative_binning,
            parameter_conversion=conv, waveform_arguments=wfa)
        like = bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(
            interferometers=ifos, waveform_generator=wg, fiducial_parameters=fiducial, priors=priors,
            distance_marginalization=True, phase_marginalization=False,
            update_fiducial_parameters=fiducial_candidates is None)  # optimise only if no scored fiducial
    else:
        wg = bilby.gw.WaveformGenerator(duration=duration, sampling_frequency=srate,
                                        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
                                        parameter_conversion=conv, waveform_arguments=wfa)
        like = bilby.gw.likelihood.GravitationalWaveTransient(ifos, wg, priors=priors,
                                                              distance_marginalization=True)
    t0 = time.time()
    res = bilby.run_sampler(like, priors, sampler="dynesty", nlive=nlive, npool=npool, outdir=str(outdir),
                            label=label, conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
                            sample="acceptance-walk", naccept=60, check_point_delta_t=1800, resume=resume)
    return res, time.time() - t0


def combine_models(samples, log_evidence, mismatches, seed=0):
    """One posterior from several waveform models, each trusted where it is accurate.

    samples: {model: array (n, d)}, log_evidence: {model: ln Z}, mismatches: {model: array (n, number of models)},
    the mismatch of every model (in the order of `samples`) against numerical relativity or a surrogate of it, at
    each of that model's samples.  The prior probability of a model at a point is M^-4 / sum M^-4 (Hoy et al.,
    Nature Astronomy 2025, doi:10.1038/s41550-025-02579-7).  They put it into the sampler; here finished runs are
    reweighted, which gives the same posterior as long as the runs cover it.

    Returns (samples, {model: probability}, effective number of samples)."""
    names = list(samples)
    logw = []
    for i, name in enumerate(names):
        mm = np.asarray(mismatches[name], float)
        if mm.shape != (len(samples[name]), len(names)) or not np.all(mm > 0):
            raise ValueError(f"{name}: need one positive mismatch per sample and model")
        l4 = -4 * np.log(mm)
        prior = l4[:, i] - np.logaddexp.reduce(l4, axis=1)
        logw.append(log_evidence[name] - np.log(len(mm)) + prior)
    prob = np.array([np.logaddexp.reduce(w) for w in logw])
    prob = np.exp(prob - np.logaddexp.reduce(prob))
    w = np.concatenate(logw)
    w = np.exp(w - w.max())
    w /= w.sum()
    x = np.concatenate([np.asarray(samples[n]) for n in names])
    ess = 1 / np.sum(w ** 2)
    pick = np.random.default_rng(seed).choice(len(x), size=max(1, int(ess)), p=w)
    return x[pick], dict(zip(names, prob.tolist())), float(ess)


# ------------------------------------------------------- another model, without sampling again
class MarginalLikelihood:
    """Exact ln(likelihood ratio) of a waveform model, integrated over arrival time, phase and precession angle.

    Models define the origins of these three differently, so two models can only be compared sample by sample after
    they are integrated out (uniform priors; `window` seconds around the sample's own time, phase and phi_jl)."""

    def __init__(self, event_gps, strain, psds, approximant, duration=4.0, f_min=20.0, f_max=896.0, n_phase=16, n_azimuth=8,
                 window=0.05):
        import bilby
        self.srate, self.window = (2048 if f_max <= 896 else 4096), window
        self.angles = [(2 * np.pi * i / n_phase, 2 * np.pi * j / n_azimuth) for i in range(n_phase) for j in range(n_azimuth)]
        self.ifos = bilby.gw.detector.InterferometerList(list(strain))
        start = event_gps + 2 - duration
        for ifo in self.ifos:
            ifo.set_strain_data_from_gwpy_timeseries(strain[ifo.name].crop(start, start + duration).resample(self.srate))
            ps = psds[ifo.name]
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=ps.frequencies.value, psd_array=ps.value)
            ifo.minimum_frequency, ifo.maximum_frequency = f_min, f_max
        self.wg = bilby.gw.WaveformGenerator(
            duration=duration, sampling_frequency=self.srate, frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
            parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
            waveform_arguments=dict(waveform_approximant=approximant, reference_frequency=20.0, minimum_frequency=f_min))
        self.duration = duration

    def __call__(self, p):
        """p: a dict of Bilby's binary-black-hole parameters.  -inf where the model refuses the point."""
        out = []
        for phase, azimuth in self.angles:
            q = dict(p, phase=(p["phase"] + phase) % (2 * np.pi), phi_jl=(p["phi_jl"] + azimuth) % (2 * np.pi))
            pol = self.wg.frequency_domain_strain(q)
            if pol is None:
                return -np.inf
            n, series, hh = 8 * int(self.duration * self.srate), 0.0, 0.0  # 8 times finer than the data's own sampling
            for ifo in self.ifos:
                h = ifo.get_detector_response(pol, q)
                m = ifo.frequency_mask
                S = ifo.power_spectral_density_array[m]
                d = ifo.frequency_domain_strain[m]
                hh += 4 / self.duration * np.sum(np.abs(h[m]) ** 2 / S)
                Z = np.zeros(n, complex)
                Z[: m.size][m] = d * np.conj(h[m]) / S
                series = series + 4 / self.duration * np.real(np.fft.ifft(Z) * n)
            k = int(self.window * 8 * self.srate)
            near = np.r_[series[-k:], series[: k + 1]]
            out.append(np.logaddexp.reduce(near - hh / 2) - np.log(near.size))
        return float(np.logaddexp.reduce(out) - np.log(len(self.angles)))


def reweight(log_l_old, log_l_new, seed=0):
    """Weights that turn samples drawn with one model into samples of another.

    Returns (indices of an equal-weight subset, ln(evidence new / old), effective number of samples).  Distrust the
    result when the effective number is below a few hundred: the new posterior then lies where few samples are."""
    d = np.asarray(log_l_new, float) - np.asarray(log_l_old, float)
    if not np.any(np.isfinite(d)):
        raise ValueError("the new model refuses every sample")
    d = np.where(np.isfinite(d), d, -np.inf)
    lnz = np.logaddexp.reduce(d) - np.log(d.size)
    w = np.exp(d - d.max())
    w /= w.sum()
    ess = float(1 / np.sum(w ** 2))
    return np.random.default_rng(seed).choice(d.size, size=max(1, int(ess)), p=w), float(lnz), ess
