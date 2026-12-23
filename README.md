# Integrated Platform for General Relativity Simulations

General relativity on the GPU or CPU: orbits, black-hole images, exact
solutions, cosmology and gravitational waves in one package. The engine is
C++20 with Kokkos; Python drives it.

The repository is named IntPlatGRSim; the programs and the Python package are named `genrel`.

![A Kerr black hole with a thin accretion disk, ray-traced by genrel](docs/images/kerr_disk.png)

*A Kerr black hole (a = 0.9) with a thin disk, ray-traced by `genrel_image`.*

## Movies

[![Two black holes orbit, merge and ring down](https://github.com/3pLe-A/IntPlatGRSim/releases/download/movies/black_hole_merger.gif)](https://github.com/3pLe-A/IntPlatGRSim/releases/tag/movies)

*Two black holes orbit, merge and ring down (sped up; 3D equations solved with [AthenaK](https://github.com/IAS-Astrophysics/athenak)).*

Full movies: [black-hole merger](https://github.com/3pLe-A/IntPlatGRSim/releases/download/movies/black_hole_merger.mp4) (36 s) and
[stellar core collapse](https://github.com/3pLe-A/IntPlatGRSim/releases/download/movies/stellar_core_collapse.mp4) (15 s). The
[release page](https://github.com/3pLe-A/IntPlatGRSim/releases/tag/movies) explains both.

## What it does

- **Orbits**: massive particles and light around black holes, in stars and in
  expanding universes, as data (HDF5) and as movies.
- **Images**: ray tracing through any of its metrics, with lensing, shadows,
  thin accretion disks and freely falling cameras.
- **Spacetime effects**: horizons, ergospheres, frame dragging, gyroscope
  precession and tidal fields.
- **Einstein's equations**: state your assumptions (symmetry, matter), and the
  symbolic solver derives the equations, solves the cases it knows how to
  solve, checks the solution by substituting it back, and names it. Solved
  metrics can be compiled into the engine.
- **Collapsing stars**: Einstein's equations solved numerically in spherical symmetry, with
  pressure, shocks and radiation, from equations the symbolic solver derives.
- **Cosmology**: expansion history and distances; with
  [CLASS](https://github.com/lesgourg/class_public), the cosmic microwave
  background and matter spectra; perturbative structure formation.
- **Gravitational waves**: from a binary to the signal in LIGO, Virgo and
  KAGRA, and from open detector data back to the source, using established
  packages (LALSuite, pySEOBNR, Bilby, jim).

## Limits

Read these before you rely on a result. [STRESS_REPORT.md](STRESS_REPORT.md)
has the full list with numbers.

- **Numerical relativity: genrel's own solver is spherical.** It evolves Einstein's equations with
  pressure, shocks and simplified radiation, without rotation or magnetic fields, and the computed spacetime ends where a
  horizon forms. Real neutrino physics is only roughly imitated. In full 3D, the separate code
  [AthenaK](https://github.com/IAS-Astrophysics/athenak) solves the equations with our setups in `extern/athenak`: a head-on
  collision and an orbiting merger of equal black holes without spin, each at one resolution, and the collapse of a uniformly rotating neutron
  star to a black hole. That collapse uses a simple gas, without neutrinos, magnetic fields or an explosion.
  The gravitational-wave source movies come from waveform models; they are reconstructions, not solutions.
- **The symbolic solver covers a fixed set of symmetries and matter types**, not
  arbitrary input. For rotating (axisymmetric) spacetimes and scalar fields it gives the equations only.
- **Waveform models fail in places.** Do not trust any of them near mass ratio
  1/100, or IMRPhenomXPHM for spins below −0.8 (genrel warns). For strongly tilted spins prefer SEOBNRv5PHM
  or IMRPhenomTPHM: against the surrogate NRSur7dq4, IMRPhenomXPHM was off by up to 12%.
- **Parameter estimation depends on the waveform model.** Aligned-spin templates gave a wrong
  mass ratio for a precessing signal already at SNR 5. The older IMRPhenomPv2 puts GW250114 at 515 Mpc, outside the published
  90% interval; IMRPhenomXPHM gives 348 Mpc, inside it. A calibration test on 50 simulated signals with all parameters free
  found no significant bias (p = 0.10), but 50 signals would not reveal a small one.
- **Extreme orbits need tighter tolerances**: use `rtol = 1e-12` or smaller for spins above 0.9999.
- **Orbits through Kerr's ring** end with status "failed". Light crossing the equator of a closed universe
  needs `stereographic = True` in the metric settings.

## Quick start

On Ubuntu, with Kokkos installed in `~/genrel-deps/kokkos`:

```bash
cmake -S . -B build -DKokkos_ROOT=$HOME/genrel-deps/kokkos
cmake --build build -j
./build/genrel_run list                            # built-in scenarios
./build/genrel_run zoom_whirl --outdir outputs     # GPU if available; --host for the CPU
./build/genrel_render outputs/zoom_whirl.h5 outputs/zoom_whirl.mp4 --seconds 30 --extent 14
./build/genrel_image shadows outputs               # black-hole images
```

[docs/INSTALL.md](docs/INSTALL.md) covers Kokkos, GPU builds, Python and the
optional parts.

From Python (built with `-DGENREL_PYTHON=ON`, `PYTHONPATH=python`):

```python
import genrel

# A bound orbit around a spinning black hole, from its energy, angular momentum and Carter constant
kerr = genrel.MetricSpec("kerr", 1.0, 0.9)
start = genrel.state_from_constants(kerr, 0.95, 2.6, 2.0, 1.0, 8.0, 1.57)  # E, Lz, Q, mass, r, theta
cfg = genrel.IntegratorConfig()
cfg.t_max, cfg.dt_sample, cfg.max_samples = 2000, 1.0, 2001
orbits, seconds = genrel.integrate(kerr, [start], cfg, device="cpu")
print(orbits[0].status, orbits[0].states.shape)   # one row per sample: t, x, y, z, p_t, p_x, p_y, p_z

# The black hole's image: camera at r = 50 M, 80 degrees from the spin axis
camera = genrel.camera_at(kerr, 50, 80, fov_deg=40, width=640, height=360)
image = genrel.raytrace(kerr, camera, genrel.SceneSpec())
print(image["rgb"].shape)

# Age of the universe for the default (Planck-like) parameters
print(genrel.Background(genrel.CosmoParams()).age_Gyr(), "Gyr")
```

## Tests

`ctest` runs the C++ checks and `pytest` the Python ones. They compare with
exact results, conservation laws or a second code. In December 2026, a fresh
CPU-only build passed 25 C++ and 64 Python tests. A GPU build with CLASS and the
gravitational-wave packages passed 30 and 75. Tests for parts you did not
install are skipped. There is no automatic testing service yet.

## Clusters and supercomputers

| Part | On a cluster today | Status |
|---|---|---|
| Orbits, images, structure formation (C++ with Kokkos) | One GPU or one node per run. Many independent runs can go to many nodes as a job array | Tested on x86 CPUs and one NVIDIA GPU |
| The same on AMD or Intel GPUs | Choose the Kokkos backend (HIP or SYCL) when you build Kokkos. We expect few or no source changes | Not tested |
| One orbit batch or image spread over several nodes | Not possible yet: genrel has no MPI | Needs new code, mainly to split the work and collect the output |
| Spherical collapse | One CPU core per run; suited to job arrays | Tested on x86 |
| Black-hole mergers in 3D | [AthenaK](https://github.com/IAS-Astrophysics/athenak) has MPI. Its authors report about 80% parallel efficiency on 65,536 GPUs ([arXiv:2409.16053](https://arxiv.org/abs/2409.16053)) | We ran our setups on one GPU only |
| Cosmological N-body simulations | [gevolution](https://github.com/gevolution-code/gevolution-1.2) has MPI | We ran it on one machine only |
| Gravitational-wave parameter estimation | One node per run (Bilby uses many cores, jim one GPU) | Tested on one machine |

## Invitation to test

This project has been tested on a single workstation. If your institution has a cluster, a supercomputer or GPUs
that we do not have, we would be glad if you tried it. The most useful tests are:

- building and running `ctest` on AMD or Intel GPUs, ARM processors, or newer NVIDIA cards;
- the two black-hole mergers and the rotating collapse (`extern/athenak`) at two or three higher resolutions. We have only one good resolution each, so
  their numerical error is unknown;
- comparing any result with your own code, above all where [STRESS_REPORT.md](STRESS_REPORT.md) lists a doubt.

Please report results, errors and suggestions as an [issue](https://github.com/3pLe-A/IntPlatGRSim/issues), with your hardware,
compiler, Kokkos version and the full output. Reports that something fails are as welcome as successes, and so are pull requests.

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md): installation, settings, known problems
- [docs/DETAILS.md](docs/DETAILS.md): methods, validation tables, results on GW150914 and GW250114
- [STRESS_REPORT.md](STRESS_REPORT.md): what broke, what was fixed, what does not work
- [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md): how genrel was built, with times: requests, tests, fixes
- [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md): licences and citations of the software and data used

Units are geometric (G = c = 1) with the mass M as the unit of length, except in
the cosmology part (Mpc) and the gravitational-wave part (solar masses, Mpc, seconds).

## Licence

Copyright (C) 2026 3pLe_A. GPL-3.0-or-later; see [LICENSE](LICENSE). It comes
with no warranty.
