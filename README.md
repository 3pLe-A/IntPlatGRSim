# genrel

An integrated General Relativity platform written in C++20 with Kokkos (CUDA on
the GPU, OpenMP on the CPU), with a thin Python layer and a symbolic
Einstein-equation solver.

- **Milestone 1**: test-particle dynamics around black holes, from initial
  data through to offline movies.
- **Milestone 2**: the cosmology direction (Friedmann background, FLRW
  geodesics and observables, anisotropic and inhomogeneous models); a symbolic
  pipeline that goes from your assumptions to the Einstein equations, a
  certified and identified solution, and generated C++ for the GPU engine; and
  Python bindings.
- **Milestone 3**: observable spacetime effects: a GPU ray tracer for any
  genrel metric, gravitational lensing, black-hole shadows and thin disks,
  frame dragging, gyroscope precession, and tidal (tendex) and frame-drag
  (vortex) field lines.

- **Milestone 4**: gravitational waves in both directions. The forward model
  computes waveforms, projects them onto H1/L1/V1/K1 and adds noise. The
  inverse model fetches GWOSC data and runs Bayesian parameter estimation
  with Bilby and jim on the GPU, then compares against LVK and reconstructs
  the source as a movie.

## Milestone 1: test particles around black holes


- **Metrics**: Minkowski, Schwarzschild and Kerr in horizon-penetrating
  Kerr–Schild Cartesian coordinates. Metric derivatives come from forward-mode
  automatic differentiation (`include/genrel/dual.hpp`), so a new metric only
  needs `g^{μν}(x)` written once as a template (see `include/genrel/metrics.hpp`).
- **Dynamics**: Hamiltonian geodesic equations, `H = ½ g^{μν} p_μ p_ν`,
  integrated in FP64 with an adaptive Dormand–Prince 5(4) scheme and cubic
  Hermite dense output. Each GPU thread integrates one trajectory. The run stops
  at the horizon, at an escape radius, or at a time or step limit.
- **Initial data**: from the constants of motion (E, L_z, Q), from orbital
  elements (p, e, inclination) for Kerr, or from a position and a coordinate
  velocity for any metric (timelike or null).
- **Scenarios**: bound orbits (circular, eccentric and precessing, inclined with
  Lense–Thirring precession), zoom-whirl near the separatrix, a plunge across
  the separatrix, escape with E > 1, hyperbolic scattering and capture, and null
  geodesics including the prograde and retrograde circular photon orbits.
- **Output**: HDF5 in the `genrel-trajectories` schema (`include/genrel/io.hpp`).
  It stores the state and the invariants H, E, L_z and the Carter constant Q,
  sampled uniformly in coordinate time.
- **Movies**: `genrel_render` ray-casts the outer horizon and the ergosurface,
  draws depth-tested worldlines with a clock in units of M, and pipes the frames
  to ffmpeg to make an MP4.

Units are geometric (G = c = 1, M = 1). The spin points along +z.

## Build

The build needs a C++20 compiler, CMake ≥ 3.22, Kokkos ≥ 4 (built with
CUDA and/or OpenMP), HDF5 (C library) and ffmpeg.

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_CXX_COMPILER=$KOKKOS/bin/nvcc_wrapper \
  -DKokkos_ROOT=$KOKKOS -DHDF5_ROOT=$HDF5
cmake --build build
```

On the workstation, run `scripts/build_workstation.sh`. It builds
against the dependencies in `~/genrel-deps` and `~/hdf5-install`:
- Kokkos 5.3.1, shared libraries, CUDA sm_89 plus OpenMP;
- a conda-forge environment with Python 3.12, numpy, scipy, h5py, astropy,
  pytest, nanobind, ffmpeg and ninja;
- SageManifolds from `pip install passagemath-standard`. The modular
  `passagemath-manifolds` package does not exist on PyPI.

Run Sage scripts under `timeout --foreground`. Plain `timeout` stops Sage at
import time.

**Important:** run `source scripts/env.sh` before running anything. The folder
`~/lammps-install/lib` contains its own old `libcuda.so.1`. Because it is on
`LD_LIBRARY_PATH`, it shadows the system driver and every CUDA program fails
with `cudaErrorSystemDriverMismatch`. `env.sh` removes such folders from the
path for the current shell only.

## Run

```bash
source scripts/env.sh
./build/genrel_run list
./build/genrel_run all --outdir outputs          # GPU; add --host for the CPU
./build/genrel_render outputs/zoom_whirl.h5 outputs/zoom_whirl.mp4 --seconds 30 --extent 14
./build/genrel_run bench --n 131072 --cpu-n 8192 --tmax 300
scripts/make_movies.sh                           # all scenarios plus eight MP4s
(cd python && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/genrel-deps/conda/bin/python -m pytest tests)
(cd build && ctest --output-on-failure)
```

## Validation (ctest, RTX 4080 SUPER)

| test | result |
|---|---|
| metric_identity | ‖g g⁻¹ − 1‖ = 2.2e-16; autodiff matches finite differences to 1.8e-11 |
| schwarzschild_isco | ISCO from R″ = 0 is 6M to 4e-10; separatrix 6 + 2e is exact; circular orbit at r = 6.5M holds to 1.4e-9 over 2000 M |
| kerr_isco | numerical ISCO matches Bardeen–Press–Teukolsky to < 1e-9 for a = 0.5, 0.9, 0.99, prograde and retrograde |
| photon_sphere | r = 3M orbit holds to 9e-10 for 50 M; Kerr a = 0.9 prograde and retrograde photon orbits hold for 40 M |
| perihelion | azimuth per radial period at p = 20, e = 0.3 matches the exact elliptic-integral value to 4.8e-13 rad |
| conservation | Kerr a = 0.9, p = 8, e = 0.4, i = 45°, 10⁴ M: \|ΔH\| = 7.6e-11, \|ΔE\| = 1e-16, \|ΔL_z\|/L_z = 6.9e-10, \|ΔQ\|/Q = 1.3e-9 |
| cpu_gpu | 33 scattering orbits: same outcome for each, states agree to 6.5e-9 (relative) |
| hdf5_roundtrip | write followed by read returns the data exactly |
| cosmo_analytic | Einstein–de Sitter, radiation and flat matter+Λ: age, a(t) and χ(z) match the closed forms to ≤ 1e-15; Planck-like age is 13.786 Gyr |
| flrw_redshift | GPU null geodesic emitted at z = 3 reaches the observer at exactly t0 (\|x\|/χ ≈ 3e-12) with E_emit/E_obs = 1 + z to 3e-11; flat, open and closed |
| kasner | p₁+p₂+p₃ = p₁²+p₂²+p₃² = 1; photon energy ∝ t^{−p₁} to 1e-13 |
| sds | horizons are roots to 1e-16; photon sphere stays at 3M with Λ; a particle at rest at the static radius stays there |
| star_tov | interior pressure satisfies TOV to 1e-10; metric continuous at the surface; mass shell holds through the star |

**pytest (21/21 passed, 2 min 39 s)**: our distances, age, lookback time and
H(z) match astropy to 1e-6 (relative) for flat ΛCDM with radiation and for
open/closed models; the GPU geodesic redshift matches 1/a to 1e-9 through the
bindings; Kerr orbit invariants and HDF5 round trip pass; Schwarzschild, RN
(with ∇F = 0), SdS/de Sitter, the Friedmann equations, a ∝ t^{2/3} and
t^{1/2}, de Sitter and Milne slicings, the Kasner rules, TOV for the
constant-density star and parabolic LTB are all derived and certified; and the
RN metric goes through codegen, compiles, runs on the GPU and holds a circular
orbit to 1e-7.

## Performance (RTX 4080 SUPER vs Ryzen 9 7900X, 24 threads, FP64)

- GPU: 131 072 geodesics to t = 300 M in 0.39 s, which is 3.4e5 geodesics/s
  and 9.7e7 RK steps/s.
- CPU (OpenMP): 7.8e4 geodesics/s and 2.3e7 RK steps/s.
- The GPU is **4.3×** faster. Consumer Ada GPUs run FP64 at 1/64 of their FP32
  rate, so the GPU advantage in double precision is modest. Ray tracing for
  lensing images (milestone 2) can use mixed precision.
- Movies: 900 frames at 1280×720 take about 35–75 s each on the CPU.

## Movies (`outputs/`)
`bound_orbits`, `zoom_whirl`, `scattering`, `photons` (milestone 1);
`star` (particles and light passing through a constant-density star),
`lcdm` (comoving galaxies in an expanding ΛCDM universe and light from
z = 1, 3, 6 reaching us today, with t, a, z and the photon's accumulated
redshift), `kasner` (a sphere of test particles deformed by anisotropic
expansion) and `sds` (a black hole in de Sitter space: matter inside the static
radius falls in, matter outside it is carried away).

## Layout

```
include/genrel/  dual.hpp metrics.hpp geodesic.hpp kerr.hpp initial_data.hpp batch.hpp io.hpp dispatch.hpp
src/             io.cpp (HDF5), scenarios.cpp
apps/            genrel_run.cpp, genrel_render.cpp, font5x7.hpp
tests/           genrel_tests.cpp (one ctest per case)
scripts/         build_workstation.sh env.sh make_movies.sh
```

## Milestone 2: cosmology, the symbolic Einstein solver and Python

### Cosmological relativity (C++, `include/genrel/cosmology.hpp`)
- **Friedmann background** with radiation, matter, curvature and CPL dark
  energy w(a) = w0 + wa(1 − a). Defaults are Planck-2018-like and can be
  overridden. It gives a(t), H(z), cosmic and conformal time, age, lookback
  time, comoving/transverse/luminosity/angular-diameter distances, and the
  Hubble radius, particle horizon and event horizon. Integrals use 8-point
  Gauss–Legendre on a 20 000-node ln a grid.
- **FLRW metric** for the geodesic engine, in comoving Cartesian coordinates,
  with k = −1/0/+1. a(t) is stored as a cubic-Hermite table in Kokkos
  `SharedSpace`, so dual numbers differentiate it on the GPU.
- **Other spacetimes**: Kasner (vacuum Bianchi I), Schwarzschild–de Sitter
  (with its black-hole horizon, cosmological horizon and static radius), and a
  constant-density star (Schwarzschild interior + exterior) that particles and
  light pass through.
- **Scenarios**: `star`, `lcdm` (comoving galaxies plus light emitted at
  z = 1, 3, 6 that reaches us exactly today), `kasner` and `sds`.

### Symbolic Einstein equations (`python/genrel/symbolic`, SageManifolds via passagemath)
```python
from genrel.symbolic import Assumptions, build, solve, identify, SPHERICAL
P = build(Assumptions("static_spherical", "maxwell"))      # ansatz + T_ab + E_ab
s = solve(P)                                               # closed form, certified
identify(s.metric, "spherical", SPHERICAL)                 # [("Reissner-Nordstrom", {M_c: M, Q_c: Q}), ...]
from genrel.symbolic import codegen                        # solved metric -> C++ -> GPU geodesics
exe = codegen.build(codegen.generate(s.metric, "static_spherical", "rn", {"M": 1, "Q": 0.5}, mass=1, horizon=1.866))
```
- **Assumptions**: static spherical, stationary axisymmetric (Lewis–Papapetrou;
  equations only), FLRW (k = −1/0/+1), Bianchi I, LTB. Matter: vacuum, Λ,
  perfect fluid p = wρ, dust, a Maxwell field (charged spherical) and a
  minimally coupled scalar field (equations only).
- **Pipeline**: build the metric ansatz → form E_ab = G_ab + Λg_ab − 8πT_ab →
  reduce (Hamiltonian constraint, energy conservation) → closed form with
  `desolve` or an ansatz (power law, exponential), otherwise numerics → certify
  by substituting back and simplifying every E_ab to zero, or report a residual
  norm for numeric solutions → identify by matching R, R_abR^ab and the
  Kretschmann scalar against a catalogue of known solutions (Minkowski,
  Schwarzschild, RN, de Sitter, SdS, RN–dS, Schwarzschild interior, FLRW
  dust/radiation, de Sitter slicing, Kasner) → generate C++ for the GPU engine.
- Results (all certified): vacuum → Schwarzschild; Maxwell →
  Reissner–Nordström, and the field satisfies ∇_aF^{ab} = 0; Λ-vacuum →
  Schwarzschild–de Sitter (M = 0 gives de Sitter); dust → a ∝ t^{2/3};
  radiation → a ∝ t^{1/2}; Λ-vacuum FLRW → de Sitter; k = −1 vacuum → Milne,
  recognised as flat spacetime; Bianchi I vacuum → the Kasner conditions;
  parabolic LTB dust; constant-density star → TOV solved numerically and
  matching the Schwarzschild interior.

### Python bindings (`genrel`, nanobind)
`genrel.integrate`, `state_from_constants`, `state_from_velocity`,
`invariants`, `Background`, `kerr.*`, `write_trajectories`,
`read_trajectories` and `render_movie`. Every loop runs in C++ and states come
back as NumPy arrays. Build with `-DGENREL_PYTHON=ON` (the workstation script
does this) and set `PYTHONPATH=python`. The Python module needs Kokkos built as
shared libraries.

## Milestone 3: observable spacetime effects

### GPU ray tracer (`include/genrel/raytrace.hpp`, `apps/genrel_image.cpp`)
- **Camera**: a pinhole camera at any event, with an orthonormal tetrad built
  by Gram–Schmidt in the local metric. The observer is static, a ZAMO
  (automatically inside an ergoregion), or follows any given 4-velocity, such
  as a freely falling camera, which brings in aberration automatically.
- **Rays**: backward null geodesics k = −u + nⁱeᵢ, so that E_obs = 1. They
  are integrated with the same Dormand–Prince stepper, which now takes the
  floating-point type as a template parameter. FP32 is used for images and
  FP64 for validation.
- **What rays hit**:
  - the horizon. In ingoing Kerr–Schild coordinates, rays falling onto the
    past horizon are detected by t → −∞ or by step-size collapse next to the
    horizon.
  - the celestial sphere, with stars and a 15° coordinate grid so that lensing
    is easy to see.
  - an optically thick, geometrically thin prograde Keplerian disk with
    Page–Thorne flux, redshift g = 1/(k·u_emit) and intensity ∝ g⁴F.
    Higher-order images appear naturally.
- **Output**: PNG via ffmpeg, and NumPy arrays through `genrel.raytrace()`
  (rgb, pixel class, g, r_hit).
- **Timings (RTX 4080 SUPER)**: 1920×1080, Kerr a = 0.9 with disk and sky:
  - FP32: 0.066 s (31.6 Mrays/s, 37 steps per ray);
  - FP64: 2.45 s (0.85 Mrays/s).
  - FP32 is 37× faster and classifies more than 99.5% of pixels the same as
    FP64 (redshift error < 1e-4; test `fp32_vs_fp64`).
  - Movie frames at 1280×720 take 0.035 s.

### Fields and surfaces (`include/genrel/fields.hpp`, `apps/genrel_fields.cpp`)
- **Curvature**: Christoffel symbols from dual numbers, Riemann tensor,
  tetrads, the ZAMO angular velocity ω = −g_tφ/g_φφ, and the Weyl parts
  E_ij and B_ij in any observer frame.
- **Tendex and vortex lines**: integral curves of the eigenvectors of E_ij
  and B_ij (Nichols et al. 2011), with horizon tendicity and vorticity.
- **Gyroscopes**: parallel transport of the spin covector along geodesics,
  as a 12-component system.
- **Special surfaces for any stationary metric**: event horizon (g^{RR} = 0
  with the trapped side inside), ergosurface (g_tt = 0), equatorial photon
  orbits and ISCO, all from Killing-vector inner products. They are stored in
  HDF5 `/surfaces` and drawn by the movie renderer, so generated metrics get
  them too.

### Validation (ctest 23/23, pytest 22/22)
| test | result |
|---|---|
| shadow_schwarzschild | shadow angular radius for static observers at 20 M and 1000 M = asin(√27 M/r · √(1−2M/r)) to 1e-12 |
| shadow_kerr | horizontal shadow edges vs the Bardeen critical curve for a = 0.5, 0.9, 0.998 at i = 90°, 60°, 17°: all within 1.1e-4 M (observer at 10⁵ M) |
| deflection | light bending at b = 500 M and 2000 M = 4M/b + 15πM²/4b² + 128M³/3b³ to 3e-7 (relative) |
| disk | Page–Thorne closed form = integral form to 1e-10; face-on redshift g = √(1−3M/r)/√(1−2M/r_obs) to 3e-8 |
| fp32_vs_fp64 | FP32 images agree with FP64 (> 99.5% of pixels, \|Δg\| < 1e-4) |
| frame_dragging | ω on the horizon = Ω_H = a/(r₊²+a²) to machine precision for a = 0.5, 0.9, 0.998; ω → 2J/r³ |
| geodetic | gyroscope on circular Schwarzschild orbits precesses 2π[1−√(1−3M/r)] per orbit to 2e-8 |
| lense_thirring | nodal precession of inclined Kerr orbits = Ω_φ − Ω_θ to 0.1%; → 2J/r³ in the weak field (4% at r = 200 M, as expected from O(a/√r) terms) |
| tidal | Schwarzschild eigenvalues (−2M/r³, M/r³, M/r³) to 1e-14 with a radial stretching eigenvector and B = 0; Kerr E and B symmetric and traceless to 1e-11 |
| surfaces | generic horizon and ergosurface lie on Kerr's r₊ and 1+√(1−a²cos²θ) to 1e-15; ISCO and photon orbits match BPT; SdS picks the black-hole horizon, not the cosmological one |

### Movies and stills (`outputs/`)
- `kerr_orbit_raytraced.mp4`: a static camera circling a Kerr hole
  (a = 0.9) at r = 35 M, inclination 15°–95°, with the disk and the lensed sky
- `schwarzschild_infall.mp4`: a freely falling camera from r = 30 M through
  the horizon to r = 0.2 M, split screen (toward the hole | back outward);
  the camera's worldline is itself integrated by the engine
- `lensing_flyby.mp4`: a Schwarzschild hole crossing a star field, with an
  Einstein ring at alignment
- `tendex.mp4`, `vortex.mp4`: Kerr tendex and vortex lines, with the horizon
  coloured by tendicity or vorticity
- `gyroscope.mp4`: a gyroscope on an inclined eccentric Kerr orbit
  (geodetic + Lense–Thirring precession)
- `stills/shadow_a*.png` and `stills/disk_a*.png`: shadows and disks for
  a = 0, 0.5, 0.9, 0.998

## Milestone 4: gravitational waves, source ↔ detector (`python/genrel/gw`)

The GW stack reuses established, validated codes and does not reimplement them.
Python orchestrates; the heavy work stays in LAL's C code or in JAX kernels on
the GPU. It lives in its own conda environment (`~/genrel-deps/gw`, Python
3.12), so its numpy/JAX pins don't disturb the Sage environment.

| package | role | licence |
|---|---|---|
| LALSuite 7 (lal, lalsimulation) | IMRPhenomXPHM/TPHM, NRSur7dq4, detectors, PSDs | GPL-2.0-or-later |
| pySEOBNR 0.3 | SEOBNRv5PHM waveforms and EOB dynamics | GPL-3.0 |
| Bilby 2.8 + dynesty 3 | PE on the CPU, relative binning | MIT |
| jim 0.6 + ripple 0.5 (JAX, CUDA 12) | PE on the GPU (flowMC), heterodyned likelihood | MIT |
| gwpy 4, gwosc | open data, whitening, Q-transforms | GPL-3.0 / MIT |
| qnm, surfinBH, sxs | Kerr QNMs, NR remnant fits, SXS NR waveforms | MIT |
| ligo.skymap | sky areas | GPL-3.0 |

### Forward: source → detector
- `genrel.gw.Binary` → `polarizations()` / `modes()` for IMRPhenomXPHM (LAL;
  modes via IMRPhenomTPHM, because this LAL build does not provide XPHM
  time-domain modes), SEOBNRv5PHM (pySEOBNR) and NRSur7dq4 (LAL data file
  from Zenodo 14999310).
- `project()` applies antenna patterns and light-travel delays for H1, L1,
  V1 and K1. `colored_noise()` and `psd()` use the O4 design curves of
  T1800545 (aLIGO 175 Mpc, AdV O4, KAGRA 80 Mpc). `optimal_snr()`,
  `matched_filter_snr()` and `mismatch()` compute SNRs and overlaps. KAGRA O4
  strain is not public, so K1 is simulation-only.
- **Validation (pytest 7/7)**:
  - antenna patterns from the arm geometry match LAL to 3e-7 (LAL stores the
    tensor in single precision);
  - H1–L1 delays stay within the 10 ms baseline;
  - peak |r h₂₂/M| for q = 1, non-spinning: SEOBNRv5PHM 0.3941, NRSur7dq4
    0.3937 and IMRPhenomTPHM 0.3938 against SXS:BBH:1132's 0.3934;
  - mismatches for a precessing GW150914-like system: XPHM–SEOBNRv5PHM
    0.70%, XPHM–NRSur 0.70%, SEOBNRv5PHM–NRSur 0.49%;
  - the design-PSD noise reproduces its PSD to 5%;
  - matched-filter SNR in noise is within ~1σ of the optimal SNR.

### Inverse: data → source
- GWOSC strain via gwpy (4 kHz). The PSD is a median Welch estimate from
  128 s of off-source data; Q-transforms are in `outputs/gw/*qtransform.png`.
- **jim (GPU)**: `pe.jim_toml()` builds the config and `jim-run` runs it,
  with a heterodyned likelihood, flowMC, and a CMA-ES reference point (or the
  injected values for P–P). Note that jim's `t_c` is an offset from the
  trigger time, not GPS.
- **Bilby (CPU)**: dynesty with 1000 live points and 22 processes, the
  relative-binning likelihood, distance marginalisation, and the fiducial
  point optimised from jim's median.
- Results are compared with the published LVK PESummary releases (GWTC-2.1
  for GW150914; GWTC-5.0 for GW250114).

### Results on real events (medians, 90% intervals; detector-frame chirp mass)

| | GW150914, LVK GWTC-2.1 | jim IMRPhenomXAS | Bilby IMRPhenomXPHM | GW250114, LVK GWTC-5.0 | jim IMRPhenomXAS | Bilby IMRPhenomXPHM |
|---|---|---|---|---|---|---|
| 𝓜_det [M☉] | 30.69 | 30.97 | 30.65 | 31.20 | 31.05 | 30.76 |
| q | 0.875 | 0.872 | 0.870 | 0.958 | 0.920 | 0.958 |
| χ_eff | −0.04 | −0.03 | −0.04 | −0.03 | −0.04 | −0.05 |
| d_L [Mpc] | 473 | 361 | 498 | 405 | 464 | 348 |
| 90% sky area [deg²] | 251 | 226 | 148 | 41 | 15 | 35 |
| wall time | | 24 min (4080) | 5.8 h (22 cores) | | 17.5 min (4080) | 8.0 h (22 cores) |

All our medians lie within the published LVK 90% intervals
(`outputs/gw/*_comparison.json`, `*_corner.png`, `*_skymap.png`). The
aligned-spin jim runs give narrower sky areas, because the simpler model has
fewer degrees of freedom; read that as model systematics, not as better
localisation. Plots of the jim XAS run use only H1 and L1, as do the LVK and
Bilby runs.

**Lessons recorded.**
- jim's `t_c` is relative to the trigger time; absolute GPS bounds give a flat
  likelihood.
- jim with fully precessing IMRPhenomXPHM evaluates every chain at once and
  needs about 148 GiB of GPU memory. Use `chain_batch_size`, or
  IMRPhenomPv2/XAS on a 16 GB card.
- Bilby's relative-binning likelihood is only accurate near its fiducial
  point. The automatic fiducial optimisation drifted to a spurious mode for
  the loud GW250114 (q pinned at the prior edge, d_L ≈ 42 Mpc). The fix,
  `fiducial_candidates`, scores 3000 jim samples with the exact LAL
  likelihood and starts from the best one; the rerun's fiducial had
  log L = 1828 against ≈ 250 before. The failed run is kept as
  `*_attempt1_wrongmode`.

### P–P test (calibration)
jim with IMRPhenomXAS, H1/L1/V1 design-PSD Gaussian noise, and 8 s segments.
The injections are drawn from exactly the sampling prior (uniform 𝓜 in
[20, 40], uniform q in [0.125, 1], uniform aligned spins, d_L ∝ d² on
[100, 800] Mpc, isotropic inclination and uniform phase). Sky position,
polarisation and arrival time are held at their true values, so this is a
**restricted** P–P test: it avoids flowMC's sky-mode collapse, which made the
first full-sky attempt unreliable (`~/genrel-data/pp_attempt*`).
- **Result after 36 injections:** combined p = 0.28. Per-parameter KS
  p-values: 𝓜 0.46, q 0.10, χ₁ 0.47, χ₂ 0.63, d_L 0.07, φ 0.35, ι 0.76
  (`outputs/gw/pp_test.png`).
- A low q p-value (0.005) at 23 injections prompted a check: the injected q
  and 𝓜 match the sampling prior exactly (KS p = 0.52, 0.18), and the
  deviation shrank to p = 0.10 with more injections, consistent with a
  statistical fluctuation.
- About 21 min per injection while Bilby shared the CPU. The queue continues
  to 50 injections, then runs jim with IMRPhenomPv2 for both events.

### Source reconstruction movies
From a posterior sample, the two-body motion comes from SEOBNRv5PHM's EOB
dynamics:
- separation and orbital phase from `dynamics`;
- the precessing orbital plane L̂_N and n̂ from `dyn_full_EOB`;
- spin vectors from `pn_dynamics`.

The remnant comes from the model's final mass and spin. The far-zone strain
r h₊ = Σ r h_lm(t−r) ₋₂Y_lm(π/2, φ) is drawn on the orbital plane, with an
inset of the whitened H1 data and the reconstructed signal, synchronised in
time. As a check, the ringdown frequency of h₂₂ matches the Kerr 220 QNM of
the remnant (qnm package) to about 1%. **This is a PN/EOB reconstruction,
not a full numerical-relativity evolution.**

Movies: `gw150914_reconstruction.mp4` (maximum-likelihood Bilby sample;
remnant 0.957 M, χ_f 0.71), `gw250114_reconstruction.mp4` (jim posterior
median; remnant 0.952 M, χ_f 0.68) and `gw_forward_q4_precessing.mp4`
(precessing 48+12 M☉ binary at 500 Mpc; optimal SNRs H1 8, L1 11, V1 16,
K1 6).

Not done yet: the Ernst-equation solver for stationary axisymmetric spacetimes,
lensing images, and gravitational-wave source inference.

Licence: GPL-3.0-or-later (see `LICENSE`).
