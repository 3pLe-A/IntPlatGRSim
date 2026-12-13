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

## Validation (ctest, RTX 4080 SUPER): 13/13 passed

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

Not done yet: the Ernst-equation solver for stationary axisymmetric spacetimes,
lensing images, and gravitational-wave source inference.

Licence: GPL-3.0-or-later (see `LICENSE`).
