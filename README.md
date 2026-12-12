# genrel

An integrated General Relativity platform written in C++20 with Kokkos (CUDA on
the GPU, OpenMP on the CPU). Milestone 1 covers test-particle dynamics around a
black hole, from initial data through to an offline movie:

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
against the dependencies in `~/genrel-deps` (Kokkos 5.3.1 with CUDA for sm_89,
plus OpenMP; ffmpeg and ninja come from conda-forge) and `~/hdf5-install`.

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
scripts/make_movies.sh                           # all scenarios plus four MP4s
(cd build && ctest --output-on-failure)
```

## Validation (ctest, RTX 4080 SUPER): 8/8 passed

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

## Performance (RTX 4080 SUPER vs Ryzen 9 7900X, 24 threads, FP64)

- GPU: 131 072 geodesics to t = 300 M in 0.39 s, which is 3.4e5 geodesics/s
  and 9.7e7 RK steps/s.
- CPU (OpenMP): 7.8e4 geodesics/s and 2.3e7 RK steps/s.
- The GPU is **4.3×** faster. Consumer Ada GPUs run FP64 at 1/64 of their FP32
  rate, so the GPU advantage in double precision is modest. Ray tracing for
  lensing images (milestone 2) can use mixed precision.
- Movies: 900 frames at 1280×720 take about 35 s each on the CPU.

## Layout

```
include/genrel/  dual.hpp metrics.hpp geodesic.hpp kerr.hpp initial_data.hpp batch.hpp io.hpp dispatch.hpp
src/             io.cpp (HDF5), scenarios.cpp
apps/            genrel_run.cpp, genrel_render.cpp, font5x7.hpp
tests/           genrel_tests.cpp (one ctest per case)
scripts/         build_workstation.sh env.sh make_movies.sh
```

Not in milestone 1: nanobind Python bindings, Einstein-equation solvers,
lensing images and gravitational-wave source inference.

Licence: GPL-3.0-or-later (see `LICENSE`).
