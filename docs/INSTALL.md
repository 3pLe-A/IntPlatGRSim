# Installation

Tested on Ubuntu 24.04 (x86-64) with g++ 13.3, on the CPU alone and with an
NVIDIA RTX 4080 SUPER. macOS, Windows and AMD or Intel GPUs have not been tried.

You need a C++20 compiler, CMake 3.22 or newer, HDF5 (C library), ffmpeg (to
write images and movies) and Kokkos 4 or newer. On Ubuntu, the first four are:

```bash
sudo apt install g++ cmake libhdf5-dev ffmpeg
```

## 1. Kokkos

CPU only:

```bash
git clone --depth 1 -b 5.3.1 https://github.com/kokkos/kokkos.git
cmake -S kokkos -B kokkos/build -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_OPENMP=ON \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=$HOME/genrel-deps/kokkos
cmake --build kokkos/build -j && cmake --install kokkos/build
```

For an NVIDIA GPU, install the CUDA toolkit and add these options to the first
`cmake` line. Replace `ADA89` with your card's
[architecture](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html):

```
-DCMAKE_CXX_COMPILER=$PWD/kokkos/bin/nvcc_wrapper -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_ADA89=ON
```

The Python module needs the shared libraries (`BUILD_SHARED_LIBS=ON`).

## 2. Python environment (optional)

Needed for `import genrel`, the symbolic solver and the Python tests. Use Python 3.12:

```bash
python3.12 -m venv ~/genrel-deps/venv
~/genrel-deps/venv/bin/pip install -r requirements/engine.txt
```

`passagemath-standard` (SageManifolds) is large. Leave it out if you do not need
`genrel.symbolic`; its tests are then skipped.

## 3. genrel

```bash
cmake -S . -B build -DKokkos_ROOT=$HOME/genrel-deps/kokkos \
  -DGENREL_PYTHON=ON -DPython_EXECUTABLE=$HOME/genrel-deps/venv/bin/python
cmake --build build -j
```

Leave out the second line's options if you skipped step 2. For a GPU build, add
`-DCMAKE_CXX_COMPILER=$HOME/genrel-deps/kokkos/bin/nvcc_wrapper`. Add
`-DHDF5_ROOT=...` if HDF5 is not in a standard place.

## 4. Check

```bash
(cd build && ctest --output-on-failure)
(cd python && ~/genrel-deps/venv/bin/python -m pytest tests)
```

If pytest fails while loading plugins of other packages, set
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. Run SageManifolds scripts under
`timeout --foreground`; plain `timeout` stops them at import.

## Optional parts

**CLASS** (CMB, matter spectra) and **gevolution** (N-body):

```bash
bash scripts/build_cosmo_deps.sh              # CLASS only
bash scripts/build_cosmo_deps.sh gevolution   # both; needs conda
```

Then add `-DCLASS_ROOT=$HOME/genrel-deps/src/class_public` to step 3.

**Gravitational waves** (`genrel.gw`) go in a second environment, because their
numpy and JAX versions clash with SageManifolds:

```bash
python3.12 -m venv ~/genrel-deps/gw
~/genrel-deps/gw/bin/pip install -r requirements/gw.txt
export LAL_DATA_PATH=~/genrel-deps/lal_data   # folder with NRSur7dq4_v1.0.h5, Zenodo record 14999310
```

## Environment variables

| variable | default | meaning |
|---|---|---|
| `GENREL_DEPS` | `~/genrel-deps` | dependencies used by the helper scripts |
| `GENREL_DATA` | `~/genrel-data` | parameter-estimation runs and caches |
| `GENREL_BUILD` | `build` in the repository | build whose compiler and libraries are reused for generated metrics |
| `GENREL_FFMPEG` | `ffmpeg` on the path | ffmpeg program |
| `GENREL_GW_PYTHON` | folder of the running Python | folder with `jim-run` |

`scripts/build_workstation.sh` does step 3 for a GPU in one go. It expects
`$GENREL_DEPS/kokkos` (CUDA build), `$GENREL_DEPS/conda` (a conda environment
with Python, ninja and `requirements/engine.txt`) and HDF5 in `$HDF5_ROOT`.

## Known problems

- `cudaErrorSystemDriverMismatch`: some software ships its own `libcuda.so.1`,
  which hides the driver's when its folder is on `LD_LIBRARY_PATH`. Run
  `source scripts/env.sh` first; it removes such folders for the current shell.
- `scripts/env.sh` also binds OpenMP threads to cores, so several genrel
  processes started together share the same first core. Unset `OMP_PROC_BIND`
  to run them side by side.
- JAX reserves 75% of the GPU's memory. Set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` when it shares the card with genrel.
