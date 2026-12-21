#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Configure and build genrel for an NVIDIA GPU against dependencies in $GENREL_DEPS
# (default ~/genrel-deps; layout in docs/INSTALL.md).
set -e
D=${GENREL_DEPS:-$HOME/genrel-deps}
cd "$(dirname "$0")/.."
cmake -S . -B build -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$D/conda/bin/ninja \
  -DCMAKE_CXX_COMPILER=$D/kokkos/bin/nvcc_wrapper \
  -DKokkos_ROOT=$D/kokkos \
  -DHDF5_ROOT=${HDF5_ROOT:-$HOME/hdf5-install} \
  $([ -f $D/src/class_public/libclass.a ] && echo -DCLASS_ROOT=$D/src/class_public) \
  -DGENREL_PYTHON=${GENREL_PYTHON:-ON} -DPython_EXECUTABLE=$D/conda/bin/python > build-configure.log
cmake --build build -j ${JOBS:-$(nproc)} > build-compile.log 2>&1 || { grep -E "error|FAILED" build-compile.log | head -60; echo BUILD_FAILED; exit 1; }
test -x build/genrel_run && test -x build/genrel_image && test -x build/genrel_render && test -x build/genrel_tests && echo BUILD_OK
