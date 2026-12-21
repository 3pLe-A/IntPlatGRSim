#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build the cosmology dependencies under ~/genrel-deps (no root needed):
#   CLASS v3.4.5 (LGPL-3.0, linked into genrel) and, with "gevolution" as argument,
#   gevolution 1.2 + LATfield2 (MIT / MIT-style, run as a separate program).
set -e
D=${GENREL_DEPS:-$HOME/genrel-deps}
mkdir -p "$D/src"; cd "$D/src"
[ -d class_public ] || git clone --depth 1 -b v3.4.5 https://github.com/lesgourg/class_public.git
make -C class_public -j "${JOBS:-$(nproc)}" libclass.a
[ "$1" = gevolution ] || exit 0
E=$D/gevo
[ -d "$E" ] || "${CONDA:-conda}" create -y -p "$E" -c conda-forge --override-channels \
  cxx-compiler mpich fftw gsl "hdf5=*=mpi_mpich*" make
[ -d gevolution-1.2 ] || git clone --depth 1 https://github.com/gevolution-code/gevolution-1.2.git
[ -d LATfield2 ] || git clone --depth 1 https://github.com/daverio/LATfield2.git
export PATH=$E/bin:$PATH
# The default limits (32 outputs, 256 characters per value) silently drop long snapshot lists.
make -C gevolution-1.2 -B COMPILER=mpic++ INCLUDE="-I$E/include -I$D/src/LATfield2" \
  LIB="-L$E/lib -Wl,-rpath,$E/lib -lfftw3 -lm -lhdf5 -lgsl -lgslcblas" \
  DLATFIELD2="-DFFT3D -DHDF5 -DH5_HAVE_PARALLEL -DMAX_OUTPUTS=256 -DPARAM_MAX_LENGTH=4096 -DPARAM_MAX_LINESIZE=8192"
