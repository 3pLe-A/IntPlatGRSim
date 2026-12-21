# SPDX-License-Identifier: GPL-3.0-or-later
# Source before running genrel on Linux:  source scripts/env.sh
# Drops library folders that ship their own libcuda.so.1,
# which would shadow the system driver and fail with cudaErrorSystemDriverMismatch.
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | while read -r d; do
  [ -n "$d" ] && [ ! -e "$d/libcuda.so.1" ] && printf '%s:' "$d"; done | sed 's/:$//')
export OMP_PROC_BIND=spread OMP_PLACES=threads
_f=${GENREL_DEPS:-$HOME/genrel-deps}/conda/bin/ffmpeg
if [ -z "$GENREL_FFMPEG" ] && [ -x "$_f" ]; then export GENREL_FFMPEG=$_f; fi; unset _f
