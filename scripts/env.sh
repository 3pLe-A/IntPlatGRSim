# Source before running genrel on the workstation:  source scripts/env.sh
# Drops library folders that ship their own libcuda.so.1 (e.g. ~/lammps-install/lib),
# which would shadow the system driver and fail with cudaErrorSystemDriverMismatch.
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | while read -r d; do
  [ -n "$d" ] && [ ! -e "$d/libcuda.so.1" ] && printf '%s:' "$d"; done | sed 's/:$//')
export OMP_PROC_BIND=spread OMP_PLACES=threads
export GENREL_FFMPEG=${GENREL_FFMPEG:-$HOME/genrel-deps/conda/bin/ffmpeg}
