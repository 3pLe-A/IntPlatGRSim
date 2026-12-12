#!/bin/bash
# Run all scenarios on the GPU and render one MP4 per scenario into outputs/.
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p outputs
./build/genrel_run all --outdir outputs
./build/genrel_render outputs/bound_orbits.h5 outputs/bound_orbits.mp4 --seconds 30 --extent 20 --elevation 30
./build/genrel_render outputs/zoom_whirl.h5   outputs/zoom_whirl.mp4   --seconds 30 --extent 14 --elevation 25 --trail 0.1
./build/genrel_render outputs/scattering.h5   outputs/scattering.mp4   --seconds 20 --extent 30 --elevation 35 --trail 0.5
./build/genrel_render outputs/photons.h5      outputs/photons.mp4      --seconds 20 --extent 12 --elevation 40 --trail 1.0
