#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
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
./build/genrel_render outputs/star.h5   outputs/star.mp4   --seconds 24 --extent 18 --elevation 35 --trail 0.3
./build/genrel_render outputs/lcdm.h5   outputs/lcdm.mp4   --seconds 30 --elevation 25 --orbit 0.15 --trail 1.0 --extent 5500 --tmax 4400
./build/genrel_render outputs/kasner.h5 outputs/kasner.mp4 --seconds 24 --elevation 20 --orbit 0.3 --trail 0.05
./build/genrel_render outputs/sds.h5    outputs/sds.mp4    --seconds 20 --extent 45 --elevation 50 --trail 0.5
# Milestone 3: ray-traced images and field movies
mkdir -p outputs/stills
./build/genrel_image shadows outputs/stills
./build/genrel_image orbit outputs/kerr_orbit_raytraced.mp4 --a 0.9 --r 25 --frames 720
./build/genrel_image fall  outputs/schwarzschild_infall.mp4 --r 30 --frames 720
./build/genrel_image lens  outputs/lensing_flyby.mp4 --frames 600
./build/genrel_fields tendex outputs/tendex.h5
./build/genrel_fields vortex outputs/vortex.h5
./build/genrel_fields gyro   outputs/gyro.h5
./build/genrel_render outputs/tendex.h5 outputs/tendex.mp4 --seconds 20 --extent 7 --elevation 22 --orbit 0.5 --trail 5
./build/genrel_render outputs/vortex.h5 outputs/vortex.mp4 --seconds 20 --extent 7 --elevation 22 --orbit 0.5 --trail 5
./build/genrel_render outputs/gyro.h5   outputs/gyroscope.mp4 --seconds 30 --extent 12 --elevation 30 --orbit 0.25 --trail 0.08
