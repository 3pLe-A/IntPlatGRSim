// SPDX-License-Identifier: GPL-3.0-or-later
// genrel_render traj.h5 out.mp4 [--width W] [--height H] [--fps F] [--seconds S]
//               [--extent R] [--elevation DEG] [--orbit TURNS] [--trail FRAC] [--tmin T] [--tmax T]
#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "genrel/render.hpp"

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 3) {
    std::fprintf(stderr, "usage: genrel_render traj.h5 out.mp4 [options]\n");
    return 1;
  }
  genrel::RenderOptions o;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const double v = std::atof(argv[i + 1]);
    if (k == "--width") o.width = int(v);
    else if (k == "--height") o.height = int(v);
    else if (k == "--fps") o.fps = int(v);
    else if (k == "--seconds") o.seconds = v;
    else if (k == "--extent") o.extent = v;
    else if (k == "--elevation") o.elevation = v;
    else if (k == "--orbit") o.orbit = v;
    else if (k == "--trail") o.trail = v;
    else if (k == "--tmin") o.t_start = v;
    else if (k == "--tmax") o.t_end = v;
  }
  try {
    return genrel::render_movie(argv[1], argv[2], o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
