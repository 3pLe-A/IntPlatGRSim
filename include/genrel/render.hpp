// SPDX-License-Identifier: GPL-3.0-or-later
// Offline movie renderer for genrel trajectory files.
#pragma once
#include <string>

namespace genrel {

struct RenderOptions {
  int width = 1280, height = 720, fps = 30;
  double seconds = 24;
  double extent = 0;      // scene half-size; 0 = automatic
  double elevation = 28;  // camera elevation, degrees
  double orbit = 0.25;    // camera turns over the movie
  double trail = 0.2;     // trail fade time as a fraction of the run
  double t_start = -1e300, t_end = 1e300;  // clip the movie to this coordinate-time window
};

// Renders `h5` to `mp4` through ffmpeg ($GENREL_FFMPEG or ffmpeg on PATH).
// Returns 0 on success.
int render_movie(const std::string& h5, const std::string& mp4, const RenderOptions& opt);

}  // namespace genrel
