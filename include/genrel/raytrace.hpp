// SPDX-License-Identifier: GPL-3.0-or-later
// Backward ray tracing of images for any genrel metric.
//
// A pinhole camera sits at an event with an observer 4-velocity u (static,
// ZAMO, or any given velocity -- e.g. a freely falling camera, which brings in
// aberration automatically).  For each pixel the past-directed null geodesic
//   k = -u + n^i e_i      (so that -p_photon . u_camera = 1)
// is integrated with the engine's Dormand–Prince stepper until it reaches the
// horizon, escapes to the celestial sphere, or hits an optically thick,
// geometrically thin equatorial disk (Kerr/Schwarzschild).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "genrel/dispatch.hpp"

namespace genrel {

struct CameraSpec {
  double pos[4] = {0, 30, 0, 0};  // event (t, x, y, z) in the metric's coordinates
  double u[4] = {0, 0, 0, 0};     // observer 4-velocity (contravariant); all zero = static or ZAMO
  double look[3] = {-1, 0, 0};    // viewing direction (coordinate components)
  double up[3] = {0, 0, 1};
  double fov_deg = 30;  // horizontal field of view
  int width = 640, height = 360;
};

// Camera at Boyer–Lindquist-like (r, inclination, azimuth) looking at the origin.
CameraSpec camera_at(const MetricSpec& m, double r, double incl_deg, double azim_deg, double fov_deg, int width,
                     int height);

struct SceneSpec {
  bool disk = true;
  double disk_rin = -1;   // < 0: prograde ISCO
  double disk_rout = 20;  // BL radius, units of M
  int sky = 1;            // 0 black, 1 stars + coordinate grid, 2 checkerboard
  double r_far = 0;       // escape radius (0: 2 * camera radius + 50)
  bool fp32 = true;       // integrate rays in single precision
  double rtol = -1;       // default: 1e-6 (FP32) or 1e-9 (FP64)
  int max_steps = 400000;  // near |a| = M rays linger at the horizon for > 1e5 steps
  double exposure = 0;    // display scaling of disk intensity (0: automatic)
};

enum PixelClass : uint8_t { kPixHorizon = 0, kPixSky = 1, kPixDisk = 2, kPixFailed = 3 };

struct Image {
  int width = 0, height = 0;
  std::vector<float> rgb;      // linear RGB, 3 per pixel
  std::vector<uint8_t> cls;    // PixelClass
  std::vector<float> redshift; // g = E_obs / E_emit for disk pixels
  std::vector<float> r_hit;    // disk radius (BL) of the first hit
  std::vector<float> dir;      // escaped rays: celestial direction (theta, phi) per pixel
  double seconds = 0;          // kernel time
  long total_steps = 0;
};

Image raytrace(const MetricSpec& m, const CameraSpec& cam, const SceneSpec& scene);

// 8-bit sRGB with a simple filmic tone map.
std::vector<unsigned char> to_rgb8(const Image& img, double exposure = 1.0);
// Writes PNG through ffmpeg ($GENREL_FFMPEG).
void write_png(const std::string& path, const Image& img, double exposure = 1.0);

// Page–Thorne flux of a Kerr thin disk (units M = 1, accretion rate 1), r >= ISCO.
double page_thorne_flux(double a, double r);

}  // namespace genrel
