// SPDX-License-Identifier: GPL-3.0-or-later
// genrel_image: ray-traced stills and movies.
//
//   genrel_image still  out.png [--metric kerr] [--a 0.9] [--r 30] [--incl 80] [--azim 0] [--fov 35]
//                       [--w 1280] [--h 720] [--fp64] [--nodisk] [--sky 0|1|2] [--exposure E]
//   genrel_image orbit  out.mp4 [--a 0.9] [--r 25] [--frames 600] ...   camera circling a Kerr hole with a disk
//   genrel_image fall   out.mp4 [--r 30] [--frames 600] ...             camera falling into a Schwarzschild hole
//   genrel_image lens   out.mp4 [--frames 600] ...                      a black hole passing in front of the stars
//   genrel_image shadows DIR                                            stills for a = 0, 0.5, 0.9, 0.998
//   genrel_image bench                                                  1920x1080 timings FP32 vs FP64
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>

#include "genrel/batch.hpp"
#include "genrel/raytrace.hpp"

using namespace genrel;

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Args {
  std::map<std::string, std::string> kv;
  double num(const char* k, double d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : std::atof(it->second.c_str());
  }
  bool flag(const char* k) const { return kv.count(k) > 0; }
  std::string str(const char* k, const char* d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
};

FILE* open_movie(const std::string& out, int w, int h, int fps) {
  const char* ff = std::getenv("GENREL_FFMPEG");
  char cmd[1024];
  std::snprintf(cmd, sizeof cmd,
                "%s -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - -c:v libx264 -preset slow "
                "-crf 17 -pix_fmt yuv420p -movflags +faststart \"%s\"",
                ff ? ff : "ffmpeg", w, h, fps, out.c_str());
  FILE* p = popen(cmd, "w");
  if (!p) throw std::runtime_error("cannot start ffmpeg");
  return p;
}

// Burn a one-line caption into the frame (tiny 3x5 digits are overkill; keep it simple: a bar).
void frame_out(FILE* p, const Image& img, double exposure) {
  const auto rgb = to_rgb8(img, exposure);
  fwrite(rgb.data(), 1, rgb.size(), p);
}

SceneSpec scene_from(const Args& A) {
  SceneSpec s;
  s.fp32 = !A.flag("--fp64");
  s.disk = !A.flag("--nodisk");
  s.sky = int(A.num("--sky", 1));
  return s;
}

int still(const std::string& out, const Args& A) {
  MetricSpec m;
  m.name = A.str("--metric", "kerr");
  m.a = A.num("--a", 0.9);
  const CameraSpec c = camera_at(m, A.num("--r", 30), A.num("--incl", 80), A.num("--azim", 0), A.num("--fov", 35),
                                 int(A.num("--w", 1280)), int(A.num("--h", 720)));
  const Image img = raytrace(m, c, scene_from(A));
  write_png(out, img, A.num("--exposure", 1.0));
  std::printf("%s: %dx%d in %.3f s (%.1f Mrays/s, %.0f steps/ray)\n", out.c_str(), img.width, img.height, img.seconds,
              img.width * img.height / img.seconds / 1e6, double(img.total_steps) / (img.width * img.height));
  return 0;
}

int orbit(const std::string& out, const Args& A) {
  MetricSpec m;
  m.name = "kerr";
  m.a = A.num("--a", 0.9);
  const int W = int(A.num("--w", 1280)), H = int(A.num("--h", 720)), N = int(A.num("--frames", 600));
  const double r = A.num("--r", 35);
  SceneSpec sc = scene_from(A);
  FILE* p = open_movie(out, W, H, 30);
  double total = 0;
  for (int f = 0; f < N; ++f) {
    const double s = double(f) / N;
    const double incl = 55 - 40 * std::cos(2 * kPi * s);  // 15 .. 95 degrees
    const CameraSpec c = camera_at(m, r, incl, 360 * s, 55, W, H);
    const Image img = raytrace(m, c, sc);
    total += img.seconds;
    frame_out(p, img, A.num("--exposure", 1.0));
    if (f % 50 == 0) std::fprintf(stderr, "\r  frame %d/%d (%.2f s/frame)", f, N, img.seconds);
  }
  pclose(p);
  std::printf("\n%s: %d frames, mean %.3f s/frame on the GPU\n", out.c_str(), N, total / N);
  return 0;
}

int fall(const std::string& out, const Args& A) {
  // The camera's worldline is itself a geodesic, integrated by the same engine.
  MetricSpec m;
  m.name = "schwarzschild";
  const Schwarzschild sm{1.0};
  const double r0 = A.num("--r", 30);
  const int W = int(A.num("--w", 1280)), H = int(A.num("--h", 720)), N = int(A.num("--frames", 600));
  BatchInput in;
  const double x[3] = {r0, 0, 0}, v[3] = {0, 0, 0};
  in.add(*state_from_velocity(sm, x, v, 1.0), "camera", 1);
  IntegratorConfig cfg;
  cfg.t_max = 1e4;
  cfg.horizon_factor = 0.1;  // keep falling through the horizon down to r = 0.2 M
  cfg.dt_sample = 0.02;
  cfg.max_samples = 500000;
  cfg.rtol = 1e-12;
  auto tr = run_batch<Kokkos::DefaultHostExecutionSpace>(sm, in, cfg);
  const auto& S = tr[0].samples;
  // Frames uniform in proper time: use the affine parameter (= proper time) via dtau = -u.dt ... approximate by
  // resampling on r so the plunge is not rushed: choose samples with r spaced by a smooth easing.
  std::vector<size_t> idx;
  const double rmin = std::sqrt(S.back()[1] * S.back()[1] + S.back()[2] * S.back()[2] + S.back()[3] * S.back()[3]);
  size_t k = 0;
  for (int f = 0; f < N; ++f) {
    const double s = double(f) / (N - 1);
    const double rt = r0 * std::pow(rmin / r0, std::pow(s, 0.85));  // logarithmic in r
    while (k + 1 < S.size() && std::abs(S[k][1]) > rt) ++k;
    idx.push_back(k);
  }
  SceneSpec sc = scene_from(A);
  sc.disk = false;
  sc.r_far = 200;
  FILE* p = open_movie(out, W, H, 30);
  double total = 0;
  std::vector<unsigned char> frame(size_t(W) * H * 3);
  for (int f = 0; f < N; ++f) {
    const State& y = S[idx[f]];
    CameraSpec c;
    for (int i = 0; i < 4; ++i) c.pos[i] = y[i];
    double gi[4][4];
    sm.inverse(y.data(), gi);
    for (int i = 0; i < 4; ++i) {
      c.u[i] = 0;
      for (int j = 0; j < 4; ++j) c.u[i] += gi[i][j] * y[4 + j];
    }
    // Split screen: left looking toward the hole, right looking back out (same observer).
    c.fov_deg = 100;
    c.width = W / 2;
    c.height = H;
    for (int side = 0; side < 2; ++side) {
      c.look[0] = side == 0 ? -1 : 1;
      c.look[1] = c.look[2] = 0;
      const Image img = raytrace(m, c, sc);
      total += img.seconds;
      const auto rgb = to_rgb8(img, 1.0);
      for (int j = 0; j < H; ++j)
        for (int i = 0; i < W / 2; ++i)
          for (int k = 0; k < 3; ++k) frame[(size_t(j) * W + side * (W / 2) + i) * 3 + k] = rgb[(size_t(j) * (W / 2) + i) * 3 + k];
    }
    for (int j = 0; j < H; ++j)  // divider
      for (int k = 0; k < 3; ++k) frame[(size_t(j) * W + W / 2) * 3 + k] = 90;
    fwrite(frame.data(), 1, frame.size(), p);
    if (f % 50 == 0) std::fprintf(stderr, "\r  frame %d/%d r = %.3f M", f, N, std::abs(y[1]));
  }
  pclose(p);
  std::printf("\n%s: %d frames (two views each) from r = %.0f M to r = %.2f M, mean %.3f s/frame\n", out.c_str(), N,
              r0, rmin, total / N);
  return 0;
}

int lens(const std::string& out, const Args& A) {
  MetricSpec m;
  m.name = "schwarzschild";
  const int W = int(A.num("--w", 1280)), H = int(A.num("--h", 720)), N = int(A.num("--frames", 600));
  SceneSpec sc = scene_from(A);
  sc.disk = false;
  sc.r_far = 400;
  FILE* p = open_movie(out, W, H, 30);
  double total = 0;
  for (int f = 0; f < N; ++f) {
    const double s = double(f) / (N - 1);
    CameraSpec c;
    c.pos[1] = -60;               // 60 M from the hole along x
    c.pos[2] = -14 + 28 * s;      // sliding sideways: the hole crosses the field of view
    c.pos[3] = 0.8;
    c.look[0] = 1;
    c.look[1] = c.look[2] = 0;
    c.fov_deg = 40;
    c.width = W;
    c.height = H;
    const Image img = raytrace(m, c, sc);
    total += img.seconds;
    frame_out(p, img, 1.0);
    if (f % 50 == 0) std::fprintf(stderr, "\r  frame %d/%d (%.2f s/frame)", f, N, img.seconds);
  }
  pclose(p);
  std::printf("\n%s: %d frames, mean %.3f s/frame\n", out.c_str(), N, total / N);
  return 0;
}

int shadows(const std::string& dir, const Args& A) {
  std::filesystem::create_directories(dir);
  for (double a : {0.0, 0.5, 0.9, 0.998})
    for (bool disk : {false, true}) {
      MetricSpec m;
      m.name = "kerr";
      m.a = a;
      // Edge-on view without a disk shows the shadow's D shape (frame dragging);
      // with a disk, a slightly tilted view shows the lensed far side above the hole.
      const CameraSpec c = camera_at(m, 50, disk ? 82 : 90, 0, disk ? 34 : 30, int(A.num("--w", 1280)),
                                     int(A.num("--h", 720)));
      SceneSpec sc;
      sc.disk = disk;
      const Image img = raytrace(m, c, sc);
      char path[512];
      std::snprintf(path, sizeof path, "%s/%s_a%.3f.png", dir.c_str(), disk ? "disk" : "shadow", a);
      write_png(path, img, 1.0);
      std::printf("%s: %.3f s\n", path, img.seconds);
    }
  return 0;
}

int bench() {
  MetricSpec m;
  m.name = "kerr";
  m.a = 0.9;
  const CameraSpec c = camera_at(m, 30, 80, 0, 45, 1920, 1080);
  for (bool fp32 : {true, false}) {
    SceneSpec sc;
    sc.fp32 = fp32;
    raytrace(m, c, sc);  // warm-up
    const Image img = raytrace(m, c, sc);
    std::printf("1920x1080 Kerr a=0.9, i=80, disk + sky, %s: %.3f s (%.2f Mrays/s, %.0f steps/ray)\n",
                fp32 ? "FP32" : "FP64", img.seconds, 1920 * 1080 / img.seconds / 1e6,
                double(img.total_steps) / (1920 * 1080));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 2) {
    std::fprintf(stderr, "usage: genrel_image still|orbit|fall|lens|shadows|bench OUT [options]\n");
    return 1;
  }
  const std::string mode = argv[1], out = argc > 2 ? argv[2] : "";
  Args A;
  for (int i = 3; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--fp64" || k == "--nodisk" || i + 1 >= argc) A.kv[k] = "1";
    else A.kv[k] = argv[++i];
  }
  try {
    if (mode == "still") return still(out, A);
    if (mode == "orbit") return orbit(out, A);
    if (mode == "fall") return fall(out, A);
    if (mode == "lens") return lens(out, A);
    if (mode == "shadows") return shadows(out, A);
    if (mode == "bench") return bench();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 1;
}
