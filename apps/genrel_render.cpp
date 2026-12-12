// SPDX-License-Identifier: GPL-3.0-or-later
// genrel_render: offline movie of test-particle worldlines from a genrel HDF5 file.
//
//   genrel_render traj.h5 out.mp4 [--width 1280] [--height 720] [--fps 30]
//                 [--seconds 24] [--extent R] [--elevation DEG] [--orbit TURNS]
//                 [--trail FRACTION] [--tmax T]
//
// Software renderer: the outer horizon and the ergosurface are ray-cast exactly
// as surfaces of the Kerr–Schild Cartesian chart; worldlines are depth-tested
// anti-aliased polylines.  Frames are piped as raw RGB to ffmpeg
// ($GENREL_FFMPEG or "ffmpeg" on PATH).
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "font5x7.hpp"
#include "genrel/io.hpp"
#include "genrel/kerr.hpp"

using namespace genrel;

namespace {

constexpr double kPi = 3.14159265358979323846;

struct V3 {
  double x = 0, y = 0, z = 0;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(double s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 normalize(V3 a) { return (1.0 / std::sqrt(dot(a, a))) * a; }

struct Color {
  float r = 0, g = 0, b = 0;
};
inline Color mix(Color a, Color b, float t) { return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t}; }

struct Image {
  int w, h;
  std::vector<Color> px;
  std::vector<float> depth;
  Image(int w_, int h_) : w(w_), h(h_), px(size_t(w_) * h_), depth(size_t(w_) * h_, 1e30f) {}
  void blend(int x, int y, Color c, float a, float z = 0) {
    if (x < 0 || y < 0 || x >= w || y >= h || a <= 0) return;
    const size_t i = size_t(y) * w + x;
    if (z > 0 && z > depth[i]) return;  // hidden behind an opaque surface
    a = std::min(1.0f, a);
    px[i] = mix(px[i], c, a);
  }
};

struct Camera {
  V3 pos, fw, right, up;
  double f;
  int w, h;
  Camera(double dist, double elev, double az, int w_, int h_, double fov_deg) : w(w_), h(h_) {
    pos = dist * V3{std::cos(elev) * std::cos(az), std::cos(elev) * std::sin(az), std::sin(elev)};
    fw = normalize(-1.0 * pos);
    right = normalize(cross(fw, V3{0, 0, 1}));
    up = cross(right, fw);
    f = 0.5 * h / std::tan(0.5 * fov_deg * kPi / 180.0);
  }
  bool project(V3 p, double& sx, double& sy, double& z) const {
    const V3 d = p - pos;
    z = dot(d, fw);
    if (z < 1e-3) return false;
    sx = 0.5 * w + f * dot(d, right) / z;
    sy = 0.5 * h - f * dot(d, up) / z;
    return true;
  }
  V3 ray(double px, double py) const {
    return normalize(fw + ((px - 0.5 * w) / f) * right + (-(py - 0.5 * h) / f) * up);
  }
};

// ---- text -----------------------------------------------------------------
void draw_text(Image& im, int x, int y, const std::string& s, int scale, Color c, float alpha = 1.0f) {
  for (char ch : s) {
    const uint8_t* g = font::glyph(ch);
    if (g)
      for (int r = 0; r < 7; ++r)
        for (int col = 0; col < 5; ++col)
          if (g[r] & (0x10 >> col))
            for (int dy = 0; dy < scale; ++dy)
              for (int dx = 0; dx < scale; ++dx) im.blend(x + col * scale + dx, y + r * scale + dy, c, alpha);
    x += 6 * scale;
  }
}
int text_width(const std::string& s, int scale) { return int(s.size()) * 6 * scale; }

// ---- lines ----------------------------------------------------------------
void splat(Image& im, double x, double y, double z, double radius, Color c, float alpha) {
  const int x0 = int(std::floor(x - radius - 1)), x1 = int(std::ceil(x + radius + 1));
  const int y0 = int(std::floor(y - radius - 1)), y1 = int(std::ceil(y + radius + 1));
  for (int j = y0; j <= y1; ++j)
    for (int i = x0; i <= x1; ++i) {
      const double d = std::hypot(i + 0.5 - x, j + 0.5 - y);
      const double cov = std::clamp(radius + 0.5 - d, 0.0, 1.0);
      if (cov > 0) im.blend(i, j, c, float(alpha * cov), float(z));
    }
}
void line3(Image& im, const Camera& cam, V3 a, V3 b, double radius, Color c, float alpha) {
  double ax, ay, az, bx, by, bz;
  if (!cam.project(a, ax, ay, az) || !cam.project(b, bx, by, bz)) return;
  const double len = std::hypot(bx - ax, by - ay);
  const int n = std::max(1, int(len / 0.6));
  if (n > 4000) return;  // degenerate projection
  for (int k = 0; k < n; ++k) {
    const double s = (k + 0.5) / n;
    splat(im, ax + s * (bx - ax), ay + s * (by - ay), az + s * (bz - az), radius, c, alpha * 0.55f);
  }
}

// ---- surfaces -------------------------------------------------------------
struct Surfaces {
  double M, a, rp;
  bool ergo;
  double bl_radius(V3 p) const {
    const double R2 = dot(p, p), w = 0.5 * (R2 - a * a);
    return std::sqrt(w + std::sqrt(w * w + a * a * p.z * p.z));
  }
  // > 0 outside the ergosurface r = M + sqrt(M^2 - a^2 cos^2 theta)
  double ergo_fn(V3 p) const {
    const double r = bl_radius(p), c = (r > 0) ? p.z / r : 0;
    return r - (M + std::sqrt(std::max(0.0, M * M - a * a * c * c)));
  }
  // Outer horizon: (x^2 + y^2)/(r+^2 + a^2) + z^2/r+^2 = 1
  bool hit_horizon(V3 o, V3 d, double& t, V3& n) const {
    const double A2 = rp * rp + a * a, B2 = rp * rp;
    const double qa = (d.x * d.x + d.y * d.y) / A2 + d.z * d.z / B2;
    const double qb = 2 * ((o.x * d.x + o.y * d.y) / A2 + o.z * d.z / B2);
    const double qc = (o.x * o.x + o.y * o.y) / A2 + o.z * o.z / B2 - 1;
    const double disc = qb * qb - 4 * qa * qc;
    if (disc < 0) return false;
    t = (-qb - std::sqrt(disc)) / (2 * qa);
    if (t <= 0) return false;
    const V3 p = o + t * d;
    n = normalize(V3{p.x / A2, p.y / A2, p.z / B2});
    return true;
  }
  bool hit_ergo(V3 o, V3 d, double tmax, double& t, V3& n) const {
    if (!ergo) return false;
    const double Rb = std::sqrt(4 * M * M + a * a) * 1.001;
    const double b = dot(o, d), c = dot(o, o) - Rb * Rb, disc = b * b - c;
    if (disc < 0) return false;
    double t0 = std::max(0.0, -b - std::sqrt(disc)), t1 = std::min(tmax, -b + std::sqrt(disc));
    if (t1 <= t0) return false;
    const int N = 96;
    double prev = ergo_fn(o + t0 * d), tp = t0;
    for (int k = 1; k <= N; ++k) {
      const double tk = t0 + (t1 - t0) * k / N, fk = ergo_fn(o + tk * d);
      if (prev > 0 && fk <= 0) {
        double lo = tp, hi = tk;
        for (int it = 0; it < 30; ++it) {
          const double mid = 0.5 * (lo + hi);
          (ergo_fn(o + mid * d) > 0 ? lo : hi) = mid;
        }
        t = hi;
        const V3 p = o + t * d;
        const double e = 1e-4;
        n = normalize(V3{ergo_fn(p + V3{e, 0, 0}) - ergo_fn(p - V3{e, 0, 0}),
                         ergo_fn(p + V3{0, e, 0}) - ergo_fn(p - V3{0, e, 0}),
                         ergo_fn(p + V3{0, 0, e}) - ergo_fn(p - V3{0, 0, e})});
        return true;
      }
      prev = fk;
      tp = tk;
    }
    return false;
  }
};

Color palette(int i, int n) {
  static const Color base[] = {{0.30f, 0.75f, 1.00f}, {1.00f, 0.62f, 0.20f}, {0.45f, 0.95f, 0.45f},
                               {1.00f, 0.40f, 0.55f}, {0.80f, 0.60f, 1.00f}, {1.00f, 0.90f, 0.35f}};
  if (n <= 6) return base[i % 6];
  // Many trajectories: a cool-to-warm ramp across the family.
  const float t = n > 1 ? float(i) / float(n - 1) : 0.0f;
  const Color c0{0.25f, 0.55f, 1.0f}, c1{0.55f, 1.0f, 0.75f}, c2{1.0f, 0.55f, 0.25f};
  return t < 0.5f ? mix(c0, c1, t * 2) : mix(c1, c2, (t - 0.5f) * 2);
}

V3 pos_of(const State& s) { return {s[1], s[2], s[3]}; }

// Position at coordinate time t by linear interpolation on the uniform samples.
bool position_at(const Trajectory& tr, double t, V3& p, size_t& last) {
  const auto& s = tr.samples;
  if (s.empty() || t < s.front()[0]) return false;
  size_t k = last;
  while (k + 1 < s.size() && s[k + 1][0] <= t) ++k;
  last = k;
  if (k + 1 >= s.size()) {
    p = pos_of(s.back());
    return true;
  }
  const double u = (t - s[k][0]) / std::max(1e-300, s[k + 1][0] - s[k][0]);
  p = pos_of(s[k]) + u * (pos_of(s[k + 1]) - pos_of(s[k]));
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 3) {
    std::fprintf(stderr, "usage: genrel_render traj.h5 out.mp4 [options]\n");
    return 1;
  }
  const std::string in = argv[1], out = argv[2];
  int W = 1280, H = 720, fps = 30;
  double seconds = 24, extent = 0, elev_deg = 28, turns = 0.25, trail = 0.2, tmax_user = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const double v = std::atof(argv[i + 1]);
    if (k == "--width") W = int(v);
    else if (k == "--height") H = int(v);
    else if (k == "--fps") fps = int(v);
    else if (k == "--seconds") seconds = v;
    else if (k == "--extent") extent = v;
    else if (k == "--elevation") elev_deg = v;
    else if (k == "--orbit") turns = v;
    else if (k == "--trail") trail = v;
    else if (k == "--tmax") tmax_user = v;
  }
  TrajectoryFile f = read_trajectories(in);
  const double M = f.metric.M, a = f.metric.name == "kerr" ? f.metric.a : 0.0;
  const bool has_bh = f.metric.name != "minkowski";
  Surfaces surf{M, a, has_bh ? kerr::horizon_plus(M, a) : 0.0, has_bh && std::abs(a) > 1e-6};

  double t_end = 0, auto_extent = 0;
  for (auto& t : f.trajectories)
    for (auto& s : t.samples) {
      t_end = std::max(t_end, s[0]);
      auto_extent = std::max(auto_extent, std::sqrt(s[1] * s[1] + s[2] * s[2] + s[3] * s[3]));
    }
  if (tmax_user > 0) t_end = std::min(t_end, tmax_user);
  if (extent <= 0) extent = std::min(auto_extent, 40.0);
  const int nframes = std::max(2, int(seconds * fps));
  const int ntr = int(f.trajectories.size());

  const char* ff = std::getenv("GENREL_FFMPEG");
  char cmd[1024];
  std::snprintf(cmd, sizeof cmd,
                "%s -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - -c:v libx264 -preset slow "
                "-crf 18 -pix_fmt yuv420p -movflags +faststart \"%s\"",
                ff ? ff : "ffmpeg", W, H, fps, out.c_str());
  FILE* pipe = popen(cmd, "w");
  if (!pipe) {
    std::fprintf(stderr, "cannot start ffmpeg\n");
    return 1;
  }

  const double dist = extent * 2.4, fov = 40;
  const double isco_r = has_bh ? kerr::isco(M, a, true) : 0;
  std::vector<unsigned char> rgb(size_t(W) * H * 3);
  std::vector<size_t> cursor(ntr, 0);
  Kokkos::Timer timer;

  for (int fr = 0; fr < nframes; ++fr) {
    const double tnow = t_end * fr / (nframes - 1);
    const double az = -kPi / 2 + 2 * kPi * turns * fr / (nframes - 1);
    const Camera cam(dist, elev_deg * kPi / 180.0, az, W, H, fov);
    Image im(W, H);

    // Background, horizon and ergosurface: one ray per pixel, in parallel.
    Kokkos::parallel_for(
        "render::surfaces", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, W * H), [&](const int idx) {
          const int px = idx % W, py = idx / W;
          const float g = float(py) / H;
          Color c{0.015f + 0.02f * g, 0.02f + 0.025f * g, 0.045f + 0.04f * g};
          unsigned hsh = unsigned(px) * 73856093u ^ unsigned(py) * 19349663u;
          hsh = (hsh ^ (hsh >> 13)) * 1274126177u;
          if ((hsh & 1023u) == 0) c = mix(c, Color{0.8f, 0.85f, 1.0f}, 0.25f + 0.4f * ((hsh >> 10) & 7) / 7.0f);
          float zbuf = 1e30f;
          if (has_bh) {
            const V3 d = cam.ray(px + 0.5, py + 0.5);
            double th, te;
            V3 nh, ne;
            const bool hh = surf.hit_horizon(cam.pos, d, th, nh);
            if (hh) {
              const double rim = std::pow(1.0 - std::abs(dot(nh, d)), 3.0);
              const double lamb = std::max(0.0, dot(nh, normalize(V3{-0.4, -0.6, 0.7})));
              c = Color{float(0.02 + 0.05 * lamb + 0.35 * rim), float(0.02 + 0.04 * lamb + 0.22 * rim),
                        float(0.03 + 0.08 * lamb + 0.55 * rim)};
              zbuf = float(dot((cam.pos + th * d) - cam.pos, cam.fw));
            }
            if (surf.hit_ergo(cam.pos, d, hh ? th : 1e30, te, ne)) {
              const double rim = std::pow(1.0 - std::abs(dot(ne, d)), 2.0);
              c = mix(c, Color{0.95f, 0.45f, 0.15f}, float(0.10 + 0.35 * rim));
            }
          }
          im.px[idx] = c;
          im.depth[idx] = zbuf;
        });

    // Equatorial reference rings (Boyer–Lindquist r = const at z = 0) and the spin axis.
    auto ring = [&](double r, Color col, float alpha, bool dashed) {
      const double q = std::sqrt(r * r + a * a);
      const int n = 256;
      for (int k = 0; k < n; ++k) {
        if (dashed && (k % 4) >= 2) continue;
        const double p0 = 2 * kPi * k / n, p1 = 2 * kPi * (k + 1) / n;
        line3(im, cam, V3{q * std::cos(p0), q * std::sin(p0), 0}, V3{q * std::cos(p1), q * std::sin(p1), 0}, 0.6,
              col, alpha);
      }
    };
    for (double r : {5.0, 10.0, 20.0, 40.0, 80.0})
      if (r < extent * 1.3 && r > 2.5) ring(r, Color{0.35f, 0.4f, 0.55f}, 0.35f, false);
    if (has_bh) {
      ring(isco_r, Color{1.0f, 0.75f, 0.3f}, 0.6f, true);
      line3(im, cam, V3{0, 0, surf.rp}, V3{0, 0, std::max(4.0, 0.25 * extent)}, 0.8, Color{0.7f, 0.75f, 0.9f}, 0.7f);
    }

    // Worldlines up to tnow.
    const double tau = std::max(1e-9, trail * t_end);
    int captured = 0, escaped = 0;
    for (int i = 0; i < ntr; ++i) {
      const Trajectory& tr = f.trajectories[i];
      const Color col = palette(i, ntr);
      const auto& s = tr.samples;
      if (s.empty()) continue;
      const double tlast = s.back()[0];
      const float width = ntr > 6 ? 0.9f : 1.3f;
      // Draw at most ~1500 segments per trajectory per frame.
      size_t stride = 1;
      size_t visible = 0;
      while (visible + 1 < s.size() && s[visible + 1][0] <= tnow) ++visible;
      stride = std::max<size_t>(1, visible / 1500);
      for (size_t k = 0; k + stride <= visible; k += stride) {
        const double age = tnow - s[k][0];
        const float al = float(0.18 + 0.82 * std::exp(-age / tau));
        line3(im, cam, pos_of(s[k]), pos_of(s[std::min(k + stride, visible)]), width, col, al);
      }
      V3 head;
      if (position_at(tr, tnow, head, cursor[i])) {
        if (visible < s.size()) line3(im, cam, pos_of(s[visible]), head, width, col, 1.0f);
        double sx, sy, sz;
        const bool done = tnow >= tlast;
        if (done && tr.status == kHorizon) ++captured;
        if (done && tr.status == kEscaped) ++escaped;
        if (cam.project(head, sx, sy, sz)) {
          if (!done) {
            splat(im, sx, sy, sz, ntr > 6 ? 2.6 : 4.2, col, 1.0f);
            splat(im, sx, sy, sz, ntr > 6 ? 1.0 : 1.8, Color{1, 1, 1}, 0.9f);
          } else if (tr.status == kHorizon) {
            splat(im, sx, sy, sz, 2.0, Color{1.0f, 0.3f, 0.3f}, 0.8f);
          }
        }
      }
    }

    // Overlay text.
    const Color white{0.92f, 0.94f, 1.0f}, dim{0.65f, 0.7f, 0.8f};
    draw_text(im, 24, 22, f.title, 2, white);
    char buf[160];
    if (f.metric.name == "kerr")
      std::snprintf(buf, sizeof buf, "KERR  M = %.2f  A = %.2f M   R+ = %.3f M   ISCO = %.3f M   KERR-SCHILD COORDS", M,
                    a / M, surf.rp, isco_r);
    else
      std::snprintf(buf, sizeof buf, "%s  M = %.2f", f.metric.name.c_str(), M);
    draw_text(im, 24, 46, buf, 1, dim);
    std::snprintf(buf, sizeof buf, "T = %7.1f M", tnow);
    draw_text(im, W - text_width(buf, 3) - 24, 22, buf, 3, white);
    if (ntr <= 6) {
      for (int i = 0; i < ntr; ++i) {
        const int y = H - 24 - 16 * (ntr - i);
        for (int dy = 0; dy < 8; ++dy)
          for (int dx = 0; dx < 14; ++dx) im.blend(24 + dx, y + dy, palette(i, ntr), 1.0f);
        std::string lab = f.trajectories[i].label;
        const auto& tr = f.trajectories[i];
        if (!tr.samples.empty() && tnow >= tr.samples.back()[0] && tr.status == kHorizon) lab += "  -> CROSSED HORIZON";
        if (!tr.samples.empty() && tnow >= tr.samples.back()[0] && tr.status == kEscaped) lab += "  -> ESCAPED";
        draw_text(im, 46, y, lab, 1, white);
      }
    } else {
      std::snprintf(buf, sizeof buf, "%d %s   CAPTURED: %d   ESCAPED: %d", ntr,
                    f.trajectories[0].mu2 > 0 ? "PARTICLES" : "PHOTONS", captured, escaped);
      draw_text(im, 24, H - 36, buf, 2, white);
    }
    draw_text(im, W - text_width("GENREL", 1) - 24, H - 20, "GENREL", 1, dim, 0.7f);

    for (size_t i = 0; i < im.px.size(); ++i) {
      auto to8 = [](float v) { return (unsigned char)std::lround(255.0f * std::pow(std::clamp(v, 0.0f, 1.0f), 1 / 1.1f)); };
      rgb[3 * i] = to8(im.px[i].r);
      rgb[3 * i + 1] = to8(im.px[i].g);
      rgb[3 * i + 2] = to8(im.px[i].b);
    }
    fwrite(rgb.data(), 1, rgb.size(), pipe);
    if (fr % 60 == 0) std::fprintf(stderr, "\r  frame %d/%d", fr, nframes);
  }
  const int rc = pclose(pipe);
  std::fprintf(stderr, "\r  %d frames rendered in %.1f s -> %s%s\n", nframes, timer.seconds(), out.c_str(),
               rc ? " (ffmpeg reported an error)" : "");
  return rc ? 1 : 0;
}
