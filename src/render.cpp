// SPDX-License-Identifier: GPL-3.0-or-later
// Offline movie renderer for genrel trajectory files (see genrel/render.hpp).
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
#include <memory>
#include <stdexcept>
#include <vector>

#include "font5x7.hpp"
#include "genrel/io.hpp"
#include "genrel/cosmology.hpp"
#include "genrel/kerr.hpp"
#include "genrel/render.hpp"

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

// Axisymmetric surface given as Cartesian distance d(theta) (from the HDF5 /surfaces group).
struct Profile {
  std::vector<double> th, d;
  double dmax = 0;
  bool ok() const { return dmax > 0; }
  double at(double t) const {
    if (th.size() < 2) return 0;
    if (t <= th.front()) return d.front();
    if (t >= th.back()) return d.back();
    size_t k = size_t((t - th.front()) / (th.back() - th.front()) * (th.size() - 1));
    k = std::min(k, th.size() - 2);
    const double u = (t - th[k]) / (th[k + 1] - th[k]);
    return d[k] + u * (d[k + 1] - d[k]);
  }
  double fn(V3 p) const {  // > 0 outside
    const double R = std::sqrt(dot(p, p));
    return R - at(std::acos(std::clamp(p.z / std::max(R, 1e-300), -1.0, 1.0)));
  }
  bool hit(V3 o, V3 dir, double tmax, double& t, V3& n) const {
    const double Rb = dmax * 1.001;
    const double b = dot(o, dir), c = dot(o, o) - Rb * Rb, disc = b * b - c;
    if (disc < 0) return false;
    const double t0 = std::max(0.0, -b - std::sqrt(disc)), t1 = std::min(tmax, -b + std::sqrt(disc));
    if (t1 <= t0) return false;
    const int N = 128;
    double prev = fn(o + t0 * dir), tp = t0;
    for (int k = 1; k <= N; ++k) {
      const double tk = t0 + (t1 - t0) * k / N, fk = fn(o + tk * dir);
      if (prev > 0 && fk <= 0) {
        double lo = tp, hi = tk;
        for (int it = 0; it < 30; ++it) {
          const double mid = 0.5 * (lo + hi);
          (fn(o + mid * dir) > 0 ? lo : hi) = mid;
        }
        t = hi;
        const V3 p = o + t * dir;
        const double e = 1e-4 * dmax;
        n = normalize(V3{fn(p + V3{e, 0, 0}) - fn(p - V3{e, 0, 0}), fn(p + V3{0, e, 0}) - fn(p - V3{0, e, 0}),
                         fn(p + V3{0, 0, e}) - fn(p - V3{0, 0, e})});
        return true;
      }
      prev = fk;
      tp = tk;
    }
    return false;
  }
};

// Shaded sphere (a black-hole horizon) with depth test.
void draw_sphere(Image& im, const Camera& cam, V3 c, double R, Color tint) {
  double sx, sy, sz;
  if (!cam.project(c, sx, sy, sz)) return;
  const double pr = cam.f * R / sz;
  const int x0 = int(sx - pr - 2), x1 = int(sx + pr + 2), y0 = int(sy - pr - 2), y1 = int(sy + pr + 2);
  for (int j = y0; j <= y1; ++j)
    for (int i = x0; i <= x1; ++i) {
      if (i < 0 || j < 0 || i >= im.w || j >= im.h) continue;
      const double dx = (i + 0.5 - sx) / pr, dy = (j + 0.5 - sy) / pr, d2 = dx * dx + dy * dy;
      if (d2 > 1.0) continue;
      const double nz = std::sqrt(1 - d2), rim = std::pow(1 - nz, 2.5);
      const double lamb = std::max(0.0, -0.4 * dx - 0.5 * dy + 0.75 * nz);
      const Color col{float(0.02 + 0.06 * lamb + tint.r * 0.55 * rim), float(0.02 + 0.05 * lamb + tint.g * 0.55 * rim),
                      float(0.03 + 0.08 * lamb + tint.b * 0.55 * rim)};
      const size_t idx = size_t(j) * im.w + i;
      const float z = float(sz - R * nz);
      if (z < im.depth[idx]) {
        im.px[idx] = mix(im.px[idx], col, float(std::min(1.0, (1 - d2) * pr)));  // soft edge
        im.depth[idx] = z;
      }
    }
}

void line2(Image& im, double x0, double y0, double x1, double y1, Color c, float a, double w = 0.8) {
  const double len = std::hypot(x1 - x0, y1 - y0);
  const int n = std::max(1, int(len / 0.5));
  for (int k = 0; k <= n; ++k) {
    const double s = double(k) / n;
    splat(im, x0 + s * (x1 - x0), y0 + s * (y1 - y0), 0, w, c, a);
  }
}

Profile make_profile(const std::vector<double>& th, const std::vector<double>& d) {
  Profile p;
  p.th = th;
  p.d = d;
  for (double v : d) p.dmax = std::max(p.dmax, v);
  return p;
}

// "#RRGGBB label" -> explicit colour.
bool label_color(const std::string& lab, Color& c) {
  if (lab.size() < 8 || lab[0] != '#') return false;
  const unsigned v = std::strtoul(lab.substr(1, 6).c_str(), nullptr, 16);
  c = {((v >> 16) & 255) / 255.0f, ((v >> 8) & 255) / 255.0f, (v & 255) / 255.0f};
  return true;
}
std::string strip_color(const std::string& lab) { return (lab.size() >= 8 && lab[0] == '#') ? lab.substr(8) : lab; }

Color palette(int i, int n) {
  static const Color base[] = {{0.30f, 0.75f, 1.00f}, {1.00f, 0.62f, 0.20f}, {0.45f, 0.95f, 0.45f},
                               {1.00f, 0.40f, 0.55f}, {0.80f, 0.60f, 1.00f}, {1.00f, 0.90f, 0.35f}};
  if (n <= 6) return base[i % 6];
  // Many trajectories: a cool-to-warm ramp across the family.
  const float t = n > 1 ? float(i) / float(n - 1) : 0.0f;
  const Color c0{0.25f, 0.55f, 1.0f}, c1{0.55f, 1.0f, 0.75f}, c2{1.0f, 0.55f, 0.25f};
  return t < 0.5f ? mix(c0, c1, t * 2) : mix(c1, c2, (t - 0.5f) * 2);
}

// A worldline in display coordinates (proper distances where the chart is comoving).
struct Path {
  std::vector<double> t;
  std::vector<V3> p;
  std::vector<V3> vec;  // optional arrows (unit vectors)
  std::vector<double> rad;  // optional body radius per sample
  int status = 0;
  double mu2 = 1;
  std::string label;
};

bool path_at(const Path& P, double t, V3& out, size_t& cur) {
  if (P.t.empty() || t < P.t.front()) return false;
  size_t k = cur;
  if (k >= P.t.size() || P.t[k] > t) k = 0;
  while (k + 1 < P.t.size() && P.t[k + 1] <= t) ++k;
  cur = k;
  if (k + 1 >= P.t.size()) {
    out = P.p.back();
    return true;
  }
  const double u = (t - P.t[k]) / std::max(1e-300, P.t[k + 1] - P.t[k]);
  out = P.p[k] + u * (P.p[k + 1] - P.p[k]);
  return true;
}

}  // namespace

namespace genrel {

int render_movie(const std::string& in, const std::string& out, const RenderOptions& opt) {
  const int W = opt.width, H = opt.height, fps = opt.fps;
  TrajectoryFile f = read_trajectories(in);
  const MetricSpec& ms = f.metric;
  const std::string& mn = ms.name;
  const bool kerrlike = mn == "kerr" || mn == "schwarzschild";
  const bool sds = mn == "schwarzschild_de_sitter", flrw = mn == "flrw", kasner = mn == "kasner",
             star = mn == "constant_density_star";
  const double M = ms.M, a = mn == "kerr" ? ms.a : 0.0;
  const SchwarzschildDeSitter sdsm{M, 0.0, ms.Lambda};
  const double rp = kerrlike ? kerr::horizon_plus(M, a) : (sds ? sdsm.horizon_radius() : 0.0);
  const bool has_bh = rp > 0 || (!f.surfaces.empty() && *std::max_element(f.surfaces.horizon.begin(), f.surfaces.horizon.end()) > 0);
  Surfaces surf{M, a, rp, kerrlike && std::abs(a) > 1e-6};
  // Generic special surfaces stored in the file (any stationary metric, incl. generated ones).
  const SurfaceProfiles& SP = f.surfaces;
  const bool generic = !SP.empty() && !kerrlike;
  const Profile hprof = generic ? make_profile(SP.theta, SP.horizon) : Profile{};
  Profile eprof = generic ? make_profile(SP.theta, SP.ergo) : Profile{};
  if (eprof.ok() && hprof.ok()) {
    double dd = 0;
    for (size_t k = 0; k < SP.theta.size(); ++k) dd = std::max(dd, std::abs(SP.ergo[k] - SP.horizon[k]));
    if (dd < 1e-3) eprof = Profile{};  // static: ergosurface coincides with the horizon
  }
  double tmax_abs = 0;
  for (double v : SP.tendicity) tmax_abs = std::max(tmax_abs, std::abs(v));
  const Profile tprof = SP.tendicity.empty() ? Profile{} : make_profile(SP.theta, SP.tendicity);
  const StrainModes& SM = f.strain;
  const bool strain_on = !SM.empty() && SM.ylm_eq.size() == SM.l.size();
  double strain_amp = 1e-300;  // max |h+| on the equator, for the colour scale
  if (strain_on)
    for (size_t k = 0; k < SM.t.size(); k += 4) {
      double hp = 0;
      for (size_t q = 0; q < SM.l.size(); ++q) hp += SM.ylm_eq[q] * SM.re[q][k];
      strain_amp = std::max(strain_amp, std::abs(hp));
    }
  strain_amp *= 0.6;
  std::unique_ptr<cosmo::Background> bg;
  if (flrw) bg = std::make_unique<cosmo::Background>(ms.cosmo);

  // Display transform: proper distances for comoving charts.
  auto display = [&](const State& s) -> V3 {
    if (flrw) {
      const double sc = bg->a_of_t(s[0]);
      return {sc * s[1], sc * s[2], sc * s[3]};
    }
    if (kasner)
      return {std::pow(s[0], ms.kasner[0]) * s[1], std::pow(s[0], ms.kasner[1]) * s[2],
              std::pow(s[0], ms.kasner[2]) * s[3]};
    return {s[1], s[2], s[3]};
  };

  std::vector<Path> paths;
  double t_begin = 1e300, t_finish = -1e300, auto_extent = 0;
  int nphot = 0, nmass = 0;
  for (auto& tr : f.trajectories) {
    Path P;
    P.status = tr.status;
    P.mu2 = tr.mu2;
    P.label = tr.label;
    for (size_t k = 0; k < tr.samples.size(); ++k) {
      const auto& s = tr.samples[k];
      if (s[0] < opt.t_start || s[0] > opt.t_end) continue;
      P.t.push_back(s[0]);
      P.p.push_back(display(s));
      if (k < tr.vectors.size()) P.vec.push_back(V3{tr.vectors[k][0], tr.vectors[k][1], tr.vectors[k][2]});
      if (k < tr.radius.size()) P.rad.push_back(tr.radius[k]);
      auto_extent = std::max(auto_extent, std::sqrt(dot(P.p.back(), P.p.back())));
    }
    if (!P.t.empty()) {
      t_begin = std::min(t_begin, P.t.front());
      t_finish = std::max(t_finish, P.t.back());
    }
    (tr.mu2 > 0 ? nmass : nphot) += 1;
    paths.push_back(std::move(P));
  }
  if (t_finish <= t_begin) throw std::runtime_error("no samples in the requested time window");
  const double extent = opt.extent > 0 ? opt.extent : (has_bh ? std::min(auto_extent, 40.0) : auto_extent);
  const int nframes = std::max(2, int(opt.seconds * fps));
  const int ntr = int(paths.size());
  const bool mixed = nphot > 0 && nmass > 0 && ntr > 6;

  const char* ff = std::getenv("GENREL_FFMPEG");
  char cmd[1024];
  std::snprintf(cmd, sizeof cmd,
                "%s -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - -c:v libx264 -preset slow "
                "-crf 18 -pix_fmt yuv420p -movflags +faststart \"%s\"",
                ff ? ff : "ffmpeg", W, H, fps, out.c_str());
  FILE* pipe = popen(cmd, "w");
  if (!pipe) throw std::runtime_error("cannot start ffmpeg");

  const double dist = extent * 2.4, fov = 40;
  const double isco_r = kerrlike ? kerr::isco(M, a, true) : 0;
  std::vector<unsigned char> rgb(size_t(W) * H * 3);
  std::vector<size_t> cursor(ntr, 0);
  Kokkos::Timer timer;
  auto color_of = [&](int i) {
    Color lc;
    if (label_color(paths[i].label, lc)) return lc;
    if (!mixed) return palette(i, ntr);
    if (paths[i].mu2 > 0) return Color{0.55f, 0.62f, 0.85f};
    int k = 0;
    for (int j = 0; j < i; ++j) k += paths[j].mu2 == 0;
    return palette(k, std::min(nphot, 6));
  };

  for (int fr = 0; fr < nframes; ++fr) {
    const double tnow = t_begin + (t_finish - t_begin) * fr / (nframes - 1);
    const double az = -kPi / 2 + 2 * kPi * opt.orbit * fr / (nframes - 1);
    const Camera cam(dist, opt.elevation * kPi / 180.0, az, W, H, fov);
    Image im(W, H);

    // Background, horizon, ergosurface and stellar surface: one ray per pixel.
    Kokkos::parallel_for(
        "render::surfaces", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, W * H), [&](const int idx) {
          const int px = idx % W, py = idx / W;
          const float g = float(py) / H;
          Color c{0.015f + 0.02f * g, 0.02f + 0.025f * g, 0.045f + 0.04f * g};
          unsigned hsh = unsigned(px) * 73856093u ^ unsigned(py) * 19349663u;
          hsh = (hsh ^ (hsh >> 13)) * 1274126177u;
          if ((hsh & 1023u) == 0) c = mix(c, Color{0.8f, 0.85f, 1.0f}, 0.25f + 0.4f * ((hsh >> 10) & 7) / 7.0f);
          float zbuf = 1e30f;
          const V3 d = cam.ray(px + 0.5, py + 0.5);
          if (has_bh) {
            double th, te;
            V3 nh, ne;
            const bool hh = generic ? hprof.hit(cam.pos, d, 1e30, th, nh) : surf.hit_horizon(cam.pos, d, th, nh);
            if (hh) {
              const double rim = std::pow(1.0 - std::abs(dot(nh, d)), 3.0);
              const double lamb = std::max(0.0, dot(nh, normalize(V3{-0.4, -0.6, 0.7})));
              c = Color{float(0.02 + 0.05 * lamb + 0.35 * rim), float(0.02 + 0.04 * lamb + 0.22 * rim),
                        float(0.03 + 0.08 * lamb + 0.55 * rim)};
              zbuf = float(dot((cam.pos + th * d) - cam.pos, cam.fw));
              if (!SP.tendicity.empty() && tmax_abs > 0) {  // horizon tendicity: red stretching, blue squeezing
                const V3 hp = cam.pos + th * d;
                const double hth = std::acos(std::clamp(hp.z / std::sqrt(dot(hp, hp)), -1.0, 1.0));
                const double v = tprof.at(hth) / tmax_abs;
                const Color tc = v < 0 ? Color{1.0f, 0.25f, 0.2f} : Color{0.25f, 0.45f, 1.0f};
                c = mix(c, tc, float(std::min(1.0, std::abs(v)) * (0.35 + 0.5 * lamb)));
              }
            }
            const bool he = generic ? eprof.ok() && eprof.hit(cam.pos, d, hh ? th : 1e30, te, ne)
                                    : surf.hit_ergo(cam.pos, d, hh ? th : 1e30, te, ne);
            if (he) {
              const double rim = std::pow(1.0 - std::abs(dot(ne, d)), 2.0);
              c = mix(c, Color{0.95f, 0.45f, 0.15f}, float(0.10 + 0.35 * rim));
            }
          }
          if (strain_on) {  // far-zone strain h+ on the orbital plane z = 0, h = sum h_lm(t - r) -2Y_lm(pi/2, phi)
            if (std::abs(d.z) > 1e-9) {
              const double tp = -cam.pos.z / d.z;
              if (tp > 0) {
                const V3 p = cam.pos + tp * d;
                const double R = std::sqrt(p.x * p.x + p.y * p.y);
                if (R < SM.r_max && R > 0.5) {
                  const double tr = tnow - R;
                  const double u = (tr - SM.t.front()) / (SM.t.back() - SM.t.front()) * (SM.t.size() - 1);
                  if (u >= 0 && u < SM.t.size() - 1) {
                    const size_t k = size_t(u);
                    const double w = u - k, ph = std::atan2(p.y, p.x);
                    double hp = 0;
                    for (size_t q = 0; q < SM.l.size(); ++q) {
                      const double re = SM.re[q][k] * (1 - w) + SM.re[q][k + 1] * w;
                      const double imv = SM.im[q][k] * (1 - w) + SM.im[q][k + 1] * w;
                      const double cm = std::cos(SM.m[q] * ph), sm = std::sin(SM.m[q] * ph);
                      hp += SM.ylm_eq[q] * (re * cm - imv * sm);  // Re[h_lm e^{i m phi}] Y_lm(pi/2,0)
                    }
                    const double v = std::clamp(hp / strain_amp, -1.0, 1.0);
                    const double fade = std::min(1.0, (SM.r_max - R) / (0.15 * SM.r_max));
                    const Color sc = v > 0 ? Color{1.0f, 0.55f, 0.15f} : Color{0.2f, 0.55f, 1.0f};
                    c = mix(c, sc, float(0.75 * std::pow(std::abs(v), 0.8) * fade));
                  }
                }
              }
            }
          }
          if (star) {  // translucent stellar surface r = R (particles pass through it)
            const double b = dot(cam.pos, d), cc = dot(cam.pos, cam.pos) - ms.R * ms.R, disc = b * b - cc;
            if (disc > 0) {
              const double t0 = -b - std::sqrt(disc);
              const V3 n = normalize(cam.pos + t0 * d);
              const double mu = std::abs(dot(n, d));
              const double lamb = std::max(0.0, dot(n, normalize(V3{-0.4, -0.6, 0.7})));
              c = mix(c, Color{float(0.9 + 0.1 * lamb), float(0.55 + 0.25 * lamb), 0.25f},
                      float(0.18 + 0.32 * mu * (0.5 + 0.5 * lamb)));
            }
          }
          im.px[idx] = c;
          im.depth[idx] = zbuf;
        });

    // Reference rings in the equatorial plane.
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
    if (!flrw && !kasner)
      for (double r : {5.0, 10.0, 20.0, 40.0, 80.0})
        if (r < extent * 1.3 && r > 2.5) ring(r, Color{0.35f, 0.4f, 0.55f}, 0.35f, false);
    if (kerrlike) {
      ring(isco_r, Color{1.0f, 0.75f, 0.3f}, 0.6f, true);
      line3(im, cam, V3{0, 0, surf.rp}, V3{0, 0, std::max(4.0, 0.25 * extent)}, 0.8, Color{0.7f, 0.75f, 0.9f}, 0.7f);
    }
    if (generic && !sds) {
      if (SP.isco_pro > 0) ring(SP.isco_pro, Color{1.0f, 0.75f, 0.3f}, 0.6f, true);
      if (SP.photon_pro > 0) ring(SP.photon_pro, Color{0.4f, 0.9f, 1.0f}, 0.5f, true);
    }
    if (sds) {
      ring(sdsm.cosmological_horizon(), Color{0.9f, 0.4f, 0.9f}, 0.8f, true);
      ring(sdsm.static_radius(), Color{0.5f, 1.0f, 0.6f}, 0.6f, true);
    }
    if (flrw) {  // the observer ("us") at the origin
      const double s = 0.03 * extent;
      line3(im, cam, V3{-s, 0, 0}, V3{s, 0, 0}, 1.2, Color{1, 1, 1}, 1.0f);
      line3(im, cam, V3{0, -s, 0}, V3{0, s, 0}, 1.2, Color{1, 1, 1}, 1.0f);
      line3(im, cam, V3{0, 0, -s}, V3{0, 0, s}, 1.2, Color{1, 1, 1}, 1.0f);
    }

    // Worldlines up to tnow.
    const double tau = std::max(1e-9, opt.trail * (t_finish - t_begin));
    int captured = 0, escaped = 0;
    for (int i = 0; i < ntr; ++i) {
      const Path& P = paths[i];
      if (P.t.empty()) continue;
      const Color col = color_of(i);
      const bool faint = mixed && P.mu2 > 0;
      const float width = faint ? 0.7f : (mixed ? 2.0f : (ntr > 6 ? 0.9f : 1.3f));
      size_t visible = 0;
      while (visible + 1 < P.t.size() && P.t[visible + 1] <= tnow) ++visible;
      const size_t stride = std::max<size_t>(1, visible / 1500);
      for (size_t k = 0; k + stride <= visible && P.t[0] <= tnow; k += stride) {
        const double age = tnow - P.t[k];
        const float al = float((faint ? 0.35 : 1.0) * (0.18 + 0.82 * std::exp(-age / tau)));
        line3(im, cam, P.p[k], P.p[std::min(k + stride, visible)], width, col, al);
      }
      V3 head;
      if (path_at(P, tnow, head, cursor[i])) {
        if (visible < P.t.size()) line3(im, cam, P.p[visible], head, width, col, faint ? 0.5f : 1.0f);
        if (!P.rad.empty() && tnow <= P.t.back() + 1e-9) {  // black-hole horizon as a sphere
          const double R = P.rad[std::min(cursor[i], P.rad.size() - 1)];
          if (R > 0) draw_sphere(im, cam, head, R, col);
        }
        if (!P.vec.empty() && tnow <= P.t.back() + 1e-9) {  // arrow for the per-sample vector (e.g. spin)
          size_t kv = std::min(cursor[i], P.vec.size() - 1);
          const V3 v = P.vec[kv];
          const double L = 0.12 * extent;
          const V3 tip = head + L * v;
          line3(im, cam, head, tip, 2.2, Color{1.0f, 0.95f, 0.4f}, 1.0f);
          // arrow head: two short strokes back from the tip
          V3 side = cross(v, normalize(cam.pos - head));
          if (dot(side, side) > 1e-12) {
            side = normalize(side);
            line3(im, cam, tip, tip - 0.25 * L * v + 0.12 * L * side, 2.0, Color{1.0f, 0.95f, 0.4f}, 1.0f);
            line3(im, cam, tip, tip - 0.25 * L * v - 0.12 * L * side, 2.0, Color{1.0f, 0.95f, 0.4f}, 1.0f);
          }
        }
        double sx, sy, sz;
        const bool done = tnow >= P.t.back();
        if (done && P.status == kHorizon) ++captured;
        if (done && P.status == kEscaped) ++escaped;
        if (cam.project(head, sx, sy, sz)) {
          if (!done || flrw || kasner || star) {
            splat(im, sx, sy, sz, faint ? 1.6 : (ntr > 6 ? 2.6 : 4.2), col, 1.0f);
            if (!faint) splat(im, sx, sy, sz, ntr > 6 ? 1.0 : 1.8, Color{1, 1, 1}, 0.9f);
          } else if (P.status == kHorizon) {
            splat(im, sx, sy, sz, 2.0, Color{1.0f, 0.3f, 0.3f}, 0.8f);
          }
        }
      }
    }

    // Overlay text.
    const Color white{0.92f, 0.94f, 1.0f}, dim{0.65f, 0.7f, 0.8f};
    // Title at double size if it fits beside the clock, otherwise single size.
    draw_text(im, 24, 22, f.title, text_width(f.title, 2) < W - 360 ? 2 : 1, white);
    char buf[200];
    if (mn == "kerr")
      std::snprintf(buf, sizeof buf, "KERR  M = %.2f  A = %.2f M   R+ = %.3f M   ISCO = %.3f M   KERR-SCHILD COORDS", M,
                    a / M, surf.rp, isco_r);
    else if (sds)
      std::snprintf(buf, sizeof buf,
                    "SCHWARZSCHILD-DE SITTER  M = %.2f  LAMBDA = %.1e   R_BH = %.3f M   R_STATIC = %.2f M   R_COSMO = %.2f M",
                    M, ms.Lambda, rp, sdsm.static_radius(), sdsm.cosmological_horizon());
    else if (flrw)
      std::snprintf(buf, sizeof buf,
                    "FLRW  H0 = %.2f KM/S/MPC  OM = %.4f  OL = %.4f  OK = %.3f   PROPER DISTANCES, BOX = %.0f MPC", ms.cosmo.H0,
                    ms.cosmo.Om, ms.cosmo.Ode(), ms.cosmo.Ok, extent);
    else if (kasner)
      std::snprintf(buf, sizeof buf, "KASNER (VACUUM BIANCHI I)  P = (%.3f, %.3f, %.3f)   PROPER DISTANCES", ms.kasner[0],
                    ms.kasner[1], ms.kasner[2]);
    else if (star)
      std::snprintf(buf, sizeof buf, "CONSTANT-DENSITY STAR  M = %.2f  R = %.2f M  (2M/R = %.2f)   INTERIOR + EXTERIOR SCHWARZSCHILD", M,
                    ms.R, 2 * M / ms.R);
    else if (f.scenario == "gw_reconstruction")
      std::snprintf(buf, sizeof buf,
                    "EOB (SEOBNRV5PHM) TWO-BODY RECONSTRUCTION - NOT A NUMERICAL-RELATIVITY EVOLUTION.  PLANE: R H+ = "
                    "SUM R H_LM(T-R) Y_LM, UNITS OF M");
    else
      std::snprintf(buf, sizeof buf, "%s  M = %.2f", mn.c_str(), M);
    draw_text(im, 24, 46, buf, 1, dim);
    if (flrw) {
      const double an = bg->a_of_t(tnow);
      std::snprintf(buf, sizeof buf, "T = %6.2f GYR", tnow * cosmo::kMpcToGyr);
      draw_text(im, W - text_width(buf, 3) - 24, 22, buf, 3, white);
      std::snprintf(buf, sizeof buf, "A = %.4f   Z = %.3f", an, 1 / an - 1);
      draw_text(im, W - text_width(buf, 2) - 24, 52, buf, 2, white);
    } else {
      std::snprintf(buf, sizeof buf, kasner ? "T = %7.2f" : "T = %7.1f M", tnow);
      draw_text(im, W - text_width(buf, 3) - 24, 22, buf, 3, white);
    }
    // Legend: every trajectory when few, otherwise the photons plus a count.
    std::vector<int> legend;
    std::vector<std::string> seen;
    bool grouped = true;  // many trajectories sharing a few explicit "#RRGGBB" labels (field lines)
    for (int i = 0; i < ntr; ++i) {
      Color tmp;
      if (!label_color(paths[i].label, tmp)) { grouped = false; break; }
      if (std::find(seen.begin(), seen.end(), paths[i].label) == seen.end()) seen.push_back(paths[i].label);
    }
    grouped = grouped && ntr > 6 && seen.size() <= 6;
    if (grouped) {
      for (auto& lab : seen)
        for (int i = 0; i < ntr; ++i)
          if (paths[i].label == lab) { legend.push_back(i); break; }
    } else {
      for (int i = 0; i < ntr; ++i)
        if (ntr <= 6 || (mixed && paths[i].mu2 == 0 && nphot <= 6)) legend.push_back(i);
    }
    for (size_t li = 0; li < legend.size(); ++li) {
      const int i = legend[li];
      const int y = H - 24 - 16 * int(legend.size() - li) - ((mixed || grouped) ? 22 : 0);
      for (int dy = 0; dy < 8; ++dy)
        for (int dx = 0; dx < 14; ++dx) im.blend(24 + dx, y + dy, color_of(i), 1.0f);
      std::string lab = strip_color(paths[i].label);
      const Path& P = paths[i];
      if (flrw && P.mu2 == 0 && !P.t.empty() && tnow >= P.t.front()) {
        const double ae = bg->a_of_t(P.t.front()), ac = bg->a_of_t(std::min(tnow, P.t.back()));
        std::snprintf(buf, sizeof buf, "   REDSHIFT SO FAR 1+Z = A/A_EMIT = %.3f", ac / ae);
        lab += buf;
      }
      if (!P.t.empty() && tnow >= P.t.back() && P.status == kHorizon) lab += "  -> CROSSED HORIZON";
      if (!P.t.empty() && tnow >= P.t.back() && P.status == kEscaped) lab += "  -> ESCAPED";
      draw_text(im, 46, y, lab, 1, white);
    }
    if (ntr > 6 && grouped) {
      std::snprintf(buf, sizeof buf, "%d FIELD LINES   HORIZON COLOURED BY ITS NORMAL-NORMAL COMPONENT", ntr);
      draw_text(im, 24, H - 36, buf, 2, white);
    } else if (ntr > 6) {
      if (flrw)
        std::snprintf(buf, sizeof buf, "%d COMOVING GALAXIES (AT REST IN COMOVING COORDINATES)   %d LIGHT RAYS", nmass,
                      nphot);
      else if (kasner)
        std::snprintf(buf, sizeof buf, "%d TEST PARTICLES INITIALLY ON A SPHERE   %d LIGHT RAYS", nmass, nphot);
      else
        std::snprintf(buf, sizeof buf, "%d %s   CAPTURED: %d   ESCAPED: %d", ntr,
                      nphot == 0 ? "PARTICLES" : (nmass == 0 ? "PHOTONS" : "PARTICLES AND PHOTONS"), captured, escaped);
      draw_text(im, 24, H - 36, buf, 2, white);
    }
    if (!f.inset.empty()) {  // detector data inset with a synchronised time cursor
      const Inset& I = f.inset;
      const int bw = 470, bh = 150, bx = W - bw - 20, by = H - bh - 34;
      for (int j = by; j < by + bh; ++j)
        for (int i = bx; i < bx + bw; ++i) im.blend(i, j, Color{0.0f, 0.0f, 0.0f}, 0.55f);
      double ymax = 1e-300;
      for (double v : I.data) ymax = std::max(ymax, std::abs(v));
      for (double v : I.model) ymax = std::max(ymax, std::abs(v));
      for (auto& cv : I.curves) for (double v : cv) ymax = std::max(ymax, std::abs(v));
      const double t0 = I.t.front(), t1 = I.t.back();
      auto X = [&](double t) { return bx + 6 + (bw - 12) * (t - t0) / (t1 - t0); };
      auto Y = [&](double v) { return by + bh / 2.0 - (bh / 2.0 - 8) * v / ymax; };
      const Color cc[4] = {{0.4f, 0.75f, 1.0f}, {1.0f, 0.6f, 0.25f}, {0.5f, 1.0f, 0.55f}, {1.0f, 0.45f, 0.75f}};
      for (size_t q = 0; q < I.curves.size(); ++q) {
        for (size_t k = 1; k < I.t.size(); ++k)
          line2(im, X(I.t[k - 1]), Y(I.curves[q][k - 1]), X(I.t[k]), Y(I.curves[q][k]), cc[q % 4], 0.85f, 0.7);
        if (q < I.curve_names.size()) draw_text(im, bx + 8 + int(q) * 115, by + 6, I.curve_names[q], 1, cc[q % 4]);
      }
      for (size_t k = 1; k < I.t.size() && !I.data.empty(); ++k) {
        line2(im, X(I.t[k - 1]), Y(I.data[k - 1]), X(I.t[k]), Y(I.data[k]), Color{0.75f, 0.78f, 0.85f}, 0.55f, 0.6);
        if (!I.model.empty())
          line2(im, X(I.t[k - 1]), Y(I.model[k - 1]), X(I.t[k]), Y(I.model[k]), Color{1.0f, 0.6f, 0.2f}, 0.9f, 0.8);
      }
      const double tc = I.t_ref + tnow * I.t_unit;
      if (tc >= t0 && tc <= t1) line2(im, X(tc), by + 4, X(tc), by + bh - 4, Color{1, 1, 1}, 0.8f, 0.6);
      draw_text(im, bx + 6, by - 12, I.label, 1, dim);
    }
    draw_text(im, W - text_width("GENREL", 1) - 24, H - 20, "GENREL", 1, dim, 0.7f);

    for (size_t i = 0; i < im.px.size(); ++i) {
      auto to8 = [](float v) {
        return (unsigned char)std::lround(255.0f * std::pow(std::clamp(v, 0.0f, 1.0f), 1 / 1.1f));
      };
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

}  // namespace genrel
