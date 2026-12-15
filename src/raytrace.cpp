// SPDX-License-Identifier: GPL-3.0-or-later
#include "genrel/raytrace.hpp"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "genrel/geodesic.hpp"
#include "genrel/initial_data.hpp"
#include "genrel/kerr.hpp"

namespace genrel {
namespace {

constexpr double kPi = 3.14159265358979323846;

// ---- Page–Thorne thin-disk flux (M = 1, Mdot = 1) ---------------------------------
KOKKOS_INLINE_FUNCTION double pt_flux(double a, double rin, double r) {
  if (r <= rin) return 0.0;
  const double x = Kokkos::sqrt(r), x0 = Kokkos::sqrt(rin);
  const double ac = Kokkos::acos(a);
  const double x1 = 2 * Kokkos::cos((ac - kPi) / 3), x2 = 2 * Kokkos::cos((ac + kPi) / 3), x3 = -2 * Kokkos::cos(ac / 3);
  auto term = [&](double xi, double xj, double xk) {
    if (Kokkos::fabs(xi) < 1e-12) return 0.0;  // a = 0: (xi - a)^2 / xi -> 0
    return 3 * (xi - a) * (xi - a) / (xi * (xi - xj) * (xi - xk)) * Kokkos::log((x - xi) / (x0 - xi));
  };
  const double bracket = x - x0 - 1.5 * a * Kokkos::log(x / x0) - term(x1, x2, x3) - term(x2, x1, x3) - term(x3, x1, x2);
  return 3.0 / (8 * kPi) * bracket / (x * x * x * x * (x * x * x - 3 * x + 2 * a));
}

// ---- display helpers (device) ------------------------------------------------------
// Approximate sRGB-linear colour of a blackbody at temperature T (Kelvin).
KOKKOS_INLINE_FUNCTION void blackbody(double T, float c[3]) {
  const double t = Kokkos::fmin(40000.0, Kokkos::fmax(1000.0, T)) / 100.0;
  double r, g, b;
  if (t <= 66) {
    r = 255;
    g = 99.4708025861 * Kokkos::log(t) - 161.1195681661;
    b = t <= 19 ? 0 : 138.5177312231 * Kokkos::log(t - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Kokkos::pow(t - 60, -0.1332047592);
    g = 288.1221695283 * Kokkos::pow(t - 60, -0.0755148492);
    b = 255;
  }
  auto lin = [](double v) {
    v = Kokkos::fmin(255.0, Kokkos::fmax(0.0, v)) / 255.0;
    return float(Kokkos::pow(v, 2.2));
  };
  c[0] = lin(r);
  c[1] = lin(g);
  c[2] = lin(b);
}

KOKKOS_INLINE_FUNCTION unsigned hash2(unsigned a, unsigned b) {
  unsigned h = a * 374761393u + b * 668265263u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}

// Celestial sphere texture for an escaping direction (theta, phi).
KOKKOS_INLINE_FUNCTION void sky_color(int mode, double th, double ph, float c[3]) {
  c[0] = c[1] = c[2] = 0;
  if (mode == 0) return;
  if (mode == 2) {
    const int a = int(Kokkos::floor(th / (kPi / 18))), b = int(Kokkos::floor(ph / (kPi / 18)));
    const float v = ((a + b) & 1) ? 0.55f : 0.08f;
    c[0] = v;
    c[1] = ((a + b) & 1) ? 0.45f : 0.1f;
    c[2] = ((a + b) & 1) ? 0.3f : 0.2f;
    return;
  }
  // Soft hemisphere tint (north blue, south amber) makes lensing flips visible.
  const double z = Kokkos::cos(th);
  c[0] = float(0.012 + 0.01 * (1 - z));
  c[1] = float(0.012 + 0.004);
  c[2] = float(0.02 + 0.014 * (1 + z));
  // Coordinate grid every 15 degrees.
  const double step = kPi / 12, w = 0.0045;
  const double dth = Kokkos::fabs(th / step - Kokkos::round(th / step)) * step;
  const double dph = Kokkos::fabs(ph / step - Kokkos::round(ph / step)) * step * Kokkos::sin(th);
  if (dth < w || dph < w) {
    c[0] += 0.10f;
    c[1] += 0.11f;
    c[2] += 0.14f;
  }
  // Stars: one candidate per 0.4-degree cell.
  const double cell = 0.4 * kPi / 180;
  const int i = int(Kokkos::floor(th / cell)), j = int(Kokkos::floor(ph * Kokkos::sin(th) / cell));
  for (int di = -1; di <= 1; ++di)
    for (int dj = -1; dj <= 1; ++dj) {
      const unsigned h = hash2(unsigned(i + di + 100000), unsigned(j + dj + 100000));
      if ((h & 7u) != 0) continue;  // 1 in 8 cells has a star
      const double cy = (i + di + ((h >> 3) & 255) / 255.0) * cell;
      const double cx = (j + dj + ((h >> 11) & 255) / 255.0) * cell;
      const double d = Kokkos::sqrt((th - cy) * (th - cy) + (ph * Kokkos::sin(th) - cx) * (ph * Kokkos::sin(th) - cx));
      const double mag = Kokkos::pow(((h >> 19) & 1023) / 1023.0, 6.0);  // many faint, few bright
      const double sig = cell * 0.12;
      const double I = (0.15 + 6.0 * mag) * Kokkos::exp(-0.5 * d * d / (sig * sig));
      float bc[3];
      blackbody(3000 + 9000 * (((h >> 5) & 63) / 63.0), bc);
      c[0] += float(I * bc[0]);
      c[1] += float(I * bc[1]);
      c[2] += float(I * bc[2]);
    }
}

// ---- tetrad -----------------------------------------------------------------------
template <class Metric>
void build_tetrad(const Metric& m, const CameraSpec& cam, double e[4][4]) {
  double g[4][4], gi[4][4];
  m.lower(cam.pos, g);
  m.inverse(cam.pos, gi);
  auto dot = [&](const double* a, const double* b) {
    double s = 0;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) s += g[i][j] * a[i] * b[j];
    return s;
  };
  double u[4];
  const bool given = cam.u[0] != 0 || cam.u[1] != 0 || cam.u[2] != 0 || cam.u[3] != 0;
  if (given) {
    for (int i = 0; i < 4; ++i) u[i] = cam.u[i];
  } else if (g[0][0] < 0) {  // static observer
    u[0] = 1;
    u[1] = u[2] = u[3] = 0;
  } else {  // zero-angular-momentum observer, u_mu = -alpha dt
    for (int i = 0; i < 4; ++i) u[i] = -gi[i][0];
  }
  const double nu = std::sqrt(-dot(u, u));
  if (!(nu > 0)) throw std::invalid_argument("camera 4-velocity is not timelike");
  for (int i = 0; i < 4; ++i) e[0][i] = u[i] / nu;
  const double right[3] = {cam.look[1] * cam.up[2] - cam.look[2] * cam.up[1],
                           cam.look[2] * cam.up[0] - cam.look[0] * cam.up[2],
                           cam.look[0] * cam.up[1] - cam.look[1] * cam.up[0]};
  const double* cand[3] = {cam.look, right, cam.up};  // e1 forward, e2 right, e3 up
  for (int k = 0; k < 3; ++k) {
    double v[4] = {0, cand[k][0], cand[k][1], cand[k][2]};
    for (int pass = 0; pass < 2; ++pass) {  // Gram–Schmidt, twice for stability
      const double cu = dot(v, e[0]);
      for (int i = 0; i < 4; ++i) v[i] += cu * e[0][i];
      for (int j = 1; j <= k; ++j) {
        const double cj = dot(v, e[j]);
        for (int i = 0; i < 4; ++i) v[i] -= cj * e[j][i];
      }
    }
    const double nv = std::sqrt(dot(v, v));
    if (!(nv > 1e-10)) throw std::invalid_argument("camera look and up directions must be non-zero and not parallel");
    for (int i = 0; i < 4; ++i) e[k + 1][i] = v[i] / nv;
  }
}

struct Outputs {
  Kokkos::View<float**> rgb;
  Kokkos::View<uint8_t*> cls;
  Kokkos::View<float*> red, rhit;
  Kokkos::View<float**> dir;
  Kokkos::View<int*> steps;
};

template <class Real, class Metric>
double trace(Metric m, const CameraSpec& cam, const SceneSpec& sc, bool kerr_disk, double spin, Outputs out) {
  // Page-Thorne's closed form is 0/0 at |a| = 1 (double root); this close to it the disk is unchanged.
  spin = std::fmin(1 - 1e-8, std::fmax(-1 + 1e-8, spin));
  if constexpr (requires { m.exterior_only; }) m.exterior_only = true;
  double e[4][4];
  build_tetrad(m, cam, e);
  const int W = cam.width, H = cam.height;
  const double tanh = std::tan(0.5 * cam.fov_deg * kPi / 180.0);
  const double rcam = m.radius(cam.pos);
  const double rh = m.horizon_radius();
  const bool inside = rh > 0 && rcam < rh;
  const double r_far = sc.r_far > 0 ? sc.r_far : 2 * rcam + 50;
  const double rin = sc.disk_rin > 0 ? sc.disk_rin : (kerr_disk ? kerr::isco(1.0, spin, true) : 0.0);
  const double rout = sc.disk_rout;
  const double rtol = sc.rtol > 0 ? sc.rtol : (sizeof(Real) == 4 ? 1e-6 : 1e-9);
  const double atol = rtol * 1e-2;
  const bool disk = sc.disk && kerr_disk;
  const int sky = sc.sky, max_steps = sc.max_steps;
  const double t_capture = 2 * r_far + 5000;  // far longer than any escaping or orbiting ray needs
  double pos[4], E[4][4];
  for (int i = 0; i < 4; ++i) pos[i] = cam.pos[i];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) E[i][j] = e[i][j];
  // Keplerian disk: maximum flux for display normalisation.
  double Fmax = 0;
  if (disk)
    for (double r = rin * 1.001; r < rout; r *= 1.01) Fmax = Kokkos::fmax(Fmax, pt_flux(spin, rin, r));
  const double exposure = sc.exposure > 0 ? sc.exposure : 1.0;

  Kokkos::fence();
  Kokkos::Timer timer;
  Kokkos::parallel_for(
      "genrel::raytrace", Kokkos::RangePolicy<>(0, W * H), KOKKOS_LAMBDA(const int idx) {
        const int px = idx % W, py = idx / W;
        const double sx = (2.0 * (px + 0.5) / W - 1.0) * tanh;
        const double sy = (1.0 - 2.0 * (py + 0.5) / H) * tanh * double(H) / double(W);
        const double nn = Kokkos::sqrt(1 + sx * sx + sy * sy);
        double k[4], g[4][4];
        for (int i = 0; i < 4; ++i) k[i] = -E[0][i] + (E[1][i] + sx * E[2][i] + sy * E[3][i]) / nn;
        m.lower(pos, g);
        Real y[8], k1[8], y1[8], k7[8];
        for (int i = 0; i < 4; ++i) {
          y[i] = Real(pos[i]);
          double s = 0;
          for (int j = 0; j < 4; ++j) s += g[i][j] * k[j];
          y[4 + i] = Real(s);
        }
        geodesic_rhs(m, y, k1);
        Real h = Real(0.01 * Kokkos::fmax(1.0, rcam));
        uint8_t cls = kPixFailed;
        float col[3] = {0, 0, 0};
        float red = 0, rh_out = 0, dth = 0, dph = 0;
        int n = 0;
        for (; n < max_steps; ++n) {
          const Real err = dopri5_step(m, y, k1, h, y1, k7, Real(rtol), Real(atol));
          bool ok = Kokkos::isfinite(err);
          for (int i = 0; i < 8; ++i) ok = ok && Kokkos::isfinite(y1[i]);
          if (!ok || err > Real(1)) {
            h *= ok ? Real(Kokkos::fmax(0.2, 0.9 * Kokkos::pow(double(err), -0.2))) : Real(0.25);
            if (Kokkos::fabs(double(h)) < 1e-9) {
              // Step collapse next to the horizon: the ray is winding onto the past
              // horizon (t and the Kerr–Schild azimuth diverge there) -> captured.
              double xx[4] = {double(y[0]), double(y[1]), double(y[2]), double(y[3])};
              // (A camera inside the hole sees the past horizon in these directions: no light
              // from our universe arrives along them either.)
              if (rh > 0 && m.radius(xx) < 1.5 * rh) cls = kPixHorizon;
              break;
            }
            continue;
          }
          if (disk && ((y[3] <= 0) != (y1[3] <= 0))) {
            // Locate the equatorial crossing by bisection on the step length.
            Real lo = 0, hi = h, ym[8], km[8];
            for (int it = 0; it < 24; ++it) {
              const Real mid = Real(0.5) * (lo + hi);
              dopri5_step(m, y, k1, mid, ym, km, Real(1), Real(1));
              if ((ym[3] <= 0) == (y[3] <= 0)) lo = mid;
              else hi = mid;
            }
            dopri5_step(m, y, k1, hi, ym, km, Real(1), Real(1));
            double xc[4];
            for (int i = 0; i < 4; ++i) xc[i] = double(ym[i]);
            const double r = m.radius(xc);
            if (r >= rin && r <= rout) {
              // Prograde Keplerian emitter u = u^t (d_t + Omega d_phi), d_phi = -y d_x + x d_y.
              const double Om = 1.0 / (r * Kokkos::sqrt(r) + spin);
              const double V[4] = {1, -Om * xc[2], Om * xc[1], 0};
              double gc[4][4];
              m.lower(xc, gc);
              double nrm = 0;
              for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) nrm += gc[i][j] * V[i] * V[j];
              const double ut = 1.0 / Kokkos::sqrt(-nrm);
              double Eem = 0;
              for (int i = 0; i < 4; ++i) Eem += double(ym[4 + i]) * ut * V[i];
              const double gfac = 1.0 / Eem;
              const double F = pt_flux(spin, rin, r) / Fmax;
              // Faint spiral texture fixed to the emitting gas (azimuth at emission, co-rotating
              // with Omega t) so rotation and lensing distortions are visible.
              const double phe = Kokkos::atan2(xc[2], xc[1]) - Om * xc[0];
              const double tex = 0.82 + 0.18 * Kokkos::cos(7.0 * Kokkos::log(r) * 3.0 + 3.0 * phe);
              const double I = gfac * gfac * gfac * gfac * F * exposure * tex;
              float bc[3];
              blackbody(9000.0 * gfac * Kokkos::pow(F, 0.25), bc);
              const float lum = float(I * 1.3);
              for (int c = 0; c < 3; ++c) col[c] = bc[c] / (0.2126f * bc[0] + 0.7152f * bc[1] + 0.0722f * bc[2] + 1e-6f) * lum;
              red = float(gfac);
              rh_out = float(r);
              cls = kPixDisk;
              break;
            }
          }
          if constexpr (requires { m.surface_radius(0.0); }) {
            // Opaque collapsing star: stop where the past-directed ray meets the surface.
            auto outside = [&](const Real* q) {
              const double xq[4] = {double(q[0]), double(q[1]), double(q[2]), double(q[3])};
              return m.radius(xq) > m.surface_radius(xq[0]);
            };
            if (!outside(y1)) {
              Real lo = 0, hi = h, ym[8], km[8];
              for (int it = 0; it < 30; ++it) {
                const Real mid = Real(0.5) * (lo + hi);
                dopri5_step(m, y, k1, mid, ym, km, Real(1), Real(1));
                (outside(ym) ? lo : hi) = mid;
              }
              dopri5_step(m, y, k1, lo, ym, km, Real(1), Real(1));
              double xc[4], u[4], Eem = 0, kn = 0;
              for (int i = 0; i < 4; ++i) xc[i] = double(ym[i]);
              m.dust_velocity(xc, u);
              for (int i = 0; i < 4; ++i) Eem += double(ym[4 + i]) * u[i];
              const double r = m.radius(xc), gfac = 1.0 / Eem;
              for (int i = 1; i < 4; ++i) kn += double(ym[4 + i]) * xc[i] / (r * Eem);
              const double mu = Kokkos::fmin(1.0, Kokkos::fabs(kn));  // emission angle in the dust frame
              const double th = Kokkos::acos(Kokkos::fmin(1.0, Kokkos::fmax(-1.0, xc[3] / r))), ph = Kokkos::atan2(xc[2], xc[1]);
              const double tex = 0.85 + 0.15 * Kokkos::cos(12 * th) * Kokkos::cos(12 * ph);
              float bc[3];
              blackbody(6000.0 * gfac, bc);
              const double I = gfac * gfac * gfac * gfac * (0.4 + 0.6 * mu) * tex * exposure;
              for (int c = 0; c < 3; ++c)
                col[c] = bc[c] / (0.2126f * bc[0] + 0.7152f * bc[1] + 0.0722f * bc[2] + 1e-6f) * float(I);
              red = float(gfac);
              rh_out = float(r);
              cls = kPixDisk;
              break;
            }
          }
          for (int i = 0; i < 8; ++i) {
            y[i] = y1[i];
            k1[i] = k7[i];
          }
          double xx[4] = {double(y[0]), double(y[1]), double(y[2]), double(y[3])};
          const double r = m.radius(xx);
          const double rdot = double(y[1] * k1[1] + y[2] * k1[2] + y[3] * k1[3]);
          if (rh > 0 && !inside && r < rh * 1.01 && rdot < 0) { cls = kPixHorizon; break; }
          if (r < 0.05) { cls = kPixHorizon; break; }  // central singularity
          // Past-directed rays falling onto the (past) horizon never cross it in
          // ingoing Kerr–Schild coordinates: t -> -infinity while r stays bounded.
          if (rh > 0 && r < 2 * rh && double(pos[0] - y[0]) > t_capture) { cls = kPixHorizon; break; }
          if (r > r_far && rdot > 0) {
            const double vx = k1[1], vy = k1[2], vz = k1[3];
            const double v = Kokkos::sqrt(vx * vx + vy * vy + vz * vz);
            dth = float(Kokkos::acos(Kokkos::fmin(1.0, Kokkos::fmax(-1.0, vz / v))));
            dph = float(Kokkos::atan2(vy, vx) + kPi);
            sky_color(sky, dth, dph, col);
            cls = kPixSky;
            break;
          }
          const double fac = err > 0 ? 0.9 * Kokkos::pow(double(err), -0.2) : 5.0;
          h *= Real(Kokkos::fmin(5.0, Kokkos::fmax(0.2, fac)));
          const double hcap = Kokkos::fmax(0.02, 0.08 * r);
          if (double(h) > hcap) h = Real(hcap);
        }
        for (int c = 0; c < 3; ++c) out.rgb(idx, c) = col[c];
        out.cls(idx) = cls;
        out.red(idx) = red;
        out.rhit(idx) = rh_out;
        out.dir(idx, 0) = dth;
        out.dir(idx, 1) = dph;
        out.steps(idx) = n;
      });
  Kokkos::fence();
  return timer.seconds();
}

}  // namespace

double page_thorne_flux(double a, double r) { return pt_flux(a, kerr::isco(1.0, a, true), r); }

CameraSpec camera_at(const MetricSpec& m, double r, double incl_deg, double azim_deg, double fov_deg, int width,
                     int height) {
  CameraSpec c;
  const double a = m.name == "kerr" ? m.a : 0.0;
  const double th = incl_deg * kPi / 180, ph = azim_deg * kPi / 180;
  const double q = std::sqrt(r * r + a * a);
  c.pos[0] = 0;
  c.pos[1] = q * std::sin(th) * std::cos(ph);
  c.pos[2] = q * std::sin(th) * std::sin(ph);
  c.pos[3] = r * std::cos(th);
  for (int i = 0; i < 3; ++i) c.look[i] = -c.pos[1 + i];
  // "Up" is the projection of +z orthogonal to the line of sight (+x when looking down the pole).
  if (std::abs(std::cos(th)) > 0.999) {
    c.up[0] = -std::cos(ph);
    c.up[1] = -std::sin(ph);
    c.up[2] = 0;
  }
  c.fov_deg = fov_deg;
  c.width = width;
  c.height = height;
  return c;
}

Image raytrace(const MetricSpec& spec, const CameraSpec& cam, const SceneSpec& sc) {
  validate(spec);
  if (cam.width <= 0 || cam.height <= 0 || double(cam.width) * cam.height > 2.0e9)
    throw std::invalid_argument("image width and height must be positive (at most 2e9 pixels)");
  if (!(cam.fov_deg > 0 && cam.fov_deg < 180)) throw std::invalid_argument("field of view must be between 0 and 180 degrees");
  const int n = cam.width * cam.height;
  Outputs o{Kokkos::View<float**>("rgb", n, 3), Kokkos::View<uint8_t*>("cls", n), Kokkos::View<float*>("red", n),
            Kokkos::View<float*>("rhit", n), Kokkos::View<float**>("dir", n, 2), Kokkos::View<int*>("steps", n)};
  const bool kerr_disk = spec.name == "kerr" || spec.name == "schwarzschild";
  const double spin = spec.name == "kerr" ? spec.a / spec.M : 0.0;
  if (kerr_disk && spec.M != 1.0) throw std::runtime_error("ray tracer disk model assumes M = 1");
  Image img;
  img.seconds = with_metric(spec, [&](const auto& m) {
    return sc.fp32 ? trace<float>(m, cam, sc, kerr_disk, spin, o) : trace<double>(m, cam, sc, kerr_disk, spin, o);
  });
  img.width = cam.width;
  img.height = cam.height;
  auto rgb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.rgb);
  auto cls = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.cls);
  auto red = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.red);
  auto rh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.rhit);
  auto dir = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.dir);
  auto st = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.steps);
  img.rgb.resize(3 * size_t(n));
  img.cls.resize(n);
  img.redshift.resize(n);
  img.r_hit.resize(n);
  img.dir.resize(2 * size_t(n));
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < 3; ++c) img.rgb[3 * size_t(i) + c] = rgb(i, c);
    img.cls[i] = cls(i);
    img.redshift[i] = red(i);
    img.r_hit[i] = rh(i);
    img.dir[2 * size_t(i)] = dir(i, 0);
    img.dir[2 * size_t(i) + 1] = dir(i, 1);
    img.total_steps += st(i);
  }
  return img;
}

std::vector<unsigned char> to_rgb8(const Image& img, double exposure) {
  std::vector<unsigned char> out(img.rgb.size());
  for (size_t i = 0; i < img.rgb.size(); ++i) {
    const double v = img.rgb[i] * exposure;
    const double t = 1.0 - std::exp(-v);                // filmic shoulder
    const double s = t <= 0.0031308 ? 12.92 * t : 1.055 * std::pow(t, 1 / 2.4) - 0.055;  // sRGB
    out[i] = (unsigned char)std::lround(255.0 * std::fmin(1.0, std::fmax(0.0, s)));
  }
  return out;
}

void write_png(const std::string& path, const Image& img, double exposure) {
  const char* ff = std::getenv("GENREL_FFMPEG");
  char cmd[1024];
  std::snprintf(cmd, sizeof cmd, "%s -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -i - -frames:v 1 \"%s\"",
                ff ? ff : "ffmpeg", img.width, img.height, path.c_str());
  FILE* p = popen(cmd, "w");
  if (!p) throw std::runtime_error("cannot start ffmpeg");
  const auto rgb = to_rgb8(img, exposure);
  fwrite(rgb.data(), 1, rgb.size(), p);
  if (pclose(p)) throw std::runtime_error("ffmpeg failed writing " + path);
}

}  // namespace genrel
