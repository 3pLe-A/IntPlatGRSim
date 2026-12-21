// SPDX-License-Identifier: GPL-3.0-or-later
// The metric of a numerical solution from spherical.hpp, for geodesics and ray tracing on the GPU.
//   ds^2 = -alpha^2 dt^2 + (delta_ij + (X^2 - 1) n_i n_j) dx^i dx^j,   X^-2 = 1 - 2 m / r
// ln(alpha) and m / r^3 are tabulated on a uniform grid in t and in asinh(r / r_scale) and interpolated with
// Catmull-Rom cubics (continuous first derivatives).  Beyond the table: Schwarzschild with the final mass
// outside it, frozen before its first and after its last time.
#pragma once
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <vector>

#include "genrel/dual.hpp"

namespace genrel {

struct EvolvedTable {
  int nt = 0, nr = 0;
  double t0 = 0, t1 = 1, r_scale = 1, r_max = 1, mass = 1;
  std::vector<double> ln_alpha, m_r3;       // nt * nr, node 0 at r = 0, last node at r_max
  std::vector<double> surface_r, surface_v;  // nt: an opaque surface and its speed for static observers (optional)
};

struct EvolvedSpherical {
  static constexpr const char* name = "evolved_spherical";
  double M = 1.0, a = 0.0;
  int nt = 0, nr = 0;
  double t0 = 0, dt = 1, r_scale = 1, r_max = 1, dx = 1;
  Kokkos::View<double**> la, mu;
  Kokkos::View<double*> sr, sv;

  static EvolvedSpherical from_table(const EvolvedTable& q) {
    const size_t n = size_t(q.nt) * size_t(q.nr);
    if (q.nt < 4 || q.nr < 8 || q.ln_alpha.size() != n || q.m_r3.size() != n || !(q.t1 > q.t0) || !(q.r_scale > 0) || !(q.r_max > 0))
      throw std::invalid_argument("evolved_spherical: the table is missing or inconsistent");
    if ((!q.surface_r.empty() || !q.surface_v.empty()) && (q.surface_r.size() != size_t(q.nt) || q.surface_v.size() != size_t(q.nt)))
      throw std::invalid_argument("evolved_spherical: the surface needs one radius and speed per time");
    EvolvedSpherical m;
    m.M = q.mass; m.nt = q.nt; m.nr = q.nr; m.t0 = q.t0; m.dt = (q.t1 - q.t0) / (q.nt - 1);
    m.r_scale = q.r_scale; m.r_max = q.r_max; m.dx = std::asinh(q.r_max / q.r_scale) / (q.nr - 1);
    m.la = Kokkos::View<double**>("ln_alpha", q.nt, q.nr);
    m.mu = Kokkos::View<double**>("m_r3", q.nt, q.nr);
    m.sr = Kokkos::View<double*>("surface_r", q.nt);
    m.sv = Kokkos::View<double*>("surface_v", q.nt);
    auto la = Kokkos::create_mirror_view(m.la), mu = Kokkos::create_mirror_view(m.mu);
    auto sr = Kokkos::create_mirror_view(m.sr), sv = Kokkos::create_mirror_view(m.sv);
    for (int i = 0; i < q.nt; ++i) {
      for (int j = 0; j < q.nr; ++j) { la(i, j) = q.ln_alpha[size_t(i) * q.nr + j]; mu(i, j) = q.m_r3[size_t(i) * q.nr + j]; }
      sr(i) = q.surface_r.empty() ? 0.0 : q.surface_r[i];
      sv(i) = q.surface_v.empty() ? 0.0 : q.surface_v[i];
    }
    Kokkos::deep_copy(m.la, la); Kokkos::deep_copy(m.mu, mu); Kokkos::deep_copy(m.sr, sr); Kokkos::deep_copy(m.sv, sv);
    return m;
  }

  template <class S>
  KOKKOS_INLINE_FUNCTION static void weights(const S& f, S w[4]) {
    w[0] = 0.5 * f * (f * (2.0 - f) - 1.0);
    w[1] = 0.5 * (f * f * (3.0 * f - 5.0) + 2.0);
    w[2] = 0.5 * f * (f * (4.0 - 3.0 * f) + 1.0);
    w[3] = 0.5 * f * f * (f - 1.0);
  }
  KOKKOS_INLINE_FUNCTION double time_cell(double t, int& i) const {
    const double s = Kokkos::fmin(Kokkos::fmax((t - t0) / dt, 0.0), nt - 1.0);
    i = Kokkos::fmin(int(s), nt - 2);
    return s;
  }
  KOKKOS_INLINE_FUNCTION double along_t(const Kokkos::View<double*>& y, double t) const {
    int i;
    const double f = time_cell(t, i) - i;
    double w[4], s = 0;
    weights(f, w);
    for (int k = 0; k < 4; ++k) s += w[k] * y(Kokkos::fmin(Kokkos::fmax(i - 1 + k, 0), nt - 1));
    return s;
  }
  // alpha^2 and c = (X^2 - 1) / r^2
  template <class S>
  KOKKOS_INLINE_FUNCTION void parts(const S* x, S& A2, S& c) const {
    const S r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    if (value(r2) >= r_max * r_max) {
      const S r = gsqrt(r2);
      A2 = 1.0 - 2.0 * M / r;
      c = 2.0 * M / (r2 * r * A2);
      return;
    }
    // asinh(r / r_scale) is not smooth in x at r = 0; the tiny softening keeps its derivative finite there.
    const S u = gsqrt(r2 + 1e-12 * r_scale * r_scale) / r_scale;
    const S q = glog(u + gsqrt(u * u + 1.0)) / dx;
    const int j = Kokkos::fmin(int(value(q)), nr - 2);
    int i;
    const double s = time_cell(double(value(x[0])), i);
    const bool inside = value(x[0]) > t0 && value(x[0]) < t0 + dt * (nt - 1);
    S wt[4], wr[4];
    weights(inside ? S((x[0] - t0) / dt - double(i)) : S(s - i), wt);
    weights(S(q - double(j)), wr);
    S l(0.0), m(0.0);
    for (int a = 0; a < 4; ++a) {
      const int ii = Kokkos::fmin(Kokkos::fmax(i - 1 + a, 0), nt - 1);
      for (int b = 0; b < 4; ++b) {
        int jj = j - 1 + b;
        jj = jj < 0 ? -jj : (jj > nr - 1 ? nr - 1 : jj);
        const S w = wt[a] * wr[b];
        l = l + w * la(ii, jj);
        m = m + w * mu(ii, jj);
      }
    }
    A2 = gexp(2.0 * l);
    c = 2.0 * m / (1.0 - 2.0 * m * r2);
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    S A2, c;
    parts(x, A2, c);
    const S r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3], ci = c / (1.0 + c * r2);
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) gi[m][n] = S(0.0);
    gi[0][0] = -1.0 / A2;
    for (int i = 1; i < 4; ++i)
      for (int j = 1; j < 4; ++j) gi[i][j] = (i == j ? 1.0 : 0.0) - ci * x[i] * x[j];
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    S A2, c;
    parts(x, A2, c);
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) g[m][n] = S(0.0);
    g[0][0] = -A2;
    for (int i = 1; i < 4; ++i)
      for (int j = 1; j < 4; ++j) g[i][j] = (i == j ? 1.0 : 0.0) + c * x[i] * x[j];
  }
  KOKKOS_INLINE_FUNCTION double surface_radius(double t) const { return along_t(sr, t); }
  // Four-velocity of the matter at the surface.
  KOKKOS_INLINE_FUNCTION void dust_velocity(const double* x, double u[4]) const {
    double A2, c;
    parts(x, A2, c);
    const double r = radius(x), v = Kokkos::fmax(-0.999999, Kokkos::fmin(0.999999, along_t(sv, x[0])));
    const double W = 1 / Kokkos::sqrt(1 - v * v), ur = W * v / Kokkos::sqrt(1 + c * r * r);
    u[0] = W / Kokkos::sqrt(A2);
    for (int i = 1; i < 4; ++i) u[i] = ur * x[i] / r;
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const { return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]); }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return 0.0; }  // these slices stay outside any horizon
};

}  // namespace genrel
