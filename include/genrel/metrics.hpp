// SPDX-License-Identifier: GPL-3.0-or-later
// Spacetime metrics in horizon-penetrating Kerr–Schild Cartesian coordinates
// x^mu = (t, x, y, z), geometric units G = c = 1.
//
// A metric is any copyable struct that provides
//   template <class S> void inverse(const S x[4], S gi[4][4]) const;   // g^{mu nu}
//   template <class S> void lower  (const S x[4], S g [4][4]) const;   // g_{mu nu}
//   double radius(const double x[4]) const;        // used for horizon/escape events
//   double horizon_radius() const;                  // 0 if no horizon
// with every member marked KOKKOS_INLINE_FUNCTION.  The scalar S is double or
// Dual<double,4>; derivatives of g^{mu nu} come from automatic differentiation.
#pragma once
#include "genrel/dual.hpp"

namespace genrel {

// g_{mu nu} = eta_{mu nu} + f l_mu l_nu,  g^{mu nu} = eta^{mu nu} - f l^mu l^nu,
// where l is null for both eta and g.  Shared by Schwarzschild and Kerr.
template <class S>
KOKKOS_INLINE_FUNCTION void kerr_schild_inverse(const S& f, const S l[4], S gi[4][4]) {
  const S lu[4] = {-l[0], l[1], l[2], l[3]};
  for (int m = 0; m < 4; ++m)
    for (int n = m; n < 4; ++n) {
      S v = -(f * lu[m] * lu[n]);
      if (m == n) v = v + (m == 0 ? -1.0 : 1.0);
      gi[m][n] = v;
      gi[n][m] = v;
    }
}
template <class S>
KOKKOS_INLINE_FUNCTION void kerr_schild_lower(const S& f, const S l[4], S g[4][4]) {
  for (int m = 0; m < 4; ++m)
    for (int n = m; n < 4; ++n) {
      S v = f * l[m] * l[n];
      if (m == n) v = v + (m == 0 ? -1.0 : 1.0);
      g[m][n] = v;
      g[n][m] = v;
    }
}

struct Minkowski {
  static constexpr const char* name = "minkowski";
  double M = 0.0, a = 0.0;
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S*, S gi[4][4]) const {
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) gi[m][n] = S(m == n ? (m == 0 ? -1.0 : 1.0) : 0.0);
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const { inverse(x, g); }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const {
    return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return 0.0; }
};

struct Schwarzschild {
  static constexpr const char* name = "schwarzschild";
  double M = 1.0, a = 0.0;
  template <class S>
  KOKKOS_INLINE_FUNCTION void ks(const S* x, S& f, S l[4]) const {
    const S r = gsqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    f = 2.0 * M / r;
    l[0] = S(1.0);
    l[1] = x[1] / r;
    l[2] = x[2] / r;
    l[3] = x[3] / r;
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    S f, l[4];
    ks(x, f, l);
    kerr_schild_inverse(f, l, gi);
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    S f, l[4];
    ks(x, f, l);
    kerr_schild_lower(f, l, g);
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const {
    return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return 2.0 * M; }
};

// Kerr with spin a M along +z.  r is the Boyer–Lindquist radius, defined
// implicitly by (x^2 + y^2)/(r^2 + a^2) + z^2/r^2 = 1.
struct Kerr {
  static constexpr const char* name = "kerr";
  double M = 1.0, a = 0.0;  // a is the spin parameter in units of length (|a| <= M)

  template <class S>
  KOKKOS_INLINE_FUNCTION S bl_radius(const S* x) const {
    const S R2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    const S w = 0.5 * (R2 - a * a);
    return gsqrt(w + gsqrt(w * w + (a * a) * x[3] * x[3]));
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void ks(const S* x, S& f, S l[4]) const {
    const S r = bl_radius(x);
    const S r2 = r * r;
    f = 2.0 * M * r2 * r / (r2 * r2 + (a * a) * x[3] * x[3]);
    const S den = r2 + a * a;
    l[0] = S(1.0);
    l[1] = (r * x[1] + a * x[2]) / den;
    l[2] = (r * x[2] - a * x[1]) / den;
    l[3] = x[3] / r;
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    S f, l[4];
    ks(x, f, l);
    kerr_schild_inverse(f, l, gi);
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    S f, l[4];
    ks(x, f, l);
    kerr_schild_lower(f, l, g);
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const { return bl_radius(x); }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return M + Kokkos::sqrt(M * M - a * a); }
};


// Schwarzschild–de Sitter (Kottler): a black hole in a universe with a
// cosmological constant.  Kerr–Schild form with f = 2M/r + Lambda r^2 / 3, so the
// static form is ds^2 = -(1 - 2M/r - Lambda r^2/3) dt^2 + ...  It has a black-hole
// horizon r_b and a cosmological horizon r_c (roots of 1 - 2M/r - Lambda r^2/3).
struct SchwarzschildDeSitter {
  static constexpr const char* name = "schwarzschild_de_sitter";
  double M = 1.0, a = 0.0, Lambda = 0.0;
  template <class S>
  KOKKOS_INLINE_FUNCTION void ks(const S* x, S& f, S l[4]) const {
    const S r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    const S r = gsqrt(r2);
    f = 2.0 * M / r + (Lambda / 3.0) * r2;
    l[0] = S(1.0);
    l[1] = x[1] / r;
    l[2] = x[2] / r;
    l[3] = x[3] / r;
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    S f, l[4];
    ks(x, f, l);
    kerr_schild_inverse(f, l, gi);
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    S f, l[4];
    ks(x, f, l);
    kerr_schild_lower(f, l, g);
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const {
    return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  }
  // Horizons by Newton iteration on F(r) = 1 - 2M/r - Lambda r^2/3.
  KOKKOS_INLINE_FUNCTION double horizon_root(double r) const {
    for (int it = 0; it < 60; ++it) {
      const double F = 1 - 2 * M / r - Lambda * r * r / 3, dF = 2 * M / (r * r) - 2 * Lambda * r / 3;
      r -= F / dF;
    }
    return r;
  }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return horizon_root(2.0 * M); }
  KOKKOS_INLINE_FUNCTION double cosmological_horizon() const { return horizon_root(Kokkos::sqrt(3.0 / Lambda)); }
  KOKKOS_INLINE_FUNCTION double static_radius() const { return Kokkos::cbrt(3.0 * M / Lambda); }
};

// Kasner (vacuum Bianchi I): ds^2 = -dt^2 + sum_i t^{2 p_i} (dx^i)^2 with
// p1 + p2 + p3 = 1 and p1^2 + p2^2 + p3^2 = 1.  Defined for t > 0.
struct Kasner {
  static constexpr const char* name = "kasner";
  double M = 0.0, a = 0.0;
  double p[3] = {-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) gi[m][n] = S(0.0);
    gi[0][0] = S(-1.0);
    for (int i = 0; i < 3; ++i) gi[i + 1][i + 1] = gpow(x[0], -2.0 * p[i]);
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) g[m][n] = S(0.0);
    g[0][0] = S(-1.0);
    for (int i = 0; i < 3; ++i) g[i + 1][i + 1] = gpow(x[0], 2.0 * p[i]);
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const {
    return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return 0.0; }
};

// Constant-density star (Schwarzschild interior, radius R) matched to the
// Schwarzschild exterior, in Cartesian Schwarzschild-areal coordinates:
//   ds^2 = -A(r)^2 dt^2 + [delta_ij + (2m/r)/(1 - 2m/r) n_i n_j] dx^i dx^j,
//   m(r) = M min(r, R)^3 / R^3,
//   A = 3/2 sqrt(1 - 2M/R) - 1/2 sqrt(1 - 2 M r^2 / R^3)  (r < R),  A^2 = 1 - 2M/r  (r >= R).
// Test particles feel only gravity and pass through the star.  Requires R > 9M/4.
struct ConstantDensityStar {
  static constexpr const char* name = "constant_density_star";
  double M = 1.0, a = 0.0, R = 5.0;
  template <class S>
  KOKKOS_INLINE_FUNCTION void parts(const S* x, S& A2, S& c) const {
    const S r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    if (value(r2) < R * R) {
      const double R3 = R * R * R;
      const S A = 1.5 * Kokkos::sqrt(1 - 2 * M / R) - 0.5 * gsqrt(1.0 - (2 * M / R3) * r2);
      A2 = A * A;
      c = S(2 * M / R3);  // 2m/r^3, so that (2m/r) n_i n_j = c x_i x_j
    } else {
      const S r = gsqrt(r2);
      A2 = 1.0 - 2.0 * M / r;
      c = (2.0 * M) / (r2 * r);
    }
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    S A2, c;
    parts(x, A2, c);
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) gi[m][n] = S(0.0);
    gi[0][0] = -1.0 / A2;
    for (int i = 1; i < 4; ++i)
      for (int j = i; j < 4; ++j) {
        S v = -(c * x[i] * x[j]);  // g^ij = delta - (2m/r) n n
        if (i == j) v = v + 1.0;
        gi[i][j] = v;
        gi[j][i] = v;
      }
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    S A2, c;
    parts(x, A2, c);
    const S r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    const S q = c / (1.0 - c * r2);  // (2m/r)/(1-2m/r) / r^2
    for (int m = 0; m < 4; ++m)
      for (int n = 0; n < 4; ++n) g[m][n] = S(0.0);
    g[0][0] = -A2;
    for (int i = 1; i < 4; ++i)
      for (int j = i; j < 4; ++j) {
        S v = q * x[i] * x[j];
        if (i == j) v = v + 1.0;
        g[i][j] = v;
        g[j][i] = v;
      }
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const {
    return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return 0.0; }
};

}  // namespace genrel
