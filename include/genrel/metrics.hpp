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

}  // namespace genrel
