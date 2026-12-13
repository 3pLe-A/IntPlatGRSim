// SPDX-License-Identifier: GPL-3.0-or-later
// Forward-mode automatic differentiation: a value plus N partial derivatives.
// Metrics are written once as templates on the scalar type; evaluating them with
// Dual<double,4> seeded on the coordinates yields every partial derivative of
// g^{mu nu} exactly (to round-off), so no Christoffel symbols are hand-coded.
#pragma once
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace genrel {

template <class T, int N>
struct Dual {
  T v;
  T d[N];

  KOKKOS_INLINE_FUNCTION Dual() : v(0) {
    for (int i = 0; i < N; ++i) d[i] = 0;
  }
  KOKKOS_INLINE_FUNCTION Dual(T c) : v(c) {  // NOLINT: implicit from scalar
    for (int i = 0; i < N; ++i) d[i] = 0;
  }
  KOKKOS_INLINE_FUNCTION static Dual variable(T c, int i) {
    Dual r(c);
    r.d[i] = 1;
    return r;
  }
};

#define GENREL_DUAL_T template <class T, int N> KOKKOS_INLINE_FUNCTION Dual<T, N>

GENREL_DUAL_T operator+(const Dual<T, N>& a, const Dual<T, N>& b) {
  Dual<T, N> r(a.v + b.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
GENREL_DUAL_T operator-(const Dual<T, N>& a, const Dual<T, N>& b) {
  Dual<T, N> r(a.v - b.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
  return r;
}
GENREL_DUAL_T operator-(const Dual<T, N>& a) {
  Dual<T, N> r(-a.v);
  for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
  return r;
}
GENREL_DUAL_T operator*(const Dual<T, N>& a, const Dual<T, N>& b) {
  Dual<T, N> r(a.v * b.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
GENREL_DUAL_T operator/(const Dual<T, N>& a, const Dual<T, N>& b) {
  const T inv = T(1) / b.v;
  Dual<T, N> r(a.v * inv);
  for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
  return r;
}
// Mixed scalar operations with any arithmetic scalar (e.g. double constants in
// float metrics); the scalar is converted to the dual's value type.
#define GENREL_DUAL_S \
  template <class T, int N, class U, std::enable_if_t<std::is_arithmetic_v<U>, int> = 0> KOKKOS_INLINE_FUNCTION Dual<T, N>
GENREL_DUAL_S operator+(const Dual<T, N>& a, U b) { Dual<T, N> r = a; r.v += T(b); return r; }
GENREL_DUAL_S operator+(U b, const Dual<T, N>& a) { Dual<T, N> r = a; r.v += T(b); return r; }
GENREL_DUAL_S operator-(const Dual<T, N>& a, U b) { Dual<T, N> r = a; r.v -= T(b); return r; }
GENREL_DUAL_S operator-(U b, const Dual<T, N>& a) {
  Dual<T, N> r(T(b) - a.v);
  for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
  return r;
}
GENREL_DUAL_S operator*(const Dual<T, N>& a, U b) {
  Dual<T, N> r(a.v * T(b));
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * T(b);
  return r;
}
GENREL_DUAL_S operator*(U b, const Dual<T, N>& a) { return a * b; }
GENREL_DUAL_S operator/(const Dual<T, N>& a, U b) { return a * (T(1) / T(b)); }
GENREL_DUAL_S operator/(U b, const Dual<T, N>& a) {
  const T inv = T(1) / a.v;
  Dual<T, N> r(T(b) * inv);
  const T s = -r.v * inv;
  for (int i = 0; i < N; ++i) r.d[i] = s * a.d[i];
  return r;
}
#undef GENREL_DUAL_S
GENREL_DUAL_T sqrt(const Dual<T, N>& a) {
  const T s = Kokkos::sqrt(a.v);
  Dual<T, N> r(s);
  const T h = T(0.5) / s;
  for (int i = 0; i < N; ++i) r.d[i] = h * a.d[i];
  return r;
}
GENREL_DUAL_T exp(const Dual<T, N>& a) {
  const T e = Kokkos::exp(a.v);
  Dual<T, N> r(e);
  for (int i = 0; i < N; ++i) r.d[i] = e * a.d[i];
  return r;
}
GENREL_DUAL_T log(const Dual<T, N>& a) {
  Dual<T, N> r(Kokkos::log(a.v));
  const T inv = T(1) / a.v;
  for (int i = 0; i < N; ++i) r.d[i] = inv * a.d[i];
  return r;
}
template <class T, int N, class P>
KOKKOS_INLINE_FUNCTION Dual<T, N> pow(const Dual<T, N>& a, P pp) {  // a > 0
  const T p = T(pp);
  const T v = Kokkos::pow(a.v, p);
  Dual<T, N> r(v);
  const T dv = p * v / a.v;
  for (int i = 0; i < N; ++i) r.d[i] = dv * a.d[i];
  return r;
}
#undef GENREL_DUAL_T

// Scalar-generic helpers used by metric templates.
KOKKOS_INLINE_FUNCTION double gsqrt(double x) { return Kokkos::sqrt(x); }
KOKKOS_INLINE_FUNCTION float gsqrt(float x) { return Kokkos::sqrt(x); }
template <class T, int N>
KOKKOS_INLINE_FUNCTION Dual<T, N> gsqrt(const Dual<T, N>& x) { return sqrt(x); }

KOKKOS_INLINE_FUNCTION double gpow(double x, double p) { return Kokkos::pow(x, p); }
KOKKOS_INLINE_FUNCTION float gpow(float x, double p) { return Kokkos::pow(x, float(p)); }
template <class T, int N>
KOKKOS_INLINE_FUNCTION Dual<T, N> gpow(const Dual<T, N>& x, double p) { return pow(x, p); }

KOKKOS_INLINE_FUNCTION double gexp(double x) { return Kokkos::exp(x); }
KOKKOS_INLINE_FUNCTION float gexp(float x) { return Kokkos::exp(x); }
template <class T, int N>
KOKKOS_INLINE_FUNCTION Dual<T, N> gexp(const Dual<T, N>& x) { return exp(x); }
KOKKOS_INLINE_FUNCTION double glog(double x) { return Kokkos::log(x); }
KOKKOS_INLINE_FUNCTION float glog(float x) { return Kokkos::log(x); }
template <class T, int N>
KOKKOS_INLINE_FUNCTION Dual<T, N> glog(const Dual<T, N>& x) { return log(x); }

KOKKOS_INLINE_FUNCTION double value(double x) { return x; }
KOKKOS_INLINE_FUNCTION float value(float x) { return x; }
template <class T, int N>
KOKKOS_INLINE_FUNCTION T value(const Dual<T, N>& x) { return x.v; }

}  // namespace genrel
