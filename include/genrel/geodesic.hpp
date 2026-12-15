// SPDX-License-Identifier: GPL-3.0-or-later
// Geodesic motion in Hamiltonian form, H = 1/2 g^{mu nu}(x) p_mu p_nu:
//   dx^mu/dlambda =  g^{mu nu} p_nu
//   dp_a /dlambda = -1/2 (d_a g^{mu nu}) p_mu p_nu
// State y = (t, x, y, z, p_t, p_x, p_y, p_z).  H = -1/2 for unit-mass particles
// (lambda = proper time), H = 0 for photons.
//
// Integrator: adaptive Dormand–Prince 5(4) with FSAL and a cubic Hermite dense
// output for sampling at uniform coordinate time.  Everything is a
// KOKKOS_INLINE_FUNCTION, so one GPU thread integrates one trajectory.
#pragma once
#include <type_traits>

#include "genrel/dual.hpp"

namespace genrel {

constexpr int kStateSize = 8;

template <class Metric, class Real>
KOKKOS_INLINE_FUNCTION void geodesic_rhs(const Metric& m, const Real* y, Real* dy) {
  using D = Dual<Real, 4>;
  D x[4];
  for (int i = 0; i < 4; ++i) x[i] = D::variable(y[i], i);
  D gi[4][4];
  m.inverse(x, gi);
  const Real* p = y + 4;
  for (int mu = 0; mu < 4; ++mu) {
    Real s = 0;
    for (int nu = 0; nu < 4; ++nu) s += gi[mu][nu].v * p[nu];
    dy[mu] = s;
  }
  for (int al = 0; al < 4; ++al) {
    Real s = 0;
    for (int mu = 0; mu < 4; ++mu)
      for (int nu = 0; nu < 4; ++nu) s += gi[mu][nu].d[al] * p[mu] * p[nu];
    dy[4 + al] = Real(-0.5) * s;
  }
}

template <class Metric>
KOKKOS_INLINE_FUNCTION double hamiltonian(const Metric& m, const double* y) {
  double gi[4][4];
  m.inverse(y, gi);
  double s = 0;
  for (int mu = 0; mu < 4; ++mu)
    for (int nu = 0; nu < 4; ++nu) s += gi[mu][nu] * y[4 + mu] * y[4 + nu];
  return 0.5 * s;
}

// One Dormand–Prince 5(4) step of size h for an N-component system y' = f(y),
// starting from (y, k1 = f(y)).  Writes the 5th-order solution to y1 and f(y1)
// to k7 (FSAL).  Returns the scaled RMS error estimate.
template <int N, class F, class Real>
KOKKOS_INLINE_FUNCTION Real dopri5_generic(const F& f, const Real* y, const Real* k1, std::type_identity_t<Real> h,
                                           Real* y1, Real* k7, std::type_identity_t<Real> rtol,
                                           std::type_identity_t<Real> atol) {
  constexpr int n = N;
  constexpr double a21 = 1.0 / 5.0;
  constexpr double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
  constexpr double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
  constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0,
                   a54 = -212.0 / 729.0;
  constexpr double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0, a63 = 46732.0 / 5247.0,
                   a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
  constexpr double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0,
                   b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
  constexpr double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0,
                   e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;
  Real k2[n], k3[n], k4[n], k5[n], k6[n], yt[n];
  for (int i = 0; i < n; ++i) yt[i] = y[i] + h * Real(a21) * k1[i];
  f(yt, k2);
  for (int i = 0; i < n; ++i) yt[i] = y[i] + h * (Real(a31) * k1[i] + Real(a32) * k2[i]);
  f(yt, k3);
  for (int i = 0; i < n; ++i) yt[i] = y[i] + h * (Real(a41) * k1[i] + Real(a42) * k2[i] + Real(a43) * k3[i]);
  f(yt, k4);
  for (int i = 0; i < n; ++i)
    yt[i] = y[i] + h * (Real(a51) * k1[i] + Real(a52) * k2[i] + Real(a53) * k3[i] + Real(a54) * k4[i]);
  f(yt, k5);
  for (int i = 0; i < n; ++i)
    yt[i] = y[i] + h * (Real(a61) * k1[i] + Real(a62) * k2[i] + Real(a63) * k3[i] + Real(a64) * k4[i] + Real(a65) * k5[i]);
  f(yt, k6);
  for (int i = 0; i < n; ++i)
    y1[i] = y[i] + h * (Real(b1) * k1[i] + Real(b3) * k3[i] + Real(b4) * k4[i] + Real(b5) * k5[i] + Real(b6) * k6[i]);
  f(y1, k7);
  Real err2 = 0;
  for (int i = 0; i < n; ++i) {
    const Real e = h * (Real(e1) * k1[i] + Real(e3) * k3[i] + Real(e4) * k4[i] + Real(e5) * k5[i] + Real(e6) * k6[i] + Real(e7) * k7[i]);
    const Real sc = atol + rtol * Kokkos::fmax(Kokkos::fabs(y[i]), Kokkos::fabs(y1[i]));
    err2 += (e / sc) * (e / sc);
  }
  return Kokkos::sqrt(err2 / Real(n));
}

// Geodesic step (8-component Hamiltonian system).
template <class Metric, class Real>
KOKKOS_INLINE_FUNCTION Real dopri5_step(const Metric& m, const Real* y, const Real* k1, std::type_identity_t<Real> h,
                                        Real* y1, Real* k7, std::type_identity_t<Real> rtol,
                                        std::type_identity_t<Real> atol) {
  auto f = [&](const Real* yy, Real* dy) { geodesic_rhs(m, yy, dy); };
  return dopri5_generic<kStateSize>(f, y, k1, h, y1, k7, rtol, atol);
}

// Cubic Hermite interpolation on [y0, y1] with derivatives f0, f1, s in [0, 1].
template <class Real>
KOKKOS_INLINE_FUNCTION void hermite(const Real* y0, const Real* f0, const Real* y1, const Real* f1,
                                    std::type_identity_t<Real> h, std::type_identity_t<Real> s, Real* out) {
  const Real s2 = s * s, s3 = s2 * s;
  const Real h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
  for (int i = 0; i < kStateSize; ++i) out[i] = h00 * y0[i] + h10 * h * f0[i] + h01 * y1[i] + h11 * h * f1[i];
}

enum Status : int {
  kRunning = 0,
  kHorizon = 1,     // crossed the (outer) event horizon
  kEscaped = 2,     // reached r_escape
  kTimeLimit = 3,   // reached t_max
  kStepLimit = 4,   // exhausted max_steps
  kFailed = 5,      // step size underflow or non-finite state
  kAffineLimit = 6  // reached lambda_max
};
inline const char* status_name(int s) {
  switch (s) {
    case kHorizon: return "horizon";
    case kEscaped: return "escaped";
    case kTimeLimit: return "time_limit";
    case kStepLimit: return "step_limit";
    case kFailed: return "failed";
    case kAffineLimit: return "affine_limit";
    default: return "running";
  }
}

struct IntegratorConfig {
  double rtol = 1e-10, atol = 1e-12;
  double h0 = 1e-2, hmin = 1e-13, hmax = 1.0;  // run_batch takes these in units of the metric's M
  double hfloor = 0.05;                         // the radius-based step cap never goes below this
  double t_max = 1000.0;
  double lambda_max = 1e300;
  double r_escape = 1e3;
  double horizon_factor = 1.0;  // stop when r < horizon_factor * r_+
  long max_steps = 50'000'000;
  double dt_sample = 1.0;  // output cadence in coordinate time
  int max_samples = 0;     // capacity of the sink
};

struct IntegrationResult {
  int status = kRunning;
  int samples = 0;
  long steps = 0;
  long rejected = 0;
  int equatorial_crossings = 0;
  double lambda = 0;
};

// Integrate one geodesic from y (overwritten with the final state).  sink(k, s)
// receives sample k at coordinate time t0 + k*dt_sample; the terminal state is
// appended as a last sample when it falls between grid points.
template <class Metric, class Sink>
KOKKOS_INLINE_FUNCTION IntegrationResult integrate_geodesic(const Metric& m, double* y,
                                                           const IntegratorConfig& c, const Sink& sink) {
  constexpr int n = kStateSize;
  IntegrationResult res;
  double k1[n], y1[n], k7[n], ys[n];
  geodesic_rhs(m, y, k1);
  const double t0 = y[0];
  const double rh = m.horizon_radius() * c.horizon_factor;
  int next = 0;
  if (c.max_samples > 0) {
    sink(0, y);
    next = 1;
  }
  double h = c.h0;
  double lam = 0;
  while (true) {
    if (res.steps >= c.max_steps) { res.status = kStepLimit; break; }
    if (lam >= c.lambda_max) { res.status = kAffineLimit; break; }
    const double err = dopri5_step(m, y, k1, h, y1, k7, c.rtol, c.atol);
    bool finite = Kokkos::isfinite(err);
    for (int i = 0; i < n; ++i) finite = finite && Kokkos::isfinite(y1[i]);
    if (!finite || err > 1.0) {
      ++res.rejected;
      h *= finite ? Kokkos::fmax(0.2, 0.9 * Kokkos::pow(err, -0.2)) : 0.25;
      if (Kokkos::fabs(h) < c.hmin) { res.status = kFailed; break; }
      continue;
    }
    ++res.steps;
    // Dense output on the uniform coordinate-time grid.
    while (next < c.max_samples) {
      const double tk = t0 + next * c.dt_sample;
      if (!(tk <= y1[0])) break;
      double s = (y1[0] > y[0]) ? (tk - y[0]) / (y1[0] - y[0]) : 1.0;
      for (int it = 0; it < 4; ++it) {  // Newton on t(s) = tk; t(s) is monotone
        const double s2 = s * s, s3 = s2 * s;
        const double tv = (2 * s3 - 3 * s2 + 1) * y[0] + (s3 - 2 * s2 + s) * h * k1[0] +
                          (-2 * s3 + 3 * s2) * y1[0] + (s3 - s2) * h * k7[0];
        const double dt = (6 * s2 - 6 * s) * y[0] + (3 * s2 - 4 * s + 1) * h * k1[0] +
                          (-6 * s2 + 6 * s) * y1[0] + (3 * s2 - 2 * s) * h * k7[0];
        if (dt != 0) s -= (tv - tk) / dt;
        s = Kokkos::fmin(1.0, Kokkos::fmax(0.0, s));
      }
      hermite(y, k1, y1, k7, h, s, ys);
      ys[0] = tk;
      sink(next, ys);
      ++next;
    }
    if (y[3] * y1[3] < 0) ++res.equatorial_crossings;
    lam += h;
    for (int i = 0; i < n; ++i) { y[i] = y1[i]; k1[i] = k7[i]; }

    const double r = m.radius(y);
    if (r < rh) res.status = kHorizon;
    else if (r > c.r_escape) res.status = kEscaped;
    else if (y[0] >= c.t_max) res.status = kTimeLimit;
    if (res.status != kRunning) break;

    // Step-size controller (I-controller, growth limited to 5x).
    const double fac = (err > 0) ? 0.9 * Kokkos::pow(err, -0.2) : 5.0;
    h *= Kokkos::fmin(5.0, Kokkos::fmax(0.2, fac));
    // Keep steps commensurate with the radius so caustics near the hole stay resolved,
    // and with the sampling cadence so the Hermite output stays accurate.
    const double hcap = Kokkos::fmin(c.hmax, Kokkos::fmax(c.hfloor, 0.1 * r));
    if (h > hcap) h = hcap;
  }
  // Append the terminal state if it is not already a grid sample.
  if (next < c.max_samples && res.status != kTimeLimit) {
    sink(next, y);
    ++next;
  }
  res.samples = next;
  res.lambda = lam;
  return res;
}

}  // namespace genrel
