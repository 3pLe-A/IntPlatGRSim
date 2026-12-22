// SPDX-License-Identifier: GPL-3.0-or-later
// Independent check of genrel.nr: the comoving scheme of May & White, Phys. Rev. 141, 1232 (1966), eqs. (9)-(18),
// with von Neumann-Richtmyer artificial viscosity, for their equation of state (i), P = 2/3 rho eps.
//     c++ -O2 -std=c++17 may_white_lagrangian.cpp -o mw && ./mw ZONES VISCOSITY MASS_FACTOR
// Units G = c = solar mass = 1.  Zones have equal volume (shells of equal rest mass).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
  const int N = std::atoi(argv[1]);
  const double k2 = std::atof(argv[2]), f = std::atof(argv[3]);
  const double L = 1.476625038e5, T = 4.925490947e-6, D = 6.17714e17, pi = M_PI, g = 5. / 3;
  const double rho0 = 1e13 / D, eps0 = 3.64e18 / (2.99792458e10 * 2.99792458e10), R0 = 34.88e5 / L * std::cbrt(f);
  std::vector<double> R(N + 1), u(N + 1, 0.), m(N + 1, 0.), G(N + 1, 1.), a(N), rho(N, rho0), e(N, eps0), Q(N, 0.), dmu(N);
  for (int j = 0; j <= N; ++j) R[j] = R0 * std::cbrt(double(j) / N);
  auto vol = [&](int i) { return 4 * pi / 3 * (R[i + 1] - R[i]) * (R[i + 1] * R[i + 1] + R[i + 1] * R[i] + R[i] * R[i]); };
  for (int i = 0; i < N; ++i) m[i + 1] = m[i] + rho0 * (1 + eps0) * vol(i);
  for (int j = 1; j <= N; ++j) G[j] = std::sqrt(1 - 2 * m[j] / R[j]);
  double rest = 0;
  for (int i = 0; i < N; ++i) rest += dmu[i] = rho0 * vol(i) * 2 / (G[i] + G[i + 1]);
  const double M0 = m[N];
  auto P = [&](int i) { return (g - 1) * rho[i] * e[i]; };
  auto lapse = [&] {  // a'/a = -(P + Q)' / (rho w), a = 1 on the surface
    double la = 0, pq = 0, rw = rho[N - 1] * (1 + e[N - 1]) + P(N - 1) + Q[N - 1];
    for (int i = N - 1; i >= 0; --i) {
      const double p = P(i) + Q[i], r = rho[i] * (1 + e[i]) + p;
      la -= (p - pq) / (0.5 * (r + rw));
      a[i] = std::exp(la), pq = p, rw = r;
    }
  };
  lapse();
  double t = 0, rmax = 0, tmax = 0, dtold = 0, smax = 0;
  const char* out = "unfinished";
  long n = 0;
  for (; n < 200000000 && t * T < 5e-3; ++n) {
    double dt = 1e30;
    for (int i = 0; i < N; ++i) {
      const double cs = std::sqrt(g * P(i) / (rho[i] * (1 + e[i]) + P(i)));
      dt = std::min(dt, 0.25 * (R[i + 1] - R[i]) / (a[i] * (0.5 * (G[i] + G[i + 1]) * cs + (1 + 4 * k2) * std::fabs(u[i + 1] - u[i]) + 1e-12)));
    }
    if (n) dt = std::min(dt, 1.05 * dtold);
    const double du = n ? 0.5 * (dt + dtold) : 0.5 * dt;
    dtold = dt;
    std::vector<double> un = u;
    for (int j = 1; j <= N; ++j) {
      const double pi_ = P(j - 1) + Q[j - 1], po = j < N ? P(j) + Q[j] : 0.;
      const double wi = 1 + e[j - 1] + pi_ / rho[j - 1], wo = j < N ? 1 + e[j] + po / rho[j] : wi;
      const double dm = j < N ? 0.5 * (dmu[j - 1] + dmu[j]) : 0.5 * dmu[j - 1];
      const double af = j < N ? 0.5 * (a[j - 1] + a[j]) : 1., pf = j < N ? 0.5 * (pi_ + po) : 0.;
      un[j] = u[j] - du * af * (4 * pi * R[j] * R[j] * G[j] * 2 / (wi + wo) * (po - pi_) / dm + m[j] / (R[j] * R[j]) + 4 * pi * R[j] * pf);
    }
    u = un;
    for (int j = 1; j <= N; ++j) R[j] += dt * (j < N ? 0.5 * (a[j - 1] + a[j]) : 1.) * u[j];
    t += dt;
    double c = 0;
    for (int i = 0; i < N; ++i) {  // Gamma, m, rho and eps of zone i together, from the centre outwards
      const double r0 = rho[i], e0 = e[i], v = vol(i);
      double Go = G[i + 1];
      for (int k = 0; k < 30; ++k) {
        const double Gm = 0.5 * (G[i] + Go);
        rho[i] = Gm * dmu[i] / v;
        const double d = u[i + 1] - u[i];
        Q[i] = rho[i] > r0 ? k2 * rho[i] * d * d / Gm : 0.;
        const double x = 1 / rho[i] - 1 / r0;  // de = -(P + Q) dx with P centred in time
        e[i] = (e0 - (0.5 * (g - 1) * r0 * e0 + Q[i]) * x) / (1 + 0.5 * (g - 1) * rho[i] * x);
        m[i + 1] = m[i] + (1 + e[i]) * Gm * dmu[i];
        const double s = 1 + u[i + 1] * u[i + 1] - 2 * m[i + 1] / R[i + 1], q = s > 0 ? std::sqrt(s) : 0.;
        const bool ok = std::fabs(q - Go) < 1e-14;
        Go = q;
        if (ok) break;
      }
      G[i + 1] = Go, c = std::max(c, 2 * m[i + 1] / R[i + 1]);
    }
    lapse(), smax = std::max(smax, c);
    if (rho[0] > rmax) rmax = rho[0], tmax = t;
    if (!(rho[0] > 0)) { out = "FAILED"; break; }
    if (c >= 1) { out = "collapse"; break; }
    if (rho[0] < 0.4 * rmax && rmax > 10 * rho0) { out = "bounce"; break; }
  }
  std::printf("N %4d  k2 %4.1f  factor %.3f  M %.4f (%.4f with 2e33 g)  rest %.4f  %s at %.3f ms  max rho %.2e at %.3f ms  max 2m/R %.3f  energy drift %.1e  steps %ld\n",
              N, k2, f, M0, M0 * 1.98841 / 2, rest, out, t * T * 1e3, rmax * D, tmax * T * 1e3, smax, m[N] / M0 - 1, n);
}
