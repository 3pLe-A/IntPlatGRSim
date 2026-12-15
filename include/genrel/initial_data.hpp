// SPDX-License-Identifier: GPL-3.0-or-later
// Initial data in Kerr–Schild Cartesian coordinates and conserved quantities.
#pragma once
#include <array>
#include <cmath>
#include <optional>

#include "genrel/geodesic.hpp"
#include "genrel/kerr.hpp"

namespace genrel {

using State = std::array<double, kStateSize>;

// Cartesian position of the point (r, theta, psi) in the oblate-spheroidal
// chart x + i y = sqrt(r^2 + a^2) sin(theta) e^{i psi}, z = r cos(theta).
// psi differs from the Boyer–Lindquist phi only by a function of r, so t, theta
// and the azimuthal Killing vector d/dpsi = x d_y - y d_x are the BL ones.
inline void spheroidal_jacobian(double a, double r, double th, double psi, double X[3], double J[3][3]) {
  const double q = std::sqrt(r * r + a * a), st = std::sin(th), ct = std::cos(th);
  const double cp = std::cos(psi), sp = std::sin(psi);
  X[0] = q * st * cp;
  X[1] = q * st * sp;
  X[2] = r * ct;
  const double dq = r / q;
  // J[i][k] = d x^i / d (r, theta, psi)_k
  J[0][0] = dq * st * cp; J[0][1] = q * ct * cp; J[0][2] = -q * st * sp;
  J[1][0] = dq * st * sp; J[1][1] = q * ct * sp; J[1][2] = q * st * cp;
  J[2][0] = ct;           J[2][1] = -r * st;     J[2][2] = 0;
}

// Solve J^T p = b for p (3x3, Cramer's rule).
inline void solve_transpose(const double J[3][3], const double b[3], double p[3]) {
  double A[3][3];
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k) A[k][i] = J[i][k];
  const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                     A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                     A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  for (int c = 0; c < 3; ++c) {
    double B[3][3];
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k) B[i][k] = (k == c) ? b[i] : A[i][k];
    p[c] = (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0]) +
            B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0])) / det;
  }
}

// State from the constants of motion (E, L_z, Q) at (r, theta, psi) for Kerr or
// Schwarzschild in Kerr–Schild coordinates.  p_t = -E, p_psi = L_z,
// p_theta = sign_th sqrt(Theta); p_r follows from the mass-shell condition
// H = -mu2/2, choosing the root whose dr/dlambda has the sign of sign_r.
template <class Metric>
std::optional<State> state_from_constants(const Metric& m, double E, double L, double Q, double mu2, double r,
                                          double th, double psi, int sign_r, int sign_th, double t0 = 0) {
  const double a = m.a;
  double X[3], J[3][3];
  spheroidal_jacobian(a, r, th, psi, X, J);
  const double Th = kerr::Theta(a, E, L, Q, mu2, th);
  const double pth = sign_th * std::sqrt(std::max(0.0, Th));
  // p_cart = p_r * A + B with A = J^{-T} e_r and B = J^{-T} (0, p_theta, L).
  double A[3], B[3];
  const double er[3] = {1, 0, 0}, rest[3] = {0, pth, L};
  solve_transpose(J, er, A);
  solve_transpose(J, rest, B);
  const double x4[4] = {t0, X[0], X[1], X[2]};
  double gi[4][4];
  m.inverse(x4, gi);
  // 2H + mu2 = alpha p_r^2 + 2 beta p_r + gamma + mu2 = 0 with P = (-E, B) + p_r (0, A)
  const double P0[4] = {-E, B[0], B[1], B[2]}, P1[4] = {0, A[0], A[1], A[2]};
  double al = 0, be = 0, ga = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      al += gi[i][j] * P1[i] * P1[j];
      be += gi[i][j] * P1[i] * P0[j];
      ga += gi[i][j] * P0[i] * P0[j];
    }
  double disc = be * be - al * (ga + mu2);
  if (disc < -1e-10 * (be * be + std::abs(al * (ga + mu2)))) return std::nullopt;
  disc = std::max(0.0, disc);
  // dr/dlambda = dH/dp_r = alpha p_r + beta = +- sqrt(disc)
  const double pr = (sign_r * std::sqrt(disc) - be) / al;
  State y{};
  y[0] = t0;
  y[1] = X[0];
  y[2] = X[1];
  y[3] = X[2];
  for (int i = 0; i < 3; ++i) y[5 + i] = B[i] + pr * A[i];
  y[4] = -E;
  for (double v : y)
    if (!std::isfinite(v)) return std::nullopt;  // e.g. on the axis with L != 0
  return y;
}

// General initial data: position x^i and coordinate velocity v^i = dx^i/dt.
// Timelike (mu2 = 1): u = u^t (1, v) normalized to g(u,u) = -1.
// Null (mu2 = 0): v is a direction; u^t is fixed by g(u,u) = 0 and the
// momentum is scaled to E = -p_t = 1.
template <class Metric>
std::optional<State> state_from_velocity(const Metric& m, const double x[3], const double v[3], double mu2,
                                         double t0 = 0) {
  const double x4[4] = {t0, x[0], x[1], x[2]};
  double g[4][4];
  m.lower(x4, g);
  double u[4];
  if (mu2 > 0) {
    const double V[4] = {1, v[0], v[1], v[2]};
    double n = 0;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) n += g[i][j] * V[i] * V[j];
    if (n >= 0) return std::nullopt;  // superluminal
    const double ut = 1 / std::sqrt(-n);
    for (int i = 0; i < 4; ++i) u[i] = ut * V[i];
  } else {
    double A = g[0][0], B = 0, C = 0;
    for (int i = 1; i < 4; ++i) {
      B += g[0][i] * v[i - 1];
      for (int j = 1; j < 4; ++j) C += g[i][j] * v[i - 1] * v[j - 1];
    }
    // A k^2 + 2 B k + C = 0, future-directed root (A < 0 outside the ergoregion)
    const double disc = B * B - A * C;
    if (disc < 0) return std::nullopt;
    const double k = (-B - std::sqrt(disc)) / A;
    u[0] = k;
    for (int i = 1; i < 4; ++i) u[i] = v[i - 1];
  }
  State y{};
  y[0] = t0;
  for (int i = 0; i < 3; ++i) y[1 + i] = x[i];
  for (int mu = 0; mu < 4; ++mu) {
    double s = 0;
    for (int nu = 0; nu < 4; ++nu) s += g[mu][nu] * u[nu];
    y[4 + mu] = s;
  }
  if (mu2 == 0) {
    const double E = -y[4];
    for (int i = 4; i < 8; ++i) y[i] /= E;
  }
  return y;
}

struct Invariants {
  double H, E, Lz, Q;
};

// H = 1/2 g^{mu nu} p p, E = -p_t, L_z = x p_y - y p_x and the Carter constant
// Q = p_theta^2 + cos^2(theta) [a^2 (mu2 - E^2) + L_z^2 / sin^2(theta)].
template <class Metric>
Invariants invariants(const Metric& m, const double* y) {
  Invariants inv{};
  inv.H = hamiltonian(m, y);
  inv.E = -y[4];
  inv.Lz = y[1] * y[6] - y[2] * y[5];
  const double a = m.a;
  const double r = m.radius(y);
  const double ct = (r > 0) ? y[3] / r : 0.0;
  const double st2 = std::max(1e-300, 1 - ct * ct);
  const double st = std::sqrt(st2);
  const double cot = ct / st;
  const double pth = cot * (y[1] * y[5] + y[2] * y[6]) - r * st * y[7];
  const double mu2 = -2 * inv.H;
  inv.Q = pth * pth + ct * ct * (a * a * (mu2 - inv.E * inv.E) + inv.Lz * inv.Lz / st2);
  return inv;
}

}  // namespace genrel
