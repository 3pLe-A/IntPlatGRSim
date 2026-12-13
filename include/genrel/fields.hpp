// SPDX-License-Identifier: GPL-3.0-or-later
// Local fields of any genrel metric: Christoffel symbols, Riemann tensor,
// observer tetrads, frame dragging (ZAMO angular velocity), the electric and
// magnetic parts of the Weyl tensor (tidal tendex / frame-drag vortex fields),
// and gyroscope (spin) parallel transport along geodesics.  Host-side.
#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "genrel/dual.hpp"
#include "genrel/geodesic.hpp"

namespace genrel {

using Mat4 = std::array<std::array<double, 4>, 4>;
using Mat3 = std::array<std::array<double, 3>, 3>;
constexpr double kPiF = 3.14159265358979323846;

// Gamma^a_{bc} from exact first derivatives of g_{ab} (dual numbers).
template <class Metric>
void christoffel(const Metric& m, const double* x, double G[4][4][4]) {
  using D = Dual<double, 4>;
  D xd[4];
  for (int i = 0; i < 4; ++i) xd[i] = D::variable(x[i], i);
  D g[4][4];
  m.lower(xd, g);
  double gi[4][4];
  m.inverse(x, gi);
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b)
      for (int c = 0; c < 4; ++c) {
        double s = 0;
        for (int d = 0; d < 4; ++d) s += gi[a][d] * (g[d][c].d[b] + g[d][b].d[c] - g[b][c].d[d]);
        G[a][b][c] = 0.5 * s;
      }
}

// R^a_{bcd} = d_c G^a_{db} - d_d G^a_{cb} + G^a_{ce} G^e_{db} - G^a_{de} G^e_{cb}
// (derivatives of Gamma by 4th-order central differences).
template <class Metric>
void riemann(const Metric& m, const double* x, double R[4][4][4][4]) {
  double G[4][4][4], dG[4][4][4][4];  // dG[c][a][b][d] = d_c G^a_{bd}
  christoffel(m, x, G);
  const double r = std::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  const double h = 1e-3 * std::max(1.0, r);
  for (int c = 0; c < 4; ++c) {
    double Gs[4][4][4][4];
    const double off[4] = {-2, -1, 1, 2};
    for (int k = 0; k < 4; ++k) {
      double xs[4] = {x[0], x[1], x[2], x[3]};
      xs[c] += off[k] * h;
      christoffel(m, xs, Gs[k]);
    }
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b)
        for (int d = 0; d < 4; ++d)
          dG[c][a][b][d] = (Gs[0][a][b][d] - 8 * Gs[1][a][b][d] + 8 * Gs[2][a][b][d] - Gs[3][a][b][d]) / (12 * h);
  }
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b)
      for (int c = 0; c < 4; ++c)
        for (int d = 0; d < 4; ++d) {
          double s = dG[c][a][d][b] - dG[d][a][c][b];
          for (int e = 0; e < 4; ++e) s += G[a][c][e] * G[e][d][b] - G[a][d][e] * G[e][c][b];
          R[a][b][c][d] = s;
        }
}

// Orthonormal tetrad e[0] = u (given, static, or ZAMO), e[1..3] from Gram–Schmidt
// of the coordinate directions c1, c2, c3.
template <class Metric>
Mat4 tetrad(const Metric& m, const double* x, const double* u_in, const double c1[3], const double c2[3],
            const double c3[3]) {
  double g[4][4], gi[4][4];
  m.lower(x, g);
  m.inverse(x, gi);
  auto dot = [&](const double* a, const double* b) {
    double s = 0;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) s += g[i][j] * a[i] * b[j];
    return s;
  };
  Mat4 e{};
  double u[4];
  const bool given = u_in && (u_in[0] != 0 || u_in[1] != 0 || u_in[2] != 0 || u_in[3] != 0);
  if (given) for (int i = 0; i < 4; ++i) u[i] = u_in[i];
  else if (g[0][0] < 0) { u[0] = 1; u[1] = u[2] = u[3] = 0; }
  else for (int i = 0; i < 4; ++i) u[i] = -gi[i][0];
  const double nu = std::sqrt(-dot(u, u));
  for (int i = 0; i < 4; ++i) e[0][i] = u[i] / nu;
  const double* cand[3] = {c1, c2, c3};
  for (int k = 0; k < 3; ++k) {
    double v[4] = {0, cand[k][0], cand[k][1], cand[k][2]};
    for (int pass = 0; pass < 2; ++pass) {
      const double cu = dot(v, e[0].data());
      for (int i = 0; i < 4; ++i) v[i] += cu * e[0][i];
      for (int j = 1; j <= k; ++j) {
        const double cj = dot(v, e[j].data());
        for (int i = 0; i < 4; ++i) v[i] -= cj * e[j][i];
      }
    }
    const double nv = std::sqrt(dot(v, v));
    for (int i = 0; i < 4; ++i) e[k + 1][i] = v[i] / nv;
  }
  return e;
}

// Radial / polar / azimuthal tetrad of the static (or ZAMO) observer at x.
template <class Metric>
Mat4 spherical_tetrad(const Metric& m, const double* x, const double* u = nullptr) {
  const double R = std::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), rho = std::hypot(x[1], x[2]);
  const double er[3] = {x[1] / R, x[2] / R, x[3] / R};
  const double eph[3] = {-x[2] / rho, x[1] / rho, 0};
  const double eth[3] = {er[2] * er[0] * R / rho, er[2] * er[1] * R / rho, -rho / R};
  return tetrad(m, x, u, er, eth, eph);
}

// Frame-dragging angular velocity of zero-angular-momentum observers,
// omega = -g(d_t, d_phi) / g(d_phi, d_phi) with d_phi = -y d_x + x d_y.
template <class Metric>
double zamo_omega(const Metric& m, const double* x) {
  double g[4][4];
  m.lower(x, g);
  const double ph[4] = {0, -x[2], x[1], 0};
  double gtp = 0, gpp = 0;
  for (int i = 0; i < 4; ++i) {
    gtp += g[0][i] * ph[i];
    for (int j = 0; j < 4; ++j) gpp += g[i][j] * ph[i] * ph[j];
  }
  return -gtp / gpp;
}

// Electric and magnetic parts of the Riemann (= Weyl in vacuum) tensor in the
// frame e:  E_ij = R(e_0, e_i, e_0, e_j),  B_ij = 1/2 eps_ipq R(e_p, e_q, e_j, e_0)
// (Nichols et al. 2011 sign conventions: E_ij = R_{0i0j}, B_ij = 1/2 eps_ipq R_pq j0).
template <class Metric>
void weyl_EB(const Metric& m, const double* x, const Mat4& e, Mat3& E, Mat3& B) {
  double Rud[4][4][4][4], g[4][4];
  riemann(m, x, Rud);
  m.lower(x, g);
  // fully covariant frame components R(e_A, e_B, e_C, e_D)
  auto Rf = [&](int A, int Bi, int C, int Dd) {
    double s = 0;
    for (int a = 0; a < 4; ++a) {
      double ea = 0;  // (e_A)_a = g_{a f} e_A^f
      for (int f = 0; f < 4; ++f) ea += g[a][f] * e[A][f];
      if (ea == 0) continue;
      for (int b = 0; b < 4; ++b)
        for (int c = 0; c < 4; ++c)
          for (int d = 0; d < 4; ++d) s += ea * Rud[a][b][c][d] * e[Bi][b] * e[C][c] * e[Dd][d];
    }
    return s;
  };
  auto eps = [](int i, int j, int k) { return (i - j) * (j - k) * (k - i) / 2; };
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      E[i][j] = Rf(0, i + 1, 0, j + 1);
      double s = 0;
      for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 3; ++q)
          if (eps(i, p, q)) s += eps(i, p, q) * Rf(p + 1, q + 1, j + 1, 0);
      B[i][j] = 0.5 * s;
    }
}

// Symmetric 3x3 eigen-decomposition (Jacobi), eigenvalues ascending.
inline void eig3(Mat3 A, double w[3], double V[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) V[i][j] = (i == j);
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = std::abs(A[0][1]) + std::abs(A[0][2]) + std::abs(A[1][2]);
    if (off < 1e-300) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (std::abs(A[p][q]) < 1e-300) continue;
        const double th = 0.5 * std::atan2(2 * A[p][q], A[q][q] - A[p][p]);
        const double c = std::cos(th), s = std::sin(th);
        for (int k = 0; k < 3; ++k) {
          const double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          const double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  int idx[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j)
      if (A[idx[j]][idx[j]] < A[idx[i]][idx[i]]) std::swap(idx[i], idx[j]);
  double Vs[3][3];
  for (int k = 0; k < 3; ++k) {
    w[k] = A[idx[k]][idx[k]];
    for (int i = 0; i < 3; ++i) Vs[i][k] = V[i][idx[k]];
  }
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k) V[i][k] = Vs[i][k];
}

// Gyroscope: geodesic state (x, p) plus spin covector S_mu, parallel transported:
//   dS_mu/dtau = Gamma^a_{mu nu} S_a dx^nu/dtau.   State size 12.
template <class Metric>
void gyro_rhs(const Metric& m, const double* y, double* dy) {
  geodesic_rhs(m, y, dy);
  double G[4][4][4];
  christoffel(m, y, G);
  for (int mu = 0; mu < 4; ++mu) {
    double s = 0;
    for (int a = 0; a < 4; ++a)
      for (int nu = 0; nu < 4; ++nu) s += G[a][mu][nu] * y[8 + a] * dy[nu];
    dy[8 + mu] = s;
  }
}


// ---- special surfaces of any stationary (axisymmetric) metric ----------------------
// Killing inner products X = g(d_t,d_t), Y = g(d_t,d_phi), Z = g(d_phi,d_phi).
template <class Metric>
void killing_products(const Metric& m, const double* x, double& X, double& Y, double& Z) {
  double g[4][4];
  m.lower(x, g);
  const double ph[4] = {0, -x[2], x[1], 0};
  X = g[0][0];
  Y = 0;
  Z = 0;
  for (int i = 0; i < 4; ++i) {
    Y += g[0][i] * ph[i];
    for (int j = 0; j < 4; ++j) Z += g[i][j] * ph[i] * ph[j];
  }
}

// Normalised gradient norm of the radius function R = m.radius(x): N = g^{mu nu} dR dR.
// N = 0 on a Killing horizon of a stationary metric (surfaces R = const become null).
template <class Metric>
double radial_norm(const Metric& m, const double* x) {
  double gi[4][4], dR[4] = {0, 0, 0, 0};
  m.inverse(x, gi);
  const double h = 1e-6 * std::max(1.0, m.radius(x));
  for (int i = 1; i < 4; ++i) {
    double xp[4] = {x[0], x[1], x[2], x[3]}, xm[4] = {x[0], x[1], x[2], x[3]};
    xp[i] += h;
    xm[i] -= h;
    dR[i] = (m.radius(xp) - m.radius(xm)) / (2 * h);
  }
  double s = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) s += gi[i][j] * dR[i] * dR[j];
  return s;
}

// Black-hole-type root of f along the ray d*(sin th, 0, cos th): the largest d at
// which f changes from negative (inside) to positive (outside).  For the horizon
// (f = g^{RR}) this skips inner (Cauchy) and cosmological horizons; for the
// ergosurface (f = -g_tt) it picks the outer ergosurface.
template <class F>
double bh_root(F&& f, double th, double dmax, double dmin = 1e-3) {
  auto at = [&](double d) {
    const double x[4] = {0, d * std::sin(th), 0, d * std::cos(th)};
    return f(x);
  };
  const int N = 4000;
  double prev = at(dmax), dprev = dmax;
  for (int k = 1; k <= N; ++k) {
    const double d = dmax - (dmax - dmin) * k / N, v = at(d);
    if (std::isfinite(v) && std::isfinite(prev) && v < 0 && prev >= 0) {
      double lo = d, hi = dprev;
      for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        (at(mid) < 0 ? lo : hi) = mid;
      }
      return 0.5 * (lo + hi);
    }
    prev = v;
    dprev = d;
  }
  return 0.0;
}

struct SpecialSurfaces {
  std::vector<double> theta, horizon, ergo;  // Cartesian distance from the origin vs polar angle
  double photon_pro = 0, photon_retro = 0, isco_pro = 0, isco_retro = 0;  // radius() values, equatorial
};

// Equatorial circular geodesics: d_R(X + 2 Omega Y + Omega^2 Z) = 0 gives Omega(R);
// photon orbits where X + 2 Omega Y + Omega^2 Z = 0, ISCO where dE/dR = 0.
template <class Metric>
void circular_orbit(const Metric& m, double R, bool prograde, double& Om, double& E, double& norm) {
  auto KP = [&](double r, double& X, double& Y, double& Z) {
    // point on the equatorial x axis with m.radius == r (invert by bisection)
    double lo = 0, hi = 4 * r + 10;
    for (int it = 0; it < 100; ++it) {
      const double mid = 0.5 * (lo + hi), x[4] = {0, mid, 0, 0};
      (m.radius(x) < r ? lo : hi) = mid;
    }
    const double x[4] = {0, 0.5 * (lo + hi), 0, 0};
    killing_products(m, x, X, Y, Z);
  };
  const double h = 1e-5 * R;
  double X, Y, Z, Xp, Yp, Zp, Xm, Ym, Zm;
  KP(R, X, Y, Z);
  KP(R + h, Xp, Yp, Zp);
  KP(R - h, Xm, Ym, Zm);
  const double dX = (Xp - Xm) / (2 * h), dY = (Yp - Ym) / (2 * h), dZ = (Zp - Zm) / (2 * h);
  const double disc = dY * dY - dX * dZ;
  Om = (-dY + (prograde ? 1 : -1) * std::sqrt(std::max(0.0, disc))) / dZ;
  norm = X + 2 * Om * Y + Om * Om * Z;  // < 0 timelike
  E = norm < 0 ? -(X + Om * Y) / std::sqrt(-norm) : NAN;
}

template <class Metric>
SpecialSurfaces special_surfaces(const Metric& m, double dmax = 40, int ntheta = 181) {
  SpecialSurfaces s;
  for (int k = 0; k < ntheta; ++k) {
    const double th = 1e-4 + (kPiF - 2e-4) * k / (ntheta - 1);
    s.theta.push_back(th);
    s.horizon.push_back(bh_root([&](const double* x) { return radial_norm(m, x); }, th, dmax));
    s.ergo.push_back(bh_root([&](const double* x) { double g[4][4]; m.lower(x, g); return -g[0][0]; }, th, dmax));
  }
  const double rh = m.horizon_radius();
  for (bool pro : {true, false}) {
    // photon orbit: outermost zero of the circular-orbit norm
    double lo = std::max(rh, 1e-3) * 1.0001, hi = 30;
    auto nrm = [&](double R) { double Om, E, n; circular_orbit(m, R, pro, Om, E, n); return n; };
    if (nrm(hi) < 0 && nrm(lo) > 0) {
      for (int it = 0; it < 80; ++it) { const double mid = 0.5 * (lo + hi); (nrm(mid) > 0 ? lo : hi) = mid; }
      (pro ? s.photon_pro : s.photon_retro) = 0.5 * (lo + hi);
    }
    // ISCO: minimum of E(R) on the timelike branch
    const double rph = pro ? s.photon_pro : s.photon_retro;
    auto dE = [&](double R) {
      double Om, Ep, Em, n;
      circular_orbit(m, R * (1 + 1e-6), pro, Om, Ep, n);
      circular_orbit(m, R * (1 - 1e-6), pro, Om, Em, n);
      return Ep - Em;
    };
    double a = rph > 0 ? rph * 1.001 : rh * 1.01 + 0.01, b = 60;
    if (std::isfinite(dE(a)) && dE(a) < 0 && dE(b) > 0) {
      for (int it = 0; it < 80; ++it) { const double mid = 0.5 * (a + b); (dE(mid) < 0 ? a : b) = mid; }
      (pro ? s.isco_pro : s.isco_retro) = 0.5 * (a + b);
    }
  }
  return s;
}

}  // namespace genrel
