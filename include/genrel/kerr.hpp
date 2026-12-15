// SPDX-License-Identifier: GPL-3.0-or-later
// Analytic Kerr results (Boyer–Lindquist), used for initial data and validation.
// Conventions: spin a along +z, prograde orbits have L_z > 0, mu2 = 1 for
// massive particles and 0 for photons.
#pragma once
#include <cmath>
#include <optional>

namespace genrel::kerr {

inline double horizon_plus(double M, double a) { return M + std::sqrt(M * M - a * a); }

// Bardeen–Press–Teukolsky (1972) innermost stable circular orbit.  "Prograde" means L_z > 0
// for either sign of a, as everywhere in genrel, so for a < 0 it counter-rotates with the hole.
inline double isco(double M, double a, bool prograde) {
  if (a < 0) {
    a = -a;
    prograde = !prograde;
  }
  const double chi = a / M;
  const double z1 = 1 + std::cbrt(1 - chi * chi) * (std::cbrt(1 + chi) + std::cbrt(1 - chi));
  const double z2 = std::sqrt(3 * chi * chi + z1 * z1);
  const double s = std::sqrt((3 - z1) * (3 + z1 + 2 * z2));
  return M * (3 + z2 + (prograde ? -s : s));
}

// Equatorial circular photon orbit, r = 2M [1 + cos(2/3 arccos(-+chi))].
inline double photon_orbit(double M, double a, bool prograde) {
  const double chi = a / M;
  return 2 * M * (1 + std::cos(2.0 / 3.0 * std::acos(prograde ? -chi : chi)));
}

// Impact parameter b = L/E of the equatorial circular photon orbit at r_ph.
inline double photon_orbit_impact(double M, double a, bool prograde) {
  const double r = photon_orbit(M, a, prograde);
  const double sd = std::sqrt(r * r - 2 * M * r + a * a) * (prograde ? 1.0 : -1.0);
  return (r * r + a * a + a * sd) / (a + sd);
}

// Energy and angular momentum per unit mass of an equatorial circular orbit.
inline void circular_EL(double M, double a, double r, bool prograde, double& E, double& L) {
  const double s = prograde ? 1.0 : -1.0;
  const double v = std::sqrt(M / r);
  const double den = std::sqrt(1 - 3 * v * v + 2 * s * (a / M) * v * v * v);
  E = (1 - 2 * v * v + s * (a / M) * v * v * v) / den;
  L = s * std::sqrt(M * r) * (1 - 2 * s * (a / M) * v * v * v + (a / M) * (a / M) * v * v * v * v) / den;
}

// Radial and polar potentials: (Sigma dr/dtau)^2 = R(r), (Sigma dtheta/dtau)^2 = Theta.
inline double R(double M, double a, double E, double L, double Q, double mu2, double r) {
  const double D = r * r - 2 * M * r + a * a;
  const double P = E * (r * r + a * a) - a * L;
  return P * P - D * (mu2 * r * r + (L - a * E) * (L - a * E) + Q);
}
inline double dR(double M, double a, double E, double L, double Q, double mu2, double r) {
  const double D = r * r - 2 * M * r + a * a, dD = 2 * r - 2 * M;
  const double P = E * (r * r + a * a) - a * L;
  return 4 * E * r * P - dD * (mu2 * r * r + (L - a * E) * (L - a * E) + Q) - D * 2 * mu2 * r;
}
inline double d2R(double M, double a, double E, double L, double Q, double mu2, double r) {
  const double h = 1e-5 * std::max(1.0, r);
  return (dR(M, a, E, L, Q, mu2, r + h) - dR(M, a, E, L, Q, mu2, r - h)) / (2 * h);
}
inline double Theta(double a, double E, double L, double Q, double mu2, double theta) {
  const double c = std::cos(theta), s = std::sin(theta);
  return Q - c * c * (a * a * (mu2 - E * E) + L * L / (s * s));
}

struct Constants {
  double E, L, Q;
};

// Bound timelike orbit with semi-latus rectum p, eccentricity e and inclination
// iota (cos iota = L / sqrt(L^2 + Q); iota > pi/2 is retrograde), solved by
// Newton iteration on R(r_p) = R(r_a) = 0 (or R = R' = 0 when e = 0).
inline std::optional<Constants> constants_from_pei(double M, double a, double p, double e, double iota,
                                                   const Constants* guess = nullptr) {
  const double ti = std::tan(iota), ci = std::cos(iota);
  const double pm = p / M;
  if (!guess && pm <= 3 + e * e) return std::nullopt;
  double E, L;
  if (guess) {
    E = guess->E;
    L = guess->L;
  } else {  // Schwarzschild values as the starting point
    E = std::sqrt(((pm - 2) * (pm - 2) - 4 * e * e) / (pm * (pm - 3 - e * e)));
    L = M * pm / std::sqrt(pm - 3 - e * e) * ci;
  }
  const double rp = p / (1 + e), ra = p / (1 - e);
  auto F = [&](double E_, double L_, double& f1, double& f2) {
    const double Q = L_ * L_ * ti * ti;
    f1 = R(M, a, E_, L_, Q, 1, rp);
    f2 = (e > 1e-9) ? R(M, a, E_, L_, Q, 1, ra) : dR(M, a, E_, L_, Q, 1, rp);
  };
  for (int it = 0; it < 100; ++it) {
    double f1, f2;
    F(E, L, f1, f2);
    const double hE = 1e-7 * std::max(1.0, std::abs(E)), hL = 1e-7 * std::max(1.0, std::abs(L));
    double a1, a2, b1, b2;
    F(E + hE, L, a1, a2);
    F(E, L + hL, b1, b2);
    const double J11 = (a1 - f1) / hE, J21 = (a2 - f2) / hE, J12 = (b1 - f1) / hL, J22 = (b2 - f2) / hL;
    const double det = J11 * J22 - J12 * J21;
    if (det == 0 || !std::isfinite(det)) return std::nullopt;
    const double dE = (f1 * J22 - f2 * J12) / det, dL = (J11 * f2 - J21 * f1) / det;
    const double lam = (it < 5) ? 0.5 : 1.0;  // damp the first iterations
    E -= lam * dE;
    L -= lam * dL;
    if (std::abs(dE) < 1e-15 && std::abs(dL) < 1e-13 * std::max(1.0, std::abs(L))) break;
  }
  // Polish with exact Newton steps; the finite-difference Jacobian limits the last digits.
  double f1, f2;
  F(E, L, f1, f2);
  if (!std::isfinite(E) || !std::isfinite(L) || E <= 0 || E >= 1) return std::nullopt;
  const double scale = std::pow(p, 4);
  if (std::abs(f1) > 1e-8 * scale || std::abs(f2) > 1e-8 * scale) return std::nullopt;
  return Constants{E, L, L * L * ti * ti};
}

// A bound orbit is stable when its periapsis is a simple root of R (R'(r_p) > 0).
inline bool pei_is_stable(double M, double a, double p, double e, double iota, Constants* out = nullptr,
                          const Constants* guess = nullptr) {
  auto c = constants_from_pei(M, a, p, e, iota, guess);
  if (!c) return false;
  if (out) *out = *c;
  const double rp = p / (1 + e);
  if (e < 1e-9) return d2R(M, a, c->E, c->L, c->Q, 1, rp) < 0;
  return dR(M, a, c->E, c->L, c->Q, 1, rp) > 0;
}

// Separatrix p_s(a, e, iota): smallest p with a stable bound orbit, by bisection
// with continuation of (E, L) from the stable side.
inline double separatrix(double M, double a, double e, double iota) {
  double hi = 20 * M, lo = 1 * M;
  Constants c{};
  if (!pei_is_stable(M, a, hi, e, iota, &c)) return NAN;
  // March down until the orbit becomes unstable, keeping the branch continuous.
  double p = hi;
  Constants last = c;
  while (p > lo) {
    const double pn = p - 0.05 * M;
    Constants cn{};
    if (!pei_is_stable(M, a, pn, e, iota, &cn, &last)) { lo = pn; hi = p; break; }
    last = cn;
    p = pn;
  }
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    Constants cm{};
    if (pei_is_stable(M, a, mid, e, iota, &cm, &last)) { hi = mid; last = cm; }
    else lo = mid;
  }
  return hi;
}

// Constants for (p, e, iota) reached by continuation from p = 20 M, which keeps
// Newton on the stable branch close to the separatrix.
inline std::optional<Constants> constants_continued(double M, double a, double p, double e, double iota) {
  Constants c{};
  double q = 20 * M;
  if (!pei_is_stable(M, a, q, e, iota, &c)) return std::nullopt;
  while (q - 0.05 * M > p) {
    q -= 0.05 * M;
    Constants n{};
    if (!pei_is_stable(M, a, q, e, iota, &n, &c)) return std::nullopt;
    c = n;
  }
  auto r = constants_from_pei(M, a, p, e, iota, &c);
  return r;
}

// ISCO located numerically as the radius where R''(r) changes sign along the
// circular-orbit family -- an independent check of the BPT formula.
inline double isco_numeric(double M, double a, bool prograde) {
  auto stable = [&](double r) {
    double E, L;
    circular_EL(M, a, r, prograde, E, L);
    return d2R(M, a, E, L, 0, 1, r) < 0;
  };
  double lo = photon_orbit(M, a, prograde) * 1.0001, hi = 12 * M;
  for (int it = 0; it < 80; ++it) {
    const double mid = 0.5 * (lo + hi);
    (stable(mid) ? hi : lo) = mid;
  }
  return 0.5 * (lo + hi);
}

}  // namespace genrel::kerr
