// SPDX-License-Identifier: GPL-3.0-or-later
// Homogeneous–isotropic cosmology: Friedmann background and the FLRW metric.
//
// Units: c = 1, lengths and times in Mpc (1 Mpc / c = 3.2616 Myr).
// Friedmann equation  H^2(a) = H0^2 [Or a^-4 + Om a^-3 + Ok a^-2 + Ode f_de(a)],
// with CPL dark energy w(a) = w0 + wa (1 - a):  f_de = a^{-3(1+w0+wa)} exp(-3 wa (1-a)).
// Spatial curvature k = -Ok H0^2.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

#include "genrel/dual.hpp"

namespace genrel::cosmo {

constexpr double kC_kms = 299792.458;
constexpr double kMpc_m = 3.0856775814913673e22;
constexpr double kGyr_s = 3.15576e16;  // Julian gigayear
constexpr double kMpcToGyr = kMpc_m / 299792458.0 / kGyr_s;
constexpr double kGlyPerMpc = 3.26156377716743;  // 1 Mpc in units of 10^6 ly -> /1000 for Gly

struct Params {
  double H0 = 67.66;      // km/s/Mpc (Planck 2018 TT,TE,EE+lowE+lensing+BAO)
  double Om = 0.3111;     // matter (baryons + CDM)
  double Or = 9.14e-5;    // radiation (photons + massless neutrinos)
  double Ok = 0.0;        // curvature
  double w0 = -1.0, wa = 0.0;
  // Used only by the perturbation (CLASS) layer; Planck 2018 values.
  double Obh2 = 0.02242;      // physical baryon density (part of Om)
  double ns = 0.9665;         // scalar tilt
  double As = 2.105e-9;       // scalar amplitude at k = 0.05/Mpc
  double tau_reio = 0.0561;   // optical depth to reionisation
  double Tcmb = 2.7255;       // K
  double Neff = 3.046;        // effective number of (massless) neutrinos
  // Photon + massless-neutrino density today for Tcmb and Neff, with the same
  // physical constants as CLASS, so that both codes share one background.
  static double radiation(double H0_, double Tcmb_, double Neff_) {
    constexpr double sigma_B = 5.670400e-8, G = 6.67428e-11, c = 2.99792458e8, Mpc = 3.085677581282e22;
    const double h0_si = H0_ * 1e3 / Mpc;
    const double og = 4 * sigma_B / c * std::pow(Tcmb_, 4) / (3 * c * c * h0_si * h0_si / (8 * 3.14159265358979323846 * G));
    return og * (1 + Neff_ * 7.0 / 8.0 * std::pow(4.0 / 11.0, 4.0 / 3.0));
  }
  void set_radiation_from_Tcmb() { Or = radiation(H0, Tcmb, Neff); }
  double Ode() const { return 1.0 - Om - Or - Ok; }
  double H0_inv_Mpc() const { return H0 / kC_kms; }
  double k() const { return -Ok * H0_inv_Mpc() * H0_inv_Mpc(); }
};

class Background {
 public:
  explicit Background(const Params& p = {}) : p_(p) {
    for (double v : {p.H0, p.Om, p.Or, p.Ok, p.w0, p.wa})
      if (!std::isfinite(v)) throw std::invalid_argument("Background: parameters must be finite");
    if (!(p.H0 > 0)) throw std::invalid_argument("Background needs H0 > 0");
    if (p.Om < 0 || p.Or < 0 || p.Om + p.Or <= 0)
      throw std::invalid_argument("Background needs Om >= 0, Or >= 0 and Om + Or > 0 (a big bang)");
    h0_ = p.H0_inv_Mpc();
    find_turnaround();
    const double du = (u1_ - u0_) / (nu_ - 1);
    t_.resize(nu_);
    eta_.resize(nu_);
    const double a0 = std::exp(u0_);
    t_[0] = t_early(a0);
    eta_[0] = eta_early(a0);
    for (int j = 1; j < nu_; ++j) {
      const double ua = u0_ + (j - 1) * du, ub = u0_ + j * du;
      t_[j] = t_[j - 1] + gl([&](double u) { return 1.0 / H(std::exp(u)); }, ua, ub);
      eta_[j] = eta_[j - 1] + gl([&](double u) { return 1.0 / (std::exp(u) * H(std::exp(u))); }, ua, ub);
      if (!std::isfinite(t_[j])) throw std::runtime_error("H(a)^2 <= 0: recollapsing model not supported");
    }
    eta_inf_ = eta_.back() + eta_tail();
  }

  const Params& params() const { return p_; }
  double E2(double a) const {
    const double O = p_.Ode();
    const double de = O == 0 ? 0 : O * std::exp(-3 * ((1 + p_.w0 + p_.wa) * std::log(a) + p_.wa * (1 - a)));
    return p_.Or / (a * a * a * a) + p_.Om / (a * a * a) + p_.Ok / (a * a) + de;
  }
  double E(double a) const { return std::sqrt(E2(a)); }
  double H(double a) const { return h0_ * E(a); }  // 1/Mpc
  // Acceleration a''/a = -H0^2/2 sum_i O_i (1 + 3 w_i) rho_i
  double addot_over_a(double a) const {
    const double w = p_.w0 + p_.wa * (1 - a);
    const double de = p_.Ode() * std::pow(a, -3 * (1 + p_.w0 + p_.wa)) * std::exp(-3 * p_.wa * (1 - a));
    return -0.5 * h0_ * h0_ * (2 * p_.Or / std::pow(a, 4) + p_.Om / std::pow(a, 3) + (1 + 3 * w) * de);
  }

  double t_of_a(double a) const { return interp(t_, a, [&](double u) { return 1.0 / H(std::exp(u)); }); }
  double eta_of_a(double a) const {
    return interp(eta_, a, [&](double u) { return 1.0 / (std::exp(u) * H(std::exp(u))); });
  }
  double a_of_t(double t) const {
    // Newton in u = ln a with dt/du = 1/H; start from a bisection bracket on the table.
    int lo = 0, hi = nu_ - 1;
    if (!(t > 0)) throw std::out_of_range("a_of_t: t must be positive");
    if (t <= t_[0]) {  // before the table: invert the radiation + matter solution
      double u = u0_ + (p_.Or > 0 ? 0.5 : 2.0 / 3.0) * std::log(t / t_[0]);
      for (int it = 0; it < 50; ++it) {
        const double du = (t_early(std::exp(u)) - t) * H(std::exp(u));
        u -= du;
        if (std::abs(du) < 1e-15) break;
      }
      return std::exp(u);
    }
    if (t >= t_.back()) throw std::out_of_range("a_of_t: t is beyond the table (a = " + std::to_string(a_max()) + ")");
    while (hi - lo > 1) {
      const int mid = (lo + hi) / 2;
      (t_[mid] <= t ? lo : hi) = mid;
    }
    double u = u0_ + (lo + 0.5) * (u1_ - u0_) / (nu_ - 1);
    for (int it = 0; it < 30; ++it) {
      const double f = t_of_a(std::exp(u)) - t;
      const double du = f * H(std::exp(u));
      u -= du;
      if (std::abs(du) < 1e-15) break;
    }
    return std::exp(u);
  }
  double age() const { return t_of_a(1.0); }  // Mpc
  double age_Gyr() const { return age() * kMpcToGyr; }
  double lookback(double z) const { return age() - t_of_a(1 / (1 + z)); }
  double comoving_distance(double z) const { return eta_of_a(1.0) - eta_of_a(1 / (1 + z)); }
  double transverse_comoving_distance(double z) const { return S_k(comoving_distance(z)); }
  double luminosity_distance(double z) const { return (1 + z) * transverse_comoving_distance(z); }
  double angular_diameter_distance(double z) const { return transverse_comoving_distance(z) / (1 + z); }
  double hubble_radius(double a) const { return 1.0 / H(a); }                      // proper, c/H
  double particle_horizon(double a) const { return a * eta_of_a(a); }               // proper
  double event_horizon(double a) const { return a * (eta_inf_ - eta_of_a(a)); }    // proper
  double eta_infinity() const { return eta_inf_; }
  // S_k(chi): comoving radial coordinate r of a point at comoving distance chi.
  double S_k(double chi) const {
    const double k = p_.k();
    if (std::abs(k) * chi * chi < 1e-12) return chi * (1 - k * chi * chi / 6);
    return k < 0 ? std::sinh(std::sqrt(-k) * chi) / std::sqrt(-k) : std::sin(std::sqrt(k) * chi) / std::sqrt(k);
  }
  double a_max() const { return std::exp(u1_); }  // largest tabulated scale factor
  double t_max() const { return t_.back(); }
  // Scale factor at which a recollapsing universe turns around (infinity if it expands for ever).
  // The table then stops at 0.99 of it; the contracting half is the time-reverse.
  double a_turnaround() const { return a_turn_; }

 private:
  void find_turnaround() {
    double prev = u0_;
    for (int j = 0; j < nu_; ++j) {
      const double u = u0_ + j * (u1_ - u0_) / (nu_ - 1);
      if (!(E2(std::exp(u)) > 0)) {
        double lo = prev, hi = u;
        for (int it = 0; it < 60; ++it) (E2(std::exp(0.5 * (lo + hi))) > 0 ? lo : hi) = 0.5 * (lo + hi);
        a_turn_ = std::exp(lo);
        if (a_turn_ <= 1.02) throw std::invalid_argument("Background: H(a)^2 <= 0 before or at a = 1, no big bang connects to today");
        u1_ = std::log(0.99 * a_turn_);
        return;
      }
      prev = u;
    }
  }
  // Conformal time from the end of the table to a = infinity.  Finite only if dark energy keeps
  // accelerating the expansion for ever: w(a) -> -infinity for wa > 0, constant w0 for wa = 0;
  // for wa < 0 the CPL density decays and matter or curvature takes over again.
  double eta_tail() const {
    if (std::isfinite(a_turn_) || p_.Ode() <= 0 || p_.wa < 0 || (p_.wa == 0 && p_.w0 >= -1.0 / 3.0)) return INFINITY;
    double s = 0, u = u1_, f = 0;
    for (int j = 0; j < 20000; ++j, u += 0.02) {  // to a = e^400 a_max at most
      f = gl([&](double v) { const double q = E2(std::exp(v)); return std::isfinite(q) ? std::exp(-v) / (h0_ * std::sqrt(q)) : 0.0; }, u, u + 0.02);
      s += f;
      if (f < 1e-17 * s || u > 100) break;
    }
    if (p_.wa == 0 && f > 0) s += f / 0.02 * 2 / -(1 + 3 * p_.w0);  // remaining power law e^{(1 + 3w) u / 2}
    return s;
  }
  // Radiation + matter asymptotics at a -> 0 (exact for Ok = Ode = 0).
  double t_early(double a) const {
    const double Om = p_.Om, Or = p_.Or;
    if (Or <= 0) return 2 * std::pow(a, 1.5) / (3 * h0_ * std::sqrt(Om));
    if (Om <= 0) return a * a / (2 * h0_ * std::sqrt(Or));
    // 2/(3 H0 Om^2) [ (Om a - 2 Or) sqrt(Or + Om a) + 2 Or^{3/2} ], series for tiny Om a / Or
    const double x = Om * a / Or;
    if (x < 1e-4) return a * a / (2 * h0_ * std::sqrt(Or)) * (1 - x / 3 + 3 * x * x / 16);
    return 2 / (3 * h0_ * Om * Om) * ((Om * a - 2 * Or) * std::sqrt(Or + Om * a) + 2 * std::pow(Or, 1.5));
  }
  double eta_early(double a) const {
    const double Om = p_.Om, Or = p_.Or;
    if (Or <= 0) return 2 * std::sqrt(a) / (h0_ * std::sqrt(Om));
    if (Om <= 0) return a / (h0_ * std::sqrt(Or));
    const double x = Om * a / Or;
    if (x < 1e-6) return a / (h0_ * std::sqrt(Or)) * (1 - x / 4);
    return 2 / (h0_ * Om) * (std::sqrt(Or + Om * a) - std::sqrt(Or));
  }
  // 8-point Gauss–Legendre on [x0, x1].
  template <class F>
  static double gl(F&& f, double x0, double x1) {
    static const double xg[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    static const double wg[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    const double c = 0.5 * (x0 + x1), h = 0.5 * (x1 - x0);
    double s = 0;
    for (int i = 0; i < 4; ++i) s += wg[i] * (f(c - h * xg[i]) + f(c + h * xg[i]));
    return s * h;
  }
  template <class F>
  double interp(const std::vector<double>& tab, double a, F&& f) const {
    if (!(a > 0)) throw std::out_of_range("scale factor must be positive (z > -1)");
    const double u = std::log(a);
    if (u > u1_ + 1e-12) throw std::out_of_range("scale factor is beyond the table (a_max = " + std::to_string(a_max()) + ")");
    if (u < u0_) return (&tab == &t_) ? t_early(a) : eta_early(a);
    const double du = (u1_ - u0_) / (nu_ - 1);
    int j = std::min(nu_ - 2, static_cast<int>((u - u0_) / du));
    const double uj = u0_ + j * du;
    return tab[j] + gl(f, uj, u);
  }

  Params p_;
  double h0_;
  double u0_ = std::log(1e-10), u1_ = std::log(1e3);
  int nu_ = 20001;
  std::vector<double> t_, eta_;
  double eta_inf_ = INFINITY, a_turn_ = INFINITY;
};

// FLRW metric in comoving Cartesian coordinates (t, x, y, z):
//   ds^2 = -dt^2 + a(t)^2 [ delta_ij + k x_i x_j / (1 - k r^2) ] dx^i dx^j,
// or, with stereographic = true, ds^2 = -dt^2 + a(t)^2 dx^2 / (1 + k r^2 / 4)^2.  In a closed universe the first
// chart ends at the equator (r = 1/sqrt(k), where momenta diverge); the second covers everything but the antipode.
// At comoving distance chi, sqrt(k) r is sin(sqrt(k) chi) in the first and 2 tan(sqrt(k) chi / 2) in the second.
// a(t) comes from a Background tabulated uniformly in ln t and interpolated by
// cubic Hermite polynomials using the exact a' = a H.  The interpolant is
// polynomial in t, so dual numbers carry d/dt (the only non-zero gradient of
// a) through to the geodesic equations.  The table lives in SharedSpace and is
// readable from host and device.
struct FLRW {
  static constexpr const char* name = "flrw";
  double M = 0.0, a = 0.0;  // unused (generic invariants interface)
  double k = 0.0;           // 1/Mpc^2
  bool stereographic = false;
  double lnt0 = 0, dlnt = 1;
  int n = 0;
  Kokkos::View<double**, Kokkos::SharedSpace> tab;  // (n, 3): t, a, adot

  static FLRW from_background(const Background& bg, double t_min, double t_max, int n = 16384) {
    if (!(t_min > 0 && t_max > t_min)) throw std::invalid_argument("flrw: need 0 < t_min < t_max");
    FLRW f;
    f.k = bg.params().k();
    f.n = n;
    t_max = std::max(t_max, std::min(1.02 * t_max, bg.t_max() * (1 - 1e-9)));  // margin for steps that overshoot t_max
    f.lnt0 = std::log(t_min);
    f.dlnt = (std::log(t_max) - f.lnt0) / (n - 1);
    f.tab = Kokkos::View<double**, Kokkos::SharedSpace>("flrw_table", n, 3);
    for (int j = 0; j < n; ++j) {
      const double t = std::exp(f.lnt0 + j * f.dlnt), av = bg.a_of_t(t);
      f.tab(j, 0) = t;
      f.tab(j, 1) = av;
      f.tab(j, 2) = av * bg.H(av);
    }
    Kokkos::fence();
    return f;
  }

  template <class S>
  KOKKOS_INLINE_FUNCTION S scale(const S& t) const {
    const double tv = value(t);
    // Outside the table a(t) is unknown: NaN makes the integrator stop with status "failed".
    if (!(tv >= tab(0, 0) * (1 - 1e-9) && tv <= tab(n - 1, 0) * (1 + 1e-9))) return t * NAN;
    int j = static_cast<int>(Kokkos::floor((Kokkos::log(tv) - lnt0) / dlnt));
    j = j < 0 ? 0 : (j > n - 2 ? n - 2 : j);
    const double t0 = tab(j, 0), h = tab(j + 1, 0) - t0;
    const S s = (t - t0) / h;
    const S s2 = s * s, s3 = s2 * s;
    return (2.0 * s3 - 3.0 * s2 + 1.0) * tab(j, 1) + (s3 - 2.0 * s2 + s) * (h * tab(j, 2)) +
           (3.0 * s2 - 2.0 * s3) * tab(j + 1, 1) + (s3 - s2) * (h * tab(j + 1, 2));
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void inverse(const S* x, S gi[4][4]) const {
    const S av = scale(x[0]);
    const S ia2 = 1.0 / (av * av);
    for (int m = 0; m < 4; ++m)
      for (int nn = 0; nn < 4; ++nn) gi[m][nn] = S(0.0);
    gi[0][0] = S(-1.0);
    if (stereographic) {
      const S w = 1.0 + 0.25 * k * (x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
      for (int i = 1; i < 4; ++i) gi[i][i] = w * w * ia2;
      return;
    }
    for (int i = 1; i < 4; ++i)
      for (int j = i; j < 4; ++j) {
        S v = -(k * x[i] * x[j]);
        if (i == j) v = v + 1.0;
        gi[i][j] = v * ia2;
        gi[j][i] = gi[i][j];
      }
  }
  template <class S>
  KOKKOS_INLINE_FUNCTION void lower(const S* x, S g[4][4]) const {
    const S av = scale(x[0]);
    const S a2 = av * av;
    const S r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    const S c = k / (1.0 - k * r2);
    for (int m = 0; m < 4; ++m)
      for (int nn = 0; nn < 4; ++nn) g[m][nn] = S(0.0);
    g[0][0] = S(-1.0);
    if (stereographic) {
      const S w = 1.0 + 0.25 * k * r2;
      for (int i = 1; i < 4; ++i) g[i][i] = a2 / (w * w);
      return;
    }
    for (int i = 1; i < 4; ++i)
      for (int j = i; j < 4; ++j) {
        S v = c * x[i] * x[j];
        if (i == j) v = v + 1.0;
        g[i][j] = v * a2;
        g[j][i] = g[i][j];
      }
  }
  KOKKOS_INLINE_FUNCTION double radius(const double* x) const {
    return Kokkos::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  }
  KOKKOS_INLINE_FUNCTION double horizon_radius() const { return 0.0; }
};

}  // namespace genrel::cosmo
