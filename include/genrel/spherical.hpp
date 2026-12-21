// SPDX-License-Identifier: GPL-3.0-or-later
// Einstein equations with matter in spherical symmetry, solved numerically in time.
//
//   ds^2 = -alpha^2 dt^2 + X^2 dr^2 + r^2 dOmega^2     (polar slices, areal radius; G = c = 1)
//
// Gravity: the constraints for m(t,r) and alpha(t,r), integrated on every slice.
// Fluid:   shock-capturing finite volumes (HLLE, monotonised-central slopes, third-order SSP Runge-Kutta).
// Radiation (optional): grey two-moment transport (E_r, F_r) with Levermore's closure in the fluid frame;
//          emission, absorption and scattering are implicit and conserve total energy and momentum.
// The gravitational terms are not typed here: spherical_terms.hpp is generated from the field equations by
// genrel.symbolic.evolution.  Conserved variables per cell (averages over the r^2 dr volume):
//   D = X rho W,   E = rho h W^2 - P,   S = rho h W^2 v,   E_r,   F_r.
// In this gauge E_total has no source and m is its integral, so the total mass is conserved to round-off.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "genrel/spherical_terms.hpp"

namespace genrel::spherical {

// P = P_cold(rho) + (Gamma_th - 1) rho eps_th,  eps = eps_cold(rho) + eps_th.
// P_cold: polytrope K rho^Gamma1 up to rho_nuc, stiffening to Gamma2 above it.  K = 0 is an ideal gas.
struct Eos {
  double K = 0.0, Gamma1 = 4.0 / 3.0, Gamma2 = 2.5, rho_nuc = 1e300, Gamma_th = 5.0 / 3.0;
  bool dust = false;
  double p_cold(double rho) const {
    if (K == 0.0) return 0.0;
    return rho <= rho_nuc ? K * std::pow(rho, Gamma1) : K * std::pow(rho_nuc, Gamma1 - Gamma2) * std::pow(rho, Gamma2);
  }
  double eps_cold(double rho) const {
    if (K == 0.0) return 0.0;
    if (rho <= rho_nuc) return K * std::pow(rho, Gamma1 - 1) / (Gamma1 - 1);
    const double n1 = std::pow(rho_nuc, Gamma1 - 1);
    return K * n1 * (std::pow(rho / rho_nuc, Gamma2 - 1) / (Gamma2 - 1) + 1 / (Gamma1 - 1) - 1 / (Gamma2 - 1));
  }
  double pressure(double rho, double eth) const { return dust ? 0.0 : p_cold(rho) + (Gamma_th - 1) * rho * eth; }
  double eps(double rho, double eth) const { return dust ? 0.0 : eps_cold(rho) + eth; }
  double cs2(double rho, double eth) const {
    if (dust || !(rho > 0)) return 0.0;
    const double pc = p_cold(rho), pth = (Gamma_th - 1) * rho * eth;
    return ((rho <= rho_nuc ? Gamma1 : Gamma2) * pc + Gamma_th * pth) / (rho * (1 + eps(rho, eth)) + pc + pth);
  }
  double temperature(double eth) const { return (Gamma_th - 1) * eth; }  // k T in units of the baryon rest energy
};

struct Radiation {
  bool on = false;
  double a = 0.0;        // energy density in equilibrium: a T^4
  double kappa_abs = 0;  // absorption per length: kappa_abs rho T^power
  double kappa_sct = 0;  // elastic scattering, same form
  double power = 0.0;
};

struct Config {
  Eos eos;
  Radiation rad;
  double Lambda = 0.0;
  bool gravity = true;
  bool reflect_inner = true;   // regular centre (or a mirror); false: outflow
  double cfl = 0.4;
  double rho_atm = 1e-14;      // density of the numerical atmosphere
  double stop_compactness = 0.995;  // stop when max(2m/r) exceeds this: a horizon is forming
  double stop_lapse = 1e-6;         // or when the lapse falls below this
  long max_steps = 100000000;
};

struct Prim { double rho, eth, u, v, W, p; };   // u = W v
constexpr int NV = 5;                          // D, E, S, E_r, F_r
using Cons = std::array<double, NV>;

struct Snapshot {
  double t, tau_center;
  std::vector<double> rho, eth, v, p, m, alpha, X, Er, Fr;
};
struct History { std::vector<double> t, tau, rho_c, alpha_c, mass, baryon_mass, compactness, r_compact, lum; };

// Levermore's closure: pressure / energy as a function of flux / energy.
inline double eddington(double z) {
  z = std::min(1.0, std::fabs(z));
  return (3 + 4 * z * z) / (5 + 2 * std::sqrt(std::max(0.0, 4 - 3 * z * z)));
}
// Radial radiation pressure in the static frame; the closure holds in the frame of the fluid.
inline double rad_pressure(double E, double F, double v) {
  if (!(E > 0)) return 0.0;
  double P = eddington(F / E) * E;
  if (std::fabs(v) < 1e-12) return P;
  const double W2 = 1 / (1 - v * v);
  for (int it = 0; it < 30; ++it) {
    const double J = W2 * (E - 2 * v * F + v * v * P), H = W2 * ((1 + v * v) * F - v * (E + P));
    const double chi = J > 0 ? eddington(H / J) : 1.0;
    const double Pn = std::clamp(chi * J / W2 + 2 * v * F - v * v * E, 0.0, E);
    const bool done = std::fabs(Pn - P) <= 1e-12 * E;
    P = Pn;
    if (done) break;
  }
  return P;
}

class Solver {
 public:
  Config c;
  int n = 0;
  std::vector<double> rf, rc, dr, V, af;      // faces, centroids, widths, volumes / 4 pi, areas / 4 pi
  std::vector<Cons> U;
  std::vector<Prim> q;
  std::vector<double> mf, mc, Xf, Xc, phf, alc, Prr;  // mass, X, ln(alpha) at faces, alpha at centres
  double t = 0, tau = 0;
  long steps = 0;
  double added_mass = 0;  // by the density floor (sum over Runge-Kutta stages: an upper estimate)
  std::string status = "running";

  Solver(const Config& cfg, const std::vector<double>& faces, const std::vector<double>& rho, const std::vector<double>& eth,
         const std::vector<double>& v, const std::vector<double>& Er, const std::vector<double>& Fr)
      : c(cfg), n(int(rho.size())), rf(faces) {
    const size_t N = rho.size();
    if (N < 8 || faces.size() != N + 1 || eth.size() != N || v.size() != N || Er.size() != N || Fr.size() != N)
      throw std::invalid_argument("need at least 8 cells, one more face than cells, and arrays of equal length");
    if (!(faces[0] >= 0)) throw std::invalid_argument("radii must not be negative");
    rc.resize(n); dr.resize(n); V.resize(n); af.resize(n + 1); U.resize(n); q.resize(n);
    mf.assign(n + 1, 0); mc.assign(n, 0); Xf.assign(n + 1, 1); Xc.assign(n, 1); phf.assign(n + 1, 0); alc.assign(n, 1); Prr.assign(n, 0);
    for (int i = 0; i <= n; ++i) af[i] = rf[i] * rf[i];
    for (int i = 0; i < n; ++i) {
      const double a = rf[i], b = rf[i + 1];
      dr[i] = b - a;
      if (!(dr[i] > 0) || !std::isfinite(b)) throw std::invalid_argument("cell faces must increase");
      V[i] = dr[i] * (a * a + a * b + b * b) / 3;
      rc[i] = 0.25 * dr[i] * (a + b) * (a * a + b * b) / V[i];
      if (!(rho[i] >= 0) || !(eth[i] >= 0) || !(std::fabs(v[i]) < 1) || !(Er[i] >= 0) || !(std::fabs(Fr[i]) <= Er[i]) ||
          !std::isfinite(rho[i] + eth[i] + Er[i]))
        throw std::invalid_argument("initial data need rho >= 0, eps_th >= 0, |v| < 1, |F_r| <= E_r");
      q[i] = make_prim(std::max(rho[i], c.rho_atm), eth[i], v[i]);
      const double w = enthalpy_density(q[i]) * q[i].W * q[i].W;
      U[i] = {0, w - q[i].p, w * q[i].v, Er[i], Fr[i]};
    }
    if (!solve_mass()) throw std::invalid_argument("the initial star is inside its own horizon (2m/r >= 1)");
    for (int i = 0; i < n; ++i) U[i][0] = Xc[i] * q[i].rho * q[i].W;
    recover();
    solve_lapse();
  }

  double compactness(int* where = nullptr) const {
    double b = 0;
    for (int i = 1; i <= n; ++i) {
      const double z = 1 - 1 / (Xf[i] * Xf[i]);
      if (z > b) { b = z; if (where) *where = i; }
    }
    return b;
  }

  // One time step, not beyond t_stop.  Returns false when the run has ended.
  bool step(double t_stop) {
    if (status != "running") return false;
    double h = 1e300;
    for (int i = 0; i < n; ++i) h = std::min(h, dr[i] * Xc[i] / alc[i]);
    h = std::min(c.cfl * h, t_stop - t);
    const double a0 = alc[0];
    const std::vector<Cons> U0 = U;
    const auto keep = std::make_tuple(q, mf, mc, Xf, Xc, phf, alc);
    static constexpr double A[3] = {0, 0.75, 1.0 / 3}, B[3] = {1, 0.25, 2.0 / 3};
    bool ok = true;
    for (int s = 0; s < 3 && ok; ++s) {
      rhs();
      for (int i = 0; i < n; ++i)
        for (int k = 0; k < NV; ++k) U[i][k] = A[s] * U0[i][k] + B[s] * (U[i][k] + h * L[i][k]);
      ok = update();
      // Inside every stage: split off to the end of the step, the flux would grow unopposed for a while and
      // diffuse too fast by a factor of about 1 + kappa dt / 2.
      if (ok && c.rad.on) { exchange(B[s] * h); ok = update(); }
    }
    if (!ok) {  // the last slice that could be computed is kept
      U = U0;
      std::tie(q, mf, mc, Xf, Xc, phf, alc) = keep;
      status = compactness() > 0.9 ? "horizon" : "failed";
      return false;
    }
    t += h;
    tau += 0.5 * h * (a0 + alc[0]);
    ++steps;
    if (c.gravity && (compactness() > c.stop_compactness || alc[0] < c.stop_lapse)) status = "horizon";
    else if (steps >= c.max_steps) status = "step_limit";
    return status == "running";
  }

  Snapshot snapshot() const {
    Snapshot s{t, tau, {}, {}, {}, {}, mc, alc, Xc, {}, {}};
    for (int i = 0; i < n; ++i) {
      s.rho.push_back(q[i].rho); s.eth.push_back(q[i].eth); s.v.push_back(q[i].v); s.p.push_back(q[i].p);
      s.Er.push_back(U[i][3]); s.Fr.push_back(U[i][4]);
    }
    return s;
  }
  void record(History& h) const {
    double mb = 0;
    for (int i = 0; i < n; ++i) mb += 4 * M_PI * V[i] * U[i][0];
    int w = 0;
    const double z = compactness(&w);
    h.t.push_back(t); h.tau.push_back(tau); h.rho_c.push_back(q[0].rho); h.alpha_c.push_back(alc[0]); h.mass.push_back(mf[n]);
    h.baryon_mass.push_back(mb); h.compactness.push_back(z); h.r_compact.push_back(rf[w]);
    h.lum.push_back(4 * M_PI * rc[n - 1] * rc[n - 1] * alc[n - 1] / Xc[n - 1] * U[n - 1][4]);  // rate of mass loss, -dM/dt
  }

 private:
  std::vector<Cons> L;

  double enthalpy_density(const Prim& p) const { return p.rho * (1 + c.eos.eps(p.rho, p.eth)) + p.p; }
  Prim make_prim(double rho, double eth, double v) const {
    const double W = 1 / std::sqrt(1 - v * v);
    return {rho, eth, W * v, v, W, c.eos.pressure(rho, eth)};
  }

  // Conserved -> primitive.  d = rho W.  Unknown: the pressure (Newton steps guarded by bisection).
  Prim to_prim(double d, double E, double S, double guess) const {
    auto at = [&](double p, Prim& r) {
      const double v = std::clamp(S / (E + p), -1 + 1e-12, 1 - 1e-12), W = 1 / std::sqrt(1 - v * v), rho = d / W;
      const double eps = (E + p) * (1 - v * v) / rho - p / rho - 1;
      const double eth = std::max(0.0, eps - c.eos.eps_cold(rho));
      r = {rho, eth, W * v, v, W, c.eos.pressure(rho, eth)};
      return r.p - p;
    };
    Prim r;
    double lo = std::max(0.0, std::fabs(S) - E), hi = std::max({2 * guess, lo * 2, 1e-30});
    for (int k = 0; k < 200 && at(hi, r) > 0; ++k) { lo = hi; hi *= 4; }
    double p = std::clamp(guess, lo, hi);
    for (int k = 0; k < 100; ++k) {
      const double f = at(p, r);
      if (std::fabs(f) <= 1e-14 * (p + r.p)) break;
      (f > 0 ? lo : hi) = p;
      double np = p + f / (1 - r.v * r.v * c.eos.cs2(r.rho, r.eth));
      if (!(np > lo && np < hi)) np = 0.5 * (lo + hi);
      if (np == p) break;
      p = np;
    }
    return r;
  }

  bool solve_mass() {
    if (!c.gravity) return true;
    mf[0] = 0;
    for (int i = 0; i < n; ++i) {
      const Point pt{1, 1, 1, U[i][1] + U[i][3], 0, 0, 0, 0, 0, c.Lambda};
      const double e = dm_dr(pt), a3 = rf[i] * rf[i] * rf[i];
      mf[i + 1] = mf[i] + e * V[i];
      mc[i] = mf[i] + e * (rc[i] * rc[i] * rc[i] - a3) / 3;
      const double y = 1 - 2 * mc[i] / rc[i], z = 1 - 2 * mf[i + 1] / rf[i + 1];
      if (!(y > 0) || !(z > 0)) return false;
      Xc[i] = 1 / std::sqrt(y);
      Xf[i + 1] = 1 / std::sqrt(z);
    }
    return true;
  }
  void solve_lapse() {
    for (int i = 0; i < n; ++i) Prr[i] = c.rad.on ? rad_pressure(U[i][3], U[i][4], q[i].v) : 0.0;
    if (!c.gravity) return;
    phf[n] = -std::log(Xf[n]);  // vacuum outside
    for (int i = n - 1; i >= 0; --i) {
      const double g = dphi_dr(point(i));
      phf[i] = phf[i + 1] - g * dr[i];
      alc[i] = std::exp(phf[i] + g * (rc[i] - rf[i]));
    }
  }
  Point point(int i) const {
    return {rc[i], alc[i], Xc[i], U[i][1] + U[i][3], U[i][2] + U[i][4], U[i][2] * q[i].v + q[i].p + Prr[i], 0, 0, 0, c.Lambda};
  }
  void recover() {
    for (int i = 0; i < n; ++i) {
      // Vacuum cells are held at rest at the atmosphere's density.  The test uses the energy, not rho: matter that
      // falls towards a horizon has a huge W, so a small rho there can still carry real mass.
      if (!(U[i][1] > 10 * c.rho_atm)) {
        added_mass += 4 * M_PI * V[i] * (c.rho_atm - U[i][1]);
        q[i] = make_prim(c.rho_atm, 0, 0);
        U[i][0] = Xc[i] * c.rho_atm; U[i][1] = enthalpy_density(q[i]) - q[i].p; U[i][2] = 0;
        continue;
      }
      const double most = U[i][1] * (1 - 1e-8);  // |S| < E for real matter
      if (std::fabs(U[i][2]) > most) U[i][2] = std::copysign(most, U[i][2]);
      U[i][0] = std::max(U[i][0], 1e-6 * Xc[i] * U[i][1]);
      if (c.eos.dust) {  // three equations for two unknowns: E and S, which shape the metric, decide
        const double v = U[i][2] / U[i][1];
        q[i] = make_prim(U[i][1] * (1 - v * v), 0, v);
        U[i][0] = Xc[i] * q[i].rho * q[i].W;
      } else q[i] = to_prim(U[i][0] / Xc[i], U[i][1], U[i][2], q[i].p);
    }
  }
  bool update() {
    if (c.rad.on)
      for (auto& u : U) { u[3] = std::max(u[3], 0.0); u[4] = std::clamp(u[4], -u[3], u[3]); }
    for (const auto& u : U)
      for (double x : u) if (!std::isfinite(x)) return false;
    if (!solve_mass()) return false;
    recover();
    solve_lapse();
    return true;
  }
  double opacity(const Prim& p, double k) const {
    return k == 0 || p.rho <= 1.001 * c.rho_atm ? 0.0 : k * p.rho * std::pow(c.eos.temperature(p.eth), c.rad.power);
  }

  void rhs() {
    // Slopes of rho, eps_th, u (and E_r, F_r / E_r) about the centroids, with ghost cells by symmetry.
    constexpr int NQ = 5;
    std::vector<std::array<double, NQ>> w(n), sl(n);
    for (int i = 0; i < n; ++i) w[i] = {q[i].rho, q[i].eth, q[i].u, U[i][3], U[i][3] > 0 ? U[i][4] / U[i][3] : 0.0};
    for (int i = 0; i < n; ++i)
      for (int k = 0; k < NQ; ++k) {
        double wl, xl;
        if (i > 0) { wl = w[i - 1][k]; xl = rc[i - 1]; }
        else if (c.reflect_inner) { wl = (k == 2 || k == 4) ? -w[0][k] : w[0][k]; xl = 2 * rf[0] - rc[0]; }
        else { wl = w[0][k]; xl = rc[0] - dr[0]; }
        const double wr = i < n - 1 ? w[i + 1][k] : w[i][k], xr = i < n - 1 ? rc[i + 1] : rc[i] + dr[i];
        const double a = (w[i][k] - wl) / (rc[i] - xl), b = (wr - w[i][k]) / (xr - rc[i]);
        sl[i][k] = a * b <= 0 ? 0.0 : std::copysign(std::min({2 * std::fabs(a), 2 * std::fabs(b), std::fabs((wr - wl) / (xr - xl))}), a);
      }
    auto side = [&](int i, double x) {
      std::array<double, NQ> s;
      for (int k = 0; k < NQ; ++k) s[k] = w[i][k] + sl[i][k] * (x - rc[i]);
      return s;
    };
    std::vector<Cons> F(n + 1);
    for (int f = 0; f <= n; ++f) {
      std::array<double, NQ> a, b;
      b = f < n ? side(f, rf[f]) : w[n - 1];
      if (f > 0) a = side(f - 1, rf[f]);
      else if (c.reflect_inner) { a = b; a[2] = -a[2]; a[4] = -a[4]; }
      else a = w[0];
      if (f == n) { b[2] = std::max(b[2], 0.0); }
      flux(a, b, f, F[f]);
    }
    L.assign(n, Cons{});
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < NV; ++k) L[i][k] = -(af[i + 1] * F[i + 1][k] - af[i] * F[i][k]) / V[i];
      Point p = point(i), g = p;
      g.r = 2 * V[i] / (af[i + 1] - af[i]);  // makes the pressure terms cancel exactly for uniform pressure
      const double tang = c.gravity ? tangential(g) : 2 / g.r;
      p.e = U[i][1]; p.s = U[i][2]; p.p = U[i][2] * q[i].v + q[i].p;
      if (c.gravity) { L[i][1] += source_E(p); L[i][2] += source_S(p); }
      L[i][2] += tang * q[i].p;
      if (c.rad.on) {
        p.e = U[i][3]; p.s = U[i][4]; p.p = Prr[i];
        if (c.gravity) { L[i][3] += source_E(p); L[i][4] += source_S(p); }
        L[i][4] += tang * 0.5 * (U[i][3] - Prr[i]);
      }
    }
  }

  void flux(const std::array<double, 5>& a, const std::array<double, 5>& b, int f, Cons& F) const {
    const double A = c.gravity ? std::exp(phf[f]) / Xf[f] : 1.0, X = Xf[f];
    double UU[2][NV], FF[2][NV], lo = 0, hi = 0, vv[2];
    for (int s = 0; s < 2; ++s) {
      const auto& w = s ? b : a;
      const double rho = std::max(w[0], c.rho_atm), eth = std::max(w[1], 0.0), W = std::sqrt(1 + w[2] * w[2]), v = w[2] / W;
      const double p = c.eos.pressure(rho, eth), H = (rho * (1 + c.eos.eps(rho, eth)) + p) * W * W, cs = std::sqrt(c.eos.cs2(rho, eth));
      UU[s][0] = X * rho * W; UU[s][1] = H - p; UU[s][2] = H * v;
      FF[s][0] = UU[s][0] * v; FF[s][1] = H * v; FF[s][2] = H * v * v + p;
      lo = std::min(lo, (v - cs) / (1 - v * cs));
      hi = std::max(hi, (v + cs) / (1 + v * cs));
      vv[s] = v;
    }
    auto hlle = [&](int k, double l, double h, double damp) {
      return h - l > 1e-300 ? (h * FF[0][k] - l * FF[1][k] + damp * h * l * (UU[1][k] - UU[0][k])) / (h - l) : 0.5 * (FF[0][k] + FF[1][k]);
    };
    for (int k = 0; k < 3; ++k) F[k] = A * hlle(k, lo, hi, 1.0);
    F[3] = F[4] = 0;
    if (!c.rad.on) return;
    lo = hi = 0;
    for (int s = 0; s < 2; ++s) {
      const auto& w = s ? b : a;
      const double E = std::max(w[3], 0.0), z = std::clamp(w[4], -1.0, 1.0), P = rad_pressure(E, z * E, vv[s]);
      UU[s][3] = E; UU[s][4] = z * E; FF[s][3] = z * E; FF[s][4] = P;
      const double thin = E > 0 ? std::clamp(1.5 * P / E - 0.5, 0.0, 1.0) : 1.0, l = thin + (1 - thin) / std::sqrt(3.0);
      lo = std::min(lo, (vv[s] - l) / (1 - vv[s] * l));
      hi = std::max(hi, (vv[s] + l) / (1 + vv[s] * l));
    }
    // Where a cell is opaque the numerical diffusion must vanish, or it would swamp the physical one.
    const int i = std::min(f, n - 1), j = std::max(f - 1, 0);
    const double k = 0.5 * (opacity(q[i], c.rad.kappa_abs + c.rad.kappa_sct) + opacity(q[j], c.rad.kappa_abs + c.rad.kappa_sct));
    const double depth = k * X * 0.5 * (dr[i] + dr[j]), damp = depth > 1 ? 1 / depth : 1.0;
    F[3] = A * hlle(3, lo, hi, damp);
    F[4] = A * (damp * damp * hlle(4, lo, hi, 1.0) + (1 - damp * damp) * 0.5 * (FF[0][4] + FF[1][4]));
  }

  // Implicit exchange of energy and momentum between the fluid and the radiation over dt:
  //   dE_r/dt = alpha W (g0 + v g1),  dF_r/dt = alpha W (g1 + v g0),
  //   g0 = k_a (a T^4 - J),  g1 = -(k_a + k_s) H     (J, H: energy density and flux in the fluid frame).
  // For a trial temperature the radiation solves a 2x2 linear system; the fluid gets the opposite change.
  void exchange(double dt) {
    for (int i = 0; i < n; ++i) {
      const double ka0 = opacity(q[i], c.rad.kappa_abs), ks = opacity(q[i], c.rad.kappa_sct);
      const double lam = dt * alc[i];
      if (lam * (ka0 + ks) < 1e-14) continue;
      const Cons u0 = U[i];
      const double v = q[i].v, W = q[i].W, chi = u0[3] > 0 ? rad_pressure(u0[3], u0[4], v) / u0[3] : 1.0 / 3;
      Cons u = u0;
      Prim r = q[i];
      auto trial = [&](double T) {
        const double B = c.rad.a * T * T * T * T, W2 = W * W, kt = ka0 + ks;
        // J = jE E + jF F,  H = hE E + hF F
        const double jE = W2 * (1 + v * v * chi), jF = -2 * v * W2, hE = -v * W2 * (1 + chi), hF = W2 * (1 + v * v);
        const double y = lam * W;
        const double a11 = 1 + y * (ka0 * jE + v * kt * hE), a12 = y * (ka0 * jF + v * kt * hF);
        const double a21 = y * (kt * hE + v * ka0 * jE), a22 = 1 + y * (kt * hF + v * ka0 * jF);
        const double b1 = u0[3] + y * ka0 * B, b2 = u0[4] + y * v * ka0 * B, det = a11 * a22 - a12 * a21;
        u[3] = (b1 * a22 - a12 * b2) / det;
        u[4] = (a11 * b2 - a21 * b1) / det;
        u[1] = u0[1] + u0[3] - u[3];
        u[2] = u0[2] + u0[4] - u[4];
        r = to_prim(u0[0] / Xc[i], u[1], u[2], r.p);
        return c.eos.temperature(r.eth) - T;  // decreases with T
      };
      const double T0 = c.eos.temperature(q[i].eth);
      double lo = 0, hi = 0, T = T0, f = trial(T);
      if (std::fabs(f) > 1e-13 * T0) {
        double flo, fhi;
        if (f > 0) {
          lo = T; flo = f; hi = std::max(2 * (T + f), 1e-300);
          while ((fhi = trial(hi)) > 0) { lo = hi; flo = fhi; hi *= 2; }
        } else { hi = T; fhi = f; flo = trial(0.0); }
        for (int k = 0, last = 0; k < 80 && hi - lo > 1e-13 * hi; ++k) {  // Illinois
          T = (lo * fhi - hi * flo) / (fhi - flo);
          if (!(T > lo && T < hi)) T = 0.5 * (lo + hi);
          f = trial(T);
          if (std::fabs(f) <= 1e-13 * T) break;
          if (f > 0) { lo = T; flo = f; if (last == 1) fhi *= 0.5; last = 1; }
          else { hi = T; fhi = f; if (last == -1) flo *= 0.5; last = -1; }
        }
      }
      U[i] = u;
    }
  }
};

}  // namespace genrel::spherical
