// SPDX-License-Identifier: GPL-3.0-or-later
// Validation tests; each is a ctest case: genrel_tests <name>.
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <functional>
#include <map>
#include <string>

#include "genrel/batch.hpp"
#include "genrel/cosmology.hpp"
#include "genrel/dispatch.hpp"
#include "genrel/fields.hpp"
#include "genrel/initial_data.hpp"
#include "genrel/io.hpp"
#include "genrel/kerr.hpp"
#include "genrel/metrics.hpp"
#include "genrel/raytrace.hpp"
#include "../src/scenarios.hpp"

using namespace genrel;
constexpr double kPi = 3.14159265358979323846;

static int g_fail = 0;
#define CHECK_CLOSE(val, ref, tol, what)                                                                  \
  do {                                                                                                    \
    const double v_ = (val), r_ = (ref), e_ = std::abs(v_ - r_);                                         \
    const bool ok_ = e_ <= (tol);                                                                         \
    std::printf("  [%s] %-44s value %.15g  ref %.15g  |diff| %.3e  (tol %.1e)\n", ok_ ? " ok " : "FAIL", \
                what, v_, r_, e_, (double)(tol));                                                         \
    if (!ok_) ++g_fail;                                                                                   \
  } while (0)
#define CHECK_TRUE(cond, what)                                    \
  do {                                                            \
    const bool ok_ = (cond);                                      \
    std::printf("  [%s] %s\n", ok_ ? " ok " : "FAIL", what);      \
    if (!ok_) ++g_fail;                                           \
  } while (0)

// Host-side integration with a per-step callback.
template <class Metric, class F>
void step_loop(const Metric& m, State& y, double t_end, double rtol, F&& on_step) {
  double k1[8], y1[8], k7[8];
  geodesic_rhs(m, y.data(), k1);
  double h = 0.01;
  while (y[0] < t_end) {
    const double err = dopri5_step(m, y.data(), k1, h, y1, k7, rtol, rtol * 1e-2);
    if (!(err <= 1.0)) { h *= std::max(0.2, 0.9 * std::pow(err, -0.2)); continue; }
    on_step(y.data(), k1, y1, k7, h);
    for (int i = 0; i < 8; ++i) { y[i] = y1[i]; k1[i] = k7[i]; }
    h *= std::min(5.0, std::max(0.2, err > 0 ? 0.9 * std::pow(err, -0.2) : 5.0));
    h = std::min(h, 1.0);
  }
}

// ---------------------------------------------------------------------------
void test_metric_identity() {
  // g_{mu a} g^{a nu} = delta and autodiff derivative vs central differences.
  const Kerr m{1.0, 0.9};
  const double pts[3][4] = {{0, 3.1, -1.2, 0.7}, {0, -0.4, 1.9, -1.1}, {0, 10, 20, -5}};
  double worst = 0, worst_d = 0;
  for (auto& x : pts) {
    double g[4][4], gi[4][4];
    m.lower(x, g);
    m.inverse(x, gi);
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b) {
        double s = 0;
        for (int c = 0; c < 4; ++c) s += g[a][c] * gi[c][b];
        worst = std::max(worst, std::abs(s - (a == b)));
      }
    using D = Dual<double, 4>;
    D xd[4];
    for (int i = 0; i < 4; ++i) xd[i] = D::variable(x[i], i);
    D gd[4][4];
    m.inverse(xd, gd);
    for (int al = 1; al < 4; ++al) {
      double xp[4], xm[4], gp[4][4], gm[4][4];
      for (int i = 0; i < 4; ++i) xp[i] = xm[i] = x[i];
      const double h = 1e-5;
      xp[al] += h;
      xm[al] -= h;
      m.inverse(xp, gp);
      m.inverse(xm, gm);
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) worst_d = std::max(worst_d, std::abs((gp[a][b] - gm[a][b]) / (2 * h) - gd[a][b].d[al]));
    }
  }
  CHECK_CLOSE(worst, 0.0, 1e-13, "max |g g^-1 - 1| (Kerr a=0.9)");
  CHECK_CLOSE(worst_d, 0.0, 1e-8, "autodiff vs finite differences");
}

void test_schwarzschild_isco() {
  CHECK_CLOSE(kerr::isco(1, 0, true), 6.0, 1e-12, "BPT formula, a = 0");
  CHECK_CLOSE(kerr::isco_numeric(1, 0, true), 6.0, 1e-6, "R''(r) = 0 along circular orbits");
  CHECK_CLOSE(kerr::separatrix(1, 0, 0.0, 0.0), 6.0, 1e-6, "separatrix p_s(e=0)");
  CHECK_CLOSE(kerr::separatrix(1, 0, 0.5, 0.0), 7.0, 1e-6, "separatrix p_s = 6 + 2e (e=0.5)");
  // Dynamics: a circular orbit at r = 6.5 M stays circular over 2000 M.
  const Schwarzschild m{1.0};
  double E, L;
  kerr::circular_EL(1, 0, 6.5, true, E, L);
  State y = *state_from_constants(m, E, L, 0, 1, 6.5, kPi / 2, 0, +1, +1);
  double dr = 0;
  step_loop(m, y, 2000, 1e-12, [&](const double*, const double*, const double* y1, const double*, double) {
    dr = std::max(dr, std::abs(m.radius(y1) - 6.5));
  });
  CHECK_CLOSE(dr, 0.0, 1e-6, "circular orbit r = 6.5 M, max |r - r0|");
}

void test_kerr_isco() {
  for (double a : {0.5, 0.9, 0.99})
    for (bool pro : {true, false}) {
      char what[96];
      std::snprintf(what, sizeof what, "ISCO a = %.2f %s (numeric vs BPT)", a, pro ? "prograde" : "retrograde");
      CHECK_CLOSE(kerr::isco_numeric(1, a, pro), kerr::isco(1, a, pro), 1e-6, what);
    }
  CHECK_CLOSE(kerr::isco(1, 1.0, true), 1.0, 1e-9, "extremal prograde ISCO = M");
  CHECK_CLOSE(kerr::isco(1, 1.0, false), 9.0, 1e-9, "extremal retrograde ISCO = 9M");
  CHECK_CLOSE(kerr::separatrix(1, 0.9, 0.0, 0.0), kerr::isco(1, 0.9, true), 1e-6, "separatrix(e=0) = ISCO, a=0.9");
}

template <class Metric>
double photon_orbit_drift(const Metric& m, double r, double b, double t_end) {
  State y = *state_from_constants(m, 1.0, b, 0, 0, r, kPi / 2, 0, +1, +1);
  double dr = 0;
  step_loop(m, y, t_end, 1e-13, [&](const double*, const double*, const double* y1, const double*, double) {
    dr = std::max(dr, std::abs(m.radius(y1) - r));
  });
  return dr;
}

void test_photon_sphere() {
  CHECK_CLOSE(kerr::photon_orbit(1, 0, true), 3.0, 1e-12, "Schwarzschild photon sphere formula");
  CHECK_CLOSE(photon_orbit_drift(Schwarzschild{1.0}, 3.0, std::sqrt(27.0), 50), 0.0, 1e-6,
              "null circular orbit at r = 3M stays for 50 M");
  CHECK_CLOSE(photon_orbit_drift(Schwarzschild{1.0}, 3.05, std::sqrt(27.0), 50) > 1e-3 ? 1.0 : 0.0, 1.0, 0,
              "control: r = 3.05M with b = sqrt(27) M leaves");
  const Kerr k{1.0, 0.9};
  for (bool pro : {true, false}) {
    const double r = kerr::photon_orbit(1, 0.9, pro), b = kerr::photon_orbit_impact(1, 0.9, pro);
    CHECK_CLOSE(photon_orbit_drift(k, r, b, 40), 0.0, 1e-6,
                pro ? "Kerr a=0.9 prograde photon orbit stays 40 M" : "Kerr a=0.9 retrograde photon orbit stays 40 M");
  }
}

void test_perihelion() {
  const Schwarzschild m{1.0};
  const double p = 20, e = 0.3;
  auto c = kerr::constants_from_pei(1, 0, p, e, 0);
  State y = *state_from_constants(m, c->E, c->L, 0, 1, p / (1 - e), kPi / 2, 0, -1, +1);
  // Periapsis: d(r^2)/dlambda = 2 x.xdot changes sign from - to +.
  auto g = [&](const double* s) {
    double d[8];
    geodesic_rhs(m, s, d);
    return s[1] * d[1] + s[2] * d[2] + s[3] * d[3];
  };
  double phi = std::atan2(y[2], y[1]);  // unwrapped azimuth
  std::vector<double> peri;
  step_loop(m, y, 3000, 1e-13, [&](const double* y0, const double* k1, const double* y1, const double*, double h) {
    const double ph1 = std::atan2(y1[2], y1[1]);
    double dph = ph1 - std::atan2(y0[2], y0[1]);
    dph -= 2 * kPi * std::round(dph / (2 * kPi));
    if (g(y0) < 0 && g(y1) >= 0 && peri.size() < 2) {
      double lo = 0, hi = h, ym[8], km[8];
      for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        dopri5_step(m, y0, k1, mid, ym, km, 1, 1);
        (g(ym) < 0 ? lo : hi) = mid;
      }
      dopri5_step(m, y0, k1, 0.5 * (lo + hi), ym, km, 1, 1);
      double dpe = std::atan2(ym[2], ym[1]) - std::atan2(y0[2], y0[1]);
      dpe -= 2 * kPi * std::round(dpe / (2 * kPi));
      peri.push_back(phi + dpe);
    }
    phi += dph;
  });
  CHECK_TRUE(peri.size() == 2, "two periapsis passages found");
  if (peri.size() < 2) return;
  const double q = p - 6 + 2 * e;
  const double exact = 4 * std::sqrt(p / q) * std::comp_ellint_1(std::sqrt(4 * e / q));
  CHECK_CLOSE(peri[1] - peri[0], exact, 1e-8 * exact, "azimuth per radial period, p=20 e=0.3");
  std::printf("  periapsis advance per orbit: %.10f rad (exact %.10f rad)\n", peri[1] - peri[0] - 2 * kPi,
              exact - 2 * kPi);
}

void test_conservation() {
  const Kerr m{1.0, 0.9};
  auto c = kerr::constants_from_pei(1, 0.9, 8.0, 0.4, 45 * kPi / 180);
  CHECK_TRUE(c.has_value(), "inclined eccentric orbit p=8 e=0.4 i=45deg exists");
  if (!c) return;
  BatchInput in;
  in.add(*state_from_constants(m, c->E, c->L, c->Q, 1, 8.0, kPi / 2, 0, +1, +1), "inclined", 1);
  IntegratorConfig cfg;
  cfg.t_max = 1e4;
  cfg.dt_sample = 1.0;
  cfg.max_samples = 10002;
  cfg.rtol = 1e-12;
  cfg.atol = 1e-14;
  auto tr = run_batch<Kokkos::DefaultExecutionSpace>(m, in, cfg);
  const auto& s = tr[0].samples;
  const Invariants I0 = invariants(m, s.front().data());
  CHECK_CLOSE(I0.E, c->E, 1e-12, "initial E matches constants");
  CHECK_CLOSE(I0.Lz, c->L, 1e-11, "initial L_z matches constants");
  CHECK_CLOSE(I0.Q, c->Q, 1e-9, "initial Carter Q matches constants");
  CHECK_CLOSE(I0.H, -0.5, 1e-12, "initial mass shell H = -1/2");
  double dH = 0, dE = 0, dL = 0, dQ = 0;
  for (auto& y : s) {
    const Invariants I = invariants(m, y.data());
    dH = std::max(dH, std::abs(I.H - I0.H));
    dE = std::max(dE, std::abs(I.E - I0.E));
    dL = std::max(dL, std::abs(I.Lz - I0.Lz) / std::abs(I0.Lz));
    dQ = std::max(dQ, std::abs(I.Q - I0.Q) / I0.Q);
  }
  std::printf("  integrated to t = %.0f M (%zu samples, %ld steps)\n", s.back()[0], s.size(), tr[0].steps);
  CHECK_TRUE(s.back()[0] >= 1e4 - 1e-6, "reached t = 10^4 M");
  CHECK_CLOSE(dH, 0, 1e-9, "max |dH| over 10^4 M");
  CHECK_CLOSE(dE, 0, 1e-13, "max |dE| over 10^4 M");
  CHECK_CLOSE(dL, 0, 1e-8, "max |dL_z|/L_z over 10^4 M");
  CHECK_CLOSE(dQ, 0, 1e-8, "max |dQ|/Q over 10^4 M");
}

void test_cpu_gpu() {
  Scenario s = make_scenario("scattering");
  s.cfg.t_max = 150;
  const Kerr m{s.metric.M, s.metric.a};
  double tg = 0, tc = 0;
  auto gpu = run_batch<Kokkos::DefaultExecutionSpace>(m, s.input, s.cfg, &tg);
  auto cpu = run_batch<Kokkos::DefaultHostExecutionSpace>(m, s.input, s.cfg, &tc);
  std::printf("  %s %.3f s, %s %.3f s\n", Kokkos::DefaultExecutionSpace::name(), tg,
              Kokkos::DefaultHostExecutionSpace::name(), tc);
  bool same_status = gpu.size() == cpu.size();
  double worst = 0;
  for (size_t i = 0; i < gpu.size() && same_status; ++i) {
    same_status = same_status && gpu[i].status == cpu[i].status;
    const size_t n = std::min(gpu[i].samples.size(), cpu[i].samples.size());
    for (size_t k = 0; k < n; ++k)
      for (int c = 0; c < 8; ++c)
        worst = std::max(worst, std::abs(gpu[i].samples[k][c] - cpu[i].samples[k][c]) /
                                    std::max(1.0, std::abs(cpu[i].samples[k][c])));
  }
  CHECK_TRUE(same_status, "same termination status for every trajectory");
  CHECK_CLOSE(worst, 0.0, 1e-7, "max relative state difference GPU vs CPU");
}

void test_hdf5_roundtrip() {
  Scenario s = make_scenario("photons");
  s.cfg.t_max = 20;
  const Kerr m{s.metric.M, s.metric.a};
  TrajectoryFile f{s.name, s.title, s.metric, run_batch<Kokkos::DefaultExecutionSpace>(m, s.input, s.cfg)};
  write_trajectories("roundtrip.h5", f);
  TrajectoryFile g = read_trajectories("roundtrip.h5");
  bool ok = g.trajectories.size() == f.trajectories.size() && g.metric.a == f.metric.a && g.title == f.title;
  for (size_t i = 0; ok && i < g.trajectories.size(); ++i) {
    ok = ok && g.trajectories[i].label == f.trajectories[i].label &&
         g.trajectories[i].samples == f.trajectories[i].samples && g.trajectories[i].status == f.trajectories[i].status;
  }
  CHECK_TRUE(ok, "HDF5 write/read round trip is exact");
}

// ---------------------------------------------------------------------------
// Cosmology
void test_cosmo_analytic() {
  using namespace genrel::cosmo;
  {  // Einstein–de Sitter: a = (t/t0)^{2/3}, t0 = 2/(3 H0), chi = 2/H0 (1 - 1/sqrt(1+z))
    Params p;
    p.Om = 1;
    p.Or = 0;
    const Background bg(p);
    const double h = p.H0_inv_Mpc(), t0 = 2 / (3 * h);
    CHECK_CLOSE(bg.age() / t0, 1.0, 1e-10, "EdS age = 2/(3 H0)");
    CHECK_CLOSE(bg.a_of_t(0.3 * t0), std::pow(0.3, 2.0 / 3.0), 1e-10, "EdS a(t) = (t/t0)^(2/3)");
    CHECK_CLOSE(bg.comoving_distance(2.0) * h, 2 * (1 - 1 / std::sqrt(3.0)), 1e-10, "EdS comoving distance z=2");
  }
  {  // radiation: a = sqrt(2 H0 t), chi = (1 - a)/H0
    Params p;
    p.Om = 0;
    p.Or = 1;
    const Background bg(p);
    const double h = p.H0_inv_Mpc();
    CHECK_CLOSE(bg.age() * h, 0.5, 1e-10, "radiation age = 1/(2 H0)");
    CHECK_CLOSE(bg.a_of_t(0.1 / h), std::sqrt(0.2), 1e-10, "radiation a(t) = sqrt(2 H0 t)");
    CHECK_CLOSE(bg.comoving_distance(3.0) * h, 0.75, 1e-10, "radiation comoving distance z=3");
  }
  {  // flat matter + Lambda: a(t) = (Om/OL)^{1/3} sinh^{2/3}(3/2 sqrt(OL) H0 t)
    Params p;
    p.Om = 0.3;
    p.Or = 0;
    const Background bg(p);
    const double h = p.H0_inv_Mpc(), OL = 0.7;
    const double t0 = 2 / (3 * h * std::sqrt(OL)) * std::asinh(std::sqrt(OL / 0.3));
    CHECK_CLOSE(bg.age() / t0, 1.0, 1e-10, "flat LCDM (no radiation) age, closed form");
    const double t = 0.4 * t0;
    CHECK_CLOSE(bg.a_of_t(t), std::cbrt(0.3 / OL) * std::pow(std::sinh(1.5 * std::sqrt(OL) * h * t), 2.0 / 3.0), 1e-10,
                "flat LCDM a(t), closed form");
    CHECK_TRUE(std::isfinite(bg.event_horizon(1.0)) && bg.event_horizon(1.0) > bg.hubble_radius(1.0), "event horizon finite and beyond the Hubble radius");
  }
  {  // Planck-like default: sanity of derived numbers
    const Background bg;
    std::printf("  Planck18-like: age = %.4f Gyr, D_L(z=1) = %.2f Mpc, D_A(z=1) = %.2f Mpc, R_H = %.1f Mpc, R_E = %.1f Mpc\n",
                bg.age_Gyr(), bg.luminosity_distance(1), bg.angular_diameter_distance(1), bg.hubble_radius(1),
                bg.event_horizon(1));
    CHECK_TRUE(std::abs(bg.age_Gyr() - 13.79) < 0.03, "Planck-like age within 0.03 Gyr of 13.79 Gyr");
    CHECK_CLOSE(bg.luminosity_distance(1.5), 2.5 * 2.5 * bg.angular_diameter_distance(1.5), 1e-9 * bg.luminosity_distance(1.5),
                "distance duality D_L = (1+z)^2 D_A");
  }
}

// A photon emitted at redshift z from comoving distance S_k(chi(z)) toward the
// origin must arrive at the origin exactly at t0 with energy ratio 1 + z.
void flrw_photon_check(double Ok, const char* what) {
  using namespace genrel::cosmo;
  MetricSpec ms;
  ms.name = "flrw";
  ms.cosmo.Ok = Ok;
  const Background bg(ms.cosmo);
  const double z = 3.0, t0 = bg.age(), te = bg.t_of_a(1 / (1 + z));
  ms.t_min = 0.5 * te;
  ms.t_max = 1.2 * t0;
  const FLRW m = make_flrw(ms);
  const double r = bg.transverse_comoving_distance(z);
  BatchInput in;
  const double x[3] = {r / std::sqrt(2.0), 0.0, r / std::sqrt(2.0)}, v[3] = {-x[0], 0.0, -x[2]};
  in.add(*state_from_velocity(m, x, v, 0, te), "ray", 0);
  IntegratorConfig cfg;
  cfg.dt_sample = (t0 - te) / 1000;
  cfg.max_samples = 1002;
  cfg.t_max = t0 + 1.5 * cfg.dt_sample;
  cfg.hmax = 20;
  cfg.r_escape = 1e7;
  cfg.rtol = 1e-12;
  cfg.atol = 1e-12;
  const auto tr = run_batch<Kokkos::DefaultExecutionSpace>(m, in, cfg);
  const auto& s = tr[0].samples;
  CHECK_TRUE(s.size() > 1000, "photon sampled up to t0");
  if (s.size() <= 1000) return;
  const State& now = s[1000];
  const double dist = std::sqrt(now[1] * now[1] + now[2] * now[2] + now[3] * now[3]);
  char buf[160];
  std::snprintf(buf, sizeof buf, "%s: arrives at the origin at t0 (|x|/r)", what);
  CHECK_CLOSE(dist / r, 0.0, 1e-7, buf);
  std::snprintf(buf, sizeof buf, "%s: E_emit/E_obs = 1+z = 1/a_e", what);
  CHECK_CLOSE(s[0][4] / now[4], 1 + z, 1e-9, buf);
}
void test_flrw_redshift() {
  flrw_photon_check(0.0, "flat LCDM");
  flrw_photon_check(0.1, "open (Ok = +0.1)");
  flrw_photon_check(-0.05, "closed (Ok = -0.05)");
}

void test_kasner() {
  const Kasner m;
  double s1 = 0, s2 = 0;
  for (double p : m.p) { s1 += p; s2 += p * p; }
  CHECK_CLOSE(s1, 1.0, 1e-15, "Kasner sum p1 + p2 + p3 = 1");
  CHECK_CLOSE(s2, 1.0, 1e-15, "Kasner sum p1^2 + p2^2 + p3^2 = 1");
  // A photon along x: p_x is conserved and the energy seen by comoving observers
  // scales as E = |p_x| / t^{p1}.
  const double x[3] = {0, 0, 0}, v[3] = {1, 0, 0};
  State y = *state_from_velocity(m, x, v, 0, 0.1);
  const double px0 = y[5];
  double worst = 0, worst_px = 0;
  step_loop(m, y, 10.0, 1e-12, [&](const double*, const double*, const double* y1, const double*, double) {
    worst = std::max(worst, std::abs(-y1[4] - std::abs(px0) * std::pow(y1[0], -m.p[0])) / -y1[4]);
    worst_px = std::max(worst_px, std::abs(y1[5] - px0));
  });
  CHECK_CLOSE(worst_px, 0.0, 1e-12, "Kasner photon: p_x conserved");
  CHECK_CLOSE(worst, 0.0, 1e-9, "Kasner photon: E = |p_x| t^{-p1}");
}

void test_sds() {
  const SchwarzschildDeSitter m{1.0, 0.0, 3e-3};
  // Horizons are roots of 1 - 2M/r - Lambda r^2/3.
  auto F = [&](double r) { return 1 - 2 / r - 1e-3 * r * r; };
  CHECK_CLOSE(F(m.horizon_radius()), 0.0, 1e-14, "black-hole horizon is a root");
  CHECK_CLOSE(F(m.cosmological_horizon()), 0.0, 1e-14, "cosmological horizon is a root");
  // The photon sphere stays at r = 3M for any Lambda.
  const double x[3] = {3.0, 0, 0}, v[3] = {0, 1, 0};
  State y = *state_from_velocity(m, x, v, 0);
  double dr = 0;
  step_loop(m, y, 30, 1e-13, [&](const double*, const double*, const double* y1, const double*, double) {
    dr = std::max(dr, std::abs(m.radius(y1) - 3.0));
  });
  CHECK_CLOSE(dr, 0.0, 1e-6, "photon sphere r = 3M with Lambda = 3e-3, 30 M");
  // A particle at rest at the static radius (3M/Lambda)^{1/3} stays there.
  const double rs = m.static_radius(), xs[3] = {rs, 0, 0}, v0[3] = {0, 0, 0};
  State ys = *state_from_velocity(m, xs, v0, 1);
  double drs = 0;
  step_loop(m, ys, 60, 1e-13, [&](const double*, const double*, const double* y1, const double*, double) {
    drs = std::max(drs, std::abs(m.radius(y1) - rs));
  });
  CHECK_CLOSE(drs, 0.0, 1e-6, "particle at the static radius stays for 60 M");
}

void test_star_tov() {
  const double M = 1.0, R = 4.0, rho = 3 * M / (4 * kPi * R * R * R);
  auto pres = [&](double r) {
    const double a = std::sqrt(1 - 2 * M * r * r / (R * R * R)), b = std::sqrt(1 - 2 * M / R);
    return rho * (a - b) / (3 * b - a);
  };
  double worst = 0;
  for (double r = 0.2; r < R; r += 0.2) {
    const double h = 1e-5, dp = (pres(r + h) - pres(r - h)) / (2 * h);
    const double m = M * r * r * r / (R * R * R), p = pres(r);
    const double tov = -(rho + p) * (m + 4 * kPi * r * r * r * p) / (r * (r - 2 * m));
    worst = std::max(worst, std::abs(dp - tov) / std::abs(tov));
  }
  CHECK_CLOSE(worst, 0.0, 1e-7, "interior pressure satisfies TOV");
  CHECK_CLOSE(pres(R), 0.0, 1e-15, "p(R) = 0");
  const ConstantDensityStar m{M, 0.0, R};
  const double xi[4] = {0, R * (1 - 1e-12), 0, 0}, xo[4] = {0, R * (1 + 1e-12), 0, 0};
  double gi[4][4], go[4][4];
  m.lower(xi, gi);
  m.lower(xo, go);
  double jump = 0;
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b) jump = std::max(jump, std::abs(gi[a][b] - go[a][b]));
  CHECK_CLOSE(jump, 0.0, 1e-10, "metric continuous at the surface");
  // Mass shell is preserved through the interior (tests the piecewise metric + autodiff).
  const double x[3] = {-20, 0.5, 0}, v[3] = {0.3, 0, 0};
  State y = *state_from_velocity(m, x, v, 1);
  double dH = 0;
  step_loop(m, y, 200, 1e-12, [&](const double*, const double*, const double* y1, const double*, double) {
    dH = std::max(dH, std::abs(hamiltonian(m, y1) + 0.5));
  });
  CHECK_CLOSE(dH, 0.0, 1e-9, "mass shell through the star, 200 M");
}

// ---------------------------------------------------------------------------
// Ray tracing
// Classify the single ray leaving the camera at angle `ang` (radians) to the
// line of sight, in the camera's horizontal plane (positive = image right).
static int g_failed_rays = 0;
static int shoot(const MetricSpec& ms, const CameraSpec& base, double ang) {
  // Two-pixel camera whose pixel centres sit at physical angles -ang and +ang
  // from the line of sight in the observer's own orthonormal frame.
  CameraSpec c = base;
  c.width = 2;
  c.height = 1;
  c.fov_deg = 2 * std::atan(2 * std::tan(std::abs(ang))) * 180 / kPi;
  SceneSpec sc;
  sc.disk = false;
  sc.fp32 = false;
  sc.rtol = 1e-11;
  sc.max_steps = 6000000;  // near-extremal photon orbits are only marginally unstable
  const int cl = raytrace(ms, c, sc).cls[ang > 0 ? 1 : 0];
  if (cl == kPixFailed) ++g_failed_rays;
  return cl;
}
// Bisection for the shadow edge between angles lo (captured) and hi (escapes).
static double edge(const MetricSpec& ms, const CameraSpec& c, double lo, double hi) {
  for (int it = 0; it < 36; ++it) {
    const double mid = 0.5 * (lo + hi);
    (shoot(ms, c, mid) == kPixHorizon ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

void test_shadow_schwarzschild() {
  MetricSpec ms;
  ms.name = "schwarzschild";
  for (double r : {20.0, 1000.0}) {
    const CameraSpec c = camera_at(ms, r, 90, 0, 1, 1, 1);
    const double a = edge(ms, c, 1e-9, 1.4);
    const double exact = std::asin(std::sqrt(27.0) / r * std::sqrt(1 - 2 / r));
    char what[96];
    std::snprintf(what, sizeof what, "shadow angular radius, static observer r = %.0f M", r);
    CHECK_CLOSE(a, exact, 1e-7 * exact, what);
  }
}

// Bardeen (1973) critical curve: beta^2(r) = eta + a^2 cos^2 - xi^2 cot^2 = 0 on the horizontal axis.
static std::vector<double> bardeen_edges(double a, double inc) {
  auto xi = [&](double r) { return (r * r * (3 - r) - a * a * (r + 1)) / (a * (r - 1)); };
  auto eta = [&](double r) { return r * r * r * (4 * a * a - r * (r - 3) * (r - 3)) / (a * a * (r - 1) * (r - 1)); };
  const double c = std::cos(inc), s = std::sin(inc);
  auto beta2 = [&](double r) { return eta(r) + a * a * c * c - xi(r) * xi(r) * c * c / (s * s); };
  const double r1 = kerr::photon_orbit(1, a, true), r2 = kerr::photon_orbit(1, a, false);
  std::vector<double> roots;
  const int N = 4000;
  double prev = beta2(r1 + 1e-9);
  for (int k = 1; k <= N; ++k) {
    const double r = r1 + (r2 - r1) * k / N, cur = beta2(r);
    if ((prev < 0) != (cur < 0) || cur == 0) {
      double lo = r1 + (r2 - r1) * (k - 1) / N, hi = r;
      for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        ((beta2(mid) < 0) == (beta2(lo) < 0) ? lo : hi) = mid;
      }
      roots.push_back(-xi(0.5 * (lo + hi)) / s);
    }
    prev = cur;
  }
  if (std::abs(c) < 1e-12) roots = {-xi(r1) / s, -xi(r2) / s};  // edge-on: circular photon orbits
  std::sort(roots.begin(), roots.end());
  return roots;
}

void test_shadow_kerr() {
  const double robs = 1e5;
  for (double a : {0.5, 0.9, 0.998})
    for (double incd : {90.0, 60.0, 17.0}) {
      MetricSpec ms;
      ms.name = "kerr";
      ms.a = a;
      const CameraSpec c = camera_at(ms, robs, incd, 0, 1, 1, 1);
      const auto ref = bardeen_edges(a, incd * kPi / 180);
      if (ref.size() != 2) {
        CHECK_TRUE(false, "Bardeen curve has two edges on the horizontal axis");
        continue;
      }
      g_failed_rays = 0;
      const double left = edge(ms, c, -1e-9, -1e-3), right = edge(ms, c, 1e-9, 1e-3);
      if (g_failed_rays) std::printf("  note: %d rays hit the step limit\n", g_failed_rays);
      // Celestial coordinate alpha = r_obs sin(angle) for a distant static observer.
      const double aL = robs * std::sin(left), aR = robs * std::sin(right);
      char what[120];
      std::snprintf(what, sizeof what, "a=%.3f i=%2.0f deg: left edge alpha (Bardeen %.4f)", a, incd, ref[0]);
      CHECK_CLOSE(aL, ref[0], 3e-4 * std::abs(ref[0]) + 2e-4, what);
      std::snprintf(what, sizeof what, "a=%.3f i=%2.0f deg: right edge alpha (Bardeen %.4f)", a, incd, ref[1]);
      CHECK_CLOSE(aR, ref[1], 3e-4 * std::abs(ref[1]) + 2e-4, what);
    }
}

void test_deflection() {
  const Schwarzschild m{1.0};
  for (double b : {500.0, 2000.0}) {
    const double L = 2e6;
    const double x[3] = {-L, b, 0}, v[3] = {1, 0, 0};
    BatchInput in;
    in.add(*state_from_velocity(m, x, v, 0), "ray", 0);
    IntegratorConfig cfg;
    cfg.t_max = 1e12;
    cfg.r_escape = L * 1.0000001;
    cfg.rtol = 1e-13;
    cfg.atol = 1e-15;
    cfg.hmax = 1e9;
    cfg.max_samples = 0;
    State y = in.y0[0];
    // integrate with the host stepper so we can read the final momentum
    double k1[8], y1[8], k7[8];
    geodesic_rhs(m, y.data(), k1);
    double h = 1.0;
    while (true) {
      const double err = dopri5_step(m, y.data(), k1, h, y1, k7, cfg.rtol, cfg.atol);
      if (!(err <= 1)) { h *= 0.5; continue; }
      for (int i = 0; i < 8; ++i) { y[i] = y1[i]; k1[i] = k7[i]; }
      if (y[1] > L) break;
      h = std::min(h * std::min(5.0, 0.9 * std::pow(std::max(err, 1e-30), -0.2)), 0.1 * m.radius(y.data()) + 1);
    }
    const double defl = std::atan2(-k1[2], k1[1]);
    const double exact = 4 / b + 15 * kPi / (4 * b * b) + 128.0 / (3 * b * b * b);
    char what[96];
    std::snprintf(what, sizeof what, "light deflection b = %.0f M vs 4M/b + 15pi M^2/4b^2 + ...", b);
    CHECK_CLOSE(defl, exact, 2e-5 * exact, what);
  }
}

void test_disk_redshift_and_flux() {
  // Page–Thorne: zero at the ISCO, Newtonian far away, and equal to the integral form.
  for (double a : {0.0, 0.9}) {
    const double rin = kerr::isco(1, a, true);
    CHECK_CLOSE(page_thorne_flux(a, rin), 0.0, 1e-15, "Page-Thorne flux vanishes at the ISCO");
    CHECK_CLOSE(page_thorne_flux(a, 1e5) * 8 * kPi * 1e15 / 3, 1.0, 2e-2, "Newtonian limit 3/(8 pi r^3)");
    auto Om = [&](double r) { return 1 / (r * std::sqrt(r) + a); };
    auto EL = [&](double r, double& E, double& L) { kerr::circular_EL(1, a, r, true, E, L); };
    const double r = 9.0, hd = 1e-5;
    double E, L, Lp, Lm, Ed;
    EL(r, E, L);
    const double dOm = (Om(r + hd) - Om(r - hd)) / (2 * hd);
    // integral of (E - Omega L) dL/dr from rin to r (Simpson)
    const int N = 20000;
    double I = 0;
    for (int k = 0; k <= N; ++k) {
      const double rr = rin + (r - rin) * k / N;
      double e, l;
      EL(rr, e, l);
      EL(rr + hd, Ed, Lp);
      EL(rr - hd, Ed, Lm);
      const double f = (e - Om(rr) * l) * (Lp - Lm) / (2 * hd);
      I += f * ((k == 0 || k == N) ? 1 : (k % 2 ? 4 : 2));
    }
    I *= (r - rin) / N / 3;
    const double F = -1 / (4 * kPi * r) * dOm / ((E - Om(r) * L) * (E - Om(r) * L)) * I;
    char what[96];
    std::snprintf(what, sizeof what, "Page-Thorne closed form = integral form (a = %.1f, r = 9M)", a);
    CHECK_CLOSE(page_thorne_flux(a, r) / F, 1.0, 1e-6, what);
  }
  // Face-on Schwarzschild disk: photons with L_z = 0, so g = sqrt(1 - 3M/r) / sqrt(1 - 2M/r_obs).
  MetricSpec ms;
  ms.name = "schwarzschild";
  const double robs = 1000;
  CameraSpec c = camera_at(ms, robs, 0.0, 0, 1.6, 41, 41);
  SceneSpec sc;
  sc.fp32 = false;
  sc.sky = 0;
  const Image img = raytrace(ms, c, sc);
  double worst = 0;
  int n = 0;
  for (int i = 0; i < 41 * 41; ++i)
    if (img.cls[i] == kPixDisk && (i % 41 == 20 || i / 41 == 20)) {  // pixels on the image axes
      const double r = img.r_hit[i], exact = std::sqrt(1 - 3 / r) / std::sqrt(1 - 2 / robs);
      worst = std::max(worst, std::abs(img.redshift[i] - exact));
      ++n;
    }
  CHECK_TRUE(n > 10, "face-on image has disk pixels on its axes");
  CHECK_CLOSE(worst, 0.0, 2e-6, "face-on disk redshift g = sqrt(1-3M/r)/sqrt(1-2M/r_obs)");
}

void test_fp32_vs_fp64() {
  MetricSpec ms;
  ms.name = "kerr";
  ms.a = 0.9;
  const CameraSpec c = camera_at(ms, 30, 80, 0, 40, 320, 180);
  SceneSpec s32, s64;
  s64.fp32 = false;
  const Image a = raytrace(ms, c, s32), b = raytrace(ms, c, s64);
  int diff = 0, nd = 0;
  double dg = 0;
  for (size_t i = 0; i < a.cls.size(); ++i) {
    diff += a.cls[i] != b.cls[i];
    if (a.cls[i] == kPixDisk && b.cls[i] == kPixDisk && std::abs(a.r_hit[i] - b.r_hit[i]) < 0.05) {
      dg = std::max(dg, double(std::abs(a.redshift[i] - b.redshift[i])));
      ++nd;
    }
  }
  std::printf("  FP32 %.3f s (%ld steps), FP64 %.3f s (%ld steps): %.1fx faster\n", a.seconds, a.total_steps, b.seconds,
              b.total_steps, b.seconds / a.seconds);
  CHECK_TRUE(double(diff) / a.cls.size() < 5e-3, "FP32 and FP64 classify > 99.5% of pixels identically");
  CHECK_CLOSE(dg, 0.0, 1e-3, "FP32 vs FP64 disk redshift, max |dg| (same disk point)");
}

// ---------------------------------------------------------------------------
// Frame dragging, gyroscopes and tidal fields
void test_frame_dragging() {
  for (double a : {0.5, 0.9, 0.998}) {
    const Kerr m{1.0, a};
    const double rp = m.horizon_radius(), OmH = a / (rp * rp + a * a);
    for (double th : {kPi / 2, kPi / 4}) {
      const double q = std::sqrt(rp * rp + a * a);
      const double x[4] = {0, q * std::sin(th) * std::cos(0.3), q * std::sin(th) * std::sin(0.3), rp * std::cos(th)};
      char what[96];
      std::snprintf(what, sizeof what, "ZAMO omega on the horizon = Omega_H (a=%.3f, theta=%.0f deg)", a, th * 180 / kPi);
      CHECK_CLOSE(zamo_omega(m, x), OmH, 1e-12 * OmH, what);
    }
  }
  // Far field: omega -> 2J/r^3 on the equator.
  const Kerr m{1.0, 0.9};
  const double r = 1e3, x[4] = {0, std::sqrt(r * r + 0.81), 0, 0};
  CHECK_CLOSE(zamo_omega(m, x) * r * r * r / (2 * 0.9), 1.0, 2e-3, "omega -> 2J/r^3 far away (r = 1000 M)");
}

// Integrate the 12-component gyroscope system with the generic stepper.
template <class Metric, class F>
void gyro_loop(const Metric& m, double* y, double t_end, double rtol, F&& on_step) {
  auto f = [&](const double* yy, double* dy) { gyro_rhs(m, yy, dy); };
  double k1[12], y1[12], k7[12];
  f(y, k1);
  double h = 0.1;
  while (y[0] < t_end) {
    double hh = h;
    double ydot0 = k1[0];
    if (y[0] + hh * ydot0 > t_end) hh = (t_end - y[0]) / ydot0;  // land on t_end (dt/dtau ~ const)
    const double err = dopri5_generic<12>(f, y, k1, hh, y1, k7, rtol, rtol * 1e-2);
    if (!(err <= 1)) { h = hh * std::max(0.2, 0.9 * std::pow(err, -0.2)); continue; }
    for (int i = 0; i < 12; ++i) { y[i] = y1[i]; k1[i] = k7[i]; }
    on_step(y);
    h = std::min(hh * std::min(5.0, 0.9 * std::pow(std::max(err, 1e-30), -0.2)), 2.0);
    if (std::abs(y[0] - t_end) < 1e-12) break;
  }
}

void test_geodetic_precession() {
  const Schwarzschild m{1.0};
  for (double r : {10.0, 30.0}) {
    double E, L;
    kerr::circular_EL(1, 0, r, true, E, L);
    State s = *state_from_constants(m, E, L, 0, 1, r, kPi / 2, 0, +1, +1);
    double y[12];
    for (int i = 0; i < 8; ++i) y[i] = s[i];
    // Spin along the local radial direction of the comoving frame.
    double u[4], gi[4][4], g[4][4];
    m.inverse(s.data(), gi);
    m.lower(s.data(), g);
    for (int i = 0; i < 4; ++i) { u[i] = 0; for (int j = 0; j < 4; ++j) u[i] += gi[i][j] * s[4 + j]; }
    auto frame_angle = [&](const double* yy) {
      double uu[4], gg[4][4], gii[4][4];
      m.inverse(yy, gii);
      for (int i = 0; i < 4; ++i) { uu[i] = 0; for (int j = 0; j < 4; ++j) uu[i] += gii[i][j] * yy[4 + j]; }
      const Mat4 e = spherical_tetrad(m, yy, uu);
      double sr = 0, sp = 0;
      for (int i = 0; i < 4; ++i) { sr += yy[8 + i] * e[1][i]; sp += yy[8 + i] * e[3][i]; }
      (void)gg;
      return std::atan2(sp, sr);
    };
    const Mat4 e0 = spherical_tetrad(m, s.data(), u);
    for (int i = 0; i < 4; ++i) { y[8 + i] = 0; for (int j = 0; j < 4; ++j) y[8 + i] += g[i][j] * e0[1][j]; }
    const double ang0 = frame_angle(y);
    const double T = 2 * kPi * std::sqrt(r * r * r);  // one orbit in coordinate time
    gyro_loop(m, y, T, 1e-12, [](const double*) {});
    double d = frame_angle(y) - ang0;
    const double expect = 2 * kPi * (1 - std::sqrt(1 - 3 / r));
    d = std::remainder(d - expect, 2 * kPi) + expect;  // compare modulo 2 pi
    char what[96];
    std::snprintf(what, sizeof what, "geodetic precession per orbit, r = %.0f M: 2pi[1-(1-3M/r)^(1/2)]", r);
    CHECK_CLOSE(d, expect, 1e-7, what);
  }
}

void test_lense_thirring() {
  // Node of a slightly inclined circular Kerr orbit: Omega_node = Omega_phi - Omega_theta,
  // with Omega_theta = Omega_phi (1 - 4a r^-3/2 + 3a^2 r^-2)^(1/2); -> 2J/r^3 in the weak field.
  const double a = 0.9;
  const Kerr m{1.0, a};
  for (double r : {20.0, 200.0}) {
    const double inc = 3.0 * kPi / 180;
    auto c = kerr::constants_continued(1, a, r, 0.0, inc);
    State s = *state_from_constants(m, c->E, c->L, c->Q, 1, r, kPi / 2, 0, +1, +1);
    const double Omphi = 1 / (r * std::sqrt(r) + a);
    const double Omth = Omphi * std::sqrt(1 - 4 * a / (r * std::sqrt(r)) + 3 * a * a / (r * r));
    const double expect = Omphi - Omth;
    // Node from the orbital angular momentum direction n = x cross v.
    const int norb = r < 50 ? 12 : 4;
    const double T = norb * 2 * kPi / Omth;
    double k1[8], y1[8], k7[8];
    geodesic_rhs(m, s.data(), k1);
    double h = 0.5, unwrap = 0, prev = 0, sumt = 0, sumn = 0, sumtt = 0, sumtn = 0;
    long n = 0;
    while (s[0] < T) {
      const double err = dopri5_step(m, s.data(), k1, h, y1, k7, 1e-13, 1e-15);
      if (!(err <= 1)) { h *= 0.5; continue; }
      for (int i = 0; i < 8; ++i) { s[i] = y1[i]; k1[i] = k7[i]; }
      const double nx = s[2] * k1[3] - s[3] * k1[2], ny = s[3] * k1[1] - s[1] * k1[3];
      double node = std::atan2(nx, -ny);
      if (n > 0) node = prev + std::remainder(node - prev, 2 * kPi);
      prev = node;
      sumt += s[0]; sumn += node; sumtt += s[0] * s[0]; sumtn += s[0] * node; ++n;
      h = std::min(h * std::min(5.0, 0.9 * std::pow(std::max(err, 1e-30), -0.2)), 0.05 * r);
    }
    (void)unwrap;
    const double slope = (n * sumtn - sumt * sumn) / (n * sumtt - sumt * sumt);
    char what[120];
    std::snprintf(what, sizeof what, "nodal precession r = %.0f M vs Omega_phi - Omega_theta (2J/r^3 = %.3e)", r,
                  2 * a / (r * r * r));
    CHECK_CLOSE(slope / expect, 1.0, r < 50 ? 2e-3 : 1e-2, what);
    if (r > 100) CHECK_CLOSE(slope / (2 * a / (r * r * r)), 1.0, 0.07, "weak field: Omega_node ~ 2J/r^3 (O(a/r^1/2) corrections)");
  }
}

void test_tidal_fields() {
  // Schwarzschild, static observer: E eigenvalues (-2M/r^3, M/r^3, M/r^3), B = 0.
  const Schwarzschild ms{1.0};
  const double r = 10, x[4] = {0, r * 0.6, r * 0.8, 0.0};
  Mat3 E, B;
  weyl_EB(ms, x, spherical_tetrad(ms, x), E, B);
  double w[3], V[3][3];
  eig3(E, w, V);
  const double s = 1 / (r * r * r);
  CHECK_CLOSE(w[0], -2 * s, 1e-9 * s, "Schwarzschild tidal eigenvalue -2M/r^3 (radial)");
  CHECK_CLOSE(w[1], s, 1e-9 * s, "Schwarzschild tidal eigenvalue M/r^3");
  CHECK_CLOSE(w[2], s, 1e-9 * s, "Schwarzschild tidal eigenvalue M/r^3");
  CHECK_CLOSE(std::abs(V[0][0]), 1.0, 1e-9, "stretching eigenvector is radial");
  double bmax = 0;
  for (auto& row : B) for (double v : row) bmax = std::max(bmax, std::abs(v));
  CHECK_CLOSE(bmax, 0.0, 1e-9 * s, "Schwarzschild B_ij = 0 for static observers");
  // Kerr, ZAMO frame: E and B symmetric and traceless (vacuum Weyl), B non-zero (frame dragging).
  const Kerr mk{1.0, 0.9};
  const double xk[4] = {0, 2.1, 1.3, 1.7};
  Mat3 Ek, Bk;
  weyl_EB(mk, xk, spherical_tetrad(mk, xk), Ek, Bk);
  double scale = 0, trE = 0, trB = 0, asymE = 0, asymB = 0, bnorm = 0;
  for (int i = 0; i < 3; ++i) {
    trE += Ek[i][i];
    trB += Bk[i][i];
    for (int j = 0; j < 3; ++j) {
      scale = std::max(scale, std::abs(Ek[i][j]));
      bnorm = std::max(bnorm, std::abs(Bk[i][j]));
      asymE = std::max(asymE, std::abs(Ek[i][j] - Ek[j][i]));
      asymB = std::max(asymB, std::abs(Bk[i][j] - Bk[j][i]));
    }
  }
  CHECK_CLOSE(trE / scale, 0.0, 1e-8, "Kerr E_ij traceless");
  CHECK_CLOSE(trB / scale, 0.0, 1e-8, "Kerr B_ij traceless");
  CHECK_CLOSE(asymE / scale, 0.0, 1e-8, "Kerr E_ij symmetric");
  CHECK_CLOSE(asymB / scale, 0.0, 1e-8, "Kerr B_ij symmetric");
  CHECK_TRUE(bnorm > 1e-3 * scale, "Kerr frame-drag field B_ij is non-zero");
}

void test_special_surfaces() {
  const double a = 0.9;
  const Kerr m{1.0, a};
  const SpecialSurfaces S = special_surfaces(m, 40, 37);
  const double rp = m.horizon_radius();
  double wh = 0, we = 0;
  for (size_t k = 0; k < S.theta.size(); ++k) {
    // The profiles are Cartesian distances along Cartesian polar angles; check that each
    // point lies on the analytic surface: BL r = r_+ and r = 1 + sqrt(1 - a^2 cos^2 theta_BL).
    const double th = S.theta[k];
    const double xh[4] = {0, S.horizon[k] * std::sin(th), 0, S.horizon[k] * std::cos(th)};
    const double xe[4] = {0, S.ergo[k] * std::sin(th), 0, S.ergo[k] * std::cos(th)};
    const double re = m.radius(xe), ce = xe[3] / re;
    wh = std::max(wh, std::abs(m.radius(xh) - rp));
    we = std::max(we, std::abs(re - (1 + std::sqrt(1 - a * a * ce * ce))));
  }
  CHECK_CLOSE(wh, 0.0, 1e-6, "generic horizon finder = Kerr outer horizon (all theta)");
  CHECK_CLOSE(we, 0.0, 1e-6, "generic ergosurface finder = 1 + sqrt(1 - a^2 cos^2)");
  CHECK_CLOSE(S.isco_pro, kerr::isco(1, a, true), 1e-5, "generic ISCO (prograde) = BPT");
  CHECK_CLOSE(S.isco_retro, kerr::isco(1, a, false), 1e-5, "generic ISCO (retrograde) = BPT");
  CHECK_CLOSE(S.photon_pro, kerr::photon_orbit(1, a, true), 1e-6, "generic photon orbit (prograde)");
  CHECK_CLOSE(S.photon_retro, kerr::photon_orbit(1, a, false), 1e-6, "generic photon orbit (retrograde)");
  const SchwarzschildDeSitter sds{1.0, 0.0, 3e-3};
  const SpecialSurfaces T = special_surfaces(sds, 40, 5);
  CHECK_CLOSE(T.horizon[2], sds.horizon_radius(), 1e-6, "SdS: black-hole horizon, not the cosmological one");
  CHECK_CLOSE(T.photon_pro, 3.0, 1e-6, "SdS photon sphere 3M");
}

// Oppenheimer–Snyder collapse: field equations, free fall, horizon formation, late-time redshift.
void test_collapse() {
  const OppenheimerSnyder m{1.0, 0.0, 0.0};
  double wi = 0, wvac = 0, wdust = 0;
  const double pts[6][4] = {{-20, 3, 2, 1}, {-20, 12, 5, -4}, {-3, 0.5, 0.4, 0.3}, {-3, 4, 1, 1}, {-1, 0.5, -0.2, 0.1}, {5, 1.2, 0.9, 0.4}};
  for (const auto& x : pts) {
    double g[4][4], gi[4][4], R[4][4][4][4];
    m.lower(x, g);
    m.inverse(x, gi);
    riemann(m, x, R);
    const double Rs = m.surface_radius(x[0]), rho = m.radius(x) < Rs ? 3 / (4 * kPi * Rs * Rs * Rs) : 0.0;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        double s = 0, ric = 0;
        for (int k = 0; k < 4; ++k) {
          s += g[i][k] * gi[k][j];
          ric += R[k][i][k][j];
        }
        wi = std::max(wi, std::abs(s - (i == j)));
        // dust: R_ab = 8 pi rho (u_a u_b + g_ab / 2), u_a = (-1, 0, 0, 0)
        const double want = 8 * kPi * rho * ((i == 0 && j == 0 ? 1.0 : 0.0) + 0.5 * g[i][j]);
        (rho > 0 ? wdust : wvac) = std::max(rho > 0 ? wdust : wvac, std::abs(ric - want) / (rho > 0 ? 8 * kPi * rho : 1));
      }
  }
  CHECK_CLOSE(wi, 0.0, 1e-13, "g_{ab} g^{bc} = delta inside, outside, after collapse");
  CHECK_CLOSE(wvac, 0.0, 1e-8, "vacuum field equations outside the star");
  CHECK_CLOSE(wdust, 0.0, 1e-7, "field equations with dust inside (relative)");
  // A particle released with the dust just outside the surface follows R(T) to the singularity.
  {
    const double T = -20, R0 = m.surface_radius(T) * (1 + 1e-9), x[4] = {T, R0, 0, 0};
    State y{};
    y[0] = T;
    y[1] = R0;
    y[4] = -1;  // u_a = -dT
    double w = 0;
    step_loop(m, y, -0.05, 1e-12, [&](const double*, const double*, const double* y1, const double*, double) {
      w = std::max(w, std::abs(m.radius(y1) / m.surface_radius(y1[0]) - 1)); });
    (void)x;
    CHECK_CLOSE(w, 0.0, 1e-6, "free fall follows R = (9M/2)^{1/3} (T0 - T)^{2/3}");
  }
  // The event horizon starts at the centre before the surface reaches 2M, and is a light ray.
  {
    const double s2 = 4.0 / 3, c = std::cbrt(s2) + 2 / (3 * std::cbrt(s2 * s2)), T = -0.9 * c * c * c, r = m.event_horizon(T);
    State y{};
    y[0] = T;
    y[1] = r;
    y[4] = -(1 - 2.0 / 3 * r / -T);  // outgoing radial null ray: p_r = 1, p_T = -(1 - v)
    y[5] = 1;
    double w = 0;
    step_loop(m, y, -0.2, 1e-13, [&](const double*, const double*, const double* y1, const double*, double) {
      w = std::max(w, std::abs(m.radius(y1) - m.event_horizon(y1[0]))); });
    CHECK_CLOSE(w, 0.0, 1e-8, "event-horizon formula follows a traced light ray to r = 2M");
    CHECK_CLOSE(m.event_horizon(-c * c * c), 0.0, 1e-12, "the event horizon starts at the centre");
    CHECK_TRUE(c * c * c > s2, "... before the surface crosses r = 2M");
  }
  // A distant observer sees the star fade exponentially: g ~ exp(-t / 4M).
  {
    MetricSpec s;
    s.name = "oppenheimer_snyder";
    CameraSpec cam = camera_at(s, 40, 90, 0, 1.0, 9, 9);
    SceneSpec sc;
    sc.fp32 = false;
    sc.rtol = 1e-11;
    double g[2], r[2];
    for (int k = 0; k < 2; ++k) {
      cam.pos[0] = 94 + 16 * k;  // redshift already > 1000: the law is asymptotic, corrections ~ g
      const Image im = raytrace(s, cam, sc);
      g[k] = im.redshift[40];
      r[k] = im.r_hit[40];
      CHECK_TRUE(im.cls[40] == kPixDisk, "the line of sight still ends on the star");
    }
    CHECK_CLOSE(std::log(g[0] / g[1]) / 16, 0.25, 1e-3, "surface fades as exp(-t / 4M)");
    CHECK_CLOSE(r[1], 2.0, 0.02, "the last light comes from r = 2M");
  }
}

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  std::map<std::string, std::function<void()>> tests = {
      {"metric_identity", test_metric_identity}, {"schwarzschild_isco", test_schwarzschild_isco},
      {"kerr_isco", test_kerr_isco},             {"photon_sphere", test_photon_sphere},
      {"perihelion", test_perihelion},           {"conservation", test_conservation},
      {"cpu_gpu", test_cpu_gpu},                 {"hdf5_roundtrip", test_hdf5_roundtrip},
      {"cosmo_analytic", test_cosmo_analytic},   {"flrw_redshift", test_flrw_redshift},
      {"kasner", test_kasner},                   {"sds", test_sds},
      {"star_tov", test_star_tov},              {"shadow_schwarzschild", test_shadow_schwarzschild},
      {"shadow_kerr", test_shadow_kerr},         {"deflection", test_deflection},
      {"disk", test_disk_redshift_and_flux},     {"fp32_vs_fp64", test_fp32_vs_fp64},
      {"frame_dragging", test_frame_dragging},   {"geodetic", test_geodetic_precession},
      {"lense_thirring", test_lense_thirring},   {"tidal", test_tidal_fields},
      {"surfaces", test_special_surfaces},      {"collapse", test_collapse}};
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] == '-') continue;  // Kokkos options
    auto it = tests.find(argv[i]);
    if (it == tests.end()) {
      std::printf("unknown test %s\n", argv[i]);
      return 2;
    }
    std::printf("== %s\n", argv[i]);
    it->second();
  }
  std::printf(g_fail ? "%d check(s) FAILED\n" : "all checks passed\n", g_fail);
  return g_fail ? 1 : 0;
}
