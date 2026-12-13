// SPDX-License-Identifier: GPL-3.0-or-later
#include "scenarios.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "genrel/initial_data.hpp"
#include "genrel/kerr.hpp"

namespace genrel {
namespace {

constexpr double kPi = 3.14159265358979323846;

std::string fmt(const char* f, double a, double b = 0, double c = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c);
  return buf;
}

State need(const std::optional<State>& s, const std::string& what) {
  if (!s) throw std::runtime_error("invalid initial data for " + what);
  return *s;
}

Scenario bound_orbits() {
  Scenario s;
  s.name = "bound_orbits";
  s.title = "Bound orbits around a Kerr black hole, a = 0.9 M";
  s.metric = {"kerr", 1.0, 0.9};
  const Kerr m{1.0, 0.9};
  const double M = m.M, a = m.a;

  const double rc = 1.4 * kerr::isco(M, a, true);
  double E, L;
  kerr::circular_EL(M, a, rc, true, E, L);
  s.input.add(need(state_from_constants(m, E, L, 0, 1, rc, kPi / 2, 0, +1, +1), "circular"),
              fmt("Circular prograde, r = %.2f M", rc), 1);

  auto ecc = kerr::constants_from_pei(M, a, 9.0, 0.5, 0.0);
  if (!ecc) throw std::runtime_error("eccentric orbit not found");
  s.input.add(need(state_from_constants(m, ecc->E, ecc->L, 0, 1, 9.0 / 0.5, kPi / 2, kPi, -1, +1), "eccentric"),
              "Eccentric equatorial, p = 9 M, e = 0.5", 1);

  auto inc = kerr::constants_from_pei(M, a, 7.0, 0.3, 60.0 * kPi / 180.0);
  if (!inc) throw std::runtime_error("inclined orbit not found");
  s.input.add(need(state_from_constants(m, inc->E, inc->L, inc->Q, 1, 7.0, kPi / 2, kPi / 2, +1, +1), "inclined"),
              "Inclined, p = 7 M, e = 0.3, i = 60 deg", 1);

  s.cfg.t_max = 2000;
  s.cfg.dt_sample = 0.5;
  s.cfg.max_samples = 4002;
  s.cfg.rtol = 1e-11;
  s.cfg.atol = 1e-13;
  return s;
}

Scenario zoom_whirl() {
  Scenario s;
  s.name = "zoom_whirl";
  s.title = "Zoom-whirl, plunge and escape, Kerr a = 0.9 M";
  s.metric = {"kerr", 1.0, 0.9};
  const Kerr m{1.0, 0.9};
  const double M = m.M, a = m.a;
  const double e = 0.6, iota = 20.0 * kPi / 180.0;
  const double ps = kerr::separatrix(M, a, e, iota);
  const double p = ps + 0.01;
  const auto cz = kerr::constants_continued(M, a, p, e, iota);
  if (!cz) throw std::runtime_error("zoom-whirl orbit not found");
  const kerr::Constants c = *cz;
  const double ra = p / (1 - e);
  s.input.add(need(state_from_constants(m, c.E, c.L, c.Q, 1, ra, kPi / 2, 0, -1, +1), "zoom-whirl"),
              fmt("Zoom-whirl, p = %.3f M (separatrix %.3f M), e = 0.6", p, ps), 1);
  // Same energy and Carter constant but 3% less angular momentum: no inner
  // turning point any more, the particle crosses the separatrix and plunges.
  s.input.add(need(state_from_constants(m, c.E, 0.97 * c.L, c.Q, 1, ra, kPi / 2, 2 * kPi / 3, -1, +1), "plunge"),
              "Plunge: same E and Q, 3% less L", 1);
  double Ec, Lc;
  kerr::circular_EL(M, a, 8.0, true, Ec, Lc);
  s.input.add(need(state_from_constants(m, 1.03, Lc, 4.0, 1, 8.0, kPi / 2, 4 * kPi / 3, +1, -1), "escape"),
              "Escape: E = 1.03 > 1, launched from r = 8 M", 1);

  s.cfg.t_max = 1500;
  s.cfg.dt_sample = 0.375;
  s.cfg.max_samples = 4002;
  s.cfg.r_escape = 250;
  s.cfg.rtol = 1e-11;
  s.cfg.atol = 1e-13;
  return s;
}

Scenario scattering() {
  Scenario s;
  s.name = "scattering";
  s.title = "Hyperbolic scattering and capture of massive particles, Kerr a = 0.9 M";
  s.metric = {"kerr", 1.0, 0.9};
  const Kerr m{1.0, 0.9};
  const double v[3] = {0.6, 0.0, 0.0};
  for (int i = 0; i <= 24; ++i) {
    const double b = -12.0 + i;
    const double x[3] = {-60.0, b, 0.0};
    s.input.add(need(state_from_velocity(m, x, v, 1), "scatter"), fmt("b = %+.1f M", b), 1);
  }
  for (int i = 0; i < 8; ++i) {  // a few out of the equatorial plane
    const double b = -7.0 + 2.0 * i;
    const double x[3] = {-60.0, b, (i % 2 ? 4.0 : -4.0)};
    s.input.add(need(state_from_velocity(m, x, v, 1), "scatter3d"), fmt("b = %+.1f M, z0 = %+.0f M", b, x[2]), 1);
  }
  s.cfg.t_max = 260;
  s.cfg.dt_sample = 0.125;
  s.cfg.max_samples = 2082;
  s.cfg.r_escape = 90;
  s.cfg.rtol = 1e-10;
  s.cfg.atol = 1e-12;
  return s;
}

Scenario photons() {
  Scenario s;
  s.name = "photons";
  s.title = "Null geodesics: lensing, capture and circular photon orbits, Kerr a = 0.9 M";
  s.metric = {"kerr", 1.0, 0.9};
  const Kerr m{1.0, 0.9};
  const double M = m.M, a = m.a;
  for (bool pro : {true, false}) {
    const double r = kerr::photon_orbit(M, a, pro), b = kerr::photon_orbit_impact(M, a, pro);
    s.input.add(need(state_from_constants(m, 1.0, b, 0.0, 0.0, r, kPi / 2, pro ? 0.0 : kPi, +1, +1), "photon orbit"),
                fmt(pro ? "Prograde photon orbit r = %.3f M" : "Retrograde photon orbit r = %.3f M", r), 0);
  }
  const double v[3] = {1.0, 0.0, 0.0};
  for (int i = 0; i <= 40; ++i) {
    const double b = -10.0 + 0.5 * i;
    const double x[3] = {-50.0, b, 0.0};
    s.input.add(need(state_from_velocity(m, x, v, 0), "photon"), fmt("photon b = %+.1f M", b), 0);
  }
  s.cfg.t_max = 160;
  s.cfg.dt_sample = 0.05;
  s.cfg.max_samples = 3202;
  s.cfg.r_escape = 80;
  s.cfg.rtol = 1e-12;
  s.cfg.atol = 1e-14;
  return s;
}

Scenario star() {
  Scenario s;
  s.name = "star";
  s.title = "Particles and light through a constant-density star (Schwarzschild interior)";
  s.metric.name = "constant_density_star";
  s.metric.M = 1.0;
  s.metric.R = 4.0;  // 2M/R = 0.5 (Buchdahl limit 8/9)
  const ConstantDensityStar m{1.0, 0.0, 4.0};
  for (int i = 0; i <= 12; ++i) {  // slow massive particles, many fall through the star and oscillate
    const double b = -6.0 + i;
    const double x[3] = {-30.0, b, 0.0}, v[3] = {0.25, 0.0, 0.0};
    s.input.add(need(state_from_velocity(m, x, v, 1), "star particle"), fmt("particle b = %+.0f M", b), 1);
  }
  for (int i = 0; i <= 16; ++i) {  // light rays, lensed by the interior and the exterior
    const double b = -8.0 + i;
    const double x[3] = {-30.0, b, 1.5}, v[3] = {1.0, 0.0, 0.0};
    s.input.add(need(state_from_velocity(m, x, v, 0), "star photon"), fmt("photon b = %+.0f M", b), 0);
  }
  s.cfg.t_max = 400;
  s.cfg.dt_sample = 0.2;
  s.cfg.max_samples = 2002;
  s.cfg.r_escape = 45;
  s.cfg.rtol = 1e-11;
  s.cfg.atol = 1e-13;
  return s;
}

Scenario lcdm() {
  Scenario s;
  s.name = "lcdm";
  s.title = "Expanding LCDM universe: comoving galaxies and light rays reaching us today";
  s.metric.name = "flrw";
  s.metric.M = 0.0;
  const cosmo::Background bg(s.metric.cosmo);
  const double t0 = bg.age();
  const double zmax = 6.0;
  const double t_start = bg.t_of_a(1 / (1 + zmax));
  s.metric.t_min = 0.5 * t_start;
  s.metric.t_max = 1.6 * t0;
  const cosmo::FLRW m = make_flrw(s.metric);
  // Comoving galaxies on three shells (Fibonacci spheres), at rest in comoving coordinates.
  const double v0[3] = {0, 0, 0};
  int g = 0;
  for (double chi : {1500.0, 3000.0, 4500.0}) {
    const int n = 40;
    for (int i = 0; i < n; ++i) {
      const double zc = 1 - 2 * (i + 0.5) / n, rc = std::sqrt(1 - zc * zc), ph = i * 2.399963229728653;
      const double x[3] = {chi * rc * std::cos(ph), chi * rc * std::sin(ph), chi * zc};
      s.input.add(need(state_from_velocity(m, x, v0, 1, t_start), "galaxy"), fmt("galaxy %.0f", g++), 1);
    }
  }
  // Light rays that reach us (the origin) exactly today: emitted at redshift z from
  // comoving distance chi(z) at time t(z), aimed at the origin.
  for (double z : {1.0, 3.0, 6.0}) {
    const double chi = bg.comoving_distance(z), te = bg.t_of_a(1 / (1 + z));
    const double dir[3] = {std::cos(z), std::sin(z), 0.3};
    const double nrm = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    const double x[3] = {chi * dir[0] / nrm, chi * dir[1] / nrm, chi * dir[2] / nrm};
    const double v[3] = {-x[0], -x[1], -x[2]};
    s.input.add(need(state_from_velocity(m, x, v, 0, te), "ray"), fmt("Light emitted at z = %.0f", z), 0);
    s.input.add(need(state_from_velocity(m, x, v0, 1, t_start), "source"), fmt("source galaxy z = %.0f", z), 1);
  }
  s.cfg.t_max = 1.5 * t0;
  s.cfg.dt_sample = (1.5 * t0 - t_start) / 3000;
  s.cfg.max_samples = 3002;
  s.cfg.hmax = 20;
  s.cfg.r_escape = 1e6;
  s.cfg.rtol = 1e-11;
  s.cfg.atol = 1e-12;
  return s;
}

Scenario kasner() {
  Scenario s;
  s.name = "kasner";
  s.title = "Kasner universe: anisotropic expansion of a sphere of test particles";
  s.metric.name = "kasner";
  s.metric.M = 0.0;
  Kasner m;
  for (int i = 0; i < 3; ++i) m.p[i] = s.metric.kasner[i];
  const double t0 = 0.1, v0[3] = {0, 0, 0};
  const int n = 240;
  for (int i = 0; i < n; ++i) {
    const double zc = 1 - 2 * (i + 0.5) / n, rc = std::sqrt(1 - zc * zc), ph = i * 2.399963229728653;
    // comoving sphere of proper radius 1 at t0: x_i = X_i t0^{-p_i}
    const double x[3] = {rc * std::cos(ph) * std::pow(t0, -m.p[0]), rc * std::sin(ph) * std::pow(t0, -m.p[1]),
                         zc * std::pow(t0, -m.p[2])};
    s.input.add(need(state_from_velocity(m, x, v0, 1, t0), "kasner particle"), fmt("particle %.0f", i), 1);
  }
  const double dirs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const char* names[3] = {"Light ray along x (p1 = -1/3)", "Light ray along y (p2 = 2/3)", "Light ray along z (p3 = 2/3)"};
  for (int k = 0; k < 3; ++k) {
    const double x[3] = {0, 0, 0};
    s.input.add(need(state_from_velocity(m, x, dirs[k], 0, t0), "kasner photon"), names[k], 0);
  }
  s.cfg.t_max = 12;
  s.cfg.dt_sample = (12 - t0) / 2400;
  s.cfg.max_samples = 2402;
  s.cfg.hmax = 0.05;
  s.cfg.r_escape = 1e6;
  s.cfg.rtol = 1e-11;
  s.cfg.atol = 1e-13;
  return s;
}

Scenario sds() {
  Scenario s;
  s.name = "sds";
  s.title = "Black hole in a de Sitter universe: inside the static radius matter falls in, outside it is swept away";
  s.metric.name = "schwarzschild_de_sitter";
  s.metric.M = 1.0;
  s.metric.Lambda = 3e-3;
  const SchwarzschildDeSitter m{1.0, 0.0, 3e-3};
  const double rs = m.static_radius(), v0[3] = {0, 0, 0};
  for (int i = 0; i < 24; ++i) {
    const double r = rs * (0.55 + 0.9 * i / 23.0), ph = 2 * kPi * i / 24 * 3;
    const double x[3] = {r * std::cos(ph), r * std::sin(ph), 0.0};
    s.input.add(need(state_from_velocity(m, x, v0, 1), "sds particle"), fmt("released at r = %.1f M", r), 1);
  }
  s.cfg.t_max = 400;
  s.cfg.dt_sample = 0.2;
  s.cfg.max_samples = 2002;
  s.cfg.r_escape = 0.97 * m.cosmological_horizon();
  s.cfg.rtol = 1e-11;
  s.cfg.atol = 1e-13;
  return s;
}

}  // namespace

std::vector<std::string> scenario_names() {
  return {"bound_orbits", "zoom_whirl", "scattering", "photons", "star", "lcdm", "kasner", "sds"};
}

Scenario make_scenario(const std::string& name) {
  if (name == "bound_orbits") return bound_orbits();
  if (name == "zoom_whirl") return zoom_whirl();
  if (name == "scattering") return scattering();
  if (name == "photons") return photons();
  if (name == "star") return star();
  if (name == "lcdm") return lcdm();
  if (name == "kasner") return kasner();
  if (name == "sds") return sds();
  throw std::runtime_error("unknown scenario: " + name);
}

Scenario make_benchmark(int n, double t_max) {
  Scenario s;
  s.name = "benchmark";
  s.title = "Benchmark";
  s.metric = {"kerr", 1.0, 0.9};
  const Kerr m{1.0, 0.9};
  const int side = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
  for (int i = 0; i < n; ++i) {
    const double by = -15.0 + 30.0 * (i % side) / std::max(1, side - 1);
    const double bz = -15.0 + 30.0 * (i / side) / std::max(1, side - 1);
    const double x[3] = {-60.0, by, bz};
    const double v[3] = {0.6, 0.0, 0.0};
    s.input.add(need(state_from_velocity(m, x, v, 1), "bench"), "", 1);
  }
  s.cfg.t_max = t_max;
  s.cfg.max_samples = 0;
  s.cfg.r_escape = 200;
  s.cfg.rtol = 1e-10;
  s.cfg.atol = 1e-12;
  return s;
}

}  // namespace genrel
