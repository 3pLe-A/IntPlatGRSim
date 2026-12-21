// SPDX-License-Identifier: GPL-3.0-or-later
// Runtime selection of a compile-time metric type.
#pragma once
#include <cmath>
#include <stdexcept>
#include <string>

#include "genrel/cosmology.hpp"
#include "genrel/evolved.hpp"
#include "genrel/metrics.hpp"

namespace genrel {

struct MetricSpec {
  // minkowski | schwarzschild | kerr | schwarzschild_de_sitter | kasner |
  // constant_density_star | flrw | oppenheimer_snyder | evolved_spherical
  std::string name = "kerr";
  double M = 1.0, a = 0.0;
  double Lambda = 0.0;                                   // schwarzschild_de_sitter
  double R = 0.0;                                        // constant_density_star
  double T0 = 0.0;                                       // oppenheimer_snyder: proper time of the singularity
  double kasner[3] = {-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};  // kasner exponents
  cosmo::Params cosmo;                                   // flrw
  double t_min = 0.0, t_max = 0.0;                       // flrw table range (Mpc)
  bool stereographic = false;                            // flrw: the chart that crosses a closed universe's equator
  EvolvedTable evolved;                                  // evolved_spherical: a numerical solution
};

inline cosmo::FLRW make_flrw(const MetricSpec& s) {
  const cosmo::Background bg(s.cosmo);
  cosmo::FLRW f = cosmo::FLRW::from_background(bg, s.t_min, s.t_max);
  f.stereographic = s.stereographic;
  return f;
}

// Rejects parameters for which the named spacetime does not exist.
inline void validate(const MetricSpec& s) {
  auto need = [&](bool ok, const char* why) {
    if (!ok) throw std::invalid_argument("metric " + s.name + ": " + why);
  };
  const bool hole = s.name == "schwarzschild" || s.name == "kerr" || s.name == "schwarzschild_de_sitter";
  if (hole || s.name == "constant_density_star" || s.name == "oppenheimer_snyder") need(std::isfinite(s.M) && s.M > 0, "the mass M must be positive and finite");
  if (s.name == "kerr") need(std::abs(s.a) <= s.M, "|a| > M is a naked singularity, not a black hole");
  if (s.name == "schwarzschild_de_sitter") {
    need(std::isfinite(s.Lambda), "Lambda must be finite");
    need(9 * s.Lambda * s.M * s.M < 1, "9 Lambda M^2 >= 1 has no static region (Nariai limit)");
  }
  if (s.name == "constant_density_star")
    need(std::isfinite(s.R) && s.R > 2.25 * s.M, "no static star exists for R <= 9M/4 (Buchdahl limit)");
  if (s.name == "oppenheimer_snyder") need(std::isfinite(s.T0), "T0 must be finite");
  if (s.name == "kasner") {
    const double* p = s.kasner;
    need(std::abs(p[0] + p[1] + p[2] - 1) < 1e-9 && std::abs(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - 1) < 1e-9,
         "vacuum needs sum p = 1 and sum p^2 = 1");
  }
  if (s.name == "flrw")
    need(std::isfinite(s.t_min) && std::isfinite(s.t_max) && s.t_min > 0 && s.t_max > s.t_min,
         "set the time range 0 < t_min < t_max (Mpc)");
}

// Calls f(metric) with the concrete metric type named by spec.
template <class F>
decltype(auto) with_metric(const MetricSpec& s, F&& f) {
  validate(s);
  if (s.name == "minkowski") return f(Minkowski{0.0, 0.0});
  if (s.name == "schwarzschild") return f(Schwarzschild{s.M, 0.0});
  if (s.name == "kerr") return f(Kerr{s.M, s.a});
  if (s.name == "schwarzschild_de_sitter") return f(SchwarzschildDeSitter{s.M, 0.0, s.Lambda});
  if (s.name == "kasner") {
    Kasner k;
    for (int i = 0; i < 3; ++i) k.p[i] = s.kasner[i];
    return f(k);
  }
  if (s.name == "constant_density_star") return f(ConstantDensityStar{s.M, 0.0, s.R});
  if (s.name == "flrw") return f(make_flrw(s));
  if (s.name == "oppenheimer_snyder") return f(OppenheimerSnyder{s.M, 0.0, s.T0});
  if (s.name == "evolved_spherical") return f(EvolvedSpherical::from_table(s.evolved));
  throw std::runtime_error("unknown metric: " + s.name);
}

}  // namespace genrel
