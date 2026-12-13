// SPDX-License-Identifier: GPL-3.0-or-later
// Runtime selection of a compile-time metric type.
#pragma once
#include <stdexcept>
#include <string>

#include "genrel/cosmology.hpp"
#include "genrel/metrics.hpp"

namespace genrel {

struct MetricSpec {
  // minkowski | schwarzschild | kerr | schwarzschild_de_sitter | kasner |
  // constant_density_star | flrw
  std::string name = "kerr";
  double M = 1.0, a = 0.0;
  double Lambda = 0.0;                                   // schwarzschild_de_sitter
  double R = 0.0;                                        // constant_density_star
  double kasner[3] = {-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};  // kasner exponents
  cosmo::Params cosmo;                                   // flrw
  double t_min = 0.0, t_max = 0.0;                       // flrw table range (Mpc)
};

inline cosmo::FLRW make_flrw(const MetricSpec& s) {
  const cosmo::Background bg(s.cosmo);
  return cosmo::FLRW::from_background(bg, s.t_min, s.t_max);
}

// Calls f(metric) with the concrete metric type named by spec.
template <class F>
decltype(auto) with_metric(const MetricSpec& s, F&& f) {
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
  throw std::runtime_error("unknown metric: " + s.name);
}

}  // namespace genrel
