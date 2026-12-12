// SPDX-License-Identifier: GPL-3.0-or-later
// Runtime selection of a compile-time metric type.
#pragma once
#include <stdexcept>
#include <string>

#include "genrel/metrics.hpp"

namespace genrel {

struct MetricSpec {
  std::string name = "kerr";  // minkowski | schwarzschild | kerr
  double M = 1.0, a = 0.0;
};

// Calls f(metric) with the concrete metric type named by spec.
template <class F>
decltype(auto) with_metric(const MetricSpec& s, F&& f) {
  if (s.name == "minkowski") return f(Minkowski{0.0, 0.0});
  if (s.name == "schwarzschild") return f(Schwarzschild{s.M, 0.0});
  if (s.name == "kerr") return f(Kerr{s.M, s.a});
  throw std::runtime_error("unknown metric: " + s.name);
}

}  // namespace genrel
