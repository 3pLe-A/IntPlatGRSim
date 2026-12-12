// SPDX-License-Identifier: GPL-3.0-or-later
// Built-in test-particle scenarios around a Kerr (or Schwarzschild) black hole.
#pragma once
#include <string>
#include <vector>

#include "genrel/batch.hpp"
#include "genrel/dispatch.hpp"

namespace genrel {

struct Scenario {
  std::string name, title;
  MetricSpec metric;
  BatchInput input;
  IntegratorConfig cfg;
};

std::vector<std::string> scenario_names();
Scenario make_scenario(const std::string& name);

// A grid of massive particles thrown past the hole, used for benchmarks.
Scenario make_benchmark(int n, double t_max);

}  // namespace genrel
