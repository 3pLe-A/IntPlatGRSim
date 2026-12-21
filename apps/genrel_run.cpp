// SPDX-License-Identifier: GPL-3.0-or-later
// genrel_run: integrate a built-in scenario on the GPU (or CPU) and write HDF5.
//
//   genrel_run list
//   genrel_run <scenario|all> [--outdir DIR] [--host]
//   genrel_run bench [--n N] [--tmax T] [--cpu-n N]
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "genrel/fields.hpp"
#include "genrel/io.hpp"
#include "scenarios.hpp"

using namespace genrel;

namespace {

template <class Space>
std::vector<Trajectory> run(const Scenario& s, double* sec) {
  return with_metric(s.metric, [&](const auto& m) { return run_batch<Space>(m, s.input, s.cfg, sec); });
}

void summarize(const Scenario& s, const std::vector<Trajectory>& tr) {
  with_metric(s.metric, [&](const auto& m) {
    std::printf("  %-48s %-11s %9s %10s %10s %10s\n", "trajectory", "status", "steps", "max|dH|", "max|dLz|",
                "max|dQ|");
    for (const auto& t : tr) {
      if (t.samples.empty()) continue;
      const Invariants I0 = invariants(m, t.samples.front().data());
      double dH = 0, dL = 0, dQ = 0;
      for (const auto& y : t.samples) {
        const Invariants I = invariants(m, y.data());
        dH = std::max(dH, std::abs(I.H - I0.H));
        dL = std::max(dL, std::abs(I.Lz - I0.Lz));
        dQ = std::max(dQ, std::abs(I.Q - I0.Q));
      }
      std::printf("  %-48s %-11s %9ld %10.2e %10.2e %10.2e\n", t.label.c_str(), status_name(t.status), t.steps, dH,
                  dL, dQ);
    }
    return 0;
  });
}

int run_scenario(const std::string& name, const std::string& outdir, bool host) {
  Scenario s = make_scenario(name);
  double sec = 0;
  auto tr = host ? run<Kokkos::DefaultHostExecutionSpace>(s, &sec) : run<Kokkos::DefaultExecutionSpace>(s, &sec);
  std::printf("%s: %zu trajectories in %.3f s on %s\n", name.c_str(), tr.size(), sec,
              host ? Kokkos::DefaultHostExecutionSpace::name() : Kokkos::DefaultExecutionSpace::name());
  summarize(s, tr);
  TrajectoryFile f{s.name, s.title, s.metric, std::move(tr), {}};
  const std::string mn = s.metric.name;
  if (mn == "schwarzschild" || mn == "kerr" || mn == "schwarzschild_de_sitter" || mn == "constant_density_star")
    with_metric(s.metric, [&](const auto& m) {
      const SpecialSurfaces S = special_surfaces(m, 40, 91);
      f.surfaces.theta = S.theta;
      f.surfaces.horizon = S.horizon;
      f.surfaces.ergo = S.ergo;
      f.surfaces.photon_pro = S.photon_pro;
      f.surfaces.photon_retro = S.photon_retro;
      f.surfaces.isco_pro = S.isco_pro;
      f.surfaces.isco_retro = S.isco_retro;
      return 0;
    });
  std::filesystem::create_directories(outdir);
  const std::string path = outdir + "/" + name + ".h5";
  write_trajectories(path, f);
  std::printf("  wrote %s\n", path.c_str());
  return 0;
}

int bench(int n, int cpu_n, double tmax) {
  Scenario g = make_benchmark(n, tmax);
  double tg = 0;
  auto tr = run<Kokkos::DefaultExecutionSpace>(g, &tg);  // warm-up
  tr = run<Kokkos::DefaultExecutionSpace>(g, &tg);
  long steps = 0;
  for (auto& t : tr) steps += t.steps;
  std::printf("GPU  (%s): %d geodesics to t = %.0f M in %.3f s  -> %.3g geodesics/s, %.3g steps/s\n",
              Kokkos::DefaultExecutionSpace::name(), n, tmax, tg, n / tg, steps / tg);
  Scenario c = make_benchmark(cpu_n, tmax);
  double tc = 0;
  auto tcpu = run<Kokkos::DefaultHostExecutionSpace>(c, &tc);
  long csteps = 0;
  for (auto& t : tcpu) csteps += t.steps;
  std::printf("CPU  (%s, %d threads): %d geodesics in %.3f s  -> %.3g geodesics/s, %.3g steps/s\n",
              Kokkos::DefaultHostExecutionSpace::name(), Kokkos::DefaultHostExecutionSpace().concurrency(), cpu_n,
              tc, cpu_n / tc, csteps / tc);
  std::printf("speed-up GPU / CPU (steps per second): %.1fx\n", (steps / tg) / (csteps / tc));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 2 || !std::strcmp(argv[1], "list")) {
    std::printf("scenarios:");
    for (auto& n : scenario_names()) std::printf(" %s", n.c_str());
    std::printf("\nusage: genrel_run <scenario|all> [--outdir DIR] [--host] | bench [--n N] [--cpu-n N] [--tmax T]\n");
    return 0;
  }
  std::string what = argv[1], outdir = ".";
  bool host = false;
  int n = 1 << 17, cpu_n = 1 << 13;
  double tmax = 300;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--outdir" && i + 1 < argc) outdir = argv[++i];
    else if (a == "--host") host = true;
    else if (a == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
    else if (a == "--cpu-n" && i + 1 < argc) cpu_n = std::atoi(argv[++i]);
    else if (a == "--tmax" && i + 1 < argc) tmax = std::atof(argv[++i]);
  }
  try {
    if (what == "bench") return bench(n, cpu_n, tmax);
    if (what == "all") {
      for (auto& s : scenario_names()) run_scenario(s, outdir, host);
      return 0;
    }
    return run_scenario(what, outdir, host);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
