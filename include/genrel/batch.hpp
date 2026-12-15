// SPDX-License-Identifier: GPL-3.0-or-later
// Many geodesics in parallel: one Kokkos thread per trajectory, on any
// execution space (CUDA on the GPU, OpenMP/Serial on the CPU).
#pragma once
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "genrel/geodesic.hpp"
#include "genrel/initial_data.hpp"

namespace genrel {

struct Trajectory {
  std::string label;
  double mu2 = 1;  // 1 timelike, 0 null
  int status = kRunning;
  long steps = 0, rejected = 0;
  int equatorial_crossings = 0;
  std::vector<State> samples;
  std::vector<std::array<double, 3>> vectors;  // optional per-sample vector (e.g. gyroscope spin)
  std::vector<double> radius;                  // optional per-sample body radius (drawn as a sphere)
};

struct BatchInput {
  std::vector<State> y0;
  std::vector<std::string> labels;
  std::vector<double> mu2;
  void add(const State& y, const std::string& label, double m2) {
    y0.push_back(y);
    labels.push_back(label);
    mu2.push_back(m2);
  }
};

template <class Space>
struct SampleSinkView {
  Kokkos::View<double***, typename Space::memory_space> out;
  int traj;
  KOKKOS_INLINE_FUNCTION void operator()(int k, const double* s) const {
    for (int i = 0; i < kStateSize; ++i) out(traj, k, i) = s[i];
  }
};

// Integrate all trajectories of `in` on execution space Space.  Returns the
// trajectories with their uniformly sampled states; `seconds` receives the
// kernel wall time (excluding transfers).
template <class Space, class Metric>
std::vector<Trajectory> run_batch(const Metric& m, const BatchInput& in, IntegratorConfig cfg,
                                  double* seconds = nullptr) {
  using mem = typename Space::memory_space;
  auto need = [](bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(std::string("integrate: ") + why);
  };
  need(cfg.rtol > 0 && cfg.atol >= 0 && std::isfinite(cfg.rtol) && std::isfinite(cfg.atol), "rtol must be > 0 and atol >= 0");
  need(cfg.h0 > 0 && cfg.hmin > 0 && cfg.hmax > 0, "h0, hmin and hmax must be positive");
  need(!std::isnan(cfg.t_max) && cfg.r_escape > 0 && cfg.lambda_max > 0, "t_max, r_escape and lambda_max must be valid numbers");
  need(cfg.max_steps > 0 && cfg.max_samples >= 0, "max_steps must be > 0 and max_samples >= 0");
  need(cfg.max_samples <= 1 || (cfg.dt_sample > 0 && std::isfinite(cfg.dt_sample)), "dt_sample must be positive");
  for (const State& s : in.y0)
    for (double v : s) need(std::isfinite(v), "initial states must be finite numbers");
  // Step limits are lengths: scale them with the mass so that the same orbit costs the same in any unit.
  if (m.M > 0 && m.M != 1) {
    cfg.h0 *= m.M;
    cfg.hmin *= m.M;
    cfg.hmax *= m.M;
    cfg.hfloor *= m.M;
  }
  const int n = static_cast<int>(in.y0.size());
  const int ns = cfg.max_samples;
  Kokkos::View<double**, mem> y("y", n, kStateSize);
  Kokkos::View<double***, mem> samples("samples", n, ns, kStateSize);
  Kokkos::View<int**, mem> info("info", n, 4);  // status, samples, eq crossings
  Kokkos::View<long**, mem> counts("counts", n, 2);
  auto yh = Kokkos::create_mirror_view(y);
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < kStateSize; ++k) yh(i, k) = in.y0[i][k];
  Kokkos::deep_copy(y, yh);

  Kokkos::fence();
  Kokkos::Timer timer;
  Kokkos::parallel_for(
      "genrel::integrate", Kokkos::RangePolicy<Space>(0, n), KOKKOS_LAMBDA(const int i) {
        double s[kStateSize];
        for (int k = 0; k < kStateSize; ++k) s[k] = y(i, k);
        SampleSinkView<Space> sink{samples, i};
        const IntegrationResult r = integrate_geodesic(m, s, cfg, sink);
        for (int k = 0; k < kStateSize; ++k) y(i, k) = s[k];
        info(i, 0) = r.status;
        info(i, 1) = r.samples;
        info(i, 2) = r.equatorial_crossings;
        counts(i, 0) = r.steps;
        counts(i, 1) = r.rejected;
      });
  Kokkos::fence();
  if (seconds) *seconds = timer.seconds();

  auto sh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), samples);
  auto ih = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), info);
  auto ch = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
  std::vector<Trajectory> out(n);
  for (int i = 0; i < n; ++i) {
    Trajectory& t = out[i];
    t.label = i < (int)in.labels.size() ? in.labels[i] : std::to_string(i);
    t.mu2 = i < (int)in.mu2.size() ? in.mu2[i] : 1.0;
    t.status = ih(i, 0);
    t.equatorial_crossings = ih(i, 2);
    t.steps = ch(i, 0);
    t.rejected = ch(i, 1);
    t.samples.resize(ih(i, 1));
    for (int k = 0; k < ih(i, 1); ++k)
      for (int c = 0; c < kStateSize; ++c) t.samples[k][c] = sh(i, k, c);
  }
  return out;
}

}  // namespace genrel
