// SPDX-License-Identifier: GPL-3.0-or-later
// HDF5 trajectory files ("genrel-trajectories" schema, version 1).
//
//   /                      attrs: format, schema_version, units, coordinates,
//                                 scenario, title, metric, M, a
//   /trajectories/NNNNN    group per trajectory, attrs: label, kind
//                          ("timelike"|"null"), status, steps, rejected_steps,
//                          equatorial_crossings
//     state       [n, 8]   t, x, y, z, p_t, p_x, p_y, p_z  (uniform in t)
//     invariants  [n, 4]   H, E, L_z, Q  (Carter constant; meaningful for Kerr)
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "genrel/batch.hpp"
#include "genrel/dispatch.hpp"

namespace genrel {

struct TrajectoryFile {
  std::string scenario, title;
  MetricSpec metric;
  std::vector<Trajectory> trajectories;
};

// `inv` computes the invariants written next to each state; when empty, the
// metric named in f.metric is used.
void write_trajectories(const std::string& path, const TrajectoryFile& f,
                        const std::function<Invariants(const double*)>& inv = {});
TrajectoryFile read_trajectories(const std::string& path);

}  // namespace genrel
