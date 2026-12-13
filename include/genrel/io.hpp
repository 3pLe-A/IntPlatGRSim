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
//     vector      [n, 3]   optional per-sample vector (gyroscope spin direction)
//     radius      [n, 1]   optional per-sample body radius (black-hole horizons)
//   /strain_modes          optional: t [n], lm [k, 2], re/im [k, n]; attr r_max
//   /inset                 optional: t, data, model [n]; attrs t_unit, t_ref, label
//   /surfaces              optional: theta, horizon, ergo [ntheta] (Cartesian distance),
//                          tendicity [ntheta]; attrs photon_pro/retro, isco_pro/retro
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "genrel/batch.hpp"
#include "genrel/dispatch.hpp"

namespace genrel {

struct SurfaceProfiles {  // see genrel/fields.hpp special_surfaces()
  std::vector<double> theta, horizon, ergo;
  double photon_pro = 0, photon_retro = 0, isco_pro = 0, isco_retro = 0;
  std::vector<double> tendicity;  // optional: horizon tendicity E_NN(theta)
  bool empty() const { return theta.empty(); }
};

// Far-zone strain modes r h_lm / M on a time grid in units of M (for strain-field rendering).
struct StrainModes {
  std::vector<double> t;
  std::vector<int> l, m;
  std::vector<std::vector<double>> re, im;  // [mode][time]
  std::vector<double> ylm_eq;               // -2Y_lm(pi/2, 0) for each mode (real)
  double r_max = 0;                         // radius of the rendered field (M)
  bool empty() const { return t.empty(); }
};

// 2D inset: e.g. whitened detector data and the best-fit waveform, time in seconds;
// t_unit converts animation time (M) to seconds and t_ref aligns the two clocks.
struct Inset {
  std::vector<double> t, data, model;
  std::vector<std::vector<double>> curves;  // optional extra curves (e.g. one per detector)
  std::vector<std::string> curve_names;
  double t_unit = 0, t_ref = 0;
  std::string label;
  bool empty() const { return t.empty(); }
};

struct TrajectoryFile {
  std::string scenario, title;
  MetricSpec metric;
  std::vector<Trajectory> trajectories;
  SurfaceProfiles surfaces;
  StrainModes strain;
  Inset inset;
};

// `inv` computes the invariants written next to each state; when empty, the
// metric named in f.metric is used.
void write_trajectories(const std::string& path, const TrajectoryFile& f,
                        const std::function<Invariants(const double*)>& inv = {});
TrajectoryFile read_trajectories(const std::string& path);

}  // namespace genrel
