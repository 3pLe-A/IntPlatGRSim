// SPDX-License-Identifier: GPL-3.0-or-later
// genrel_fields: tidal tendex / frame-drag vortex lines and gyroscope precession,
// written as genrel trajectory files for genrel_render.
//
//   genrel_fields tendex out.h5 [--a 0.9]     tendex lines (E_ij eigenvectors) + horizon tendicity
//   genrel_fields vortex out.h5 [--a 0.9]     vortex lines (B_ij eigenvectors) + horizon vorticity
//   genrel_fields gyro   out.h5 [--a 0.9]     gyroscope spin along an inclined eccentric Kerr orbit
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "genrel/fields.hpp"
#include "genrel/initial_data.hpp"
#include "genrel/io.hpp"
#include "genrel/kerr.hpp"

using namespace genrel;

namespace {

constexpr double kPi = 3.14159265358979323846;

// ZAMO 4-velocity (u_mu = -alpha dt) at x.
template <class Metric>
void zamo_u(const Metric& m, const double* x, double u[4]) {
  double gi[4][4];
  m.inverse(x, gi);
  for (int i = 0; i < 4; ++i) u[i] = -gi[i][0];
}

// Eigenvector k of E (tendex) or B (vortex) as a Euclidean unit coordinate direction.
template <class Metric>
bool field_dir(const Metric& m, const double* x, bool magnetic, int k, double out[3], double& eigval) {
  double u[4];
  zamo_u(m, x, u);
  const Mat4 e = spherical_tetrad(m, x, u);
  Mat3 E, B;
  weyl_EB(m, x, e, E, B);
  double w[3], V[3][3];
  eig3(magnetic ? B : E, w, V);
  eigval = w[k];
  double v[3] = {0, 0, 0};
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) v[i] += V[j][k] * e[j + 1][i + 1];
  const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (!(n > 0)) return false;
  for (int i = 0; i < 3; ++i) out[i] = v[i] / n;
  return true;
}

template <class Metric>
Trajectory trace_line(const Metric& m, const double seed[3], bool magnetic, int k, double sign, const std::string& label,
                      double rstop_in, double rstop_out) {
  Trajectory t;
  t.label = label;
  t.mu2 = 1;
  double x[4] = {0, seed[0], seed[1], seed[2]}, prev[3] = {0, 0, 0}, s = 0, w;
  field_dir(m, x, magnetic, k, prev, w);
  for (int i = 0; i < 3; ++i) prev[i] *= sign;
  const double ds = 0.025;
  for (int n = 0; n < 900; ++n) {
    State st{};
    st[0] = s;
    for (int i = 0; i < 3; ++i) st[1 + i] = x[1 + i];
    t.samples.push_back(st);
    double d1[3], d2[3];
    if (!field_dir(m, x, magnetic, k, d1, w)) break;
    if (d1[0] * prev[0] + d1[1] * prev[1] + d1[2] * prev[2] < 0) for (double& v : d1) v = -v;
    double xm[4] = {0, x[1] + 0.5 * ds * d1[0], x[2] + 0.5 * ds * d1[1], x[3] + 0.5 * ds * d1[2]};
    if (!field_dir(m, xm, magnetic, k, d2, w)) break;
    if (d2[0] * d1[0] + d2[1] * d1[1] + d2[2] * d1[2] < 0) for (double& v : d2) v = -v;
    for (int i = 0; i < 3; ++i) { x[1 + i] += ds * d2[i]; prev[i] = d2[i]; }
    s += ds;
    const double r = m.radius(x), R = std::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    if (r < rstop_in || R > rstop_out) break;
  }
  t.status = kTimeLimit;
  return t;
}

template <class Metric>
SurfaceProfiles surfaces_with_normal_component(const Metric& m, bool magnetic) {
  const SpecialSurfaces S = special_surfaces(m, 20, 91);
  SurfaceProfiles P;
  P.theta = S.theta;
  P.horizon = S.horizon;
  P.ergo = S.ergo;
  P.photon_pro = S.photon_pro;
  P.photon_retro = S.photon_retro;
  P.isco_pro = S.isco_pro;
  P.isco_retro = S.isco_retro;
  const double rp = m.horizon_radius();
  for (size_t k = 0; k < S.theta.size(); ++k) {
    // Normal-normal component just outside the horizon, in the ZAMO frame.
    const double th = std::clamp(S.theta[k], 0.02, kPi - 0.02), r = 1.02 * rp, a = m.a;
    const double q = std::sqrt(r * r + a * a);
    const double x[4] = {0, q * std::sin(th), 0, r * std::cos(th)};
    double u[4];
    zamo_u(m, x, u);
    const Mat4 e = spherical_tetrad(m, x, u);
    Mat3 E, B;
    weyl_EB(m, x, e, E, B);
    P.tendicity.push_back(magnetic ? B[0][0] : E[0][0]);
  }
  return P;
}

int lines(const std::string& out, double a, bool magnetic) {
  const Kerr m{1.0, a};
  TrajectoryFile f;
  f.scenario = magnetic ? "vortex" : "tendex";
  f.title = magnetic ? "Frame-drag vortex lines of a Kerr black hole (a = 0.9 M)"
                     : "Tidal tendex lines of a Kerr black hole (a = 0.9 M)";
  f.metric.name = "kerr";
  f.metric.a = a;
  const double rp = m.horizon_radius();
  const int nseed = 36;
  const char* col[2] = {magnetic ? "#40e070" : "#ff4a35", magnetic ? "#c070ff" : "#4a78ff"};
  const char* nm[2] = {magnetic ? "clockwise vortex line (negative vorticity)" : "stretching tendex line (negative tendicity)",
                       magnetic ? "counter-clockwise vortex line (positive vorticity)" : "squeezing tendex line (positive tendicity)"};
  for (int fam = 0; fam < 2; ++fam) {
    const int k = fam == 0 ? 0 : 2;
    for (int i = 0; i < nseed; ++i) {
      const double zc = 1 - 2 * (i + 0.5) / nseed, rc = std::sqrt(1 - zc * zc), ph = i * 2.399963229728653 + fam;
      const double r0 = 1.5 * rp, q = std::sqrt(r0 * r0 + a * a);
      const double seed[3] = {q * rc * std::cos(ph), q * rc * std::sin(ph), r0 * zc};
      for (double sgn : {1.0, -1.0}) {
        const std::string lab = std::string(col[fam]) + " " + nm[fam];
        Trajectory t = trace_line(m, seed, magnetic, k, sgn, lab, 1.03 * rp, 9.0);
        if (t.samples.size() > 3) f.trajectories.push_back(std::move(t));
      }
    }
  }
  f.surfaces = surfaces_with_normal_component(m, magnetic);
  write_trajectories(out, f);
  std::printf("%s: %zu field lines\n", out.c_str(), f.trajectories.size());
  return 0;
}

int gyro(const std::string& out, double a) {
  const Kerr m{1.0, a};
  auto c = kerr::constants_continued(1, a, 7.0, 0.3, 50 * kPi / 180);
  if (!c) throw std::runtime_error("orbit not found");
  const State s = *state_from_constants(m, c->E, c->L, c->Q, 1, 7.0, kPi / 2, 0, +1, +1);
  double y[12];
  for (int i = 0; i < 8; ++i) y[i] = s[i];
  // Initial spin: the comoving frame's x-like direction, orthogonal to u.
  double gi[4][4], g[4][4], u[4];
  m.inverse(y, gi);
  m.lower(y, g);
  for (int i = 0; i < 4; ++i) { u[i] = 0; for (int j = 0; j < 4; ++j) u[i] += gi[i][j] * y[4 + j]; }
  const double c1[3] = {0, 0, 1}, c2[3] = {1, 0, 0}, c3[3] = {0, 1, 0};
  const Mat4 e = tetrad(m, y, u, c1, c2, c3);
  for (int i = 0; i < 4; ++i) { y[8 + i] = 0; for (int j = 0; j < 4; ++j) y[8 + i] += g[i][j] * e[1][j]; }
  auto f = [&](const double* yy, double* dy) { gyro_rhs(m, yy, dy); };
  Trajectory t;
  t.label = "Gyroscope on an inclined eccentric orbit (p = 7 M, e = 0.3, i = 50 deg)";
  t.mu2 = 1;
  double k1[12], y1[12], k7[12];
  f(y, k1);
  double h = 0.2, next = 0;
  const double T = 2500, dt = 0.5;
  auto record = [&](const double* yy) {
    State st;
    for (int i = 0; i < 8; ++i) st[i] = yy[i];
    double gii[4][4], S[4] = {0, 0, 0, 0};
    m.inverse(yy, gii);
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) S[i] += gii[i][j] * yy[8 + j];
    const double n = std::sqrt(S[1] * S[1] + S[2] * S[2] + S[3] * S[3]);
    t.samples.push_back(st);
    t.vectors.push_back({S[1] / n, S[2] / n, S[3] / n});
  };
  record(y);
  next = dt;
  while (y[0] < T) {
    const double err = dopri5_generic<12>(f, y, k1, h, y1, k7, 1e-11, 1e-13);
    if (!(err <= 1)) { h *= 0.5; continue; }
    while (next <= y1[0]) {  // linear interpolation onto the output grid (steps are short)
      const double w = (next - y[0]) / (y1[0] - y[0]);
      double yi[12];
      for (int i = 0; i < 12; ++i) yi[i] = y[i] + w * (y1[i] - y[i]);
      record(yi);
      next += dt;
    }
    for (int i = 0; i < 12; ++i) { y[i] = y1[i]; k1[i] = k7[i]; }
    h = std::min(h * std::min(5.0, 0.9 * std::pow(std::max(err, 1e-30), -0.2)), 0.5);
  }
  t.status = kTimeLimit;
  TrajectoryFile F;
  F.scenario = "gyroscope";
  F.title = "Gyroscope precession on a Kerr orbit: geodetic + Lense-Thirring (a = 0.9 M)";
  F.metric.name = "kerr";
  F.metric.a = a;
  F.trajectories.push_back(std::move(t));
  write_trajectories(out, F);
  std::printf("%s: %zu samples\n", out.c_str(), F.trajectories[0].samples.size());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 3) {
    std::fprintf(stderr, "usage: genrel_fields tendex|vortex|gyro out.h5 [--a A]\n");
    return 1;
  }
  const std::string mode = argv[1], out = argv[2];
  double a = 0.9;
  for (int i = 3; i + 1 < argc; i += 2)
    if (std::string(argv[i]) == "--a") a = std::atof(argv[i + 1]);
  try {
    if (mode == "tendex") return lines(out, a, false);
    if (mode == "vortex") return lines(out, a, true);
    if (mode == "gyro") return gyro(out, a);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 1;
}
