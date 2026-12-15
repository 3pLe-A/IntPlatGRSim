// SPDX-License-Identifier: GPL-3.0-or-later
// Physics checks of the CLASS-backed perturbation layer: genrel_class_tests <name>.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "genrel/perturbations.hpp"

using namespace genrel::cosmo;
static int g_fail = 0;
static void check(const char* what, double v, double ref, double tol) {
  const bool ok = std::abs(v - ref) <= tol;
  std::printf("  [%s] %-58s value %.10g  ref %.10g  |diff| %.2e (tol %.1e)\n", ok ? " ok " : "FAIL", what, v, ref,
              std::abs(v - ref), tol);
  if (!ok) ++g_fail;
}
static const std::vector<double>& col(const Table& t, const std::string& n) {
  for (size_t i = 0; i < t.names.size(); ++i)
    if (t.names[i] == n) return t.columns[i];
  std::string all;
  for (auto& s : t.names) all += s + " | ";
  throw std::runtime_error("no column " + n + " in: " + all);
}

// genrel's own Friedmann solver against CLASS's background for one shared parameter set.
static void background() {
  for (auto [ok, w0, wa] : {std::tuple{0.0, -1.0, 0.0}, {0.02, -1.0, 0.0}, {0.0, -0.9, 0.2}}) {
    Params p;
    p.Ok = ok;
    p.w0 = w0;
    p.wa = wa;
    p.set_radiation_from_Tcmb();
    PerturbationOptions o;
    o.cmb = o.matter = false;
    Perturbations c(p, o);
    Background b(p);
    // CLASS defines Omega_cdm, Omega_b, photons and ur separately; Om = b + cdm in both codes.
    double wH = 0, wD = 0;
    for (double z : {0.0, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0, 1100.0}) {
      wH = std::max(wH, std::abs(c.H(z) / b.H(1 / (1 + z)) - 1));
      if (z > 0) wD = std::max(wD, std::abs(c.angular_diameter_distance(z) / b.angular_diameter_distance(z) - 1));
    }
    std::printf("  Ok = %g, w0 = %g, wa = %g\n", ok, w0, wa);
    check("max rel. difference in H(z), z = 0..1100", wH, 0, 1e-5);
    check("max rel. difference in D_A(z), z = 0.1..1100", wD, 0, 1e-5);
    check("age ratio", c.age_Gyr() / b.age_Gyr(), 1, 1e-5);
  }
}

// Flat matter + radiation universe: the growing mode is exactly D = a + (2/3) a_eq (Meszaros),
// which is the Einstein-de Sitter law D = a once a >> a_eq.
static void eds_growth() {
  Params p;
  p.H0 = 100;
  p.set_radiation_from_Tcmb();
  p.Om = 1.0 - p.Or;
  PerturbationOptions o;
  o.cmb = o.matter = false;
  Perturbations c(p, o);
  const double q = 2.0 / 3.0 * p.Or / p.Om;
  double w = 0, wf = 0, we = 0;
  for (double z : {0.5, 1.0, 5.0, 20.0, 50.0, 1000.0}) {
    const double a = 1 / (1 + z);
    w = std::max(w, std::abs(c.growth_D(z) / ((a + q) / (1 + q)) - 1));
    wf = std::max(wf, std::abs(c.growth_f(z) - a / (a + q)));
    if (z <= 5) we = std::max(we, std::abs(c.growth_D(z) / a - 1));
  }
  check("max rel. deviation of D from a + (2/3) a_eq, z <= 1000", w, 0, 1e-4);
  check("max |f - a/(a + (2/3) a_eq)|, z <= 1000", wf, 0, 1e-4);
  check("Einstein-de Sitter limit: max |D/a - 1|, z <= 5", we, 0, 5 * q * 1.05);
}

// Scale-invariant spectrum, ordinary Sachs-Wolfe term only: l(l+1)C_l = const at low l.
static void sachs_wolfe() {
  Params p;
  p.ns = 1.0;
  p.set_radiation_from_Tcmb();
  PerturbationOptions o;
  o.matter = false;
  o.lmax = 200;
  o.extra = {{"output", "tCl"}, {"lensing", "no"}, {"temperature contributions", "tsw"},
             {"reio_parametrization", "reio_none"}, {"tau_reio", "-"}};
  Perturbations c(p, o);
  const Spectra s = c.cl(false);
  double lo = 1e300, hi = 0;
  for (size_t i = 0; i < s.ell.size() && s.ell[i] <= 10; ++i) {
    const double d = s.ell[i] * (s.ell[i] + 1) * s.tt[i];
    lo = std::min(lo, d);
    hi = std::max(hi, d);
    std::printf("    l = %2.0f  l(l+1)C_l/2pi = %.4e\n", s.ell[i], d / 6.283185307);
  }
  check("Sachs-Wolfe plateau: (max-min)/mean of l(l+1)C_l, 2 <= l <= 10", 2 * (hi - lo) / (hi + lo), 0, 0.10);
}

// The Bardeen potentials are gauge invariant: compute them from the synchronous metric
// (h, eta) and compare with the Newtonian-gauge run of the same modes.
static void gauge() {
  Params p;
  p.set_radiation_from_Tcmb();
  PerturbationOptions o;
  o.cmb = false;
  o.matter = true;
  o.kmax = 1;
  o.k_output = {0.001, 0.01, 0.1};
  // CLASS's default output is too sparse at late times (steps of ~4000 Mpc) for interpolation.
  o.extra = {{"perturbations_sampling_stepsize", "0.01"}, {"radiation_streaming_approximation", "3"},
             {"ur_fluid_approximation", "3"}, {"l_max_g", "50"}, {"l_max_ur", "50"}, {"l_max_pol_g", "50"},
             {"tol_perturbations_integration", "1e-7"}};
  PerturbationOptions n = o;
  n.gauge = "newtonian";
  Perturbations cs(p, o), cn(p, n);
  const auto ms = cs.modes(), mn = cn.modes();
  for (size_t i = 0; i < ms.size(); ++i) {
    const auto &ts = col(ms[i], "tau [Mpc]"), &fs = col(ms[i], "phi"), &tn = col(mn[i], "tau [Mpc]"), &fn = col(mn[i], "phi");
    double w = 0, scale = 0;
    for (double v : fn) scale = std::max(scale, std::abs(v));
    for (size_t j = 0; j < ts.size(); ++j) {
      if (ts[j] < tn.front() * 1.5 || ts[j] < 1.0 || ts[j] > tn.back()) continue;
      const size_t k = std::clamp<size_t>(std::upper_bound(tn.begin(), tn.end(), ts[j]) - tn.begin(), 1, tn.size() - 1);
      const double u = (ts[j] - tn[k - 1]) / (tn[k] - tn[k - 1]);
      w = std::max(w, std::abs(fs[j] - (fn[k - 1] * (1 - u) + fn[k] * u)) / scale);
    }
    char what[96];
    std::snprintf(what, sizeof what, "Bardeen Phi, synchronous vs Newtonian, k = %g /Mpc", o.k_output[i]);
    check(what, w, 0, 1e-4);
  }
  check("sigma8 ratio between gauges", cs.sigma8() / cn.sigma8(), 1, 1e-3);
}

// Planck 2018 (TT,TE,EE+lowE+lensing) best fit with one 0.06 eV neutrino.
static void planck() {
  Params p;
  p.H0 = 67.36;
  p.Obh2 = 0.02237;
  const double h2 = 0.6736 * 0.6736;
  p.Om = (0.02237 + 0.1200) / h2;  // baryons + CDM; the massive neutrino is added through `extra`
  p.ns = 0.9649;
  p.As = 2.100e-9;
  p.tau_reio = 0.0544;
  PerturbationOptions o;
  o.extra = {{"N_ur", "2.0328"}, {"N_ncdm", "1"}, {"m_ncdm", "0.06"}};
  Perturbations c(p, o);
  check("sigma8 (Planck 2018: 0.811 +- 0.006)", c.sigma8(), 0.811, 0.003);
  check("100 theta_* (Planck 2018: 1.0411 +- 0.0003)", c.theta_star_100(), 1.0411, 0.0003);
  check("r_drag [Mpc] (Planck 2018: 147.09 +- 0.26)", c.rs_drag(), 147.09, 0.26);
  std::printf("  f sigma8(z=0) = %.4f, f sigma8(0.5) = %.4f, CLASS %s\n", c.growth_f(0) * c.sigma8(0),
              c.growth_f(0.5) * c.sigma8(0.5), Perturbations::class_version().c_str());
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string t = argv[i];
    std::printf("== %s\n", argv[i]);
    try {
      if (t == "background") background();
      else if (t == "eds_growth") eds_growth();
      else if (t == "sachs_wolfe") sachs_wolfe();
      else if (t == "gauge") gauge();
      else if (t == "planck") planck();
      else return 2;
    } catch (const std::exception& e) {
      std::printf("  [FAIL] exception: %s\n", e.what());
      ++g_fail;
    }
  }
  std::printf(g_fail ? "FAILED\n" : "all checks passed\n");
  return g_fail ? 1 : 0;
}
