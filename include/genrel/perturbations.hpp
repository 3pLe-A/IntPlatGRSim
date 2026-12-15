// SPDX-License-Identifier: GPL-3.0-or-later
// Linear cosmological perturbations, CMB and matter spectra through CLASS
// (LGPL-3.0; please cite Blas, Lesgourgues & Tram 2011, arXiv:1104.2933).
// This header does not expose any CLASS type.  Units: k in 1/Mpc, P(k) in Mpc^3,
// C_l dimensionless (multiply by Tcmb^2 for temperature units).
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "genrel/cosmology.hpp"

namespace genrel::cosmo {

struct PerturbationOptions {
  bool cmb = true;                      // TT, TE, EE, BB, lensing potential
  bool matter = true;                   // P(k, z), sigma8
  bool transfers = false;               // density/velocity transfer functions
  int lmax = 2600;
  double kmax = 10.0;                   // 1/Mpc, for P(k)
  double zmax = 3.0;                    // largest redshift of P(k, z) and transfers
  std::string nonlinear = "";           // "", "halofit" or "hmcode"
  std::string gauge = "synchronous";    // or "newtonian"
  std::vector<double> k_output;         // 1/Mpc: store the time evolution of these modes
  std::map<std::string, std::string> extra;  // further CLASS input, overrides the above
};

struct Spectra {
  std::vector<double> ell, tt, te, ee, bb, pp;
};

struct Table {  // column names and rows
  std::vector<std::string> names;
  std::vector<std::vector<double>> columns;
};

class Perturbations {
 public:
  Perturbations(const Params& p, const PerturbationOptions& o = {});
  ~Perturbations();
  Perturbations(const Perturbations&) = delete;
  Perturbations& operator=(const Perturbations&) = delete;

  Spectra cl(bool lensed = true) const;
  std::vector<double> pk(const std::vector<double>& k, double z, bool nonlinear = false) const;
  double sigma8(double z = 0) const;
  double growth_D(double z) const;  // normalised to D(0) = 1
  double growth_f(double z) const;  // dlnD/dlna
  double H(double z) const;         // 1/Mpc
  double comoving_distance(double z) const;
  double angular_diameter_distance(double z) const;
  double age_Gyr() const;
  double theta_star_100() const;
  double rs_drag() const;           // Mpc
  double z_star() const;
  Table transfer(double z) const;   // needs options.transfers
  std::vector<Table> modes() const; // one table per options.k_output entry
  static std::string class_version();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace genrel::cosmo
