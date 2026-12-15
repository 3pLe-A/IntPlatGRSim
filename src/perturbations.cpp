// SPDX-License-Identifier: GPL-3.0-or-later
#include "genrel/perturbations.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "class.h"  // CLASS (LGPL-3.0)

namespace genrel::cosmo {

namespace {
std::string num(double v) {
  char b[40];
  std::snprintf(b, sizeof b, "%.17g", v);
  return b;
}
std::vector<std::string> split_titles(const char* t) {  // tab-separated
  std::vector<std::string> out;
  std::stringstream ss(t);
  for (std::string s; std::getline(ss, s, '\t');)
    if (!s.empty()) out.push_back(s);
  return out;
}
}  // namespace

struct Perturbations::Impl {
  file_content fc{};
  precision pr{};
  background ba{};
  thermodynamics th{};
  perturbations pt{};
  primordial pm{};
  fourier fo{};
  ::transfer tr{};
  harmonic hr{};
  lensing le{};
  distortions sd{};
  output op{};
  int stage = 0;  // how many modules were initialised

  void fail(const char* where, const char* msg) {
    const std::string m = std::string("CLASS ") + where + ": " + msg;
    release();
    throw std::runtime_error(m);
  }
  void release() {  // free in reverse order of initialisation
    if (stage >= 9) lensing_free(&le);
    if (stage >= 8) harmonic_free(&hr);
    if (stage >= 7) transfer_free(&tr);
    if (stage >= 6) fourier_free(&fo);
    if (stage >= 5) primordial_free(&pm);
    if (stage >= 4) perturbations_free(&pt);
    if (stage >= 3) thermodynamics_free(&th);
    if (stage >= 2) background_free(&ba);
    if (stage >= 1) parser_free(&fc);
    stage = 0;
  }
  std::vector<double> bg(double z) {
    std::vector<double> v(ba.bg_size);
    int last = 0;
    if (background_at_z(&ba, z, long_info, inter_normal, &last, v.data()) == _FAILURE_)
      throw std::runtime_error(std::string("CLASS background: ") + ba.error_message);
    return v;
  }
  // (line-of-sight distance) / (transverse comoving distance); 1 in a flat universe.
  double curvature_ratio(const std::vector<double>& v) const {
    return v[ba.index_bg_conf_distance] * v[ba.index_bg_a] / v[ba.index_bg_ang_distance];
  }
};

Perturbations::Perturbations(const Params& p, const PerturbationOptions& o) : impl_(new Impl) {
  const double h = p.H0 / 100, Ob = p.Obh2 / (h * h), Oc = p.Om - Ob;
  if (Oc <= 0) throw std::invalid_argument("Om must exceed the baryon density Obh2 / h^2");
  std::map<std::string, std::string> in;
  in["H0"] = num(p.H0);
  in["T_cmb"] = num(p.Tcmb);
  in["N_ur"] = num(p.Neff);
  in["Omega_b"] = num(Ob);
  in["Omega_cdm"] = num(Oc);
  in["Omega_k"] = num(p.Ok);
  if (p.w0 != -1 || p.wa != 0) {
    in["Omega_Lambda"] = "0";
    in["w0_fld"] = num(p.w0);
    in["wa_fld"] = num(p.wa);
  }
  in["n_s"] = num(p.ns);
  in["A_s"] = num(p.As);
  in["tau_reio"] = num(p.tau_reio);
  std::string out;
  if (o.cmb) out += "tCl,pCl,lCl,";
  if (o.matter) out += "mPk,";
  if (o.transfers) out += "mTk,vTk,";
  if (!out.empty()) {
    out.pop_back();
    in["output"] = out;
  }
  if (o.cmb) {
    in["lensing"] = "yes";
    in["l_max_scalars"] = std::to_string(o.lmax);
  }
  if (o.matter || o.transfers) {
    in["P_k_max_1/Mpc"] = num(o.kmax);
    in["z_max_pk"] = num(o.zmax);
  }
  if (!o.nonlinear.empty()) in["non_linear"] = o.nonlinear;
  if (!out.empty()) in["gauge"] = o.gauge;  // background-only runs do not read it
  if (!o.k_output.empty()) {
    std::string ks;
    for (double k : o.k_output) ks += (ks.empty() ? "" : ",") + num(k);
    in["k_output_values"] = ks;
  }
  for (auto& [k, v] : o.extra) {
    if (v == "-") in.erase(k);  // "-" removes a default
    else in[k] = v;
  }

  Impl& c = *impl_;
  ErrorMsg err;
  if (parser_init(&c.fc, int(in.size()), const_cast<char*>("genrel"), err) == _FAILURE_) c.fail("parser", err);
  c.stage = 1;
  int i = 0;
  for (auto& [k, v] : in) {
    std::snprintf(c.fc.name[i], sizeof c.fc.name[i], "%s", k.c_str());
    if (v.size() >= sizeof c.fc.value[i]) c.fail("input", ("value too long: " + k).c_str());
    std::snprintf(c.fc.value[i], sizeof c.fc.value[i], "%s", v.c_str());
    c.fc.read[i++] = _FALSE_;
  }
  if (input_read_from_file(&c.fc, &c.pr, &c.ba, &c.th, &c.pt, &c.tr, &c.pm, &c.hr, &c.fo, &c.le, &c.sd, &c.op, err) ==
      _FAILURE_)
    c.fail("input", err);
  for (i = 0; i < c.fc.size; ++i)  // CLASS ignores unknown names silently; a typo must not
    if (c.fc.read[i] == _FALSE_) {
      const std::string m = std::string("parameter not used by CLASS: ") + c.fc.name[i];
      c.fail("input", m.c_str());
    }
  if (background_init(&c.pr, &c.ba) == _FAILURE_) c.fail("background", c.ba.error_message);
  c.stage = 2;
  if (thermodynamics_init(&c.pr, &c.ba, &c.th) == _FAILURE_) c.fail("thermodynamics", c.th.error_message);
  c.stage = 3;
  if (perturbations_init(&c.pr, &c.ba, &c.th, &c.pt) == _FAILURE_) c.fail("perturbations", c.pt.error_message);
  c.stage = 4;
  if (primordial_init(&c.pr, &c.pt, &c.pm) == _FAILURE_) c.fail("primordial", c.pm.error_message);
  c.stage = 5;
  if (fourier_init(&c.pr, &c.ba, &c.th, &c.pt, &c.pm, &c.fo) == _FAILURE_) c.fail("fourier", c.fo.error_message);
  c.stage = 6;
  if (transfer_init(&c.pr, &c.ba, &c.th, &c.pt, &c.fo, &c.tr) == _FAILURE_) c.fail("transfer", c.tr.error_message);
  c.stage = 7;
  if (harmonic_init(&c.pr, &c.ba, &c.pt, &c.pm, &c.fo, &c.tr, &c.hr) == _FAILURE_) c.fail("harmonic", c.hr.error_message);
  c.stage = 8;
  if (lensing_init(&c.pr, &c.pt, &c.hr, &c.fo, &c.le) == _FAILURE_) c.fail("lensing", c.le.error_message);
  c.stage = 9;
}

Perturbations::~Perturbations() {
  if (impl_) impl_->release();
}

std::string Perturbations::class_version() { return _VERSION_; }

Spectra Perturbations::cl(bool lensed) const {
  Impl& c = *impl_;
  if (c.pt.has_cls == _FALSE_) throw std::runtime_error("no C_l computed: set options.cmb");
  Spectra s;
  const int lmax = lensed ? c.le.l_lensed_max : c.hr.l_max_tot;
  std::vector<double> v(lensed ? c.le.lt_size : c.hr.ct_size);
  std::vector<std::vector<double>> md(c.hr.md_size), ic(c.hr.md_size);
  std::vector<double*> pmd(c.hr.md_size), pic(c.hr.md_size);
  for (int m = 0; m < c.hr.md_size; ++m) {
    md[m].resize(c.hr.ct_size);
    ic[m].resize(c.hr.ic_ic_size[m] * c.hr.ct_size);
    pmd[m] = md[m].data();
    pic[m] = ic[m].data();
  }
  auto get = [&](int has, int idx) { return has ? v[idx] : 0.0; };
  for (int l = 2; l <= lmax; ++l) {
    s.ell.push_back(l);
    if (lensed) {
      if (lensing_cl_at_l(&c.le, l, v.data()) == _FAILURE_) throw std::runtime_error(c.le.error_message);
      s.tt.push_back(get(c.le.has_tt, c.le.index_lt_tt));
      s.te.push_back(get(c.le.has_te, c.le.index_lt_te));
      s.ee.push_back(get(c.le.has_ee, c.le.index_lt_ee));
      s.bb.push_back(get(c.le.has_bb, c.le.index_lt_bb));
      s.pp.push_back(get(c.le.has_pp, c.le.index_lt_pp));
    } else {
      if (harmonic_cl_at_l(&c.hr, l, v.data(), pmd.data(), pic.data()) == _FAILURE_)
        throw std::runtime_error(c.hr.error_message);
      s.tt.push_back(get(c.hr.has_tt, c.hr.index_ct_tt));
      s.te.push_back(get(c.hr.has_te, c.hr.index_ct_te));
      s.ee.push_back(get(c.hr.has_ee, c.hr.index_ct_ee));
      s.bb.push_back(get(c.hr.has_bb, c.hr.index_ct_bb));
      s.pp.push_back(get(c.hr.has_pp, c.hr.index_ct_pp));
    }
  }
  return s;
}

std::vector<double> Perturbations::pk(const std::vector<double>& k, double z, bool nonlinear) const {
  Impl& c = *impl_;
  if (c.pt.has_pk_matter == _FALSE_) throw std::runtime_error("no P(k) computed: set options.matter");
  if (nonlinear && c.fo.method == nl_none) throw std::runtime_error("set options.nonlinear to halofit or hmcode");
  std::vector<double> out(k.size());
  for (size_t i = 0; i < k.size(); ++i)
    if (fourier_pk_at_k_and_z(&c.ba, &c.pm, &c.fo, nonlinear ? pk_nonlinear : pk_linear, k[i], z, c.fo.index_pk_m,
                              &out[i], nullptr) == _FAILURE_)
      throw std::runtime_error(std::string("CLASS fourier: ") + c.fo.error_message);
  return out;
}

double Perturbations::sigma8(double z) const {
  Impl& c = *impl_;
  if (c.pt.has_pk_matter == _FALSE_) throw std::runtime_error("no P(k) computed: set options.matter");
  double s = 0;
  if (fourier_sigmas_at_z(&c.pr, &c.ba, &c.fo, 8.0 / c.ba.h, z, c.fo.index_pk_m, out_sigma, &s) == _FAILURE_)
    throw std::runtime_error(std::string("CLASS fourier: ") + c.fo.error_message);
  return s;
}

double Perturbations::growth_D(double z) const { return impl_->bg(z)[impl_->ba.index_bg_D]; }
double Perturbations::growth_f(double z) const { return impl_->bg(z)[impl_->ba.index_bg_f]; }
double Perturbations::H(double z) const { return impl_->bg(z)[impl_->ba.index_bg_H]; }
double Perturbations::comoving_distance(double z) const { return impl_->bg(z)[impl_->ba.index_bg_conf_distance]; }
double Perturbations::angular_diameter_distance(double z) const { return impl_->bg(z)[impl_->ba.index_bg_ang_distance]; }
double Perturbations::age_Gyr() const { return impl_->ba.age; }
double Perturbations::theta_star_100() const {
  const auto v = impl_->bg(z_star());
  return 100.0 * v[impl_->ba.index_bg_rs] / v[impl_->ba.index_bg_conf_distance] * impl_->curvature_ratio(v);
}
double Perturbations::rs_drag() const { return impl_->th.rs_d; }
// Optical depth one, counted without the reionisation part, as Planck and CAMB define z_*.
// CLASS's own th.z_star includes reionisation, which shifts theta_* by about 0.3%.
double Perturbations::z_star() const {
  const auto& th = impl_->th;
  auto e = [&](int i) { return th.thermodynamics_table[size_t(i) * th.th_size + th.index_th_exp_m_kappa]; };
  const double target = std::exp(-1.0 - (th.reio_parametrization == reio_none ? 0.0 : th.tau_reio));
  int i = 1;
  while (i < th.tt_size - 1 && e(i) > target) ++i;
  return th.z_table[i - 1] + (target - e(i - 1)) / (e(i) - e(i - 1)) * (th.z_table[i] - th.z_table[i - 1]);
}

Table Perturbations::transfer(double z) const {
  Impl& c = *impl_;
  if (c.pt.has_density_transfers == _FALSE_) throw std::runtime_error("no transfer functions: set options.transfers");
  std::vector<char> titles(_MAXTITLESTRINGLENGTH_, 0);
  const int md = c.pt.index_md_scalars;
  if (perturbations_output_titles(&c.ba, &c.pt, class_format, md, titles.data()) == _FAILURE_)
    throw std::runtime_error(c.pt.error_message);
  Table t;
  t.names = split_titles(titles.data());
  const int nt = int(t.names.size()), nk = c.pt.k_size[md];
  std::vector<double> d(size_t(nt) * nk * c.pt.ic_size[md]);
  if (perturbations_output_data_at_z(&c.ba, &c.pt, class_format, md, z, nt, d.data()) == _FAILURE_)
    throw std::runtime_error(c.pt.error_message);
  t.columns.assign(nt, std::vector<double>(nk));
  for (int ik = 0; ik < nk; ++ik)
    for (int j = 0; j < nt; ++j) t.columns[j][ik] = d[size_t(ik) * nt + j];
  return t;
}

std::vector<Table> Perturbations::modes() const {
  Impl& c = *impl_;
  std::vector<Table> out;
  const auto names = split_titles(c.pt.scalar_titles);
  const size_t nt = names.size();
  for (int i = 0; i < c.pt.k_output_values_num; ++i) {
    Table t;
    t.names = names;
    const size_t rows = nt ? c.pt.size_scalar_perturbation_data[i] / nt : 0;
    t.columns.assign(nt, std::vector<double>(rows));
    for (size_t r = 0; r < rows; ++r)
      for (size_t j = 0; j < nt; ++j) t.columns[j][r] = c.pt.scalar_perturbations_data[i][r * nt + j];
    out.push_back(std::move(t));
  }
  return out;
}

}  // namespace genrel::cosmo
