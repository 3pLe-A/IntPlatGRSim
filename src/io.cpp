// SPDX-License-Identifier: GPL-3.0-or-later
#include "genrel/io.hpp"

#include <hdf5.h>

#include <cstdio>
#include <stdexcept>

namespace genrel {
namespace {

void check(herr_t e, const char* what) {
  if (e < 0) throw std::runtime_error(std::string("HDF5 error: ") + what);
}

void attr_str(hid_t obj, const char* name, const std::string& v) {
  hid_t t = H5Tcopy(H5T_C_S1);
  H5Tset_size(t, v.size() + 1);
  H5Tset_strpad(t, H5T_STR_NULLTERM);
  hid_t sp = H5Screate(H5S_SCALAR);
  hid_t a = H5Acreate2(obj, name, t, sp, H5P_DEFAULT, H5P_DEFAULT);
  check(H5Awrite(a, t, v.c_str()), name);
  H5Aclose(a);
  H5Sclose(sp);
  H5Tclose(t);
}
template <class T>
void attr_num(hid_t obj, const char* name, T v, hid_t type) {
  hid_t sp = H5Screate(H5S_SCALAR);
  hid_t a = H5Acreate2(obj, name, type, sp, H5P_DEFAULT, H5P_DEFAULT);
  check(H5Awrite(a, type, &v), name);
  H5Aclose(a);
  H5Sclose(sp);
}
std::string read_attr_str(hid_t obj, const char* name) {
  if (H5Aexists(obj, name) <= 0) return "";
  hid_t a = H5Aopen(obj, name, H5P_DEFAULT);
  hid_t ft = H5Aget_type(a);
  size_t n = H5Tget_size(ft) + 1;  // +1: null-padded strings (e.g. from h5py) need room for a terminator
  hid_t t = H5Tcopy(H5T_C_S1);
  H5Tset_size(t, n);
  std::string s(n, '\0');
  check(H5Aread(a, t, s.data()), name);
  H5Tclose(t);
  H5Tclose(ft);
  H5Aclose(a);
  s.resize(s.find('\0') == std::string::npos ? s.size() : s.find('\0'));
  return s;
}
template <class T>
T read_attr_num(hid_t obj, const char* name, hid_t type) {
  T v{};
  if (H5Aexists(obj, name) <= 0) return v;
  hid_t a = H5Aopen(obj, name, H5P_DEFAULT);
  check(H5Aread(a, type, &v), name);
  H5Aclose(a);
  return v;
}
void write_matrix(hid_t g, const char* name, const std::vector<double>& data, hsize_t rows, hsize_t cols) {
  hsize_t dims[2] = {rows, cols};
  hid_t sp = H5Screate_simple(2, dims, nullptr);
  hid_t plist = H5Pcreate(H5P_DATASET_CREATE);
  if (rows > 0) {
    hsize_t chunk[2] = {rows < 4096 ? rows : 4096, cols};
    H5Pset_chunk(plist, 2, chunk);
    H5Pset_deflate(plist, 4);
  }
  hid_t d = H5Dcreate2(g, name, H5T_IEEE_F64LE, sp, H5P_DEFAULT, plist, H5P_DEFAULT);
  if (rows > 0) check(H5Dwrite(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()), name);
  H5Dclose(d);
  H5Pclose(plist);
  H5Sclose(sp);
}

}  // namespace

void write_trajectories(const std::string& path, const TrajectoryFile& f,
                        const std::function<Invariants(const double*)>& inv_fn) {
  hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (file < 0) throw std::runtime_error("cannot create " + path);
  attr_str(file, "format", "genrel-trajectories");
  attr_num<int>(file, "schema_version", 1, H5T_NATIVE_INT);
  attr_str(file, "units", "geometric, G = c = 1, lengths and times in units of M");
  attr_str(file, "coordinates", "Kerr-Schild Cartesian (t, x, y, z); spin along +z");
  attr_str(file, "scenario", f.scenario);
  attr_str(file, "title", f.title);
  attr_str(file, "metric", f.metric.name);
  attr_num<double>(file, "M", f.metric.M, H5T_NATIVE_DOUBLE);
  attr_num<double>(file, "a", f.metric.a, H5T_NATIVE_DOUBLE);
  {
    const MetricSpec& m = f.metric;
    hid_t mg = H5Gcreate2(file, "metric_parameters", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const std::pair<const char*, double> kv[] = {
        {"Lambda", m.Lambda},       {"R", m.R},           {"kasner_p1", m.kasner[0]}, {"kasner_p2", m.kasner[1]},
        {"kasner_p3", m.kasner[2]}, {"H0", m.cosmo.H0},   {"Om", m.cosmo.Om},         {"Or", m.cosmo.Or},
        {"Ok", m.cosmo.Ok},         {"w0", m.cosmo.w0},   {"wa", m.cosmo.wa},         {"t_min", m.t_min},
        {"t_max", m.t_max},         {"T0", m.T0},         {"stereographic", m.stereographic ? 1.0 : 0.0}};
    for (auto& [k, v] : kv) attr_num<double>(mg, k, v, H5T_NATIVE_DOUBLE);
    H5Gclose(mg);
  }
  hid_t root = H5Gcreate2(file, "trajectories", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  auto body = [&](auto&& invf) {
    for (size_t i = 0; i < f.trajectories.size(); ++i) {
      const Trajectory& t = f.trajectories[i];
      char name[16];
      std::snprintf(name, sizeof name, "%05zu", i);
      hid_t g = H5Gcreate2(root, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      attr_str(g, "label", t.label);
      attr_str(g, "kind", t.mu2 > 0 ? "timelike" : "null");
      attr_str(g, "status", status_name(t.status));
      attr_num<long>(g, "steps", t.steps, H5T_NATIVE_LONG);
      attr_num<long>(g, "rejected_steps", t.rejected, H5T_NATIVE_LONG);
      attr_num<int>(g, "equatorial_crossings", t.equatorial_crossings, H5T_NATIVE_INT);
      const hsize_t n = t.samples.size();
      std::vector<double> st(n * 8), inv(n * 4);
      for (hsize_t k = 0; k < n; ++k) {
        for (int c = 0; c < 8; ++c) st[k * 8 + c] = t.samples[k][c];
        const Invariants I = invf(t.samples[k].data());
        inv[k * 4 + 0] = I.H;
        inv[k * 4 + 1] = I.E;
        inv[k * 4 + 2] = I.Lz;
        inv[k * 4 + 3] = I.Q;
      }
      write_matrix(g, "state", st, n, 8);
      write_matrix(g, "invariants", inv, n, 4);
      if (!t.vectors.empty()) {
        std::vector<double> vv(t.vectors.size() * 3);
        for (size_t k = 0; k < t.vectors.size(); ++k)
          for (int c = 0; c < 3; ++c) vv[3 * k + c] = t.vectors[k][c];
        write_matrix(g, "vector", vv, t.vectors.size(), 3);
      }
      if (!t.radius.empty()) write_matrix(g, "radius", t.radius, t.radius.size(), 1);
      H5Gclose(g);
    }
    return 0;
  };
  if (inv_fn) body(inv_fn);
  else
    with_metric(f.metric, [&](const auto& m) { return body([&](const double* y) { return invariants(m, y); }); });
  H5Gclose(root);
  if (!f.surfaces.empty()) {
    const SurfaceProfiles& S = f.surfaces;
    hid_t sg = H5Gcreate2(file, "surfaces", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    write_matrix(sg, "theta", S.theta, S.theta.size(), 1);
    write_matrix(sg, "horizon", S.horizon, S.horizon.size(), 1);
    write_matrix(sg, "ergo", S.ergo, S.ergo.size(), 1);
    if (!S.tendicity.empty()) write_matrix(sg, "tendicity", S.tendicity, S.tendicity.size(), 1);
    attr_num<double>(sg, "photon_pro", S.photon_pro, H5T_NATIVE_DOUBLE);
    attr_num<double>(sg, "photon_retro", S.photon_retro, H5T_NATIVE_DOUBLE);
    attr_num<double>(sg, "isco_pro", S.isco_pro, H5T_NATIVE_DOUBLE);
    attr_num<double>(sg, "isco_retro", S.isco_retro, H5T_NATIVE_DOUBLE);
    H5Gclose(sg);
  }
  H5Fclose(file);
}

namespace {
std::vector<double> read_vector(hid_t g, const char* name) {
  std::vector<double> v;
  if (H5Lexists(g, name, H5P_DEFAULT) <= 0) return v;
  hid_t d = H5Dopen2(g, name, H5P_DEFAULT);
  hid_t sp = H5Dget_space(d);
  hsize_t dims[2] = {0, 1};
  H5Sget_simple_extent_dims(sp, dims, nullptr);
  v.resize(dims[0] * dims[1]);
  if (!v.empty()) check(H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()), name);
  H5Sclose(sp);
  H5Dclose(d);
  return v;
}
}  // namespace

TrajectoryFile read_trajectories(const std::string& path) {
  TrajectoryFile f;
  hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file < 0) throw std::runtime_error("cannot open " + path);
  if (read_attr_str(file, "format") != "genrel-trajectories")
    throw std::runtime_error(path + " is not a genrel trajectory file");
  f.scenario = read_attr_str(file, "scenario");
  f.title = read_attr_str(file, "title");
  f.metric.name = read_attr_str(file, "metric");
  f.metric.M = read_attr_num<double>(file, "M", H5T_NATIVE_DOUBLE);
  f.metric.a = read_attr_num<double>(file, "a", H5T_NATIVE_DOUBLE);
  if (H5Lexists(file, "metric_parameters", H5P_DEFAULT) > 0) {
    hid_t mg = H5Gopen2(file, "metric_parameters", H5P_DEFAULT);
    auto g = [&](const char* k) { return read_attr_num<double>(mg, k, H5T_NATIVE_DOUBLE); };
    MetricSpec& m = f.metric;
    m.Lambda = g("Lambda");
    m.R = g("R");
    m.kasner[0] = g("kasner_p1");
    m.kasner[1] = g("kasner_p2");
    m.kasner[2] = g("kasner_p3");
    m.cosmo.H0 = g("H0");
    m.cosmo.Om = g("Om");
    m.cosmo.Or = g("Or");
    m.cosmo.Ok = g("Ok");
    m.cosmo.w0 = g("w0");
    m.cosmo.wa = g("wa");
    m.t_min = g("t_min");
    m.t_max = g("t_max");
    m.T0 = g("T0");
    if (H5Aexists(mg, "stereographic") > 0) m.stereographic = g("stereographic") != 0;
    H5Gclose(mg);
  }
  hid_t root = H5Gopen2(file, "trajectories", H5P_DEFAULT);
  H5G_info_t info;
  H5Gget_info(root, &info);
  for (hsize_t i = 0; i < info.nlinks; ++i) {
    char name[16];
    std::snprintf(name, sizeof name, "%05llu", (unsigned long long)i);
    hid_t g = H5Gopen2(root, name, H5P_DEFAULT);
    Trajectory t;
    t.label = read_attr_str(g, "label");
    t.mu2 = read_attr_str(g, "kind") == "null" ? 0.0 : 1.0;
    const std::string st = read_attr_str(g, "status");
    for (int s = 0; s <= kAffineLimit; ++s)
      if (st == status_name(s)) t.status = s;
    t.steps = read_attr_num<long>(g, "steps", H5T_NATIVE_LONG);
    t.equatorial_crossings = read_attr_num<int>(g, "equatorial_crossings", H5T_NATIVE_INT);
    hid_t d = H5Dopen2(g, "state", H5P_DEFAULT);
    hid_t sp = H5Dget_space(d);
    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    std::vector<double> buf(dims[0] * dims[1]);
    if (dims[0] > 0) check(H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "state");
    t.samples.resize(dims[0]);
    for (hsize_t k = 0; k < dims[0]; ++k)
      for (int c = 0; c < 8; ++c) t.samples[k][c] = buf[k * 8 + c];
    H5Sclose(sp);
    H5Dclose(d);
    t.radius = read_vector(g, "radius");
    const auto vv = read_vector(g, "vector");
    for (size_t k = 0; k + 2 < vv.size(); k += 3) t.vectors.push_back({vv[k], vv[k + 1], vv[k + 2]});
    H5Gclose(g);
    f.trajectories.push_back(std::move(t));
  }
  H5Gclose(root);
  if (H5Lexists(file, "surfaces", H5P_DEFAULT) > 0) {
    hid_t sg = H5Gopen2(file, "surfaces", H5P_DEFAULT);
    SurfaceProfiles& S = f.surfaces;
    S.theta = read_vector(sg, "theta");
    S.horizon = read_vector(sg, "horizon");
    S.ergo = read_vector(sg, "ergo");
    S.tendicity = read_vector(sg, "tendicity");
    S.photon_pro = read_attr_num<double>(sg, "photon_pro", H5T_NATIVE_DOUBLE);
    S.photon_retro = read_attr_num<double>(sg, "photon_retro", H5T_NATIVE_DOUBLE);
    S.isco_pro = read_attr_num<double>(sg, "isco_pro", H5T_NATIVE_DOUBLE);
    S.isco_retro = read_attr_num<double>(sg, "isco_retro", H5T_NATIVE_DOUBLE);
    H5Gclose(sg);
  }
  if (H5Lexists(file, "strain_modes", H5P_DEFAULT) > 0) {
    hid_t sg = H5Gopen2(file, "strain_modes", H5P_DEFAULT);
    StrainModes& M = f.strain;
    M.t = read_vector(sg, "t");
    const auto lm = read_vector(sg, "lm"), re = read_vector(sg, "re"), im = read_vector(sg, "im");
    const size_t k = lm.size() / 2, n = M.t.size();
    for (size_t i = 0; i < k; ++i) {
      M.l.push_back(int(lm[2 * i]));
      M.m.push_back(int(lm[2 * i + 1]));
      M.re.emplace_back(re.begin() + i * n, re.begin() + (i + 1) * n);
      M.im.emplace_back(im.begin() + i * n, im.begin() + (i + 1) * n);
    }
    M.ylm_eq = read_vector(sg, "ylm_eq");
    M.r_max = read_attr_num<double>(sg, "r_max", H5T_NATIVE_DOUBLE);
    H5Gclose(sg);
  }
  if (H5Lexists(file, "inset", H5P_DEFAULT) > 0) {
    hid_t ig = H5Gopen2(file, "inset", H5P_DEFAULT);
    f.inset.t = read_vector(ig, "t");
    f.inset.data = read_vector(ig, "data");
    f.inset.model = read_vector(ig, "model");
    f.inset.t_unit = read_attr_num<double>(ig, "t_unit", H5T_NATIVE_DOUBLE);
    f.inset.t_ref = read_attr_num<double>(ig, "t_ref", H5T_NATIVE_DOUBLE);
    f.inset.label = read_attr_str(ig, "label");
    const auto cv = read_vector(ig, "curves");
    const size_t n = f.inset.t.size();
    for (size_t k = 0; n && k + 1 <= cv.size() / n; ++k) f.inset.curves.emplace_back(cv.begin() + k * n, cv.begin() + (k + 1) * n);
    std::string names = read_attr_str(ig, "curve_names");
    for (size_t pos = 0; !names.empty();) {
      const size_t sc = names.find(';', pos);
      f.inset.curve_names.push_back(names.substr(pos, sc == std::string::npos ? std::string::npos : sc - pos));
      if (sc == std::string::npos) break;
      pos = sc + 1;
    }
    H5Gclose(ig);
  }
  H5Fclose(file);
  return f;
}

}  // namespace genrel
