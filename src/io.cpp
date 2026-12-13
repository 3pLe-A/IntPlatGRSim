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
  size_t n = H5Tget_size(ft);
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
        {"t_max", m.t_max}};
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
      H5Gclose(g);
    }
    return 0;
  };
  if (inv_fn) body(inv_fn);
  else
    with_metric(f.metric, [&](const auto& m) { return body([&](const double* y) { return invariants(m, y); }); });
  H5Gclose(root);
  H5Fclose(file);
}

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
    H5Gclose(g);
    f.trajectories.push_back(std::move(t));
  }
  H5Gclose(root);
  H5Fclose(file);
  return f;
}

}  // namespace genrel
