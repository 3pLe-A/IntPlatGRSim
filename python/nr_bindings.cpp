// SPDX-License-Identifier: GPL-3.0-or-later
// genrel._nr: the spherical Einstein + matter solver (CPU, no Kokkos initialisation needed).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "genrel/spherical.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace genrel::spherical;

static auto array(const std::vector<double>& v, std::initializer_list<size_t> shape) {
  auto* buf = new double[v.size()];
  std::copy(v.begin(), v.end(), buf);
  nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  return nb::ndarray<nb::numpy, double>(buf, shape.size(), shape.begin(), owner);
}

NB_MODULE(_nr, m) {
  nb::class_<Eos>(m, "Eos").def(nb::init<>())
      .def_rw("K", &Eos::K).def_rw("Gamma1", &Eos::Gamma1).def_rw("Gamma2", &Eos::Gamma2)
      .def_rw("rho_nuc", &Eos::rho_nuc).def_rw("Gamma_th", &Eos::Gamma_th).def_rw("dust", &Eos::dust)
      .def("pressure", &Eos::pressure).def("eps", &Eos::eps).def("cs2", &Eos::cs2);
  nb::class_<Radiation>(m, "Radiation").def(nb::init<>())
      .def_rw("on", &Radiation::on).def_rw("a", &Radiation::a).def_rw("kappa_abs", &Radiation::kappa_abs)
      .def_rw("kappa_sct", &Radiation::kappa_sct).def_rw("power", &Radiation::power);
  nb::class_<Config>(m, "Config").def(nb::init<>())
      .def_rw("eos", &Config::eos).def_rw("rad", &Config::rad).def_rw("Lambda", &Config::Lambda)
      .def_rw("gravity", &Config::gravity).def_rw("reflect_inner", &Config::reflect_inner).def_rw("cfl", &Config::cfl)
      .def_rw("rho_atm", &Config::rho_atm).def_rw("stop_compactness", &Config::stop_compactness)
      .def_rw("stop_lapse", &Config::stop_lapse).def_rw("max_steps", &Config::max_steps);
  m.def(
      "evolve",
      [](const Config& c, const std::vector<double>& faces, const std::vector<double>& rho, const std::vector<double>& eth,
         const std::vector<double>& v, const std::vector<double>& Er, const std::vector<double>& Fr,
         const std::vector<double>& times, int history_every) {
        std::vector<Snapshot> s;
        History h;
        Solver S(c, faces, rho, eth, v, Er, Fr);
        {
          nb::gil_scoped_release release;
          S.record(h);
          for (double T : times) {
            bool go = true;
            while (go && S.t < T) {
              go = S.step(T);
              if (S.steps % history_every == 0) S.record(h);
            }
            s.push_back(S.snapshot());
            if (!go && S.status != "running") break;
          }
          S.record(h);
        }
        const size_t n = S.n, k = s.size();
        nb::dict d;
        auto grid = [&](std::vector<double> Snapshot::* f) {
          std::vector<double> a;
          for (const auto& x : s) a.insert(a.end(), (x.*f).begin(), (x.*f).end());
          return array(a, {k, n});
        };
        std::vector<double> t, tau;
        for (const auto& x : s) { t.push_back(x.t); tau.push_back(x.tau_center); }
        d["r"] = array(S.rc, {n}); d["faces"] = array(S.rf, {n + 1}); d["volume"] = array(S.V, {n});
        d["t"] = array(t, {k}); d["tau_center"] = array(tau, {k});
        d["rho"] = grid(&Snapshot::rho); d["eps_th"] = grid(&Snapshot::eth); d["v"] = grid(&Snapshot::v); d["p"] = grid(&Snapshot::p);
        d["m"] = grid(&Snapshot::m); d["alpha"] = grid(&Snapshot::alpha); d["X"] = grid(&Snapshot::X);
        d["E_rad"] = grid(&Snapshot::Er); d["F_rad"] = grid(&Snapshot::Fr);
        nb::dict e;
        auto put = [&](const char* name, const std::vector<double>& a) { e[name] = array(a, {a.size()}); };
        put("t", h.t); put("tau_center", h.tau); put("rho_c", h.rho_c); put("alpha_c", h.alpha_c); put("mass", h.mass);
        put("baryon_mass", h.baryon_mass); put("compactness", h.compactness); put("r_compact", h.r_compact);
        put("luminosity", h.lum);
        d["history"] = e;
        d["status"] = S.status; d["steps"] = S.steps; d["added_mass"] = S.added_mass;
        return d;
      },
      "config"_a, "faces"_a, "rho"_a, "eps_th"_a, "v"_a, "E_rad"_a, "F_rad"_a, "times"_a, "history_every"_a = 10);
}
