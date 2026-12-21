// SPDX-License-Identifier: GPL-3.0-or-later
// nanobind module genrel._core: a thin Python layer over the C++/Kokkos engine.
// All loops (integration, rendering, I/O) run in C++; Python only assembles
// inputs and receives NumPy arrays.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Kokkos_Core.hpp>

#include "genrel/batch.hpp"
#include "genrel/cosmology.hpp"
#include "genrel/dispatch.hpp"
#include "genrel/initial_data.hpp"
#include "genrel/io.hpp"
#include "genrel/kerr.hpp"
#ifdef GENREL_HAVE_CLASS
#include <nanobind/stl/map.h>
#include "genrel/perturbations.hpp"
#endif
#include "genrel/raytrace.hpp"
#include "genrel/render.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace genrel;

namespace {

using Array2 = nb::ndarray<nb::numpy, double, nb::ndim<2>>;

Array2 to_numpy(const std::vector<State>& s) {
  auto* buf = new double[s.size() * kStateSize];
  for (size_t k = 0; k < s.size(); ++k)
    for (int c = 0; c < kStateSize; ++c) buf[k * kStateSize + c] = s[k][c];
  nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  return Array2(buf, {s.size(), size_t(kStateSize)}, owner);
}

// Kokkos aborts the process when used outside its lifetime; Python deserves an exception.
void need_engine() {
  if (!Kokkos::is_initialized() || Kokkos::is_finalized())
    throw std::runtime_error("the genrel engine is not running (initialize() missing, or finalize() was called)");
}

std::vector<Trajectory> integrate(const MetricSpec& spec, const std::vector<std::vector<double>>& y0,
                                  const std::vector<std::string>& labels, const std::vector<double>& mu2,
                                  const IntegratorConfig& cfg, const std::string& device, double* seconds) {
  need_engine();
  if (device != "cpu" && device != "gpu") throw std::invalid_argument("device must be 'cpu' or 'gpu'");
  BatchInput in;
  for (size_t i = 0; i < y0.size(); ++i) {
    if (y0[i].size() != kStateSize) throw std::invalid_argument("each state needs 8 components");
    State s;
    std::copy(y0[i].begin(), y0[i].end(), s.begin());
    in.add(s, i < labels.size() ? labels[i] : std::to_string(i), i < mu2.size() ? mu2[i] : 1.0);
  }
  nb::gil_scoped_release release;
  return with_metric(spec, [&](const auto& m) {
    return device == "cpu" ? run_batch<Kokkos::DefaultHostExecutionSpace>(m, in, cfg, seconds)
                           : run_batch<Kokkos::DefaultExecutionSpace>(m, in, cfg, seconds);
  });
}

std::vector<double> as_vec(const std::optional<State>& s) {
  if (!s) throw std::invalid_argument("no real initial data for these parameters");
  return {s->begin(), s->end()};
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "genrel C++/Kokkos engine (geodesics, cosmology, HDF5, movies)";

  m.def("initialize", []() {
    if (Kokkos::is_finalized()) throw std::runtime_error("the engine was finalized and cannot restart in this process");
    if (!Kokkos::is_initialized()) Kokkos::initialize();
  });
  m.def("finalize", []() {
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
  });
  m.def("device_name", []() { return std::string(Kokkos::DefaultExecutionSpace::name()); });

  nb::class_<cosmo::Params>(m, "CosmoParams")
      .def(nb::init<>())
      .def_rw("H0", &cosmo::Params::H0)
      .def_rw("Om", &cosmo::Params::Om)
      .def_rw("Or", &cosmo::Params::Or)
      .def_rw("Ok", &cosmo::Params::Ok)
      .def_rw("w0", &cosmo::Params::w0)
      .def_rw("wa", &cosmo::Params::wa)
      .def_rw("Obh2", &cosmo::Params::Obh2)
      .def_rw("ns", &cosmo::Params::ns)
      .def_rw("As", &cosmo::Params::As)
      .def_rw("tau_reio", &cosmo::Params::tau_reio)
      .def_rw("Tcmb", &cosmo::Params::Tcmb)
      .def_rw("Neff", &cosmo::Params::Neff)
      .def("set_radiation_from_Tcmb", &cosmo::Params::set_radiation_from_Tcmb)
      .def_prop_ro("Ode", &cosmo::Params::Ode)
      .def_prop_ro("k", &cosmo::Params::k);

  nb::class_<cosmo::Background>(m, "Background",
                                "Friedmann background. Lengths and times in Mpc (c = 1); see MPC_TO_GYR.")
      .def(nb::init<const cosmo::Params&>(), "params"_a = cosmo::Params{})
      .def("E", &cosmo::Background::E)
      .def("H", &cosmo::Background::H)
      .def("t_of_a", &cosmo::Background::t_of_a)
      .def("a_of_t", &cosmo::Background::a_of_t)
      .def("eta_of_a", &cosmo::Background::eta_of_a)
      .def("age", &cosmo::Background::age)
      .def("age_Gyr", &cosmo::Background::age_Gyr)
      .def("lookback", &cosmo::Background::lookback)
      .def("comoving_distance", &cosmo::Background::comoving_distance)
      .def("transverse_comoving_distance", &cosmo::Background::transverse_comoving_distance)
      .def("luminosity_distance", &cosmo::Background::luminosity_distance)
      .def("angular_diameter_distance", &cosmo::Background::angular_diameter_distance)
      .def("hubble_radius", &cosmo::Background::hubble_radius)
      .def("particle_horizon", &cosmo::Background::particle_horizon)
      .def("event_horizon", &cosmo::Background::event_horizon)
      .def("a_max", &cosmo::Background::a_max)
      .def("a_turnaround", &cosmo::Background::a_turnaround)
      .def("addot_over_a", &cosmo::Background::addot_over_a);
  m.attr("MPC_TO_GYR") = cosmo::kMpcToGyr;
#ifdef GENREL_HAVE_CLASS
  m.attr("has_class") = true;
  nb::class_<cosmo::PerturbationOptions>(m, "PerturbationOptions")
      .def(nb::init<>())
      .def_rw("cmb", &cosmo::PerturbationOptions::cmb)
      .def_rw("matter", &cosmo::PerturbationOptions::matter)
      .def_rw("transfers", &cosmo::PerturbationOptions::transfers)
      .def_rw("lmax", &cosmo::PerturbationOptions::lmax)
      .def_rw("kmax", &cosmo::PerturbationOptions::kmax)
      .def_rw("zmax", &cosmo::PerturbationOptions::zmax)
      .def_rw("nonlinear", &cosmo::PerturbationOptions::nonlinear)
      .def_rw("gauge", &cosmo::PerturbationOptions::gauge)
      .def_rw("k_output", &cosmo::PerturbationOptions::k_output)
      .def_rw("extra", &cosmo::PerturbationOptions::extra);
  auto tab = [](const cosmo::Table& t) {
    nb::dict d;
    for (size_t i = 0; i < t.names.size(); ++i) d[t.names[i].c_str()] = t.columns[i];
    return d;
  };
  using Pert = cosmo::Perturbations;
  nb::class_<Pert>(m, "Perturbations", "Linear perturbations and spectra through CLASS. k in 1/Mpc, P in Mpc^3.")
      .def(nb::init<const cosmo::Params&, const cosmo::PerturbationOptions&>(), "params"_a = cosmo::Params{},
           "options"_a = cosmo::PerturbationOptions{}, nb::call_guard<nb::gil_scoped_release>())
      .def("cl", [](const Pert& p, bool lensed) {
            const auto s = p.cl(lensed);
            nb::dict d;
            d["ell"] = s.ell; d["tt"] = s.tt; d["te"] = s.te; d["ee"] = s.ee; d["bb"] = s.bb; d["pp"] = s.pp;
            return d;
          }, "lensed"_a = true)
      .def("pk", &Pert::pk, "k"_a, "z"_a = 0.0, "nonlinear"_a = false)
      .def("sigma8", [](const Pert& p, double z) {
            const double s = p.sigma8(z);
            if (s > 1.5 && PyErr_WarnEx(PyExc_RuntimeWarning, "sigma8 > 1.5: fluctuations are nonlinear on 8 Mpc/h "
                                        "scales, linear perturbation theory does not describe this universe", 1) < 0)
              throw nb::python_error();
            return s;
          }, "z"_a = 0.0)
      .def("growth_D", &Pert::growth_D)
      .def("growth_f", &Pert::growth_f)
      .def("H", &Pert::H)
      .def("comoving_distance", &Pert::comoving_distance)
      .def("angular_diameter_distance", &Pert::angular_diameter_distance)
      .def("age_Gyr", &Pert::age_Gyr)
      .def("theta_star_100", &Pert::theta_star_100)
      .def("rs_drag", &Pert::rs_drag)
      .def("z_star", &Pert::z_star)
      .def("transfer", [tab](const Pert& p, double z) { return tab(p.transfer(z)); }, "z"_a = 0.0)
      .def("modes", [tab](const Pert& p) {
            nb::list l;
            for (auto& t : p.modes()) l.append(tab(t));
            return l;
          })
      .def_static("class_version", &Pert::class_version);
#else
  m.attr("has_class") = false;
#endif

  nb::class_<MetricSpec>(m, "MetricSpec")
      .def(nb::init<>())
      .def("__init__",
           [](MetricSpec* s, const std::string& name, double M, double a) {
             new (s) MetricSpec();
             s->name = name;
             s->M = M;
             s->a = a;
           },
           "name"_a, "M"_a = 1.0, "a"_a = 0.0)
      .def_rw("name", &MetricSpec::name)
      .def_rw("M", &MetricSpec::M)
      .def_rw("a", &MetricSpec::a)
      .def_rw("Lambda", &MetricSpec::Lambda)
      .def_rw("R", &MetricSpec::R)
      .def_rw("T0", &MetricSpec::T0)
      .def_prop_rw(
          "kasner", [](const MetricSpec& s) { return std::vector<double>{s.kasner[0], s.kasner[1], s.kasner[2]}; },
          [](MetricSpec& s, const std::vector<double>& p) {
            for (int i = 0; i < 3; ++i) s.kasner[i] = p.at(i);
          })
      .def("set_evolved",
           [](MetricSpec& s, double t0, double t1, double r_scale, double r_max, double mass,
              nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> ln_alpha,
              nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> m_r3, const std::vector<double>& surface_r,
              const std::vector<double>& surface_v) {
             if (ln_alpha.shape(0) != m_r3.shape(0) || ln_alpha.shape(1) != m_r3.shape(1))
               throw std::invalid_argument("ln_alpha and m_r3 need the same shape (times, radii)");
             EvolvedTable q;
             q.nt = int(ln_alpha.shape(0)); q.nr = int(ln_alpha.shape(1));
             q.t0 = t0; q.t1 = t1; q.r_scale = r_scale; q.r_max = r_max; q.mass = mass;
             q.ln_alpha.assign(ln_alpha.data(), ln_alpha.data() + ln_alpha.size());
             q.m_r3.assign(m_r3.data(), m_r3.data() + m_r3.size());
             q.surface_r = surface_r; q.surface_v = surface_v;
             s.name = "evolved_spherical"; s.M = mass; s.a = 0;
             s.evolved = std::move(q);
           },
           "t0"_a, "t1"_a, "r_scale"_a, "r_max"_a, "mass"_a, "ln_alpha"_a, "m_r3"_a, "surface_r"_a = std::vector<double>{},
           "surface_v"_a = std::vector<double>{}, "Tables of a numerical solution; see genrel.nr.Simulation.metric_spec().")
      .def_rw("cosmo", &MetricSpec::cosmo)
      .def_rw("t_min", &MetricSpec::t_min)
      .def_rw("stereographic", &MetricSpec::stereographic)
      .def_rw("t_max", &MetricSpec::t_max);

  nb::class_<IntegratorConfig>(m, "IntegratorConfig")
      .def(nb::init<>())
      .def_rw("rtol", &IntegratorConfig::rtol)
      .def_rw("atol", &IntegratorConfig::atol)
      .def_rw("h0", &IntegratorConfig::h0)
      .def_rw("hmin", &IntegratorConfig::hmin)
      .def_rw("hmax", &IntegratorConfig::hmax)
      .def_rw("t_max", &IntegratorConfig::t_max)
      .def_rw("lambda_max", &IntegratorConfig::lambda_max)
      .def_rw("r_escape", &IntegratorConfig::r_escape)
      .def_rw("horizon_factor", &IntegratorConfig::horizon_factor)
      .def_rw("max_steps", &IntegratorConfig::max_steps)
      .def_rw("dt_sample", &IntegratorConfig::dt_sample)
      .def_rw("max_samples", &IntegratorConfig::max_samples)
      .def_rw("project", &IntegratorConfig::project);

  nb::class_<Trajectory>(m, "Trajectory")
      .def_ro("label", &Trajectory::label)
      .def_ro("mu2", &Trajectory::mu2)
      .def_prop_ro("status", [](const Trajectory& t) { return std::string(status_name(t.status)); })
      .def_ro("steps", &Trajectory::steps)
      .def_ro("rejected", &Trajectory::rejected)
      .def_ro("equatorial_crossings", &Trajectory::equatorial_crossings)
      .def_prop_ro("states", [](const Trajectory& t) { return to_numpy(t.samples); }, nb::rv_policy::move,
                   "(n, 8) array: t, x, y, z, p_t, p_x, p_y, p_z");

  m.def(
      "integrate",
      [](const MetricSpec& spec, const std::vector<std::vector<double>>& y0, const IntegratorConfig& cfg,
         const std::vector<std::string>& labels, const std::vector<double>& mu2, const std::string& device) {
        double sec = 0;
        auto tr = integrate(spec, y0, labels, mu2, cfg, device, &sec);
        return nb::make_tuple(tr, sec);
      },
      "spec"_a, "states"_a, "config"_a, "labels"_a = std::vector<std::string>{}, "mu2"_a = std::vector<double>{},
      "device"_a = "gpu", "Integrate geodesics in parallel; returns (trajectories, kernel_seconds).");

  m.def(
      "state_from_constants",
      [](const MetricSpec& spec, double E, double L, double Q, double mu2, double r, double theta, double psi,
         int sign_r, int sign_theta, double t0) {
        if (spec.name != "kerr" && spec.name != "schwarzschild")
          throw std::invalid_argument("state_from_constants needs a Kerr or Schwarzschild spec");
        validate(spec);
        return as_vec(spec.name == "kerr"
                          ? state_from_constants(Kerr{spec.M, spec.a}, E, L, Q, mu2, r, theta, psi, sign_r, sign_theta, t0)
                          : state_from_constants(Schwarzschild{spec.M}, E, L, Q, mu2, r, theta, psi, sign_r, sign_theta, t0));
      },
      "spec"_a, "E"_a, "L"_a, "Q"_a, "mu2"_a, "r"_a, "theta"_a, "psi"_a = 0.0, "sign_r"_a = 1, "sign_theta"_a = 1,
      "t0"_a = 0.0);
  m.def(
      "state_from_velocity",
      [](const MetricSpec& spec, const std::vector<double>& x, const std::vector<double>& v, double mu2, double t0) {
        if (x.size() != 3 || v.size() != 3) throw std::invalid_argument("x and v need 3 components");
        const double xx[3] = {x.at(0), x.at(1), x.at(2)}, vv[3] = {v.at(0), v.at(1), v.at(2)};
        if (spec.name == "flrw" || spec.name == "evolved_spherical") need_engine();  // its table lives in Kokkos memory
        return with_metric(spec, [&](const auto& m) { return as_vec(state_from_velocity(m, xx, vv, mu2, t0)); });
      },
      "spec"_a, "x"_a, "v"_a, "mu2"_a = 1.0, "t0"_a = 0.0);
  m.def(
      "invariants",
      [](const MetricSpec& spec, const std::vector<double>& y) {
        if (y.size() != kStateSize) throw std::invalid_argument("a state needs 8 components");
        State s{};
        std::copy(y.begin(), y.end(), s.begin());
        if (spec.name == "flrw" || spec.name == "evolved_spherical") need_engine();
        const Invariants I = with_metric(spec, [&](const auto& m) { return invariants(m, s.data()); });
        return std::vector<double>{I.H, I.E, I.Lz, I.Q};
      },
      "spec"_a, "state"_a, "Returns [H, E, L_z, Q].");

  nb::module_ k = m.def_submodule("kerr", "Analytic Kerr results (Boyer-Lindquist)");
  k.def("horizon_plus", &kerr::horizon_plus);
  k.def("isco", &kerr::isco, "M"_a, "a"_a, "prograde"_a = true);
  k.def("isco_numeric", &kerr::isco_numeric, "M"_a, "a"_a, "prograde"_a = true);
  k.def("photon_orbit", &kerr::photon_orbit, "M"_a, "a"_a, "prograde"_a = true);
  k.def("separatrix", &kerr::separatrix, "M"_a, "a"_a, "e"_a, "iota"_a);
  k.def("constants_from_pei", [](double M, double a, double p, double e, double iota) {
    auto c = kerr::constants_continued(M, a, p, e, iota);
    if (!c) throw std::invalid_argument("no stable bound orbit for these elements");
    return std::vector<double>{c->E, c->L, c->Q};
  });

  m.def(
      "write_trajectories",
      [](const std::string& path, const MetricSpec& spec, const std::vector<Trajectory>& tr, const std::string& scenario,
         const std::string& title) { write_trajectories(path, TrajectoryFile{scenario, title, spec, tr}); },
      "path"_a, "spec"_a, "trajectories"_a, "scenario"_a = "python", "title"_a = "");
  m.def("read_trajectories", [](const std::string& path) {
    TrajectoryFile f = read_trajectories(path);
    return nb::make_tuple(f.metric, f.trajectories, f.title);
  });

  nb::class_<CameraSpec>(m, "CameraSpec")
      .def(nb::init<>())
      .def_prop_rw("pos", [](const CameraSpec& c) { return std::vector<double>(c.pos, c.pos + 4); },
                   [](CameraSpec& c, const std::vector<double>& v) { for (int i = 0; i < 4; ++i) c.pos[i] = v.at(i); })
      .def_prop_rw("u", [](const CameraSpec& c) { return std::vector<double>(c.u, c.u + 4); },
                   [](CameraSpec& c, const std::vector<double>& v) { for (int i = 0; i < 4; ++i) c.u[i] = v.at(i); })
      .def_prop_rw("look", [](const CameraSpec& c) { return std::vector<double>(c.look, c.look + 3); },
                   [](CameraSpec& c, const std::vector<double>& v) { for (int i = 0; i < 3; ++i) c.look[i] = v.at(i); })
      .def_prop_rw("up", [](const CameraSpec& c) { return std::vector<double>(c.up, c.up + 3); },
                   [](CameraSpec& c, const std::vector<double>& v) { for (int i = 0; i < 3; ++i) c.up[i] = v.at(i); })
      .def_rw("fov_deg", &CameraSpec::fov_deg)
      .def_rw("width", &CameraSpec::width)
      .def_rw("height", &CameraSpec::height);
  m.def("camera_at", &camera_at, "spec"_a, "r"_a, "incl_deg"_a, "azim_deg"_a = 0.0, "fov_deg"_a = 30.0,
        "width"_a = 640, "height"_a = 360);
  nb::class_<SceneSpec>(m, "SceneSpec")
      .def(nb::init<>())
      .def_rw("disk", &SceneSpec::disk)
      .def_rw("disk_rin", &SceneSpec::disk_rin)
      .def_rw("disk_rout", &SceneSpec::disk_rout)
      .def_rw("sky", &SceneSpec::sky)
      .def_rw("r_far", &SceneSpec::r_far)
      .def_rw("fp32", &SceneSpec::fp32)
      .def_rw("rtol", &SceneSpec::rtol)
      .def_rw("max_steps", &SceneSpec::max_steps)
      .def_rw("exposure", &SceneSpec::exposure);
  m.def(
      "raytrace",
      [](const MetricSpec& spec, const CameraSpec& cam, const SceneSpec& sc) {
        need_engine();
        Image img;
        {
          nb::gil_scoped_release release;
          img = raytrace(spec, cam, sc);
        }
        const size_t W = img.width, H = img.height;
        auto arr = [](std::vector<float> v, std::initializer_list<size_t> shape) {
          auto* buf = new float[v.size()];
          std::copy(v.begin(), v.end(), buf);
          nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
          return nb::ndarray<nb::numpy, float>(buf, shape.size(), shape.begin(), owner);
        };
        std::vector<float> cls(img.cls.begin(), img.cls.end());
        nb::dict d;
        d["rgb"] = arr(img.rgb, {H, W, 3});
        d["cls"] = arr(cls, {H, W});
        d["redshift"] = arr(img.redshift, {H, W});
        d["r_hit"] = arr(img.r_hit, {H, W});
        d["seconds"] = img.seconds;
        d["steps"] = img.total_steps;
        return d;
      },
      "spec"_a, "camera"_a, "scene"_a = SceneSpec{},
      "Backward ray tracing on the GPU. Returns rgb (H,W,3 linear), cls (0 horizon, 1 sky, 2 disk, 3 failed), "
      "redshift g, r_hit and the kernel time.");

  nb::class_<RenderOptions>(m, "RenderOptions")
      .def(nb::init<>())
      .def_rw("width", &RenderOptions::width)
      .def_rw("height", &RenderOptions::height)
      .def_rw("fps", &RenderOptions::fps)
      .def_rw("seconds", &RenderOptions::seconds)
      .def_rw("extent", &RenderOptions::extent)
      .def_rw("elevation", &RenderOptions::elevation)
      .def_rw("orbit", &RenderOptions::orbit)
      .def_rw("trail", &RenderOptions::trail)
      .def_rw("t_start", &RenderOptions::t_start)
      .def_rw("t_end", &RenderOptions::t_end);
  m.def(
      "render_movie",
      [](const std::string& h5, const std::string& mp4, const RenderOptions& o) {
        nb::gil_scoped_release release;
        return render_movie(h5, mp4, o);
      },
      "h5"_a, "mp4"_a, "options"_a = RenderOptions{});
}
