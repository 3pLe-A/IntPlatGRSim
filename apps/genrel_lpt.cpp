// SPDX-License-Identifier: GPL-3.0-or-later
// 2LPT structure formation.   genrel_lpt test   |   genrel_lpt INPUT OUTPUT_PREFIX
// INPUT (text): n box seed npix depth k_trunc fixed sub edge ; nk, then nk lines "k P" ; nf, then nf lines "z D1 D2".
// Writes PREFIX.f32 (nf * npix * npix floats, slab surface density / mean) and PREFIX.pk (frame k P modes).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "genrel/lpt.hpp"

using namespace genrel::lpt;

static int fails = 0;
static void check(const char* what, double v, double tol) {
  std::printf("  [%s] %-62s %.2e (tol %.1e)\n", v <= tol ? " ok " : "FAIL", what, v, tol);
  if (!(v <= tol)) ++fails;
}

static int tests() {
  const int n = 64;
  const double box = 100, kf = 2 * M_PI / box;
  const size_t N = size_t(n) * n * n;
  {  // round trip and Parseval
    CGrid g("g", N);
    Kokkos::parallel_for(N, KOKKOS_LAMBDA(const size_t i) { g(i) = Cplx(float(normal(7, i)), float(normal(8, i))); });
    auto norm2 = [&](const CGrid& a) {
      double s = 0;
      Kokkos::parallel_reduce(N, KOKKOS_LAMBDA(const size_t i, double& t) {
        t += double(a(i).real()) * a(i).real() + double(a(i).imag()) * a(i).imag(); }, s);
      return s;
    };
    const double a = norm2(g);
    fft3(g, n, -1);
    check("FFT: Parseval, relative", std::abs(norm2(g) * N / a - 1), 1e-5);
    fft3(g, n, +1);
    double w = 0;
    Kokkos::parallel_reduce(N, KOKKOS_LAMBDA(const size_t i, double& m) {
      m = Kokkos::max(m, Kokkos::abs(double(g(i).real()) - normal(7, i))); }, Kokkos::Max<double>(w));
    check("FFT: forward and inverse restore the field", w, 1e-5);
  }
  {  // delta = A (cos kx + cos ky):  psi1_x = -(A/k) sin kx,  psi2_x = (A^2 / 2k) sin kx cos ky
    const double A = 0.3, k = 3 * kf;
    CGrid d("d", N);
    Kokkos::parallel_for(N, KOKKOS_LAMBDA(const size_t i) {
      const double x = box / n * double(i / (size_t(n) * n)), y = box / n * double(i / n % n);
      d(i) = Cplx(float(A * (Kokkos::cos(k * x) + Kokkos::cos(k * y))), 0.0f); });
    fft3(d, n, -1);
    const Field f = displacements(d, n, box);
    auto p = f.psi1[0], q = f.psi2[0], qy = f.psi2[1], qz = f.psi2[2];
    double e1 = 0, e2 = 0;
    Kokkos::parallel_reduce(N, KOKKOS_LAMBDA(const size_t i, double& a, double& b) {
      const double x = box / n * double(i / (size_t(n) * n)), y = box / n * double(i / n % n), B = A * A / (2 * k);
      a = Kokkos::max(a, Kokkos::abs(p(i) + A / k * Kokkos::sin(k * x)) / (A / k));
      b = Kokkos::max(b, (Kokkos::abs(q(i) - B * Kokkos::sin(k * x) * Kokkos::cos(k * y)) +
                          Kokkos::abs(qy(i) - B * Kokkos::sin(k * y) * Kokkos::cos(k * x)) + Kokkos::abs(double(qz(i)))) / B);
    }, Kokkos::Max<double>(e1), Kokkos::Max<double>(e2));
    check("Zel'dovich displacement of crossed plane waves", e1, 1e-5);
    check("second-order displacement of crossed plane waves", e2, 1e-4);
  }
  {  // an unperturbed lattice must project to a uniform image with the right mean
    Field f;
    f.n = n;
    f.box = box;
    for (int a = 0; a < 3; ++a) f.psi1[a] = RGrid("z", N), f.psi2[a] = RGrid("z", N);
    auto g = project(f, 1, 1, 2 * n, box / 4, 2, box / 32);
    double w = 0;
    Kokkos::parallel_reduce(g.extent(0), KOKKOS_LAMBDA(const size_t i, double& m) {
      m = Kokkos::max(m, Kokkos::abs(g(i) - 1.0)); }, Kokkos::Max<double>(w));
    check("unperturbed lattice projects to a uniform image", w, 1e-4);
  }
  {  // particles at small growth reproduce the input spectrum (fixed amplitudes: no cosmic variance)
    std::vector<double> k, P;
    for (int i = 0; i < 200; ++i) {
      k.push_back(1e-3 * std::pow(1e4, i / 199.0));
      P.push_back(1e4 * k[i] / 0.02 / std::pow(1 + std::pow(k[i] / 0.02, 2), 1.3));
    }
    const double D = 0.01;
    const Field f = displacements(gaussian_delta(n, box, 3, k, P, true), n, box);
    const Pk m = measure_pk(f, D, -3.0 / 7 * D * D, 12);
    double w = 0;
    for (size_t i = 0; i < m.k.size(); ++i)
      if (m.k[i] < 0.25 * M_PI * n / box) {
        const double p = 1e4 * m.k[i] / 0.02 / std::pow(1 + std::pow(m.k[i] / 0.02, 2), 1.3);
        w = std::max(w, std::abs(m.P[i] / (D * D * p) - 1));
      }
    check("P(k) of the particles against linear theory, k < k_Nyquist/4", w, 0.05);
  }
  std::printf(fails ? "FAILED\n" : "all checks passed\n");
  return fails ? 1 : 0;
}

static int run(const char* in, const std::string& out) {
  std::ifstream s(in);
  int n, npix, fixed, nk, nf, sub;
  double box, depth, ktr, edge;
  uint64_t seed;
  if (!(s >> n >> box >> seed >> npix >> depth >> ktr >> fixed >> sub >> edge >> nk)) throw std::runtime_error("bad input file");
  std::vector<double> k(nk), P(nk);
  for (int i = 0; i < nk; ++i) s >> k[i] >> P[i];
  s >> nf;
  std::vector<double> z(nf), d1(nf), d2(nf);
  for (int i = 0; i < nf; ++i) s >> z[i] >> d1[i] >> d2[i];
  if (!s) throw std::runtime_error("input file is truncated");
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const double t0 = now();
  const Field f = displacements(gaussian_delta(n, box, seed, k, P, fixed, ktr), n, box);
  Kokkos::fence();
  const double t1 = now();
  std::ofstream img(out + ".f32", std::ios::binary), pk(out + ".pk");
  for (int i = 0; i < nf; ++i) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), project(f, d1[i], d2[i], npix, depth, sub, edge));
    img.write(reinterpret_cast<const char*>(h.data()), std::streamsize(h.size() * sizeof(float)));
    const Pk m = measure_pk(f, d1[i], d2[i]);
    for (size_t j = 0; j < m.k.size(); ++j) pk << i << ' ' << m.k[j] << ' ' << m.P[j] << ' ' << m.modes[j] << '\n';
  }
  if (!img || !pk) throw std::runtime_error("write failed: " + out);
  std::printf("%d^3 = %.1f M particles: displacements %.2f s, %d frames %.2f s\n", n, f.size() / 1e6, t1 - t0, nf, now() - t1);
  return 0;
}

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  try {
    if (argc == 2 && !std::strcmp(argv[1], "test")) return tests();
    if (argc == 3) return run(argv[1], argv[2]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "genrel_lpt: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "usage: genrel_lpt test | genrel_lpt INPUT OUTPUT_PREFIX\n");
  return 2;
}
