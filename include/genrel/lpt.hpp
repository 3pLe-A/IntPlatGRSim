// SPDX-License-Identifier: GPL-3.0-or-later
// First- and second-order Lagrangian perturbation theory (Zel'dovich / 2LPT) in a periodic
// comoving box.  This is a perturbative approximation, not an N-body simulation: after
// trajectories cross, particles stream through each other instead of forming bound haloes.
//   x(q, z) = q + D1 psi1(q) + D2 psi2(q),   psi1 = -grad phi1,  psi2 = grad phi2,
//   lap phi1 = delta,  lap phi2 = sum_{i<j} (phi1,ii phi1,jj - phi1,ij^2),  D2 ~ -3/7 D1^2.
#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace genrel::lpt {

using Cplx = Kokkos::complex<float>;
using CGrid = Kokkos::View<Cplx*>;
using RGrid = Kokkos::View<float*>;
using Team = Kokkos::TeamPolicy<>;

// In-place 3D transform of an n^3 grid (n a power of two), index = (x * n + y) * n + z.
// sign = -1: forward, divided by n^3;  sign = +1: inverse, unnormalised.
inline void fft3(const CGrid& g, int n, int sign) {
  if (n < 2 || (n & (n - 1))) throw std::invalid_argument("fft3: grid size must be a power of two");
  Kokkos::View<Cplx*> tw("twiddle", n);
  auto th = Kokkos::create_mirror_view(tw);
  for (int i = 0; i < n; ++i) {
    const double a = sign * 2 * M_PI * i / n;
    th(i) = Cplx(float(std::cos(a)), float(std::sin(a)));
  }
  Kokkos::deep_copy(tw, th);
  using Scratch = Kokkos::View<Cplx*, Kokkos::DefaultExecutionSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
  const float norm = sign < 0 ? 1.0f / n : 1.0f;
  for (int axis = 0; axis < 3; ++axis) {
    const size_t stride = axis == 0 ? size_t(n) * n : axis == 1 ? n : 1;
    Kokkos::parallel_for(
        "fft_lines", Team(n * n, Kokkos::AUTO).set_scratch_size(1, Kokkos::PerTeam(2 * Scratch::shmem_size(n))),
        KOKKOS_LAMBDA(const Team::member_type& t) {
          const size_t u = t.league_rank() / n, v = t.league_rank() % n;
          const size_t base = axis == 0 ? u * n + v : axis == 1 ? u * n * n + v : (u * n + v) * n;
          Scratch a(t.team_scratch(1), n), b(t.team_scratch(1), n);
          Kokkos::parallel_for(Kokkos::TeamThreadRange(t, n), [&](int i) { a(i) = g(base + i * stride); });
          t.team_barrier();
          // Stockham autosort, radix 2: no bit reversal needed.
          bool in_a = true;
          for (int l = n / 2, m = 1; l >= 1; l /= 2, m *= 2) {
            const Cplx* s = in_a ? a.data() : b.data();
            Cplx* d = in_a ? b.data() : a.data();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, n / 2), [&](int i) {
              const int j = i / m, k = i % m;
              const Cplx p = s[j * m + k], q = s[j * m + k + n / 2];
              d[2 * j * m + k] = p + q;
              d[(2 * j + 1) * m + k] = (p - q) * tw(j * m);
            });
            t.team_barrier();
            in_a = !in_a;
          }
          const Cplx* s = in_a ? a.data() : b.data();
          Kokkos::parallel_for(Kokkos::TeamThreadRange(t, n), [&](int i) { g(base + i * stride) = s[i] * norm; });
        });
  }
  Kokkos::fence();
}

KOKKOS_INLINE_FUNCTION int freq(int i, int n) { return i <= n / 2 ? i : i - n; }

// Reproducible per-cell unit normal deviate (SplitMix64 + Box-Muller), independent of thread count.
KOKKOS_INLINE_FUNCTION double normal(uint64_t seed, uint64_t i) {
  auto mix = [](uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  const uint64_t a = mix(mix(seed) ^ (2 * i)), b = mix(mix(seed) ^ (2 * i + 1));
  const double u = (double(a >> 11) + 0.5) * 0x1.0p-53, v = double(b >> 11) * 0x1.0p-53;
  return Kokkos::sqrt(-2 * Kokkos::log(u)) * Kokkos::cos(2 * M_PI * v);
}

struct Field {
  int n = 0;
  double box = 0;       // comoving Mpc
  RGrid psi1[3], psi2[3];
  size_t size() const { return size_t(n) * n * n; }
};

// Gaussian density field delta_k at z = 0 from a tabulated linear P(k) (k ascending, 1/Mpc; P in Mpc^3).
// fixed_amplitude keeps random phases but sets |delta_k|^2 to its mean (no cosmic variance).
// k_trunc > 0 multiplies delta_k by exp(-k^2 / (2 k_trunc^2)) ("truncated" Zel'dovich).
inline CGrid gaussian_delta(int n, double box, uint64_t seed, const std::vector<double>& k, const std::vector<double>& P,
                            bool fixed_amplitude = false, double k_trunc = 0) {
  const size_t N = size_t(n) * n * n;
  const int m = int(k.size());
  Kokkos::View<double*> lk("lk", m), lp("lp", m);
  auto hk = Kokkos::create_mirror_view(lk), hp = Kokkos::create_mirror_view(lp);
  for (int i = 0; i < m; ++i) {
    hk(i) = std::log(k[i]);
    hp(i) = std::log(P[i]);
  }
  Kokkos::deep_copy(lk, hk);
  Kokkos::deep_copy(lp, hp);
  CGrid d("delta_k", N);
  Kokkos::parallel_for("noise", N, KOKKOS_LAMBDA(const size_t i) { d(i) = Cplx(float(normal(seed, i)), 0.0f); });
  fft3(d, n, -1);
  const double kf = 2 * M_PI / box, amp = std::sqrt(double(N) / (box * box * box));
  Kokkos::parallel_for(
      "colour", N, KOKKOS_LAMBDA(const size_t i) {
        const int x = int(i / (size_t(n) * n)), y = int(i / n % n), z = int(i % n);
        const double kx = kf * freq(x, n), ky = kf * freq(y, n), kz = kf * freq(z, n);
        const double q = Kokkos::sqrt(kx * kx + ky * ky + kz * kz);
        if (q == 0 || 2 * x == n || 2 * y == n || 2 * z == n) {
          d(i) = Cplx(0, 0);
          return;
        }
        const double l = Kokkos::log(q);
        int a = 0, b = m - 1;
        while (b - a > 1) {
          const int c = (a + b) / 2;
          (lk(c) <= l ? a : b) = c;
        }
        double s = amp * Kokkos::exp(0.5 * (lp(a) + (lp(b) - lp(a)) * (l - lk(a)) / (lk(b) - lk(a))));
        if (k_trunc > 0) s *= Kokkos::exp(-0.5 * q * q / (k_trunc * k_trunc));
        if (fixed_amplitude) s /= Kokkos::abs(d(i)) * Kokkos::sqrt(double(N));
        d(i) = d(i) * float(s);
      });
  return d;
}

namespace detail {
// out = Re inverse FFT of factor(k) * src(k);  kind 0..2: i k_a / k^2 (gradient), else second derivative k_a k_b / k^2.
inline void derivative(const CGrid& src, const CGrid& work, const RGrid& out, int n, double box, int a, int b, float sign) {
  const double kf = 2 * M_PI / box;
  Kokkos::parallel_for(
      "deriv", src.extent(0), KOKKOS_LAMBDA(const size_t i) {
        const int f[3] = {freq(int(i / (size_t(n) * n)), n), freq(int(i / n % n), n), freq(int(i % n), n)};
        const double k2 = double(f[0]) * f[0] + double(f[1]) * f[1] + double(f[2]) * f[2];
        const bool nyq = 2 * f[0] == n || 2 * f[1] == n || 2 * f[2] == n;
        if (k2 == 0 || nyq) work(i) = Cplx(0, 0);
        else if (b < 0) work(i) = src(i) * Cplx(0.0f, float(sign * f[a] / (k2 * kf)));
        else work(i) = src(i) * float(sign * f[a] * f[b] / k2);
      });
  fft3(work, n, +1);
  Kokkos::parallel_for("real", src.extent(0), KOKKOS_LAMBDA(const size_t i) { out(i) = work(i).real(); });
}
}  // namespace detail

inline Field displacements(const CGrid& delta_k, int n, double box) {
  Field f;
  f.n = n;
  f.box = box;
  const size_t N = f.size();
  CGrid w("work", N);
  for (int a = 0; a < 3; ++a) {
    f.psi1[a] = RGrid("psi1", N);
    f.psi2[a] = RGrid("psi2", N);
  }
  // Source of the second-order potential; psi2 arrays serve as temporaries.  phi1,ab = k_a k_b delta_k / k^2.
  auto s = f.psi1[0], p = f.psi2[0], q = f.psi2[1];
  detail::derivative(delta_k, w, p, n, box, 0, 0, 1);
  detail::derivative(delta_k, w, q, n, box, 1, 1, 1);
  Kokkos::parallel_for("s12", N, KOKKOS_LAMBDA(const size_t i) {
    s(i) = p(i) * q(i);
    p(i) += q(i);
  });
  detail::derivative(delta_k, w, q, n, box, 2, 2, 1);
  Kokkos::parallel_for("s3", N, KOKKOS_LAMBDA(const size_t i) { s(i) += p(i) * q(i); });
  for (auto [a, b] : {std::pair{0, 1}, {0, 2}, {1, 2}}) {
    detail::derivative(delta_k, w, q, n, box, a, b, 1);
    Kokkos::parallel_for("off", N, KOKKOS_LAMBDA(const size_t i) { s(i) -= q(i) * q(i); });
  }
  CGrid sk("source_k", N);
  Kokkos::parallel_for("copy", N, KOKKOS_LAMBDA(const size_t i) { sk(i) = Cplx(s(i), 0.0f); });
  fft3(sk, n, -1);
  for (int a = 0; a < 3; ++a) {
    detail::derivative(sk, w, f.psi2[a], n, box, a, -1, -1);       // grad phi2 = -i k S / k^2
    detail::derivative(delta_k, w, f.psi1[a], n, box, a, -1, +1);  // -grad phi1 = i k delta / k^2
  }
  return f;
}

KOKKOS_INLINE_FUNCTION double wrap(double x, double box) { return x - box * Kokkos::floor(x / box); }

// Position of particle i, comoving Mpc in [0, box).
struct Position {
  RGrid a0, a1, a2, b0, b1, b2;
  int n;
  double box, d1, d2;
  Position(const Field& f, double D1, double D2)
      : a0(f.psi1[0]), a1(f.psi1[1]), a2(f.psi1[2]), b0(f.psi2[0]), b1(f.psi2[1]), b2(f.psi2[2]), n(f.n), box(f.box), d1(D1), d2(D2) {}
  KOKKOS_INLINE_FUNCTION Kokkos::Array<double, 3> operator()(size_t i) const {
    const double h = box / n;
    return {wrap(h * double(i / (size_t(n) * n)) + d1 * a0(i) + d2 * b0(i), box),
            wrap(h * double(i / n % n) + d1 * a1(i) + d2 * b1(i), box), wrap(h * double(i % n) + d1 * a2(i) + d2 * b2(i), box)};
  }
};

// Surface density / mean of the slab 0 <= z < depth, cloud-in-cell on npix^2 pixels (row = y, column = x).
// The displacement field is interpolated trilinearly to sub^3 points per Lagrangian cell, so the dark-matter
// sheet, not the particle lattice, is imaged; sub * n a multiple of npix makes an unperturbed lattice uniform.
// The slab edges are linear ramps of width `edge` inside and outside the nominal faces.
inline RGrid project(const Field& f, double D1, double D2, int npix, double depth, int sub = 1, double edge = 0) {
  RGrid img("image", size_t(npix) * npix);
  const int n = f.n;
  const double box = f.box, g = box / n, h = box / npix;
  const double mean = double(f.size()) * sub * sub * sub * depth / box / (double(npix) * npix);
  auto a0 = f.psi1[0], a1 = f.psi1[1], a2 = f.psi1[2], b0 = f.psi2[0], b1 = f.psi2[1], b2 = f.psi2[2];
  Kokkos::parallel_for(
      "project", f.size(), KOKKOS_LAMBDA(const size_t i) {
        const int c[3] = {int(i / (size_t(n) * n)), int(i / n % n), int(i % n)};
        float u[8][3];
        for (int m = 0; m < 8; ++m) {
          const size_t j = (size_t((c[0] + (m & 1)) % n) * n + (c[1] + ((m >> 1) & 1)) % n) * n + (c[2] + ((m >> 2) & 1)) % n;
          u[m][0] = float(D1 * a0(j) + D2 * b0(j));
          u[m][1] = float(D1 * a1(j) + D2 * b1(j));
          u[m][2] = float(D1 * a2(j) + D2 * b2(j));
        }
        for (int s = 0; s < sub * sub * sub; ++s) {
          const float t[3] = {float(s / (sub * sub)) / sub, float(s / sub % sub) / sub, float(s % sub) / sub};
          double x[3];
          for (int d = 0; d < 3; ++d) {
            double v = 0;
            for (int m = 0; m < 8; ++m)
              v += u[m][d] * ((m & 1) ? t[0] : 1 - t[0]) * (((m >> 1) & 1) ? t[1] : 1 - t[1]) *
                   (((m >> 2) & 1) ? t[2] : 1 - t[2]);
            x[d] = wrap(g * (c[d] + t[d]) + v, box);
          }
          float w = float(1 / mean);
          if (edge > 0) {
            double z = wrap(x[2] + edge, box) - edge;  // in [-edge, box - edge)
            w *= float(Kokkos::clamp(0.5 + 0.5 * z / edge, 0.0, 1.0) * Kokkos::clamp(0.5 + 0.5 * (depth - z) / edge, 0.0, 1.0));
          } else if (x[2] >= depth) w = 0;
          if (w == 0) continue;
          const double U = x[0] / h, V = x[1] / h;
          const int a = int(U), b = int(V);
          const float p = float(U - a), q = float(V - b);
          const size_t ax = a % npix, ay = (a + 1) % npix, bx = b % npix, by = (b + 1) % npix;
          Kokkos::atomic_add(&img(bx * npix + ax), w * (1 - p) * (1 - q));
          Kokkos::atomic_add(&img(bx * npix + ay), w * p * (1 - q));
          Kokkos::atomic_add(&img(by * npix + ax), w * (1 - p) * q);
          Kokkos::atomic_add(&img(by * npix + ay), w * p * q);
        }
      });
  Kokkos::fence();
  return img;
}

struct Pk {
  std::vector<double> k, P, modes;
};

// Matter power spectrum of the particles (cloud-in-cell on the n^3 grid, window corrected, no shot-noise subtraction).
inline Pk measure_pk(const Field& f, double D1, double D2, int nbins = 40) {
  const int n = f.n;
  const size_t N = f.size();
  RGrid rho("rho", N);
  const Position pos(f, D1, D2);
  const double h = f.box / n;
  Kokkos::parallel_for(
      "cic", N, KOKKOS_LAMBDA(const size_t i) {
        const auto x = pos(i);
        int c[3];
        float w[3];
        for (int d = 0; d < 3; ++d) {
          const double u = x[d] / h;
          c[d] = int(u);
          w[d] = float(u - c[d]);
        }
        for (int m = 0; m < 8; ++m) {
          size_t id = 0;
          float g = 1;
          for (int d = 0; d < 3; ++d) {
            const int s = (m >> d) & 1;
            id = id * n + (c[d] + s) % n;
            g *= s ? w[d] : 1 - w[d];
          }
          Kokkos::atomic_add(&rho(id), g);
        }
      });
  CGrid d("d", N);
  Kokkos::parallel_for("c", N, KOKKOS_LAMBDA(const size_t i) { d(i) = Cplx(rho(i) - 1.0f, 0.0f); });
  rho = RGrid();
  fft3(d, n, -1);
  const double kf = 2 * M_PI / f.box, l0 = std::log(kf * 0.999), l1 = std::log(kf * n / 2), V = f.box * f.box * f.box;
  Kokkos::View<double* [3]> b("bins", nbins);
  Kokkos::parallel_for(
      "bin", N, KOKKOS_LAMBDA(const size_t i) {
        const int g[3] = {freq(int(i / (size_t(n) * n)), n), freq(int(i / n % n), n), freq(int(i % n), n)};
        const double k = kf * Kokkos::sqrt(double(g[0]) * g[0] + double(g[1]) * g[1] + double(g[2]) * g[2]);
        if (k == 0) return;
        const int j = int(nbins * (Kokkos::log(k) - l0) / (l1 - l0));
        if (j < 0 || j >= nbins) return;
        double w = 1;
        for (int a = 0; a < 3; ++a) {
          const double u = M_PI * g[a] / n;
          if (g[a]) w *= Kokkos::sin(u) / u;
        }
        const double re = d(i).real(), im = d(i).imag();
        Kokkos::atomic_add(&b(j, 0), 1.0);
        Kokkos::atomic_add(&b(j, 1), k);
        Kokkos::atomic_add(&b(j, 2), (re * re + im * im) * V / (w * w * w * w));
      });
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
  Pk out;
  for (int j = 0; j < nbins; ++j)
    if (hb(j, 0) > 0) {
      out.k.push_back(hb(j, 1) / hb(j, 0));
      out.P.push_back(hb(j, 2) / hb(j, 0));
      out.modes.push_back(hb(j, 0));
    }
  return out;
}

}  // namespace genrel::lpt
