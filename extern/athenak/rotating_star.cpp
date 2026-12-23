//========================================================================================
// Collapse of a rotating star in full 3D, for AthenaK.
// Structure based on dyngr_tov.cpp: Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the
// Athena code team.  Licensed under the 3-clause BSD License (see AthenaK's LICENSE).
//========================================================================================
//! \file rotating_star.cpp
//! \brief Reads an equilibrium star made by genrel (python/genrel/rotating_star.py, export_athenak) and sets
//!   g_ij = A^2 delta_ij + (B^2 - A^2) / (r sin)^2 m_i m_j,  m = (-y, x, 0),
//!   K_ij = -B^2 (m_i d_j w + m_j d_i w) / (2 N),  lapse N, shift -w m,  fluid velocity (Omega - w) m / N.
//! The pressure is multiplied by problem/pressure_factor (below 1: the star collapses).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_amr.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"

namespace {
constexpr int kFields = 7;  // nu, A^2, (B^2-A^2)/(r sin)^2, w, w_r / r, w_th / (r^2 sin), log enthalpy

KOKKOS_INLINE_FUNCTION
void Weights(Real u, int n, int &i0, Real w[4]) {  // cubic Lagrange interpolation
  i0 = static_cast<int>(u) - 1;
  i0 = (i0 < 0) ? 0 : ((i0 > n - 4) ? n - 4 : i0);
  Real t = u - i0;
  w[0] = -(t-1)*(t-2)*(t-3)/6;
  w[1] = t*(t-2)*(t-3)/2;
  w[2] = -t*(t-1)*(t-3)/2;
  w[3] = t*(t-1)*(t-2)/6;
}

void History(HistoryData *pdata, Mesh *pm) {
  pdata->nhist = 3;
  pdata->label[0] = "rho-max";
  pdata->label[1] = "alpha-min";
  pdata->label[2] = "rho-max-out";  // largest density where the lapse exceeds 0.3
  auto &w0 = pm->pmb_pack->pmhd->w0;
  auto &adm = pm->pmb_pack->padm->adm;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  Real rmax = 0, amin = 1, rout = 0;
  Kokkos::parallel_reduce("rot_hist", Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>(DevExeSpace(),
    {0, ks, js, is}, {pm->pmb_pack->nmb_thispack, ks + indcs.nx3, js + indcs.nx2, is + indcs.nx1}),
  KOKKOS_LAMBDA(int m, int k, int j, int i, Real &a, Real &b, Real &c) {
    a = fmax(a, w0(m,IDN,k,j,i));
    b = fmin(b, adm.alpha(m,k,j,i));
    if (adm.alpha(m,k,j,i) > 0.3) c = fmax(c, w0(m,IDN,k,j,i));
  }, Kokkos::Max<Real>(rmax), Kokkos::Min<Real>(amin), Kokkos::Max<Real>(rout));
  pdata->hdata[0] = rmax;  // correct on one rank only: AthenaK adds the values of all ranks
  pdata->hdata[1] = amin;
  pdata->hdata[2] = rout;
}

void Refine(MeshBlockPack *pmbp) { pmbp->pz4c->pamr->Refine(pmbp); }
}  // namespace

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_ref_func = Refine;
  user_hist_func = History;
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pz4c == nullptr || pmbp->pdyngr == nullptr) {
    std::cout << "rotating_star needs the blocks <z4c>, <adm> and <mhd>" << std::endl;
    exit(EXIT_FAILURE);
  }
  // read the table
  std::string fname = pin->GetString("problem", "star");
  Real factor = pin->GetOrAddReal("problem", "pressure_factor", 1.0);
  FILE *f = std::fopen(fname.c_str(), "rb");
  double head[8];
  if (f == nullptr || std::fread(head, sizeof(double), 8, f) != 8) {
    std::cout << "cannot read " << fname << std::endl;
    exit(EXIT_FAILURE);
  }
  int nr = static_cast<int>(head[0]), nth = static_cast<int>(head[1]);
  std::vector<double> buf(static_cast<size_t>(kFields)*nr*nth);
  if (std::fread(buf.data(), sizeof(double), buf.size(), f) != buf.size()) {
    std::cout << fname << " is too short" << std::endl;
    exit(EXIT_FAILURE);
  }
  std::fclose(f);
  DvceArray3D<Real> tab("star", kFields, nr, nth);
  auto htab = Kokkos::create_mirror_view(tab);
  for (int q = 0; q < kFields; ++q)
    for (int i = 0; i < nr; ++i)
      for (int j = 0; j < nth; ++j) htab(q,i,j) = buf[(static_cast<size_t>(q)*nr + i)*nth + j];
  Kokkos::deep_copy(tab, htab);
  Real re = head[2], Omega = head[3], K = head[4], gam = head[5];
  if (global_variable::my_rank == 0) {
    std::cout << "Rotating star: M = " << head[6] << ", J/M^2 = " << head[7]/(head[6]*head[6])
              << ", equator at r = " << re << ", pressure x " << factor << std::endl;
  }

  auto &indcs = pmy_mesh_->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int is = indcs.is, js = indcs.js, ks = indcs.ks, ng = indcs.ng;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int n1 = nx1 + 2*ng, n2 = nx2 + 2*ng, n3 = nx3 + 2*ng;
  auto &w0 = pmbp->pmhd->w0;
  auto &adm = pmbp->padm->adm;
  par_for("pgen rotating star", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real z = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real cyl2 = x*x + y*y, r = sqrt(cyl2 + z*z);
    Real s = r/(r + re), th = atan2(sqrt(cyl2), fabs(z));
    int ir, it;
    Real wr[4], wt[4], q[kFields];
    Weights(s*(nr - 1), nr, ir, wr);
    Weights(th*(nth - 1)/(0.5*M_PI), nth, it, wt);
    for (int n = 0; n < kFields; ++n) {
      q[n] = 0;
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) q[n] += wr[a]*wt[b]*tab(n, ir + a, it + b);
    }
    if (z < 0) q[5] = -q[5];  // odd across the equator; the table covers z >= 0
    Real N = exp(q[0]), A2 = q[1], w = q[3];
    Real B2 = A2 + q[2]*cyl2;
    Real mv[3] = {-y, x, 0.0};
    // d_i w = w_r x_i / r + (w_th / r) e_th,  e_th = (x z, y z, -cyl^2) / (r cyl)
    Real dw[3] = {q[4]*x + q[5]*x*z/r, q[4]*y + q[5]*y*z/r, q[4]*z - q[5]*cyl2/r};
    for (int a = 0; a < 3; ++a) {
      for (int b = a; b < 3; ++b) {
        adm.g_dd(m,a,b,k,j,i) = (a == b ? A2 : 0.0) + q[2]*mv[a]*mv[b];
        adm.vK_dd(m,a,b,k,j,i) = -B2*(mv[a]*dw[b] + mv[b]*dw[a])/(2.0*N);
      }
      adm.beta_u(m,a,k,j,i) = -w*mv[a];
    }
    adm.alpha(m,k,j,i) = N;
    adm.psi4(m,k,j,i) = pow(A2*A2*B2, 1.0/3.0);
    Real d = 0.0, p = 0.0, u = 0.0;
    if (q[6] > 0.0 && r <= 1.05*re) {
      d = pow(expm1(q[6])*(gam - 1.0)/(gam*K), 1.0/(gam - 1.0));
      p = K*pow(d, gam);
      Real v = (Omega - w)/N;
      u = v/sqrt(1.0 - B2*cyl2*v*v);
    }
    w0(m,IDN,k,j,i) = d;
    w0(m,IPR,k,j,i) = p*factor;
    w0(m,IVX,k,j,i) = u*mv[0];
    w0(m,IVY,k,j,i) = u*mv[1];
    w0(m,IVZ,k,j,i) = 0.0;
  });
  Kokkos::deep_copy(pmbp->pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmbp->pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmbp->pmhd->b0.x3f, 0.0);
  Kokkos::deep_copy(pmbp->pmhd->bcc0, 0.0);

  pmbp->pdyngr->PrimToConInit(0, n1-1, 0, n2-1, 0, n3-1);
  switch (ng) {
    case 2: pmbp->pz4c->ADMToZ4c<2>(pmbp, pin); pmbp->pz4c->ADMConstraints<2>(pmbp); break;
    case 3: pmbp->pz4c->ADMToZ4c<3>(pmbp, pin); pmbp->pz4c->ADMConstraints<3>(pmbp); break;
    case 4: pmbp->pz4c->ADMToZ4c<4>(pmbp, pin); pmbp->pz4c->ADMConstraints<4>(pmbp); break;
  }
}
