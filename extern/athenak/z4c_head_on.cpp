//========================================================================================
// Head-on collision of two black holes released from rest, for AthenaK.
// Based on z4c_one_puncture.cpp: Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the
// Athena code team.  Licensed under the 3-clause BSD License (see AthenaK's LICENSE).
//========================================================================================
//! \file z4c_head_on.cpp
//! \brief Brill-Lindquist data: g_ij = psi^4 delta_ij, K_ij = 0 with
//!        psi = 1 + m1 / (2 |x - x1|) + m2 / (2 |x - x2|),
//! an exact solution of the constraints.  Total (ADM) mass m1 + m2; the holes sit on the x axis.

#include <algorithm>
#include <cmath>
#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_amr.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cell_locations.hpp"

namespace {
void BrillLindquist(MeshBlockPack *pmbp, ParameterInput *pin) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int is = indcs.is, js = indcs.js, ks = indcs.ks, ng = indcs.ng;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int nmb = pmbp->nmb_thispack;
  Real m1 = pin->GetOrAddReal("problem", "m1", 0.5), m2 = pin->GetOrAddReal("problem", "m2", 0.5);
  Real x1 = pin->GetOrAddReal("problem", "x1", 3.0), x2 = pin->GetOrAddReal("problem", "x2", -3.0);
  adm::ADM::ADM_vars &adm = pmbp->padm->adm;
  par_for("pgen head on", DevExeSpace(), 0, nmb-1, ks-ng, ks+nx3-1+ng, js-ng, js+nx2-1+ng, is-ng, is+nx1-1+ng,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real z = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real ra = std::sqrt((x-x1)*(x-x1) + y*y + z*z), rb = std::sqrt((x-x2)*(x-x2) + y*y + z*z);
    Real psi = 1.0 + 0.5*m1/ra + 0.5*m2/rb;
    adm.psi4(m,k,j,i) = psi*psi*psi*psi;
    for (int a = 0; a < 3; ++a)
      for (int b = a; b < 3; ++b)
        adm.g_dd(m,a,b,k,j,i) = (a == b ? adm.psi4(m,k,j,i) : 0.0);
  });  // K_ij is zero when the views are created
}
void Refine(MeshBlockPack *pmbp) { pmbp->pz4c->pamr->Refine(pmbp); }
}  // namespace

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_ref_func = Refine;
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pz4c == nullptr) {
    std::cout << "z4c_head_on needs a <z4c> block in the input file" << std::endl;
    exit(EXIT_FAILURE);
  }
  BrillLindquist(pmbp, pin);
  pmbp->pz4c->GaugePreCollapsedLapse(pmbp, pin);
  switch (pmy_mesh_->mb_indcs.ng) {
    case 2: pmbp->pz4c->ADMToZ4c<2>(pmbp, pin); break;
    case 3: pmbp->pz4c->ADMToZ4c<3>(pmbp, pin); break;
    case 4: pmbp->pz4c->ADMToZ4c<4>(pmbp, pin); break;
  }
  pmbp->pz4c->Z4cToADM(pmbp);
  switch (pmy_mesh_->mb_indcs.ng) {
    case 2: pmbp->pz4c->ADMConstraints<2>(pmbp); break;
    case 3: pmbp->pz4c->ADMConstraints<3>(pmbp); break;
    case 4: pmbp->pz4c->ADMConstraints<4>(pmbp); break;
  }
}
