# Third-party software and data

genrel itself is GPL-3.0-or-later. This repository contains no third-party
source code (except `extern/athenak/z4c_head_on.cpp` and `rotating_star.cpp`, adapted from AthenaK examples, and the `.patch` files, which quote a few lines of AthenaK), binaries, waveform files or detector data. You install the
packages below yourself. Licences were read in December 2026 from the
installed packages at the versions given.

## Linked into the C++ engine

| package | tested version | licence | needed for |
|---|---|---|---|
| Kokkos | 5.3.1 | Apache-2.0 with LLVM exceptions | everything |
| HDF5 (C library) | system or own build | BSD-style | everything |
| nanobind | 3.1.0 | BSD | Python module |
| CLASS | 3.4.5 | LGPL-3.0; cite arXiv:1104.2933 | perturbations, optional |
| NVIDIA CUDA runtime | 13.0 compiler | proprietary | GPU builds only |

These licences allow use in a GPL-3.0 program. If you hand out **compiled GPU
builds**, check first how the CUDA runtime's terms and the GPL apply to them.
Publishing the source raises no such question.

## Python packages

| package | tested version | licence | used by |
|---|---|---|---|
| numpy, scipy, h5py, astropy, sympy | see `requirements/` | BSD | engine, tests |
| matplotlib | 3.11.2 | PSF-style | figures |
| passagemath-standard (SageManifolds) | 10.8.16 | GPL-2.0-or-later | `genrel.symbolic` |
| healpy | 1.20.1 | GPL-2.0-or-later in its source files (its package metadata says GPL-2.0-only) | `scripts/cosmo_cmb_sky.py` |
| LALSuite | 8.0.2 | GPL-3.0-or-later | `genrel.gw` |
| pySEOBNR | 0.3.7 | GPL-3.0-or-later | SEOBNRv5 waveforms |
| Bilby, dynesty | 2.8.3, 3.1.0 | MIT | estimation on the CPU |
| jim, flowMC | 0.6.1, 0.6.5 | MIT | estimation on the GPU |
| ripple | 0.5.1 | GPL-2.0-or-later and MIT | waveforms for jim |
| JAX | 0.12.1 | Apache-2.0 | jim |
| GWpy, ligo.skymap | 4.1.0, 2.5.4 | GPL-3.0-or-later | open data, sky maps |
| gwosc, qnm, surfinBH, sxs | see `requirements/` | MIT | data access, checks |

## Separate programs

| program | licence | use |
|---|---|---|
| ffmpeg | LGPL or GPL, depending on the build | writes PNG and MP4 files; genrel starts it as a separate process |
| gevolution 1.2, LATfield2 | MIT, MIT-style; cite Nature Phys. 12, 346 (2016) | relativistic N-body runs |
| AthenaK (commit d59a54b, December 2026) | BSD-3-Clause; cite [arXiv:2409.16053](https://arxiv.org/abs/2409.16053) and [arXiv:2409.10383](https://arxiv.org/abs/2409.10383) | black-hole mergers and rotating collapse in full 3D; `extern/athenak/` holds our problem files, based on AthenaK's own examples |
| [TwoPuncturesC](https://github.com/computationalrelativity/TwoPuncturesC) (commit ec563ae) | no licence file, so nothing from it is included here; cite [arXiv:gr-qc/0404056](https://arxiv.org/abs/gr-qc/0404056) and [arXiv:2101.08289](https://arxiv.org/abs/2101.08289) | initial data of the orbiting merger; put it in AthenaK's folder as `twopuncturesc` |
| CAMB 2.0.5 | LGPL **plus extra conditions** | cross-check in `scripts/cosmo_vs_camb.py` only |

CAMB's extra conditions (for example, that papers using its results go to
arXiv no later than journal submission) do not fit the GPL. genrel therefore
never links or ships it, and no other part of genrel needs it. Read its licence
before you publish results made with that script.

## Data

Nothing here is stored in the repository.

- **Strain data** for GW150914 and GW250114 are downloaded from the
  [Gravitational Wave Open Science Center](https://gwosc.org) when a script
  runs. Follow its terms and acknowledgement text when you publish.
- **LVK posterior samples** used for comparison (GWTC-2.1 and GWTC-5.0) come from
  the collaboration's Zenodo releases. This repository quotes only medians and
  interval widths.
- **NRSur7dq4** needs its data file from Zenodo record 14999310.
- **SXS:BBH:1132** is fetched by the `sxs` package.
