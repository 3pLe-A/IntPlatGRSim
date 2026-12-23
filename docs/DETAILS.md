# Methods, validation and results

This is the detailed record behind the [README](../README.md): what each part
computes, how it was checked, and what it gave. All timings and test numbers
were measured in December 2026 on one machine (RTX 4080 SUPER, Ryzen 9 7900X),
at the time each part was finished; test counts have grown since. Movies and figures named here
are not in the repository. The scripts write them to `outputs/`.
What does not work is in [STRESS_REPORT.md](../STRESS_REPORT.md).

## Milestone 1: test particles around black holes


- **Metrics**: Minkowski, Schwarzschild and Kerr in horizon-penetrating
  Kerr–Schild Cartesian coordinates. Metric derivatives come from forward-mode
  automatic differentiation (`include/genrel/dual.hpp`), so a new metric only
  needs `g^{μν}(x)` written once as a template (see `include/genrel/metrics.hpp`).
- **Dynamics**: Hamiltonian geodesic equations, `H = ½ g^{μν} p_μ p_ν`,
  integrated in FP64 with an adaptive Dormand–Prince 5(4) scheme and cubic
  Hermite dense output. Each GPU thread integrates one trajectory. The run stops
  at the horizon, at an escape radius, or at a time or step limit.
- **Initial data**: from the constants of motion (E, L_z, Q), from orbital
  elements (p, e, inclination) for Kerr, or from a position and a coordinate
  velocity for any metric (timelike or null).
- **Scenarios**: bound orbits (circular, eccentric and precessing, inclined with
  Lense–Thirring precession), zoom-whirl near the separatrix, a plunge across
  the separatrix, escape with E > 1, hyperbolic scattering and capture, and null
  geodesics including the prograde and retrograde circular photon orbits.
- **Output**: HDF5 in the `genrel-trajectories` schema (`include/genrel/io.hpp`).
  It stores the state and the invariants H, E, L_z and the Carter constant Q,
  sampled uniformly in coordinate time.
- **Movies**: `genrel_render` ray-casts the outer horizon and the ergosurface,
  draws depth-tested worldlines with a clock in units of M, and pipes the frames
  to ffmpeg to make an MP4.

Units are geometric (G = c = 1, M = 1). The spin points along +z.

## Validation (ctest, RTX 4080 SUPER)

| test | result |
|---|---|
| metric_identity | ‖g g⁻¹ − 1‖ = 2.2e-16; autodiff matches finite differences to 1.8e-11 |
| schwarzschild_isco | ISCO from R″ = 0 is 6M to 4e-10; separatrix 6 + 2e is exact; circular orbit at r = 6.5M holds to 1.4e-9 over 2000 M |
| kerr_isco | numerical ISCO matches Bardeen–Press–Teukolsky to < 1e-9 for a = 0.5, 0.9, 0.99, prograde and retrograde |
| photon_sphere | r = 3M orbit holds to 9e-10 for 50 M; Kerr a = 0.9 prograde and retrograde photon orbits hold for 40 M |
| perihelion | azimuth per radial period at p = 20, e = 0.3 matches the exact elliptic-integral value to 4.8e-13 rad |
| conservation | Kerr a = 0.9, p = 8, e = 0.4, i = 45°, 10⁴ M: \|ΔH\| = 7.6e-11, \|ΔE\| = 1e-16, \|ΔL_z\|/L_z = 6.9e-10, \|ΔQ\|/Q = 1.3e-9 |
| cpu_gpu | 33 scattering orbits: same outcome for each, states agree to 6.5e-9 (relative) |
| hdf5_roundtrip | write followed by read returns the data exactly |
| cosmo_analytic | Einstein–de Sitter, radiation and flat matter+Λ: age, a(t) and χ(z) match the closed forms to ≤ 1e-15; Planck-like age is 13.786 Gyr |
| flrw_redshift | GPU null geodesic emitted at z = 3 reaches the observer at exactly t0 (\|x\|/χ ≈ 3e-12) with E_emit/E_obs = 1 + z to 3e-11; flat, open and closed |
| kasner | p₁+p₂+p₃ = p₁²+p₂²+p₃² = 1; photon energy ∝ t^{−p₁} to 1e-13 |
| sds | horizons are roots to 1e-16; photon sphere stays at 3M with Λ; a particle at rest at the static radius stays there |
| star_tov | interior pressure satisfies TOV to 1e-10; metric continuous at the surface; mass shell holds through the star |

**pytest (21/21 passed, 2 min 39 s)**: our distances, age, lookback time and
H(z) match astropy to 1e-6 (relative) for flat ΛCDM with radiation and for
open/closed models; the GPU geodesic redshift matches 1/a to 1e-9 through the
bindings; Kerr orbit invariants and HDF5 round trip pass; Schwarzschild, RN
(with ∇F = 0), SdS/de Sitter, the Friedmann equations, a ∝ t^{2/3} and
t^{1/2}, de Sitter and Milne slicings, the Kasner rules, TOV for the
constant-density star and parabolic LTB are all derived and certified; and the
RN metric goes through codegen, compiles, runs on the GPU and holds a circular
orbit to 1e-7.

## Performance (RTX 4080 SUPER vs Ryzen 9 7900X, 24 threads, FP64)

- GPU: 131 072 geodesics to t = 300 M in 0.39 s, which is 3.4e5 geodesics/s
  and 9.7e7 RK steps/s.
- CPU (OpenMP): 7.8e4 geodesics/s and 2.3e7 RK steps/s.
- The GPU is **4.3×** faster. Consumer Ada GPUs run FP64 at 1/64 of their FP32
  rate, so the GPU advantage in double precision is modest. Ray tracing for
  lensing images (milestone 2) can use mixed precision.
- Movies: 900 frames at 1280×720 take about 35–75 s each on the CPU.

## Movies
`bound_orbits`, `zoom_whirl`, `scattering`, `photons` (milestone 1);
`star` (particles and light passing through a constant-density star),
`lcdm` (comoving galaxies in an expanding ΛCDM universe and light from
z = 1, 3, 6 reaching us today, with t, a, z and the photon's accumulated
redshift), `kasner` (a sphere of test particles deformed by anisotropic
expansion) and `sds` (a black hole in de Sitter space: matter inside the static
radius falls in, matter outside it is carried away).

## Milestone 2: cosmology, the symbolic Einstein solver and Python

### Cosmological relativity (C++, `include/genrel/cosmology.hpp`)
- **Friedmann background** with radiation, matter, curvature and CPL dark
  energy w(a) = w0 + wa(1 − a). Defaults are Planck-2018-like and can be
  overridden. It gives a(t), H(z), cosmic and conformal time, age, lookback
  time, comoving/transverse/luminosity/angular-diameter distances, and the
  Hubble radius, particle horizon and event horizon. Integrals use 8-point
  Gauss–Legendre on a 20 000-node ln a grid.
- **FLRW metric** for the geodesic engine, in comoving Cartesian coordinates,
  with k = −1/0/+1. a(t) is stored as a cubic-Hermite table in Kokkos
  `SharedSpace`, so dual numbers differentiate it on the GPU.
- **Other spacetimes**: Kasner (vacuum Bianchi I), Schwarzschild–de Sitter
  (with its black-hole horizon, cosmological horizon and static radius), and a
  constant-density star (Schwarzschild interior + exterior) that particles and
  light pass through.
- **Scenarios**: `star`, `lcdm` (comoving galaxies plus light emitted at
  z = 1, 3, 6 that reaches us exactly today), `kasner` and `sds`.

### Symbolic Einstein equations (`python/genrel/symbolic`, SageManifolds via passagemath)
```python
from genrel.symbolic import Assumptions, build, solve, identify, SPHERICAL
P = build(Assumptions("static_spherical", "maxwell"))      # ansatz + T_ab + E_ab
s = solve(P)                                               # closed form, certified
identify(s.metric, "spherical", SPHERICAL)                 # [("Reissner-Nordstrom", {M_c: M, Q_c: Q}), ...]
from genrel.symbolic import codegen                        # solved metric -> C++ -> GPU geodesics
exe = codegen.build(codegen.generate(s.metric, "static_spherical", "rn", {"M": 1, "Q": 0.5}, mass=1, horizon=1.866))
```
- **Assumptions**: static spherical, stationary axisymmetric (Lewis–Papapetrou;
  equations only), FLRW (k = −1/0/+1), Bianchi I, LTB. Matter: vacuum, Λ,
  perfect fluid p = wρ, dust, a Maxwell field (charged spherical) and a
  minimally coupled scalar field (equations only).
- **Pipeline**: build the metric ansatz → form E_ab = G_ab + Λg_ab − 8πT_ab →
  reduce (Hamiltonian constraint, energy conservation) → closed form with
  `desolve` or an ansatz (power law, exponential), otherwise numerics → certify
  by substituting back and simplifying every E_ab to zero, or report a residual
  norm for numeric solutions → identify by matching R, R_abR^ab and the
  Kretschmann scalar against a catalogue of known solutions (Minkowski,
  Schwarzschild, RN, de Sitter, SdS, RN–dS, Schwarzschild interior, FLRW
  dust/radiation, de Sitter slicing, Kasner) → generate C++ for the GPU engine.
- Results (all certified): vacuum → Schwarzschild; Maxwell →
  Reissner–Nordström, and the field satisfies ∇_aF^{ab} = 0; Λ-vacuum →
  Schwarzschild–de Sitter (M = 0 gives de Sitter); dust → a ∝ t^{2/3};
  radiation → a ∝ t^{1/2}; Λ-vacuum FLRW → de Sitter; k = −1 vacuum → Milne,
  recognised as flat spacetime; Bianchi I vacuum → the Kasner conditions;
  parabolic LTB dust; constant-density star → TOV solved numerically and
  matching the Schwarzschild interior.

### Python bindings (`genrel`, nanobind)
`genrel.integrate`, `state_from_constants`, `state_from_velocity`,
`invariants`, `Background`, `kerr.*`, `write_trajectories`,
`read_trajectories` and `render_movie`. Every loop runs in C++ and states come
back as NumPy arrays. Build with `-DGENREL_PYTHON=ON` and set
`PYTHONPATH=python`. The Python module needs Kokkos built as
shared libraries.

## Milestone 3: observable spacetime effects

### GPU ray tracer (`include/genrel/raytrace.hpp`, `apps/genrel_image.cpp`)
- **Camera**: a pinhole camera at any event, with an orthonormal tetrad built
  by Gram–Schmidt in the local metric. The observer is static, a ZAMO
  (automatically inside an ergoregion), or follows any given 4-velocity, such
  as a freely falling camera, which brings in aberration automatically.
- **Rays**: backward null geodesics k = −u + nⁱeᵢ, so that E_obs = 1. They
  are integrated with the same Dormand–Prince stepper, which now takes the
  floating-point type as a template parameter. FP32 is used for images and
  FP64 for validation.
- **What rays hit**:
  - the horizon. In ingoing Kerr–Schild coordinates, rays falling onto the
    past horizon are detected by t → −∞ or by step-size collapse next to the
    horizon.
  - the celestial sphere, with stars and a 15° coordinate grid so that lensing
    is easy to see.
  - an optically thick, geometrically thin prograde Keplerian disk with
    Page–Thorne flux, redshift g = 1/(k·u_emit) and intensity ∝ g⁴F.
    Higher-order images appear naturally.
- **Output**: PNG via ffmpeg, and NumPy arrays through `genrel.raytrace()`
  (rgb, pixel class, g, r_hit).
- **Timings (RTX 4080 SUPER)**: 1920×1080, Kerr a = 0.9 with disk and sky:
  - FP32: 0.066 s (31.6 Mrays/s, 37 steps per ray);
  - FP64: 2.45 s (0.85 Mrays/s).
  - FP32 is 37× faster and classifies more than 99.5% of pixels the same as
    FP64 (redshift error < 1e-4; test `fp32_vs_fp64`).
  - Movie frames at 1280×720 take 0.035 s.

### Fields and surfaces (`include/genrel/fields.hpp`, `apps/genrel_fields.cpp`)
- **Curvature**: Christoffel symbols from dual numbers, Riemann tensor,
  tetrads, the ZAMO angular velocity ω = −g_tφ/g_φφ, and the Weyl parts
  E_ij and B_ij in any observer frame.
- **Tendex and vortex lines**: integral curves of the eigenvectors of E_ij
  and B_ij (Nichols et al. 2011), with horizon tendicity and vorticity.
- **Gyroscopes**: parallel transport of the spin covector along geodesics,
  as a 12-component system.
- **Special surfaces for any stationary metric**: event horizon (g^{RR} = 0
  with the trapped side inside), ergosurface (g_tt = 0), equatorial photon
  orbits and ISCO, all from Killing-vector inner products. They are stored in
  HDF5 `/surfaces` and drawn by the movie renderer, so generated metrics get
  them too.

### Validation (ctest 23/23, pytest 22/22)
| test | result |
|---|---|
| shadow_schwarzschild | shadow angular radius for static observers at 20 M and 1000 M = asin(√27 M/r · √(1−2M/r)) to 1e-12 |
| shadow_kerr | horizontal shadow edges vs the Bardeen critical curve for a = 0.5, 0.9, 0.998 at i = 90°, 60°, 17°: all within 1.1e-4 M (observer at 10⁵ M) |
| deflection | light bending at b = 500 M and 2000 M = 4M/b + 15πM²/4b² + 128M³/3b³ to 3e-7 (relative) |
| disk | Page–Thorne closed form = integral form to 1e-10; face-on redshift g = √(1−3M/r)/√(1−2M/r_obs) to 3e-8 |
| fp32_vs_fp64 | FP32 images agree with FP64 (> 99.5% of pixels, \|Δg\| < 1e-4) |
| frame_dragging | ω on the horizon = Ω_H = a/(r₊²+a²) to machine precision for a = 0.5, 0.9, 0.998; ω → 2J/r³ |
| geodetic | gyroscope on circular Schwarzschild orbits precesses 2π[1−√(1−3M/r)] per orbit to 2e-8 |
| lense_thirring | nodal precession of inclined Kerr orbits = Ω_φ − Ω_θ to 0.1%; → 2J/r³ in the weak field (4% at r = 200 M, as expected from O(a/√r) terms) |
| tidal | Schwarzschild eigenvalues (−2M/r³, M/r³, M/r³) to 1e-14 with a radial stretching eigenvector and B = 0; Kerr E and B symmetric and traceless to 1e-11 |
| surfaces | generic horizon and ergosurface lie on Kerr's r₊ and 1+√(1−a²cos²θ) to 1e-15; ISCO and photon orbits match BPT; SdS picks the black-hole horizon, not the cosmological one |

### Movies and stills
- `kerr_orbit_raytraced.mp4`: a static camera circling a Kerr hole
  (a = 0.9) at r = 35 M, inclination 15°–95°, with the disk and the lensed sky
- `schwarzschild_infall.mp4`: a freely falling camera from r = 30 M through
  the horizon to r = 0.2 M, split screen (toward the hole | back outward);
  the camera's worldline is itself integrated by the engine
- `lensing_flyby.mp4`: a Schwarzschild hole crossing a star field, with an
  Einstein ring at alignment
- `tendex.mp4`, `vortex.mp4`: Kerr tendex and vortex lines, with the horizon
  coloured by tendicity or vorticity
- `gyroscope.mp4`: a gyroscope on an inclined eccentric Kerr orbit
  (geodetic + Lense–Thirring precession)
- `stills/shadow_a*.png` and `stills/disk_a*.png`: shadows and disks for
  a = 0, 0.5, 0.9, 0.998

## Milestone 4: gravitational waves, source ↔ detector (`python/genrel/gw`)

The GW stack reuses established, validated codes and does not reimplement them.
Python orchestrates; the heavy work stays in LAL's C code or in JAX kernels on
the GPU. It lives in its own Python environment, so its
numpy/JAX pins don't disturb the Sage environment.

The packages, their versions and licences are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

### Forward: source → detector
- `genrel.gw.Binary` → `polarizations()` / `modes()` for IMRPhenomXPHM (LAL;
  modes via IMRPhenomTPHM, because this LAL build does not provide XPHM
  time-domain modes), SEOBNRv5PHM (pySEOBNR) and NRSur7dq4 (LAL data file
  from Zenodo 14999310).
- `project()` applies antenna patterns and light-travel delays for H1, L1,
  V1 and K1. `colored_noise()` and `psd()` use the O4 design curves of
  T1800545 (aLIGO 175 Mpc, AdV O4, KAGRA 80 Mpc). `optimal_snr()`,
  `matched_filter_snr()` and `mismatch()` compute SNRs and overlaps. KAGRA O4
  strain is not public, so K1 is simulation-only.
- **Validation (pytest 7/7)**:
  - antenna patterns from the arm geometry match LAL to 3e-7 (LAL stores the
    tensor in single precision);
  - H1–L1 delays stay within the 10 ms baseline;
  - peak |r h₂₂/M| for q = 1, non-spinning: SEOBNRv5PHM 0.3941, NRSur7dq4
    0.3937 and IMRPhenomTPHM 0.3938 against SXS:BBH:1132's 0.3934;
  - mismatches for a precessing GW150914-like system: XPHM–SEOBNRv5PHM
    0.70%, XPHM–NRSur 0.70%, SEOBNRv5PHM–NRSur 0.49%;
  - the design-PSD noise reproduces its PSD to 5%;
  - matched-filter SNR in noise is within ~1σ of the optimal SNR.

### Inverse: data → source
- GWOSC strain via gwpy (4 kHz). The PSD is a median Welch estimate from
  128 s of off-source data; Q-transforms are in `outputs/gw/*qtransform.png`.
- **jim (GPU)**: `pe.jim_toml()` builds the config and `jim-run` runs it,
  with a heterodyned likelihood, flowMC, and a CMA-ES reference point (or the
  injected values for P–P). Note that jim's `t_c` is an offset from the
  trigger time, not GPS.
- **Bilby (CPU)**: dynesty with 1000 live points and 22 processes, the
  relative-binning likelihood, distance marginalisation, and the fiducial
  point optimised from jim's median.
- Results are compared with the published LVK PESummary releases (GWTC-2.1
  for GW150914; GWTC-5.0 for GW250114).

### Results on real events (medians, 90% intervals; detector-frame chirp mass)

| | GW150914, LVK GWTC-2.1 | jim IMRPhenomXAS | jim IMRPhenomPv2 | Bilby IMRPhenomXPHM | GW250114, LVK GWTC-5.0 | jim IMRPhenomXAS | jim IMRPhenomPv2 | Bilby IMRPhenomXPHM |
|---|---|---|---|---|---|---|---|---|
| 𝓜_det [M☉] | 30.69 | 30.97 | 30.86 | 30.65 | 31.20 | 31.05 | 30.82 | 30.76 |
| q | 0.875 | 0.872 | 0.862 | 0.870 | 0.958 | 0.920 | 0.905 | 0.958 |
| χ_eff | −0.04 | −0.03 | −0.04 | −0.04 | −0.03 | −0.04 | −0.06 | −0.05 |
| d_L [Mpc] | 473 | 361 | 492 | 498 | 405 | 464 | **515** | 348 |
| 90% sky area [deg²] | 251 | 225 | 144 | 148 | 41 | 15 | 26 | 35 |
| wall time | | 24 min (4080) | 10 min (4080) | 5.8 h (22 cores) | | 17.5 min (4080) | 9 min (4080) | 8.0 h (22 cores) |

All our medians lie within the published LVK 90% intervals, **with one
exception**: the IMRPhenomPv2 distance of GW250114 (515 Mpc, our 90% interval
453–554) lies above LVK's 332–488 Mpc
(`outputs/gw/*_comparison.json`, `*_corner.png`, `*_skymap.png`). The
aligned-spin jim runs give narrower sky areas, because the simpler model has
fewer degrees of freedom; read that as model systematics, not as better
localisation. Our runs use H1 and L1 data.

**Lessons recorded.**
- jim's `t_c` is relative to the trigger time; absolute GPS bounds give a flat
  likelihood.
- jim with fully precessing IMRPhenomXPHM evaluates every chain at once and
  needs about 148 GiB of GPU memory. Use `chain_batch_size`, or
  IMRPhenomPv2/XAS on a 16 GB card.
- Bilby's relative-binning likelihood is only accurate near its fiducial
  point. The automatic fiducial optimisation drifted to a spurious mode for
  the loud GW250114 (q pinned at the prior edge, d_L ≈ 42 Mpc). The fix,
  `fiducial_candidates`, scores 3000 jim samples with the exact LAL
  likelihood and starts from the best one; the rerun's fiducial had
  log L = 1828 against ≈ 250 before. 

### P–P test (calibration)
jim with IMRPhenomXAS, H1/L1/V1 design-PSD Gaussian noise, and 8 s segments.
The injections are drawn from exactly the sampling prior (uniform 𝓜 in
[20, 40], uniform q in [0.125, 1], uniform aligned spins, d_L ∝ d² on
[100, 800] Mpc, isotropic inclination and uniform phase). Sky position,
polarisation and arrival time are held at their true values, so this is a
**restricted** P–P test: it avoids flowMC's sky-mode collapse, which made the
first full-sky attempt unreliable. For the full-sky test see below.
- **Result after 50 injections:** combined p = 0.79. Per-parameter KS
  p-values: 𝓜 0.90, q 0.15, χ₁ 0.67, χ₂ 0.96, d_L 0.11, φ 0.85, ι 0.99
  (`outputs/gw/pp_test.png`).
- A low q p-value (0.005) at 23 injections prompted a check: the injected q
  and 𝓜 match the sampling prior (KS p = 0.52, 0.18). It rose to 0.10 at 36
  and 0.15 at 50 injections, consistent with a statistical fluctuation.
- **Full sky** (nested sampler, `gw_pp.py 50 OUT --full-sky`: sky position, polarisation and arrival time are free too), 50 injections:
  combined p = 0.10, the lowest single value is 0.05 (declination). No significant bias.

### Source reconstruction movies
From a posterior sample, the two-body motion comes from SEOBNRv5PHM's EOB
dynamics:
- separation and orbital phase from `dynamics`;
- the precessing orbital plane L̂_N and n̂ from `dyn_full_EOB`;
- spin vectors from `pn_dynamics`.

The remnant comes from the model's final mass and spin. The far-zone strain
r h₊ = Σ r h_lm(t−r) ₋₂Y_lm(π/2, φ) is drawn on the orbital plane, with an
inset of the whitened H1 data and the reconstructed signal, synchronised in
time. As a check, the ringdown frequency of h₂₂ matches the Kerr 220 QNM of
the remnant (qnm package) to about 1%. **This is a PN/EOB reconstruction,
not a full numerical-relativity evolution.**

Movies: `gw150914_reconstruction.mp4` (maximum-likelihood Bilby sample;
remnant 0.957 M, χ_f 0.71), `gw250114_reconstruction.mp4` (jim posterior
median; remnant 0.952 M, χ_f 0.68) and `gw_forward_q4_precessing.mp4`
(precessing 48+12 M☉ binary at 500 Mpc; optimal SNRs H1 8, L1 11, V1 16,
K1 6).

## Milestone 5: perturbations, the CMB and structure formation

### `genrel::cosmo::Perturbations` (`include/genrel/perturbations.hpp`)
- Takes the same `cosmo::Params` as the milestone-2 background and hides all
  CLASS types. In Python: `genrel.Perturbations(params, options)`.
- Gives lensed/unlensed TT, TE, EE, BB and lensing-potential C_ℓ; linear and
  nonlinear (halofit, HMcode) P(k, z); transfer functions and the time
  evolution of chosen k modes in synchronous or Newtonian gauge; σ8, D, f,
  θ\*, r_drag. `options.extra` passes any CLASS input; a name CLASS does not
  use raises an error instead of being ignored.
- `params.set_radiation_from_Tcmb()` gives both codes the same radiation.
- θ\* and z\* leave out the reionisation optical depth, as Planck and CAMB do.
  CLASS's own `z_star` includes it, which shifts 100 θ\* from 1.0411 to 1.0442.

### Validation (ctest `class_*` and `lpt`, pytest `test_cosmo.py`)

| check | result |
|---|---|
| H(z), z ≤ 1100, CLASS vs genrel's own solver (also Ω_k = 0.02; w0 = −0.9, wa = 0.2) | 1.0e-8 |
| D_A(z), same models | 5.2e-7 |
| growth vs exact D ∝ a + ⅔ a_eq (Einstein–de Sitter limit D ∝ a) | < 1e-4 |
| Bardeen Φ, synchronous vs Newtonian gauge, k = 0.001, 0.01, 0.1 /Mpc | 4.0e-5, 2.4e-5, 1.4e-5 |
| Sachs–Wolfe term only, n_s = 1: spread of ℓ(ℓ+1)C_ℓ for ℓ = 2–10 | 6.8% (a gentle slope, not exactly flat) |
| Planck 2018 best fit (one 0.06 eV neutrino) | σ8 = 0.8109, 100 θ\* = 1.0411, r_drag = 147.10 Mpc |

**CLASS vs CAMB** for one shared cosmology (massless neutrinos, fixed helium;
CLASS at default precision, CAMB with accuracy boosts of 2):

| quantity | largest difference |
|---|---|
| C_ℓ^TT (lensed) | 0.11% for ℓ = 30–2500, 0.17% for ℓ < 30 |
| C_ℓ^EE, C_ℓ^BB | 0.28%, 0.21% for ℓ = 30–2500 |
| C_ℓ^TE, relative to √(TT·EE) | 0.16% |
| lensing potential | 0.09% |
| linear P(k), k ≤ 1 h/Mpc, z = 0, 1, 2 | 0.094% |
| HMcode-2020; halofit (z = 0) | 0.06%; 0.36% |
| σ8 | 0.011% |

Run it with `scripts/cosmo_vs_camb.py`.

### GPU Lagrangian perturbation theory (`include/genrel/lpt.hpp`, `genrel_lpt`)
- Zel'dovich + second-order (2LPT) displacements from the CLASS P(k), with a
  portable radix-2 3D FFT in Kokkos, so no vendor FFT library is needed.
- **It is a perturbative approximation, not an N-body simulation**: particles
  stream through each other after crossing, so there are no bound haloes. The
  movie uses truncated LPT (initial waves smoothed above k = 0.35/Mpc) and
  shows its own P(k) against linear theory and HMcode, so the missing
  small-scale power is visible.
- Crossed plane waves match the exact first- and second-order solutions to
  2e-7. Without truncation, the particle P(k) at k < 0.1/Mpc is 0.998 of
  linear theory at z = 50 and 0.91 at z = 0.
- 512³ = 134 million particles on the RTX 4080 SUPER: displacements 0.8 s;
  360 frames including a P(k) measurement each, 207 s.

### Relativistic N-body: gevolution (`scripts/cosmo_gevolution_*.py`)
- 256³ grid and particles, box 320 Mpc/h, z = 100 → 0, started from genrel's
  CLASS transfer functions. 9.5 min on 16 processes with 72 snapshots
  (about 48 GB).
- **Consistency:** the frame-dragging field B_i evolved in time agrees with
  the one solved from the momentum constraint to 3–14% in power at z ≤ 1
  (128³ runs). At z = 10 and 30 they differ by up to 38% and 62%.
- **Against the gevolution paper** (Fig. 2 of arXiv:1509.01699, read off by
  eye): same shape and hierarchy, with B's power 5–6 orders of magnitude
  below Φ's at z = 0 and enhanced by nonlinear structure at z ≤ 1. Our B power at
  z = 0, k = 0.1 h/Mpc is about half the paper's. A smaller box that misses
  long waves and has only one realisation is a likely reason; not tested.
- The density power averages 0.90 (z = 0) to 0.95 (z = 30) of linear/HMcode
  theory for k below a quarter of the grid limit, lowest (0.79) at the small
  scales, as expected from a particle-mesh code without force refinement.

### Movies and figures
- `cosmo_modes.mp4`: four wavelengths through horizon entry: slow
  dark-matter growth before equality, baryon–photon oscillations, and baryons
  falling into the dark-matter wells after decoupling.
- `cmb_sky.png`: one **simulated** Gaussian CMB sky with polarisation, beside
  the input spectra and those measured back from the map (χ² = 47, 54, 44 for
  50 bins in TT, EE, TE).
- `cosmo_structure_2lpt.mp4`: structure formation from z = 50 to today.
- `gevolution_frame_dragging.mp4`: density, potential and B_i.

### Run
```
export PYTHONPATH=python:scripts
python scripts/cosmo_modes_movie.py outputs/cosmo
python scripts/cosmo_cmb_sky.py outputs/cosmo
python scripts/cosmo_lpt_movie.py outputs/cosmo
python scripts/cosmo_gevolution_setup.py RUN $GENREL_DEPS/src/gevolution-1.2 256 320 72
python scripts/cosmo_gevolution_movie.py RUN outputs/cosmo
```

### Fix to milestone 2: naming a solution no longer depends on machine load
`identify()` used 30 s wall-clock alarms around Maxima. On a busy machine it
could hang, and once returned "Reissner–Nordström–de Sitter" for
Reissner–Nordström. Parameters are now read exactly from |∇r|² (linear in M,
Q², Λ) and checked against the curvature invariants, with no time limits.
Constant-density stars are recognised in closed form. The certification of
solutions is separate code and was not affected.

## Numerical relativity in spherical symmetry (`python/genrel/nr.py`, `include/genrel/spherical.hpp`)

genrel evolves Einstein's equations together with a relativistic gas and light, on
a grid, from data you choose. The equations are not typed in by hand: SageManifolds
derives them from the metric and writes the C++ that the solver compiles
(`python -m genrel.symbolic.evolution`).

- **Metric**: ds² = −α²dt² + dr²/(1 − 2m/r) + r²dΩ². These time slices never enter a
  horizon: the clock rate α goes to zero there, and the run stops with "horizon".
- **Matter**: gas with cold pressure (one or several polytropes) plus heat, or dust.
  Shocks are captured (HLLE fluxes, MC-limited slopes, third-order Runge–Kutta).
- **Radiation**: one energy group (M1 closure); absorption, emission and scattering with
  constant opacities or a simple neutrino model. Not a full neutrino transport.
- **Left out**: rotation, magnetic fields, nuclear reactions, gravitational waves (there are
  none in spherical symmetry).

```python
from genrel.symbolic import Assumptions, evolve

system, run = evolve(Assumptions("dynamic_spherical", "perfect_fluid",
                                 parameters=dict(rho_c=8e-3, K=100, Gamma=2, t_end=400)))
print(system.dm_dr, run.status)      # the derived equation, and how the star ended
spacetime = run.metric_spec()        # use it like any other metric: orbits, ray tracing
```

`scripts/nr_collapse_movie.py` renders such a collapse. Validation is in the table of
[DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) (22 December) and in `python/tests/test_nr.py`.

Limits: the time slices stop at the horizon, so what happens inside a black hole
is not computed. For dust, the count of rest mass drifts by 3% (3200 cells) to 24%
(200 cells) shortly before the horizon forms; the total mass is not affected. The
radiation closure gives about 7% too little light from a ball with a sharp edge.

**Core collapse** (`scripts/nr_core_run.py`, movie `scripts/nr_core_movie.py`): a 1.42 solar-mass core bounces after
48 ms. Without neutrinos the shock leaves the star about 45 ms later; with the simple neutrino model it
stalls near 208 km (1200 cells; 216 km with 600). The peak density at the bounce, 5.6e14 g/cm³, is not yet converged
(5.0e14 with 600 cells). Do not read the neutrino brightness as a prediction (one energy group, no chemistry).

## Black-hole mergers in three dimensions (AthenaK)

The full equations without symmetry are solved by
[AthenaK](https://github.com/IAS-Astrophysics/athenak) on the GPU. `extern/athenak/` holds a problem file for
a head-on collision of two black holes from exact initial data, and its input file.
Copy the `.cpp` into AthenaK's `src/pgen/z4c/`, configure with `-DPROBLEM=z4c/z4c_head_on
-DKokkos_ENABLE_CUDA=ON`, create a folder `waveforms`
in the run folder (otherwise the wave output is lost without a message), and run
`athena -i head_on.athinput`. On an RTX 4080 SUPER
AthenaK updates 13 million cells per second in double precision and fits about 7 million cells.

Result (equal masses, at rest 6 M apart, `scripts/nr_merger_check.py`): the merged hole rings at Mω = 0.3744 − 0.0890i,
against 0.3737 − 0.0890i in theory, and about 5.8e-4 of the mass is radiated, including the spurious burst in the initial data.
One resolution only, no convergence test. `scripts/nr_merger_movie.py` renders it.

Two holes that orbit before they merge: `extern/athenak/orbit.athinput`. Download and build TwoPuncturesC, link its folder as
`twopuncturesc` inside AthenaK's, apply `extern/athenak/tracker-mirror.patch`
(`git apply`), create `waveforms` in the run folder and configure with `-DPROBLEM=z4c/two_punctures/z4c_two_puncture`. About 26 s per M of time.
Result: two orbits, then a hole with spin 0.70 (accepted value 0.69) and mass 0.970 M, both read off its ringing; 3.7% of the mass is
radiated. One resolution only. `scripts/nr_merger_movie.py` renders it (it holds the wave panel where AthenaK saved stale blocks).

## Collapse of a rotating neutron star (AthenaK)

`genrel.rotating_star.rotating_star(rho_c, axis_ratio, K, Gamma)` computes a uniformly rotating star in equilibrium in a few seconds. It reproduces the mass, radius,
spin rate and angular momentum of the eight models in Table I of [Baiotti et al. 2005](https://arxiv.org/abs/gr-qc/0403029) within about 0.6%.
`export_athenak(star, path)` writes the table that `extern/athenak/rotating_star.cpp` reads:

1. copy the `.cpp` into AthenaK's `src/pgen/dyn_grmhd/`, apply `extern/athenak/fastflow-mirror.patch` and configure with `-DPROBLEM=dyn_grmhd/rotating_star`;
2. put the table next to `rotating_star.athinput` as `star.bin`, make the folders `horizons` and `waveforms`, and run `athena -i rotating_star.athinput`.

The pressure is lowered by 2% at the start, as in the paper, and the star falls in. Units: G = c = M_sun = 1, gas with p = 100 rho^2. Grid spacing 0.125 (0.18 km)
in the centre, mirror symmetry at the equator, 9 GB of GPU memory, 32 minutes on an RTX 4080 SUPER.

| | slow star (D1) | paper | fast star (D4) | paper |
|---|---|---|---|---|
| spin J/M^2 of the star | 0.207 | 0.206 | 0.544 | 0.543 |
| horizon first found | 0.549 ms | 0.546 ms | 0.639 ms | 0.649 ms |
| spin of the black hole | 0.207 | 0.21 | 0.542 | 0.54 |
| mass of the black hole / of the star | 0.998 | | 0.998 | |
| angular momentum, hole / star | 0.995 | | 0.994 | |

At twice the spacing the fast star's horizon appears at 0.670 ms, and the spin of the hole drifts from 0.54 to 0.59 with nothing falling in: too coarse. There is no run at a
finer grid, so the grid error of the main run is not measured; the agreement with the paper is the only check of its size. `scripts/nr_rotating_collapse_movie.py` makes the movie.
