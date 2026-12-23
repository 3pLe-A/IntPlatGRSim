# Stress report: trying to break genrel

2026-12-15, workstation with an RTX 4080 SUPER and a Ryzen 9 7900X. Every check
compares with something independent: an exact result, a conservation law, a
second code, or a convergence series. No tolerance was loosened to make a test
pass. Scripts are in `scripts/stress/`; they write their raw
results to `$GENREL_STRESS_DIR` (default `~/genrel-data/stress`), which is not part
of this repository.

**Verdicts:** ✅ works · ⚠️ works with a caveat · ❌ does not work · 🚫 cannot
work with these models or methods.

## Summary

- **16 defects found and fixed.** Six gave wrong physics without any warning
  (rows 1, 2, 4, 12, 13 and 14 below); the rest were crashes, missing checks, or cost.
- **After the fixes, 30 C++ and 75 Python tests pass** (29 and 33 before the campaign).
- **Short and long times are consistent**: from single light rays to orbits of
  10⁷ M, errors follow the theory of the integrator and shrink with the tolerance.
- **The limits are mostly in the models, not in genrel's code**: waveform models
  near mass ratio 1/100, strongly tilted spins, dust instead of real stars, and
  linear theory for strong fluctuations.

## Bugs found and fixed

Each has a regression test (`tests/test_limits.py`, `test_collapse.py`,
`test_symbolic.py`, `test_gw_forward.py`).

| # | what was wrong | effect |
|---|---|---|
| 1 | `event_horizon()` assumed a cosmological constant in the far future | 14% too small for w = −0.5; finite instead of infinite when dark energy decays (w0 = −0.9, wa = −0.5) |
| 2 | `kerr.isco(a < 0, prograde=True)` returned the co-rotating orbit | 2.32 M instead of 8.72 M at a = −0.9; disk images full of NaN |
| 3 | Page–Thorne disk formula is 0/0 at a = 1 | NaN image |
| 4 | a(t) before the table assumed radiation | up to a factor of 3 wrong at a ~ 1e-12 without radiation |
| 5 | recollapsing universes were refused | now followed to 0.99 of the turnaround; age matches the cycloid to 1e-10 |
| 6 | step limits were absolute lengths | a hole with M = 1000 needed about 800 times more steps than the same orbit at M = 1 |
| 7 | `invariants()` with too few numbers read outside its memory | garbage or a crash |
| 8 | FLRW run without a time range; `t_of_a(a < 0)` or NaN | crash |
| 9 | any call after `finalize()` | Python aborted |
| 10 | impossible objects accepted: Kerr \|a\| > M, M ≤ 0, stars with R ≤ 9M/4, Nariai limit, invalid Kasner exponents, H0 < 0 | silent nonsense |
| 11 | NaN states, bad tolerances, unknown device names, zero-size images, impossible fields of view | accepted silently |
| 12 | orbital eccentricity was ignored by all three waveform models | now refused, unless the model uses it (SEOBNRv5EHM) |
| 13 | detector projection: linear interpolation, Earth frozen at merger time, long signals cut silently | 2% error at 500 Hz and 18% at 1500 Hz; now below 2e-5, follows the Earth's rotation, and warns |
| 14 | solver: stars beyond the Buchdahl limit "solved", static dust crashed, empty closed universe not flagged | now "no solution", with the reason |
| 15 | metric identification missed isotropic, rescaled, expanding and Rindler coordinates | now recognised |
| 16 | ray tracer ran out of steps near a = M | 1.3% of the shadow's area lost at a = 0.9999999; with a larger budget 0.013% |

## Black holes, stars and orbits

| test | reference | result | |
|---|---|---|---|
| shadow at a = 0.5–1 (extremal included), inclinations 1°, 45°, 90° | Bardeen's critical curve | area within 0.021%, no failed pixels; 1024² takes 3 s at a = 0.5 and 59 s at a = 1 | ✅ |
| photon-orbit instability rate, a = 0–0.99 | analytic Lyapunov exponent | within 0.024% | ✅ |
| photon subring width ratio | e^−π | within 0.01% | ✅ |
| single vs double precision, camera at 100–10⁶ M | same image | shadow areas equal to 0.01% | ✅ |
| light bending of particles with γ up to 10⁹ | photon limit | converges to 1e-14 rad | ✅ |
| bound orbits for 10⁷ M (14–110 million steps) | conserved quantities | drift grows exactly as t^1.00; \|dH\| = 5e-7 at default tolerance, 3e-9 at 1e-12 | ✅ |
| position after 10⁶ M (a = 0.9) | run at 1e-13 | 2e-3 M off at the default 1e-10 (0.11 M without the step that restores H and L_z), 6e-5 M at 1e-12 | ✅ improved 22 December |
| orbits 5% outside the innermost orbit, a → 1, 10⁴ M | Ω = 1/(r^1.5 + a) | phase off by 0.04–0.21 rad at default tolerance | ⚠️ |
| orbit deep in the throat, a = 1 − 10⁻⁷ | H = −1/2 | error 3e-3 at 1e-10, 1.3e-6 at 1e-13 | ⚠️ use 1e-13 |
| whirling orbits near the plunge boundary | exact integral | right to p_s + 10⁻⁵ (8.9 turns); wrong from about 3×10⁻⁶ | 🚫 the margin shrinks as δ², below double precision |
| orbits through a star's surface (R = 4 M), 10⁵ M | conserved H; position at 1e-13 | H to 1e-8, position to 2e-8 M at default tolerance (1e-7 and 0.014 M without restoring H and L_z) | ✅ fixed 22 December: steps end on the surface |
| ring singularity | – | the integrator stops with status "failed"; no passage to r < 0 | ❌ chart limitation |
| star just above the Buchdahl limit (R = 2.2501 M) | exact central pressure | matches (p_c = 3750 ρ) | ✅ |

## A star collapsing to a black hole (new)

genrel had no collapse model. It now has the exact Oppenheimer–Snyder solution,
as a GPU metric (`oppenheimer_snyder`, from rest at infinity) and as
`genrel.collapse.DustCollapse` (from rest at finite radius).

| test | reference | result |
|---|---|---|
| Einstein equations outside / inside the star | vacuum / dust | 1e-11 / 6e-12 |
| event horizon | a traced light ray | 3e-13 M; it starts at the centre before the surface reaches 2M |
| fading of the star for a distant observer | e^(−t/4M) | rate 0.249984 vs 0.25 |
| last visible radius | 2 M | 2.000005 M |
| surface layer at the star's edge (Israel conditions) | none | below 1e-7 of each term |
| collapse time from rest, R0 = 2.05–1000 M | (π/2)√(R0³/2M), and an independent free-fall integration | radius agrees to 1e-7 |

🚫 **This is dust: no pressure, rotation, shocks, neutrinos or emitted
gravitational waves.** For collapse with pressure, shocks and radiation use the spherical
solver `genrel.nr` (added 22 December 2026; tests in `python/tests/test_nr.py`). Rotation is still missing.

## Gravitational waves

| test | reference | result | |
|---|---|---|---|
| radiated energy, q = 1–1/4, spins ±0.8 | remnant-mass fits | within 1.5% (SEOBNRv5PHM), 2.4% (IMRPhenomTPHM) | ✅ |
| Schwarzschild ringdown | Leaver | 2e-8 | ✅ |
| model agreement at q = 1/20 | each other | mismatch 0.2–0.3% | ✅ |
| q = 1/100 | each other | mismatch 10–19% | ❌ no reliable model here |
| q = 1/1000 | – | only IMRPhenomXPHM answers, uncalibrated; the others refuse | ❌ |
| spins −0.99 | three other models | IMRPhenomXPHM is off by 7.6%; the rest agree to 0.9%. It drifts from about −0.8 | ❌ use SEOBNRv5PHM or IMRPhenomTPHM |
| q = 1/8 with a strongly tilted spin | each other | mismatch 14–19% even after matching phase and polarisation | ❌ model uncertainty |
| eccentric binaries | – | only SEOBNRv5EHM; all others now refuse | ⚠️ |
| neutron stars from 15 Hz | – | IMRPhenomXPHM: 374 s, 8 550 cycles; no tides or matter effects. SEOBNRv5PHM refuses at 16 kHz sampling | ⚠️ |
| surrogate signal, nearly equal masses, recovered with IMRPhenomXAS | 0.06% best mismatch | model error matters above SNR ~ 50: q 0.85 is recovered as 1.00 | ⚠️ |
| surrogate signal, q = 1/4, precessing, recovered with aligned-spin templates | 6–8% best mismatch | biased already at SNR ~ 5: q 0.25 is recovered as 0.13 | ❌ needs a precessing analysis |
| SNR-100 glitch and no signal | – | matched filter reports SNR 44; the chi-squared test (`gw.trigger`) rates it below 8 | ✅ fixed 22 December |
| source masses with Bilby's Planck15 vs genrel's cosmology | – | at most 0.02% shift up to 10 Gpc | ✅ |
| jim recovery of injected signals (IMRPhenomXAS; sky, polarisation and time fixed) | true values | see below | ✅ |

| injection | chirp mass, recovered (90%) / true | mass ratio, recovered / true | effective spin, recovered / true | time |
|---|---|---|---|---|
| SNR 8 | 29.3 (27.6–31.3) / 28 | 0.73 / 0.80 | 0.25 ± 0.11 / 0.08 | 20 min |
| SNR 30 | 28.03 (27.50–28.55) / 28 | 0.71 / 0.80 | 0.074 ± 0.035 / 0.078 | 13 min |
| SNR 300 | 28.03 (27.98–28.09) / 28 | 0.82 / 0.80 | 0.077 ± 0.005 / 0.078 | 13 min |
| SNR 30, q = 0.13, spins ±0.98 | 28.12 (27.73–28.50) / 28 | 0.133 / 0.130 | 0.765 ± 0.015 / 0.755 | 9 min |

All true values lie between the 5.5% and 81% points of the posteriors. Injection
and recovery use the same model here; the surrogate rows above show what happens
when they do not.

## Cosmology

| test | reference | result | |
|---|---|---|---|
| age and distances to z = 10⁹ in 13 universes (closed, open, phantom, Λ < 0, …) | independent quadrature | 1e-8 or better | ✅ |
| genrel vs CLASS in curved, phantom and crossing models | CLASS | H 1e-8, D_A 1.5e-6 | ✅ |
| big rip for w = −1.5 | full integral | 22.58 Gyr from now, matches to 1e-6 | ✅ |
| light crossing the equator of a closed universe (Ω_k = −0.3, z = 1000) | redshift 1001 | within 1e-6 with `stereographic = True`; the default chart ends at the equator with status "failed" | ✅ fixed 22 December |
| fluctuations 50 times too large | – | σ8 = 5.7; genrel now warns that linear theory does not apply | 🚫 |
| N_eff = 10, almost no baryons, τ = 2, H0 = 1000 | – | CLASS refuses with a reason | ✅ |
| 6.8% slope of the Sachs–Wolfe plateau | direct projection of the source | same slope to 0.7%; a constant source is flat to 0.01% | ✅ physics, not an error |
| gevolution frame dragging at k = 0.1 h/Mpc | curve read from the paper's vector figure | 2.0e-15 vs 2.8e-15 in the best box (640 Mpc/h). Our potential is also lower; after allowing for that, about 18% low | ⚠️ 256³ vs the paper's 2048³ |

## Symbolic solver

Identified in disguise: Schwarzschild in Painlevé–Gullstrand,
Eddington–Finkelstein, Kerr–Schild, isotropic and rescaled coordinates;
Reissner–Nordström in null coordinates; de Sitter in flat slicing; anti-de
Sitter; flat space in Milne and Rindler form. Kerr is confirmed as vacuum and
Kerr–Newman as electrovac-like (R = 0, Ricci ≠ 0) in about 30 s each. Stiff, phantom,
string and vacuum-energy fluids give certified solutions. For phantom matter it
returns the expanding branch, which ends in a big rip (the contracting one before 22 December).

## Code and hardware

| test | result |
|---|---|
| strict warnings (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion`) | 58 warnings, all reviewed and harmless (exact integer conversions, unused fields, one shadowed variable; several come from headers of other projects) |
| AddressSanitizer + UBSan, all 30 C++ tests on the final code | clean |
| CUDA compute-sanitizer, memcheck and initcheck, 5 programs | 0 errors |
| 20 000 random Python calls | no crash |
| leaks over 100 000 calls | none |
| same input twice on the GPU | bit-identical |
| CPU vs GPU after 2000 M, 2000 orbits | at most 7e-10 M apart |
| JAX and genrel in one process | fine, but JAX reserves 75% of the GPU by default: set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for very large images |
| 16K × 8.6K image in single precision | 4.2 s, 32 million rays/s |
| heaviest load: GPU single-precision rays + 16 CPU processes, 10 min | speed constant to 0.1%, image identical in all 65 frames |
| – GPU | 54 °C mean, 61 °C peak; 144 W mean, 199 W peak of 320 W; clock 2610–2730 MHz, no throttling |
| – CPU | 81 °C mean, 84 °C peak |
| double-precision load, 12 min | constant speed (+3% once the parallel CPU job ended), results bit-identical, only about 95 W |
| temperature guard over the whole campaign | never had to pause; GPU peak 66 °C, CPU touched 91 °C for a few seconds |

The card never reached its 320 W limit: double-precision units are slow on this
model, and copying results back to the CPU leaves the GPU idle about 30% of the
time. There is thermal headroom left.

## Still open

- Numerical relativity only in spherical symmetry: no rotating collapse.
- Black-hole mergers in 3D (AthenaK): one head-on and one orbiting merger (equal masses, no spin), each at one resolution.
- Rotating collapse in 3D (AthenaK): two uniformly rotating stars at one good resolution. Half that resolution is too coarse: the black hole's spin drifts from 0.54 to 0.59.
- Reweighting GW250114 to better waveform models leaves 7 to 32 usable samples of 2000, so its estimates still rest on
  IMRPhenomXPHM. For GW150914 it works with IMRPhenomXPNR (407 of 2000) and the shifts are small.
- No chart through Kerr's ring.
- Collapse or bounce of neutron spheres (May & White 1966, Table I): 6 of 7 cases agree. A sphere of 0.892 solar masses
  bounces in the paper and collapses in genrel. Most likely the paper's shells were too coarse: an independent version
  of its own method (`scripts/may_white_lagrangian.cpp`) bounces with 50 shells and collapses with 100 or more (moderate viscosity).
- Not tested: the CUDA race checker, the Bilby pipeline under these extremes, full-sky
  recovery at low SNR, and glitches overlapping a signal in parameter estimation.
