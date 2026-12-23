# Development log

How genrel was built: what its owner asked for, what was suggested, what was
tested, what broke and how it was fixed. The owner (3plea) wrote the requests;
Claude, an AI assistant, wrote the code, ran the tests and wrote this log.

- Times are UTC+5. Requests are quoted as written. Left out: messages that only
  concern the connection to the workstation, plain "continue" messages (listed
  together), and addresses, logins and folder names of private machines.
- "Commit" times are when the work was recorded, often some time after it was done.
- Results that later turned out to be wrong are kept, with the correction.
- The full test results are in [STRESS_REPORT.md](../STRESS_REPORT.md) and
  [DETAILS.md](DETAILS.md).

## 12 December 2026: survey, design, milestone 1

**17:20, request**
> I want to create a calculating simulator that generates solutions to Einstein
> field equations. That's what you need to do:
> 1. Web search for various open-source similar projects
> 2. Find out what their calculation methods and techniques are
> 3. If they use datasets - which ones are in current use, and what are their differences
> 4. Find pros and cons of the methods
> 5. Same as 4 but for the projects themselves and how they try to overcome it
> 6. I understand that there are different subfields in Relativity itself - from
> simply toy models with different assumptions to gravitational wave physics, to
> Lagrangian particle dynamics, etc. - find and sort them too.

**17:30, answer.** No existing project covers symbolic solving, numerical
simulation, visualisation and observable effects together. Mature codes exist for
each layer.

**18:40, request**
> Make an entirely new generalized integrated software package that combines each
> of the open source projects - from each field the best of them in terms of
> adaptability and performance. [...] For starters explain how will you make this
> software, which packages you will combine and how the resulting software will look
> like - whether it will be ready binary package, or it needed to be built.

**18:42, suggestion.** Reuse existing solvers, connect them through one data model,
and write only what no open code provides. The owner then chose: a workstation with
an RTX 4080 SUPER, a C++ core, bound orbits and escapes, movies rendered offline.

**19:28, commit `f72233f`.** Geodesics in Kerr-Schild coordinates, scenarios, output, renderer.

**13 December 03:08, commit `d5fd7bd`: milestone 1.** Test particles on the GPU; 8
validation tests, including the innermost stable orbit and perihelion advance.
*Fixed on the way:* orbits very close to the separatrix needed a continuation solver.

## 13 December: cosmology, symbolic solver, ray tracing

**05:41, request**
> Continue. Also do you have the working direction for cosmological relativity? If
> not - add it too

**07:20, commit `f31e003`: milestone 2.** Assumptions in, Einstein equations derived
and solved symbolically (SageManifolds), solution exported to the GPU. Expanding
universes added. 13 C++ and 21 Python tests.

**09:00, commit `c0d10e7`: milestone 3.** Ray tracing in any metric: shadows, lensing,
disks; frame dragging, gyroscopes, tidal fields. 23 C++ and 22 Python tests.

## 13 to 15 December: gravitational waves, milestone 4

**13 December 18:19, commit `b321197`.** From a source to detector strain and back,
with two independent samplers (jim on the GPU, Bilby on the CPU).

What went wrong, in order:

| time | problem | what was done |
|---|---|---|
| 14 Dec 11:14 | on a very weak test signal the GPU sampler locked onto noise | test signals limited to 100-800 Mpc; stated as a limit |
| 14 Dec 13:00 | full-sky calibration unreliable: one run settled on a wrong sky position, one crashed | calibration done with sky position, polarisation and time fixed; stated as a limit. **Full-sky calibration is still open** |
| 14 Dec 17:07 | Bilby's GW250114 result was wrong (chirp mass 39.6 solar masses) because its reference waveform had drifted from the signal | result discarded; reference now chosen with the exact likelihood (`219fbca`) |
| 14 Dec 21:16 | mass ratio looked biased in the calibration (p = 0.005 after 23 signals) | checked that the test signals follow the prior; the effect faded to p = 0.10 after 36 and 0.15 after 50 signals: chance |
| 14 Dec | jim with the fully precessing model needs about 148 GB of GPU memory | an older precessing model used instead |

**15 December 01:40, commit `910a870`: milestone 4.** For GW150914 and GW250114 all
medians lie inside the 90% intervals published by LIGO-Virgo-KAGRA. Later, the older
precessing model gave 515 Mpc for GW250114, outside the published 332-488 Mpc.

## 15 December: structure in the universe, milestone 5

**12:35, commits `93d8dbc` to `257fc21`.** CLASS coupled to the core; agrees with CAMB
to 0.11% (CMB) and 0.094% (matter). GPU structure formation, a gevolution run with
frame dragging. 29 C++ and 33 Python tests.
*Fixed:* naming a symbolic solution depended on a 30-second limit and once gave a
wrong name on a busy machine; replaced by an exact method (`b6bdad6`).
*Left open:* gevolution's frame-dragging power is half the published value.

## 15 December: stress tests

**13:10, request**
> Now I want you to think really hard and make the most extreme assumptions in
> testing models and debug of the code and its components - find any inconsistencies
> in either the language or models. Be as violent in this context as you can and bring
> the realistic outputs - whether it can or cannot work.
> Test the most extreme cases of cosmological, star-to-black hole, gravitational wave
> generation and source assumption, and find whether they stay consistent on
> short-/long-term scales.
> Push the hardware to the limit, but workable limit, so as not to overheat the
> workstation.

and "And continue with your usual tests".

**13:11, rule adopted.** Every check compares with something independent, and no
tolerance is loosened to make a test pass.

**16:06, commits `93d3c1c` to `0516353`.** 16 defects found and fixed, six of which gave
wrong physics silently. Dust collapse to a black hole added (exact solution). 30 C++
and 75 Python tests. Every finding: [STRESS_REPORT.md](../STRESS_REPORT.md).

## 18 December: fiction as test cases

**16:19, request**
> Being straight and honest with you: I want you to research through various sci-fi
> books, comics, or games, or whatever and find the ignorantly fantastic extreme cases
> of massive collapsing stars - blackholes, wormholes, whiteholes, etc., [...] and let
> the software test them too as use cases. [...] Be as irrational in this field as you
> physically can

**16:55, answer.** 87 cases with separate scripts, none crashed. Of 38 cases from
fiction 6 passed and 30 broke a definite physical law. Two bugs were found in EinsteinPy
0.5.0 (not used by genrel).

## 22 December: public release and numerical relativity

**01:05, request**
> Prepare the repo to be released in public

**01:11, commits `1d9807d`, `a2aec3f`.** Private paths removed, README, install guide and
licences written, versions pinned, builds repeated from a clean copy.

**01:35, request**
> Well, it wasn't what I was expecting regarding Limits 1. I thought it actually solves
> numeric GR and produces solutions that can be animated: 2. Stellar collapse shall also
> include other nonlinear parameters, including pressure, rotation, radiation, shocks,
> etc. 3. Symbolic solver, while producing equations only, shall be input into numerical
> solver with given user parameters and then solved; 4. Can the parameter estimation be
> less biased then? Try to find on the web what solutions were proposed regarding this
> inconsistency. Also, all other inconsistencies and errors, wherever they were found
> through tests - point them out here and try to also find any propositions to mitigate
> these problems

**01:38, suggestion.** In this order: (1) a spherical solver whose equations come from the
symbolic part, with pressure, shocks and radiation; (2) parameter-estimation fixes and
smaller items; (3) AthenaK for mergers and rotating collapse.

**01:55, request**
> [...] For the order of fixes - go with what you suggested, after which focus on each
> problem you found and not yet fixed. NOTE: keep the timestamp history of my prompts,
> suggestions, your tests, fixes, etc. for the future users of the repo to know the
> development process.

### 02:14, commit `6f61f57`: spherical numerical relativity

The Einstein equations are derived symbolically and written out as the solver's C++
source terms. Tests and results:

| test | compared with | result |
|---|---|---|
| dust collapse | exact Oppenheimer-Snyder solution | density error 1.5e-3 with 200 cells, 5.8e-6 with 3200: second order |
| static star | Tolman-Oppenheimer-Volkoff solution | central density drifts 2.8e-3 with 200 cells, 6.7e-4 with 800 |
| oscillating star | published frequency, 1446 Hz | within 25 Hz |
| Einstein equations the solver does not use | zero | residuals fall about 4 to 6 times per doubling of cells |
| shock tube | exact solution | converges at first order, as expected with jumps |
| light diffusing out of a dense ball | exact diffusion solution | within 0.3% |
| collapsing iron core (1.42 solar masses) | none, demonstration | bounces at 48 ms and 5e14 g/cm³, shock runs outwards |

Problems found while testing:

| problem | cause and fix |
|---|---|
| dust collapse stopped early and lost up to 15% of its mass near the horizon | the "empty cell" rule used rest density, which is tiny for matter near light speed; it now uses energy |
| light diffused too fast | matter-light exchange was applied once per step; it is now solved in every sub-step |
| luminosity read at the wrong radius | cell centre used instead of the outer face |
| a shock-tube test failed | the reference formula in the test was wrong, not the solver |
| luminosity of a glowing sphere 7% below the exact value | limit of the radiation method (M1) at sharp edges, does not shrink with resolution; the test allows 8% |
| rest-mass count of dust drifts 3-24% close to horizon formation | not fixed; shrinks with resolution; total mass is unaffected |
| this commit did not build from a fresh clone | the generated file `spherical_terms.hpp` was missing; added in the next commit |

### 02:18 to 02:50: numerical spacetimes in use, estimation and orbit fixes

Commits `cfc7752`, `d155f5e` and the one that contains this entry.

- **Assumptions and parameters now run the solver** (`genrel.symbolic.evolve`), and its result can
  be used like any other spacetime. An orbit around collapsing dust follows Schwarzschild's to 2e-3 M over 60 M.
  First movie: a star of 1.58 solar masses collapsing in 0.44 ms, ray-traced through the computed spacetime.
- **AthenaK**: 1.3e7 cell updates per second on an RTX 4080 SUPER, about 7 million cells at most. The
  single-precision build does not compile in the version used.
- **Waveform models against the surrogate NRSur7dq4** (total mass 90 solar masses, spin 0.7, mismatch):

  | case | XPHM | XPNR | TPHM | SEOBNRv5PHM |
  |---|---|---|---|---|
  | q = 1/2, tilted spin | 1.9-6.2% | 1.2-3.1% | 0.8-2.2% | 0.4-2.4% |
  | q = 1/4, tilted spin | 2.8-12.3% | 1.0-6.8% | 0.6-2.5% | 0.9-5.2% |

  A first version of this comparison was unfair (start-up transient included, spin angle not aligned) and was discarded.

| problem | cause and fix |
|---|---|
| no glitch veto | Allen's chi-squared test (`gw.trigger`): an SNR-100 glitch is now rated below 8, an SNR-20 signal keeps over 85% |
| no tides for neutron stars | `lambda1`, `lambda2` with the NRTidalv3 models; other models refuse them |
| spins below -0.8 and mass ratios below 1/20 used silently | warning, with the better models named |
| orbits lose their phase over long times | every step returns to the exact energy and angular momentum: at least 10 times less error after 1e5 M at the same tolerance |
| orbits through a star's surface lose accuracy | the step now stops on the surface instead of crossing the density jump |
| light stops at the equator of a closed universe | second coordinate chart (`stereographic`) |
| crash on the GPU when an orbit started in a numerical spacetime | tables were in GPU-only memory; now shared |
| merger run did not start, then ran out of memory | wrong library picked up outside the environment script; block limit too high; mirror symmetry now halves the grid |
| merger wave output silently missing | AthenaK creates its `waveforms` folder in the wrong place; noticed before any wave arrived |
| moving GW250114 to better models left 5-22 usable samples of 2608 | **result not used**; the models define the precession angle differently, being fixed |

### 02:50: measured effect of the orbit fixes

Kerr a = 0.9, default tolerance 1e-10, position error against a run at 1e-13: after 1e5 M 9e-4 M before and
3e-5 M after; after 1e6 M 0.11 M before and 2e-3 M after. Through a star (R = 4 M) for 1e5 M: 0.014 M without
restoring H and L_z, 2e-8 M with it. README and STRESS_REPORT updated to match.

### 02:52 to 03:02: reweighting repaired, phantom matter, full-sky calibration prepared

- **Reweighting GW250114**: integrating out the precession angle as well raised the usable share from under 1% to
  about 5% (10 to 12 of 200 samples). A run with 2000 samples was started. New tests: exact Gaussian
  case, and invariance of the likelihood under each model convention.
- **Phantom matter** (w < -1): the solver now returns the expanding branch with its big rip,
  certified by substitution. Maxima could not fix the amplitude until it was written in the time left before the rip.
- **AthenaK output**: only the upper half sphere is integrated under mirror symmetry; `nr_merger_movie.mode` adds the
  rest. Check: the ratio of the (2,2) and (2,0) modes must be -1.2247 for a head-on collision; found -1.231 at r = 20.
- **Full-sky calibration**: `gw_pp.py --full-sky` uses jim's nested sampler, because flowMC lost sky positions. Not run yet:
  it waits for the graphics card.

### 02:14 to 03:06: the owner's papers, used as tests

> **Owner:** "Here." (three papers: Misner & Sharp 1964, May & White 1966, Hernandez & Misner 1966)

- **Misner & Sharp, equations (1.12)**: these use coordinates that move with the gas; genrel's do not. The mass law follows
  exactly by algebra. The equation of motion holds in a numerical run to 6e-5 of the gravity term (400 cells), four times
  better than with 200 cells. New test: `test_misner_sharp_equation_of_motion`. Its first version looked at a moment when
  the star passes through balance, where there is nothing to compare; it now looks at the infall.
- **May & White, Table I** (`scripts/nr_may_white.py`): seven cold neutron spheres that collapse or bounce. Done so far, with
  their equation of state (i): 1.10 and 1.63 solar masses both collapse to a black hole, as in the paper. genrel's masses are 0.6%
  higher, which fits a solar mass rounded to 2e33 g in 1966. The other five cases were still running.
- **Hernandez & Misner**: a time coordinate tied to a distant observer, so that the outer layers can be followed after the
  centre has collapsed. genrel's slices avoid the horizon in a similar way, but the run stops when it forms. Not implemented.
- All 16 symbolic tests pass after the phantom-matter change.

### 03:12 to 03:19: May & White, Table I, complete

| equation of state | mass in the paper | paper | genrel | highest density, paper / genrel (g/cm3) |
|---|---|---|---|---|
| (i) | 0.689 | bounces | bounces | 2e15 / 1.9e15 |
| (i) | 0.892 | bounces | **collapses** | 1e16 / - |
| (i) | 1.102 | collapses | collapses | |
| (i) | 1.632 | collapses | collapses | |
| (ii), approximated | 0.892 | collapses | collapses | |
| (iii), approximated | 1.102 | bounces | bounces | 3e15 / 3.9e15 |
| (iii), approximated | 1.304 | collapses | collapses | |

**The one disagreement** is close to the dividing line. genrel collapses at 0.892 with 400, 800 and 1600 cells alike, also when the
sphere has exactly the paper's mass, and bounces at 0.862 (highest density 6.8e15). So its dividing mass is
0.86 to 0.89; the paper's is above 0.892. The cause is not established. The 1966 code used artificial viscosity that
spread shocks over three or four zones, which affects how much heat supports the star, but this was not tested.
The heaviest static star for this gas is 0.778 solar masses in genrel; the paper quotes about 0.8.

### 03:28: moving GW250114 to better models by reweighting does not work

The full run (2000 samples, arrival time, phase and precession angle integrated out) left 13 usable samples for IMRPhenomXPNR,
32 for IMRPhenomTPHM and 7 for NRSur7dq4. The trial with 200 samples had left 10, 12 and 11, so the usable number does not grow
with the number of samples: a few points carry nearly all the weight. **The 5% quoted above was misleading, and none of
these numbers are used.** The event is so loud that small model errors exceed the noise. It needs a direct run with the
better model. jim offers none of the three on the graphics card, so that means Bilby on the processor.

### 04:04: reweighting GW150914, and the first complete core collapse

- **GW150914** is quiet enough for reweighting to IMRPhenomXPNR: 407 of 2000 samples stay usable (medians and 90% intervals).

  | | IMRPhenomXPHM | reweighted to IMRPhenomXPNR |
  |---|---|---|
  | chirp mass (solar masses) | 30.66 [29.27, 32.02] | 30.40 [28.69, 31.64] |
  | mass ratio | 0.87 [0.68, 0.99] | 0.86 [0.68, 0.99] |
  | effective spin | -0.04 [-0.16, 0.06] | -0.07 [-0.23, 0.02] |
  | distance (Mpc) | 502 [343, 620] | 485 [337, 608] |

  All shifts are small against the intervals. IMRPhenomTPHM (96 usable samples) and NRSur7dq4 (3) are not used. Neither
  model refused any sample, so the NRSur7dq4 failure is uneven weights, cause not studied.
- **Core collapse without neutrinos**: 1.42 solar masses, starting at 1e10 g/cm3 and 1546 km. It bounces after 48 ms at 5.6e14 g/cm3 and settles
  at 3.55e14. The shock passes 409 km 15 ms after the bounce and leaves the surface about 45 ms after it. The count of rest mass changes by 0.6%.

### 04:21: first black-hole merger with the full equations

Two equal black holes released from rest 6 M apart, AthenaK on an RTX 4080 SUPER, 150 M of time in 1 h 41 min (02:37 to about 04:19).
Checked with `scripts/nr_merger_check.py`:

| quantity | expected | found |
|---|---|---|
| ringing of the merged hole, M omega (r = 30, from 25 M after the peak) | 0.3737 - 0.0890i | 0.3744 - 0.0890i |
| same at r = 20 | | 0.3748 - 0.0890i |
| ratio of the (2,2) and (2,0) modes at the peak | -1.2247 | -1.230 (r = 30), -1.232 (r = 20) |

About 5.8e-4 of the mass is radiated, the same at both radii to 1%. This includes the spurious burst that these initial data contain
(before t of about 50 at r = 30). The waves reflect weakly at the grid's refinement boundaries (faint zigzags in the movie). One resolution only:
no convergence test yet.

### 04:46: core collapse with simplified neutrinos

Same star as at 04:04. Both runs bounce after 47.6 ms (centre passing 1e14 g/cm3).

| time after the bounce | shock, no neutrinos | shock, with neutrinos |
|---|---|---|
| 1 ms | 37 km | 34 km |
| 5 ms | 177 km | 104 km |
| 15 ms | 409 km | 150 km |
| 45 ms | 1399 km | 208 km |
| 60 ms | left the star | 208 km, stalled |

Neutrinos carry away 1.2e52 erg by the end of the run, equal to the drop in the star's mass (0.0067 solar masses). The rest mass is conserved to 6e-11.
A stalled shock is the known outcome of spherical models. The peak brightness, 3e54 erg/s, is an output of the rough neutrino
model (one energy group, no chemistry) and should not be taken as a prediction. One resolution only (1200 cells).

### 05:08: the core collapse at half the resolution

| | 600 cells | 1200 cells |
|---|---|---|
| bounce | 47.51 ms | 47.50 ms |
| density at the bounce (g/cm3) | 4.99e14 | 5.64e14 |
| central density at the end, no neutrinos | 3.550e14 | 3.550e14 |
| shock 15 / 30 ms after the bounce, no neutrinos | 408 / 770 km | 409 / 771 km |
| shock 15 / 45 / 70 ms after the bounce, with neutrinos | 155 / 216 / 209 km | 150 / 208 / 201 km |
| energy lost to neutrinos (erg) | 1.157e52 | 1.183e52 |
| peak neutrino brightness (erg/s) | 2.3e54 | 3.0e54 |

The stall and the shock without neutrinos hold up (4% and below 1%). The density peak and the brightness peak, both very short, are not converged.

### 05:11: why one May & White case differs

`scripts/may_white_lagrangian.cpp` is a separate, short program with the paper's own method: shells that move with the gas, and
artificial viscosity. It shares no code with genrel. For the disputed sphere (0.892 solar masses in the paper, equation of state (i)):

| shells | no viscosity | viscosity 2 | viscosity 4 |
|---|---|---|---|
| 50 | bounces | bounces | bounces |
| 100 | collapses | collapses | bounces |
| 200 | collapses | collapses | collapses |

With viscosity 2 the dividing mass falls from 0.915-0.933 (50 shells) to 0.888-0.897 (100) and settles at 0.879-0.888 (200 and 400), in
units of today's solar mass, where the disputed sphere has 0.897. genrel collapses at 0.880 (800 cells). So at high resolution
both methods say "collapse", and a coarse grid or strong viscosity gives the paper's bounce. The paper does not state
its number of shells or its viscosity, so this is the likely explanation, not a proven one.

### 05:18: genrel's dividing mass for the same case

genrel bounces at 0.8706 (800 and 1600 cells) and 0.8751 (800 cells) and collapses at 0.8796 (800 and 1600 cells). Its dividing
mass is therefore 0.875 to 0.880, against 0.879 to 0.888 from the separate program: agreement to about 1%.

### 18:36 to 19:30: full-sky calibration done, two long runs started

**Request, 18:36** (answers to three open questions)
> 1. Yes, keep the copy's public commits with all the sensitive info about me, session links and timestamps, workstation paths removed
> 2. Yes, download it
> 3. Yes, you can start the simulation run for GW250114 with more accurate waveform model

- **Full-sky calibration** (`scripts/gw_pp.py 50 OUT --full-sky`, nested sampler, sky position, polarisation and arrival time free): 50
  simulated signals, combined p = 0.10. Per parameter: chirp mass 0.32, mass ratio 0.33, spins 0.16 and 0.28, distance 0.25, phase 0.31,
  inclination 0.18, arrival time 0.30, polarisation 0.29, right ascension 0.63, declination 0.05. No significant bias, but
  most values are on the low side, so a larger set would be worth running. The earlier full-sky attempt had been unreliable.
- **GW250114 with IMRPhenomXPNR**: a direct Bilby run was started (8 processes, lowest priority, continues from a checkpoint after an
  interruption). Its starting point is the best of the 2608 samples of the IMRPhenomXPHM run.
- **Orbiting merger** (`extern/athenak/orbit.athinput`): run "R1" of Baker et al. 2006, with initial data from TwoPuncturesC. The first try
  stopped because AthenaK wants an `<amr_criterion0>` block with `method = user`. The short test then ran, and the full run was started.

### 19:30 to 19:50: two failures of the orbiting merger, and their fixes

- **Out of blocks.** The run stopped at t = 5.3 M: the fine grid that follows the holes needed 662 blocks, 640 were allowed. A 16 GB card holds
  about 690. A small model of the grid (it reproduces the 452 and 662 blocks of the real run) gave a peak of 704 over the whole orbit. With a domain
  25% wider and the same number of cells the peak is 676. The finest spacing is now M/26 instead of M/32.
- **Lost hole.** AthenaK then stopped with "couldn't find the compact object": round-off had put a hole at z = -7e-27, just below the mirror plane.
  `extern/athenak/tracker-mirror.patch` (two lines) reflects it back.
- **Public copy**: a separate copy with all commits kept and private details removed was prepared. All 100 Python tests pass.

## 23 December 2026

### 14:21: the orbiting merger, finished on 22 December at 21:38

270 M of time in 2 hours on an RTX 4080 SUPER, no further failures (2436 blocks created and 2604 removed as the grid followed the holes).

| quantity | found | comparison |
|---|---|---|
| orbits until the centres are 1 M apart | 2.0, at t = 164 M | |
| ringing of the merged hole (r = 30, from 25 M after the peak) | M omega = 0.5473 - 0.0834i | |
| spin of the merged hole, from that ringing | 0.70 | 0.69 is the accepted value for equal holes without spin |
| mass of the merged hole, from that ringing | 0.970 M | |
| energy radiated (l up to 4) | 3.65% (r = 30), 3.73% (r = 20) | |

The mass of the merged hole and the radiated energy add up to 1.007, so the numbers are consistent to about 1%. One resolution only.

**Fault in the movie**: 16 of 541 pictures of the wave field contained square patches (a first count, made on a coarser grid, wrongly said 77). AthenaK saves old wave data in blocks that it has just
rearranged. The wave signal is not affected (it is smooth at every step). The movie script now recognises such pictures, because two equal holes must look the
same after half a turn, and keeps showing the previous one.

### 14:30: decisions on the public release

**Request**
> Commit dates will stay
> Take copyright name from the github account
> Public release should also be on the github from my account, find a connector or plugin

The copyright line now carries the GitHub profile name, 3pLe_A.

### 15:07: published

The cleaned copy went public at https://github.com/3pLe-A/genrel with all 56 commits. Checks: a scan of every version of every file, file name and commit
message found no private details, and an anonymous clone was identical to the prepared copy.

Installing GitHub's `gh` tool through Homebrew failed on macOS 14 (no ready-made package, and the source build stopped on a download), so GitHub's own signed
build was used.

### 15:12: showcase movies

**Request**: "you should actually at least release one or two movies as showcases"

The orbiting merger and the core collapse are published at https://github.com/3pLe-A/genrel/releases/tag/movies, with animated previews.

### 15:20: new name

On request the public repository was renamed from `genrel` to `IntPlatGRSim`, titled "Integrated Platform for General Relativity Simulations". The programs and
the Python package keep the name `genrel`. The older addresses above forward to the new one.

### 15:23: were the listed limits really overcome?

**Request**: "The limits written in `README.md` were supposedly overcome as you wrote, no? If not, what's the reason?"

Partly. Two entries were out of date (the size of the calibration test and the distance of GW250114) and were corrected. The others are real limits.

### 15:26: rotating collapse, clusters, an invitation

**Request**
> 1. Go on with your suggestion
> 2. Yes, push the corrected version
> 3. Can this repo be repurposed for example for GPU/CPU clusters, supercomputers, etc. without changing much of the source code? And an invitation in `README.md` for institutions with capabilities to also test it, make suggestions, etc?

- **README**: the corrected limits, a section on clusters (AthenaK runs on them already; genrel's own programs use one node) and an invitation to test were published.
- **Rotating stars** (`python/genrel/rotating_star.py`): AthenaK evolves stars, but has no single rotating star to start from. The new solver finds one in a few
  seconds. All eight models of Baiotti et al. 2005 (gr-qc/0403029, Table I) are reproduced within about 0.6%. Two faults on the way: the iteration diverged until the
  potentials were rescaled with the star's size, and flat stars diverged until the flattening was raised in steps.
- **Grid**: the first two grids did not fit into 16 GB. Mirror symmetry at the equator halves the memory.
- **Sign error in the starting data**: at two resolutions the error in the momentum constraint inside the star stayed the same, 1.5 to 4% of its source.
  The same equation held to better than 1 part in 1,000 in the Python solution, so the fault was in the import: one field changes sign across the equator, and the cells below the
  mirror plane had the wrong sign. The first run was stopped after a minute. With the fix the error at 0.5 to 4 solar masses from the centre is more than 1,000 times smaller.
- **Horizon finder** (`extern/athenak/fastflow-mirror.patch`): AthenaK's finder did not know about mirror symmetry. It also interpolated derivatives of the metric
  from cells that are never filled. Test on a black hole with spin 0.5: spin 0.49999 in all cases, the mirrored grid agrees with the full one in every digit, and the unpatched
  finder gives a mean radius 8% too small and a mass 0.2% too large.

### 16:21 to 19:29: the rotating collapse

- The fast star (D4) fell in completely, but no horizon was reported: AthenaK's search has a stop time whose default, -1, means "never". Searching in the saved states found it.
- The replay with the search on failed too: 200 steps per search were too few (about 500 are needed). Repeated from the saved states with 1000.

| | found | Baiotti et al. 2005 |
|---|---|---|
| fast star: horizon / spin of the hole | 0.639 ms / 0.542 | 0.649 ms / 0.54 |
| slow star: horizon / spin of the hole | 0.549 ms / 0.207 | 0.546 ms / 0.21 |

The holes keep 99.8% of the mass and 99.4 to 99.5% of the angular momentum of the stars. With cells twice as large the spin of the hole drifts from 0.54 to 0.59, so that grid is
too coarse. A grid twice as fine does not fit on this GPU, and the comparison with the paper is the only measure of the error of the main run.

### 19:40: published

**Requests**: "Yes, do all that" (push the rotating-star code, its documentation and the new limits; add the movie to the release), then "Ok, push them too" (this log).

The code, documentation and this log went to the public repository, and `rotating_star_collapse.mp4` with an animated preview to the release "movies".
