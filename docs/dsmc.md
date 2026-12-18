# DSMC with elastic VHS collisions (M3)

DSMC extends the collisionless transport of TPMC with intermolecular
collisions. Geometry, inflow, the Maxwell/CLL kernels, the event balance and
the result schema are shared with TPMC ([geometry.md](geometry.md),
[tpmc.md](tpmc.md)).

**Scope:** up to 8 species from the database ([species.md](species.md)),
monatomic and diatomic (N2, O2 with rotation and vibration), VHS or VSS
collisions (`dsmc.collision_model`). Mixtures and internal energy were added
in M4 (section 9).

## 1. Time step (M3.1)

| # | Phase | Details |
| - | ----- | ------- |
| 1 | inject | per (face, species) channel: k = ⌊R_c Δt / W + U⌋ new particles (U from the stream (step, channel)); each enters at a random time within the step |
| 2 | move | ballistic motion for Δt with surface interactions (Maxwell/CLL), multiple reflections and the event balance of tpmc.md §2; leaving the domain removes the particle (open boundary) |
| 3 | sample | sampling phase only: per-step sums of Δp, Δl, ΔE, ΔE± (deterministic reduction), surface fields (atomic), cell populations |
| 4 | compact | order-preserving removal of exited/failed particles (prefix sum) |
| 5 | bin | cell index → histogram (atomic counts) → exclusive prefix sum → fill → per-cell sort by particle id |
| 6 | collide | NTC per cell (section 4) |

All random numbers are bound to (cell, step), (particle id, event) or
(step, channel). The particle order is deterministic (prefix-sum compaction,
id-sorted cells) and the global tallies are reductions, so a run is bitwise
reproducible for a given backend and configuration (tested with 12 OpenMP
threads and on the GPU).

The initial state is free-stream gas: particles are placed uniformly in the
domain box with the drifting Maxwellian, those inside the body are discarded.

## 2. Collision grid and cut cells (M3.2, M3.3, M3.9, M3.10)

- Cartesian grid over the domain box; n_k = ⌈L_k / Δx⌉ cells per axis with
  edge L_k / n_k ≤ Δx (the box is divided exactly). c = ix + nx (iy + ny iz).
  Positions on or rounded slightly beyond the box are clamped to the boundary cell.
- **Binning** is verified in `test_grid`: every particle appears exactly once,
  in the cell of its position, sorted by id.
- **Gas fraction f of a cell:** cells not touched by a closed surface use a
  point-in-body test of their centre (f = 0 or 1). Cells overlapping the
  bounding box of a closed-surface triangle (plus one neighbour layer) are
  sampled with n³ stratified points (default n = 16); f is the share outside
  every closed component. Point-in-body uses the crossing parity along three
  generic directions with a majority vote. Open (two-sided) surfaces have no
  volume.
- **Accuracy:** exact when the surface lies on the sample sub-grid (tested
  with an axis-aligned box at 1/16 offsets); otherwise the error is confined to
  a shell of half a sample spacing, |ΔV| ≤ A · Δx / (2n) (tested for a sphere
  with n = 8, 16, 32). Thin parts below the sample spacing (e.g. 2 cm panels in
  22 cm cells) are resolved only approximately; the grid report states the
  total gas volume for checking.
- **Small cells:** the collision volume is V_eff = max(f, f_min) V_cell with
  f_min = 0.05, so a tiny gas fraction cannot inflate the candidate number;
  the number of such cells is reported as a warning.

## 3. Numerical parameters and automatic choices

| Parameter | Fixed | Automatic |
| --------- | ----- | --------- |
| cell size | `dsmc.cell_size_m` | min(λ∞ / 2, L_max / 16), then refined by pilot runs (§3.1; `dsmc.cell_size_pilot`, default on) |
| time step | `dsmc.timestep_s` | min(τ∞ / 10, Δx_min / (4 (V∞ + 3 c_mp))) |
| particle weight | – | W = n∞ V_cell / `particles_per_cell_target` |
| warm-up | `dsmc.warmup_steps` | 3 · (domain diagonal / max(V∞, c_mp)) / Δt |
| sampling | `dsmc.sample_steps` (default 1000), `dsmc.blocks` (default 20) | – |
| capacity | `dsmc.max_particles` | max(10⁶, 6 × free-stream population) |

λ∞ = c̄ / (n∞ ⟨σg⟩) and τ∞ = 1 / (n∞ ⟨σg⟩) with the equilibrium VHS average
⟨σ_T g⟩ = 2√π d_ref² √(2kT_ref/m_r) (T/T_ref)^{1−ω}. The automatic values are
starting points, not accuracy guarantees: section 6 shows the separate
convergence studies, and the run diagnostics report the achieved resolution.

### 3.1 Cell size from the local mean free path (M5)

The free-stream rule ignores the compressed gas at the body, where the local
mean free path is far below λ∞ (study in §8: Δx = λ∞/2 gives +8 % in C_D).
With `cell_size_mode: automatic` and `cell_size_pilot: true` (default) the
solver therefore runs short **pilot runs** before the actual run
(`refine_cell_size_with_pilot`, `include/vleo/dsmc/Dsmc.hpp`):

1. Pilot on the free-stream grid: 10 particles per cell (or fewer if the
   target is lower), half the automatic warm-up, 200 sampled steps.
2. Local mean free path per cell from the sampled density,
   λ_loc = λ∞ n∞ / n_cell, over cells with gas fraction ≥ 0.25 (smaller cut
   cells are too noisy); λ_min = min λ_loc.
3. New cell size Δx = min(Δx₀, 1.5 λ_min). If it shrinks by more than 20 %, a
   second pilot on the finer grid re-measures λ_min (a coarse grid smears the
   density peak) and Δx is updated once more.
4. The lower limit is the maximum cell count (`GridOptions::max_cells`,
   2²⁴); if it binds, the run warns that the grid does not resolve λ_loc.
5. Time step, particle weight, warm-up and capacity are then resolved for the
   new Δx as in the table above.

`results.json → diagnostics.cell_size_pilot` records the pilots, λ_min, the
initial and the chosen cell size and the pilot cost.

**Calibration of the factor 1.5** (cube case of §8, n∞ = 1e19, λ∞ = 0.50 m):
λ_min ≈ 0.030 m, located in the thin layer of cold re-emitted gas at the
front face, nearly independent of Δx (0.0297 m at Δx = 0.1 m, 0.0295 m at
0.05 m, 0.023 m at 0.025 m). The study gave +3.6 % at Δx = 0.1 m = 3.4 λ_min
and +0.24 % at 0.05 m = 1.7 λ_min, so Δx ≤ 1.5 λ_min targets an error well
below 1 %. End-to-end check (20 particles per cell, Δt = 2 µs, 300 + 1000
steps, 2026-11-13, cpu-release):

| cell size | Δx | C_D | Q̇ [W] | wall time |
| --------- | -- | --- | ----- | --------- |
| fixed reference | 0.025 m | 0.71113 ± 0.00016 | 4351.8 | 68 s |
| automatic with pilot (1 pilot, 1.4 s) | 0.0444 m | 0.71550 ± 0.00041 (+0.6 %) | 4391.5 (+0.9 %) | 8.6 s |
| automatic without pilot (L_max/16 cap) | 0.05 m | 0.71191 ± 0.00051 (+0.1 %) | 4386.9 (+0.8 %) | 6.8 s |

The pilot cell size is not aligned with the cube faces (cut cells), the
0.05 m and 0.025 m grids are; this explains why 0.0444 m is not closer to the
reference than 0.05 m. Both are within 1 %. The pilot matters where the
free-stream rule is far too coarse: for the example satellite at
n∞ = 1e19 (`configs/simulations/dsmc_*.yaml`) it refines 0.25 m → 0.028 m
(λ_min = 1.9 cm at the panels), i.e. ~730× more cells and particles; the
shipped quick examples therefore set `cell_size_pilot: false`.

Limits: λ_loc uses the free-stream temperature (no local temperature or
species dependence) and a single calibration case; the rule is a resolution
heuristic, not an error estimate. Production runs should still check the
reported `fraction_cells_dx_gt_local_lambda` and, for final numbers, do a
cell-size study.

## 4. NTC collisions (M3.4 – M3.8)

Per cell with N particles and collision volume V_eff:

- candidates: N_cand = ½ N (N − 1) W (σ_T g)_max Δt / V_eff + r, the integer
  part is used, the fraction r is carried to the next step of that cell;
- pair selection: i uniform in [0, N), j uniform in [0, N − 1) shifted past i,
  so a particle never collides with itself;
- acceptance: σ_T(g) g / (σ_T g)_max with the VHS cross-section
  σ_T(g) = π d² (2kT_ref/(m_r g²))^{ω−1/2} / Γ(5/2 − ω);
- the bound (σ_T g)_max is per cell, initialised with σ_T g at 3 c_mp. All
  candidates of a step use the bound from the start of the step (the same
  one that determined the candidate number); a candidate with σ_T g above it
  is always accepted, and the bound is raised to the largest σ_T g of the step
  for the next step. The counted updates (candidates above the bound) show
  that the bounds settle during the warm-up;
- **parallel processing (M5):** every candidate k of cell c has its own
  random stream (seed, c + k·2³², step), so its outcome depends only on the
  current velocities of its two particles. Processing the candidates in index
  order, or in any order in which a candidate runs after all earlier
  candidates sharing one of its particles, gives identical results. Host
  backends use one thread per cell in index order (`per_cell`). The `waves`
  kernel uses one team (32 threads) per cell, which processes the candidates
  in chunks of 256 and, within a chunk, in waves of mutually independent
  candidates. GPU backends use `hybrid` by default: `per_cell` for cells with
  at most 256 candidates, `waves` only for the heavier cells (compacted list).
  On the W7700 with 4–5 candidates per cell, `per_cell` is 4.5× faster than
  `waves` (team barriers and reductions per cell dominate;
  benchmarks/profiling, `compare_collision_kernels.sh`). All are tested to be
  bitwise identical (`test_dsmc`); `dsmc.collision_kernel` selects one.
  Before M5 the candidates of a cell shared one random stream and the bound
  was raised immediately; the results of the two versions agree
  statistically, not bitwise;
- **particle order (`dsmc.reorder_interval: n`):** every n steps, after the
  binning, the particles are copied into the order of the cell lists (inactive
  ones dropped), so the per-cell kernels read contiguous memory instead of
  gathering. The cell lists are then sorted by particle id instead of array
  index; on one rank both orders coincide without reordering (injection
  appends ascending ids, compaction keeps the order), and the random streams
  are keyed by particle id (move) and by cell and candidate (collisions), so
  the physics is bitwise unchanged (`test_dsmc`); only the per-step force
  sums are added in another order (round-off). Default n = 20 (W7700: 5–20
  steps equally good; GOCE 244 km 73.1 → 48 ms per step, also the move gets
  faster through coherent geometry access; RTX 4070 Ti SUPER: 20 is 2.4 %
  faster than 10, the copy weighs more there); 0 switches it off;
- post-collision velocities: v_cm is kept, g' = |g| · (isotropic unit vector),
  v_p' = v_cm + m_q/(m_p+m_q) g', v_q' = v_cm − m_p/(m_p+m_q) g'.
- diagnostics: candidates, accepted, rejected, bound updates, acceptance ratio
  and collisions per particle per step (compare with the free-stream Δt/τ∞).

## 5. Sampling and statistics (M3.11 – M3.13)

- **Warm-up and sampling are separate phases:** only steps after
  `warmup_steps` enter the statistics and the surface fields.
- Per sampled step the rates are (W/Δt) · Σ (event values of that step); the
  result is the mean over the sampling phase.
- **Standard error by block averaging:** the sampling phase is split into
  `blocks` equal blocks, SE = sd(block means)/√B. The integrated
  autocorrelation time τ_int (Geyer's initial positive sequence) is reported for
  the drag and the heat rate; blocks shorter than 5 τ_int trigger a warning.
  Verified on an AR(1) process with known τ_int (`test_dsmc`).
- **Resolution diagnostics** (results.json → `diagnostics`): Δx, Δt, λ∞, τ∞,
  Δx/λ∞, Δt/τ∞, maximum CFL number, minimum local mean free path (from the
  sampled density, λ∞ n∞ / n_cell), share of gas cells with Δx > local λ,
  mean particles per gas cell, share of cells with < 5 particles, particle
  numbers, grid report (cut cells, small cells, gas volume). Warnings are
  issued for Δx > local λ, Δt > 0.2 τ∞, CFL > 1, > 10 % cells with < 5
  particles, small cut cells, short blocks, truncated or failed particles.

## 6. Verification and convergence studies (M3.14 – M3.17)

Tolerances were fixed before the tests were run:

| Check | Tolerance | Test |
| ----- | --------- | ---- |
| binary collisions conserve momentum and energy, \|g\| preserved | 1e-13 relative | `test_vhs` (equal and unequal masses, on the device) |
| isotropic scattering | KS √n D < 1.95, ⟨g'·g⟩ within 5 SE | `test_vhs` |
| ⟨σg⟩ formula vs. numerical Maxwell average | 1e-8 | `test_vhs` |
| closed specular argon box: energy conserved over the run | 1e-10 relative | `test_dsmc` |
| collision count vs. equilibrium theory ½ N(N−1)/M · W⟨σg⟩Δt/V_c | 5 √K + 0.5 % | `test_dsmc` (3.2·10⁵ collisions: −0.34 %, 1.9 σ) |
| equilibrium velocity distribution stays Maxwellian | KS | `test_dsmc` |
| relaxation T_x = 2T, T_y = T_z = T/2 → isotropic after 30 τ | 5 SE | `test_dsmc` (1.006 / 1.005 / 0.989, SE 0.0125) |
| cut-cell volumes | exact / shell bound | `test_grid` |
| free-molecular DSMC vs. TPMC (satellite, CLL) | 5 √(SE_a² + SE_b²) | `test_dsmc`; long run with 6·10⁴ sampled steps: C_D, C_L, C_Y, Q̇ within 1.5 σ (ΔC_D 3·10⁻⁴) |
| reproducibility | bitwise | `test_dsmc`, smoke `repro_dsmc_*` |
| periodic / specular / wall faces: positions and velocities | 1e-12 / exact | `test_dsmc_walls` |
| six diffuse walls in equilibrium: normal force p A, no shear, no heat | 5 SE + 0.5 % | `test_dsmc_walls` |
| free-molecular Couette (τ = ½ n m c̄ U) and Fourier (q = 2 k Γ (T₁ − T₂)) | 5 SE + 0.5 % | `test_dsmc_walls` |
| near-continuum μ and κ of argon (VHS, VSS) vs. Chapman–Enskog, Kn 0.05 | 5 SE + 2 % | `test_dsmc_transport` ([verification.md](verification.md)) |
| inflow faces: injected number, tangential moments; region fill counts and states | 5 SE / ±1 particle | `test_dsmc_shock` |
| normal shock Ma 1.4: plateaus vs. Rankine–Hugoniot, mass flux; thickness vs. Navier–Stokes | 1–1.5 %; 1 ≤ δ/δ_NS ≤ 1.2 | `test_dsmc_shock_ma14` ([verification.md](verification.md)) |

The studies M3.16/M3.17 are produced by `scripts/dsmc_studies.py`
(0.5 m cube, helium, 900 K, 7.5 km/s, diffuse wall at 300 K; A_ref = 0.25 m²).
Each parameter is varied with the other two fixed; the recorded tables are in
section 8.

## 9. Gas mixtures and internal energy (M4)

**Species-pair collisions (M4.2).** NTC uses one bound (σg)_max per cell over
all pairs; a candidate pair (i, j) is accepted with σ_pq(g) g / (σg)_max using
the pair parameters of species.md (reduced mass, averaged d, ω, T_ref, α). This
reproduces the pair collision rates n_p n_q ⟨σg⟩_pq for any mixture. Reference
values λ∞ and τ∞ are mixture averages (Dsmc.hpp).

**Mixture injection and species diagnostics (M4.3).** Each (face, species)
channel injects ⌊R_c Δt/W + U⌋ particles. `results.json → diagnostics.species`
lists per species: mean particle number, injected particles, its share of the
force and heat rate (the shares add up to the totals), and the accepted
collisions with every species.

**Internal energy (M4.5).** Particles carry e_rot (continuous, 2 DOF) and
e_vib = i k θ_v (quantised harmonic oscillator). Free-stream molecules enter in
equilibrium at T∞ (e_rot ~ Exp(kT), P(i) ∝ e^{−iθ_v/T}).

**Larsen-Borgnakke (M4.6, M4.9).** In every accepted collision each molecule
relaxes its vibration with probability 1/Z_vib and then its rotation with
probability 1/Z_rot (serial, particle selection), exchanging energy with the
relative translational energy E_t = ½ m_r g²:

- rotation: e_rot' = x (E_t + e_rot), x ~ Beta(1, 5/2 − ω) sampled exactly as
  x = 1 − U^{1/(5/2−ω)};
- vibration (quantum LB): level i uniform in [0, ⌊E_c/(kθ_v)⌋], accepted with
  (1 − i kθ_v/E_c)^{3/2−ω};
- the post-collision relative speed is √(2E_t'/m_r); scattering is isotropic
  (VHS) or VSS (cos χ = 2R^{1/α} − 1 about g).

Collision numbers are constant ([species.md](species.md)). With this scheme the
difference T_tr − T_rot of a single gas decays at the rate
(5/3) ν (1/Z_rot) b/(1+b), b = 5/2 − ω (mean-field derivation, docs and
`test_internal`); note that this effective relaxation time differs from the
"continuum" Z_rot of other codes by the factor (1+b)/b · 3/5, which matters
when comparing with SPARTA (M4.10).

**Verification (M4.4, M4.6, M4.9).**

| Test | Result |
| ---- | ------ |
| O/N/He mixture, 6 pair collision rates vs. n_p n_q ⟨σg⟩_pq | all within 1.5 σ (5 √K + 1 %) |
| mixture energy conservation, common temperature | 1e-10, all species within 5 σ |
| He (1200 K) / Ar (300 K) relaxation | common T within 5 σ |
| injection shares O/N/He vs. flux shares | within 0.1 σ |
| N2 equilibrium at 3000 K, time-averaged | T_rot/T_tr = 1.0018 ± 0.0021, T_vib/T_tr = 0.998 ± 0.003 |
| rotational relaxation rate vs. mean-field rate of the scheme | −3.5 % ± 1.4 % over 10 seeds (old and new collision kernel alike; tolerance 7 % since M5, 600 particles per cell) |
| vibrational relaxation from the ground state | T_vib, T_rot → T_tr within 5 %, levels exactly quantised |
| VSS deflection angle distribution, α ∈ {1, 1.36, 1.6} | KS √n D < 1.95 |

## 7. Output

`results.json` uses the TPMC schema (tpmc.md §8) with a DSMC-specific
`statistics` block (warm-up and sampled steps, blocks, block length, τ_int,
naive SE for comparison) and `diagnostics` (section 5, collision statistics,
grid report, particle balance). CLI overrides: `--warmup-steps N`,
`--sample-steps N`. Flow fields per cell (density, velocity, temperatures,
…) over time: `dsmc.dt_DSMCState_out`, section 10.

## 10. Cell-state output for ParaView (`dsmc.dt_DSMCState_out`)

With `dsmc.dt_DSMCState_out: Δt_out` (seconds of simulated time) the solver
writes the macroscopic flow field per grid cell:

```yaml
dsmc:
  dt_DSMCState_out: 2.0e-5   # one file per 2e-5 s of simulated time
```

**Averaging.** Every time step (with `dsmc.state_sample_every: n`, every n-th
step of the window, always including its first one) adds the particle moments
of each cell to a window accumulator (kernel `vleo::dsmc_cell_state`, one
thread per cell over the id-sorted cell list: deterministic, no atomics).
Consecutive steps see nearly the same molecules, so n of a few steps loses
little statistics while the kernel cost drops by 1/n (W7700: the kernel took
~30–45 % of the step time at n = 1 before its register rewrite). A window ends with the
first step whose end time reaches the next multiple of Δt_out; its average is
written and the accumulator restarts. Windows cover the whole run, warm-up
included (field `SamplingPhase` tells which phase a window ended in); the run
end closes a last, shorter window. If Δt_out < Δt, every step is one window
(warning). Single-step snapshots are very noisy with few particles per cell –
choose Δt_out as long as the time resolution you need allows.

**Fields** (cell data, SI units, velocities in the body frame):

| Name | Definition (sums over the samples of the window, N particle samples, S sampled steps) |
| ---- | ------------------------------------------------------------------- |
| `number_density_m3` | n = (N/S) W / (f V_cell), f = gas fraction |
| `mass_density_kg_m3` | ρ = (Σm/S) W / (f V_cell) |
| `velocity_mps` | u = Σ m v / Σ m (mass average) |
| `temperature_trans_K` | T_tr = (Σ m v² − Σm \|u\|²) / (3 k N) |
| `temperature_rot_K` | T_rot = 2 Σ e_rot / (k Σ ζ_rot) (NaN without molecules) |
| `temperature_vib_K` | per species θ_v / ln(1 + k θ_v / ⟨e_vib⟩) (harmonic oscillator), number-weighted over the vibrating species (NaN without) |
| `temperature_K` | (3 T_tr + ζ_rot T_rot + Σ_s x_s ζ_v,s T_v,s) / (3 + ζ_rot + Σ_s x_s ζ_v,s), ζ_v = 2 (θ_v/T_v)/(exp(θ_v/T_v) − 1) |
| `pressure_Pa` | n k T_tr |
| `mach` | \|u\| / √(γ k T_tr / m̄), γ = (5 + ζ_rot)/(3 + ζ_rot) |
| `mean_free_path_m` | λ∞ n∞ / n (as in the resolution diagnostics) |
| `cell_size_over_lambda` | largest cell edge / local λ (should stay ≲ 1) |
| `collision_frequency_per_s` | 2 · accepted collisions / (N Δt) per molecule |
| `particles_per_cell` | N / S simulator particles |
| `gas_fraction` | f (cut cells < 1) |
| `number_density_<species>_m3` | per species (mixtures only) |
| `cell_index` | c = ix + nx (iy + ny iz) of the DSMC grid |

Cells without particles in the window have n = 0 and NaN for the intensive
quantities. Temperatures, pressure and Mach number also stay NaN when the
window has fewer than two samples or no velocity spread (one molecule seen in
several steps without a collision): one sample carries no temperature. The
temperature is measured about the window-mean velocity of the same samples,
which lowers it by about 1/(number of distinct molecules in the window); with
the usual ≥ 10 particles per cell and molecules passing through the cell this
is below the statistical noise.

Field data: `TimeValue` (end of the window, s), `AveragingWindow_s` (all
steps of the window × Δt, sampled or not),
`FirstStep`, `LastStep`, `SamplingPhase` (0/1).

**Files.** `<output-dir>/dsmc_state/dsmc_state_NNNNNN.vtkhdf`, one per window,
plus `dsmc_state.vtkhdf.series` (JSON file series with the physical times,
rewritten after every file, so a running simulation can already be opened).
Each file is an HDF5 file in the VTKHDF 1.0 layout, type `UnstructuredGrid`
– the data model of a `.vtu` file: hexahedra of the gas cells (f > 0; solid
cells inside the body are left out), lattice points of the whole grid, large
datasets deflate-compressed. Inspect with `h5dump -H` or `h5ls -r`.

**ParaView.** Open `dsmc_state.vtkhdf.series` (ParaView ≥ 5.11, VTKHDF
reader): the files appear as one time series with the simulated time.
Typical pipeline: *Slice* or *Threshold* on `number_density_m3`, colour by
`mach` or `temperature_K`, *Glyph* on `velocity_mps`; load the STL as well to
see the body. For older ParaView versions, or tools that need `.vtu`:

```bash
scripts/vtkhdf_to_vtu.py results/run/dsmc_state/dsmc_state.vtkhdf.series
# -> dsmc_state_NNNNNN.vtu + dsmc_state.pvd (time series), needs numpy + h5py
```

**Build.** The output needs the HDF5 C library (CMake option `VLEO_HDF5`:
`AUTO` default – used if found, `ON` – required, `OFF`). Ubuntu/Debian:
`apt install libhdf5-dev`. Without HDF5 a configuration with
`dt_DSMCState_out` is rejected at start-up (`--check` included).

**Verification** (`test_dsmc`, `test_vtkhdf`, smoke tests): in a closed
equilibrium box the cell molecules add up exactly to N W, the box-averaged
temperature matches the temperature of the simulated gas within 1 %, the gas
is at rest, the collision frequency equals 1/τ∞ within 5 %, p = n k T_tr
exactly; window boundaries for intervals above and below Δt; the VTKHDF
layout is read back value by value with the HDF5 API; the solver writes the
expected files and series. The files were also read with VTK 9.7
(`vtkHDFReader`), and the `.vtu` conversion gives identical cell data.

## 11. Closed reservoir (`dsmc.boundary: specular`)

With `boundary: specular` the domain box is a closed reservoir: no inflow,
specular reflection at the six faces, and the gas of the initial free-stream
fill (number density, temperature, composition, equilibrium internal
energies) stays in the box. The particle count is constant, the energy is
conserved, and the collision rate per particle and step must equal
Δt/τ∞ (`diagnostics.collisions_per_particle_per_step` vs.
`free_stream_collisions_per_particle_per_step`) – the homogeneous-gas checks
of the unit tests (section 6) as a run configuration. A geometry is still
required: use a small body (e.g. a millimetre cube) that does not disturb
the gas. `gas.bulk_velocity_body_mps` must be non-zero (it defines the
aerodynamic axes) but should be tiny (e.g. 1e-3 m/s); the force coefficients
are meaningless in a reservoir. Use fixed `timestep_s`, `cell_size_m` and
`warmup_steps` (the automatic choices assume a flow). Example:
`benchmarks/profiling/p3_reservoir_air.yaml`.

### 11.1 Face boundaries (`dsmc.faces`)

Each face of the closed box can be changed individually:

```yaml
dsmc:
  boundary: specular
  faces:
    x_min: periodic            # periodic faces come in pairs
    x_max: periodic
    y_min: {type: wall, temperature_K: 273.0, velocity_mps: [-100.0, 0.0, 0.0]}
    y_max: {type: wall, temperature_K: 273.0, velocity_mps: [100.0, 0.0, 0.0]}
    # z_min / z_max not given: specular
```

| Type | Move kernel |
| ---- | ----------- |
| `specular` | v_n → −v_n (default of the closed box) |
| `periodic` | the particle re-enters through the opposite face with unchanged velocity (also across MPI ranks: the migration after the move sends it to the owner of its new cell) |
| `wall` | fully diffuse Maxwell re-emission at `temperature_K` in the frame of the wall (`velocity_mps`, tangential), internal energies drawn at the wall temperature; same random stream as a body interaction, so runs stay bitwise reproducible |
| `inflow` | open face with its own drifting Maxwellian (`number_density_m3`, `temperature_K`, `velocity_mps`, composition of `gas`): the molecules that cross it inwards are injected every step (same flux sampler as the free-stream inflow), leaving molecules are removed. With `fill_depth_m` the initial fill puts this state into the slab next to the face (faces of one axis; the rest of the box gets the `gas` state, if any is left) |

The momentum m (v_in − v_out) and the energy ½ m (|v_in − u_w|² − |v_out − u_w|²) + Δe_int
given to a wall are summed per particle and step in extra tally columns
(allocated only when a wall face exists; production runs carry no extra
memory or work) and reduced with the body tallies. `results.json` reports per
wall face (`diagnostics.walls`): area, temperature, velocity, the force on the
wall `force_{x,y,z}_N` and the heat rate into the wall `heat_rate_W`, each with
block standard error and confidence interval. The body quantities (C_D, …)
keep referring to the STL body only.

**Measuring fluxes in the gas.** The wall values are the exact fluxes of the
scheme. The box average Σ m v_x v_y / V of the particle velocities after a time
step is *not* the shear stress: the collisions at the end of each step relax the
stress by about Δt/τ_μ (τ_μ = μ/p), the free flight rebuilds it, and the
post-collision value is low by about Δt/(2 τ_μ) – 6 % at Δt = 0.2 τ in the
argon Couette case (shrinking with Δt, independent of the cell size). The
flux through a plane, counted from the particles that cross it during a step,
agrees with the wall values (Couette and Fourier: within 1 σ). Velocity and
temperature profiles from the cell state are not affected (collisions conserve
momentum and energy per cell).

Inflow faces of a closed box replace the free-stream inflow channels; without them the inflow and the initial fill are unchanged bit for bit.

Verification: kinematics of periodic, specular and wall faces; injected flux and moments of inflow faces, region fill; equilibrium
pressure n k T and zero shear and heat flux on six walls; free-molecular
Couette and Fourier flow against the exact solutions; near-continuum
viscosity and thermal conductivity of argon against Chapman–Enskog; normal
shock at Ma 1.4 against Rankine–Hugoniot and Navier–Stokes
([verification.md](verification.md), `test_dsmc_walls`, `test_dsmc_transport`,
`test_dsmc_shock`, `test_dsmc_shock_ma14`).

### 11.2 Outflow, patches, emitters and boundary fluxes (M7.2)

For internal flows such as the pump case (`IMPLEMENTATION_PLAN.md`, M7):

```yaml
dsmc:
  boundary: specular
  faces:
    x_max: outflow               # vacuum: leaving particles are removed, nothing enters
  patches:                       # parts of faces, up to 8 (first match wins, else the face type)
    inlet:
      face: x_min
      type: inflow               # specular | wall | inflow | outflow
      range: {y: [0.002, 0.012], z: [-0.01, 0.01]}   # tangential coordinates, open = to the face edge
      temperature_K: 300
      number_density_m3: 2.414e20
      velocity_mps: [0, 0, 0]
      species: {H2: 1.0}         # composition (default: mole fractions of gas.species)
  emitters:                      # injection planes inside the box, up to 8
    nozzle:
      axis: x
      direction: '+'             # emission along +x
      position_m: 0.014
      range: {y: [0.0, 0.00025]}
      temperature_K: 300
      number_density_m3: 1.4e24
      velocity_mps: [1318.5, 0, 0]
      species: {H2_jet: 1.0}
```

- `outflow`: like `inflow` without injection. A leaving particle is removed at its exit point; the face or patch is
  tallied.
- A **patch** is a rectangle on a face (ranges of the two tangential coordinates, clipped to the box). A particle that
  reaches the face inside a patch follows the patch type, elsewhere the type of the face. Wall patches are diffuse
  (Maxwell, 100 %) but their force is not tallied (wall tallies exist for whole faces).
- An **emitter** injects the flux of a drifting Maxwellian through a rectangle perpendicular to `axis` at `position_m`
  (same sampler as the inflow faces). The plane is transparent: a particle that crosses it from the other side passes.
  It must not lie inside a body; for a nozzle give the hole of the exit.
- `species:` selects which species of `gas.species` enter through an inflow face, patch or emitter; species with
  share 0 are skipped (jet and background tag in the pump case).
- **Boundary fluxes:** for every inflow/outflow face, patch and emitter the sampling phase tallies, per species, the
  molecules injected and the molecules removed per second with block standard errors
  (`results.json` → `diagnostics.boundary_fluxes`, regions without events are not listed). The pump efficiency is
  out(outlet) / in(inlet) of the background species.
- The initial fill (`fill_freestream`) puts the `gas` state into the whole box; without the call the box starts empty.

Verification (`test_dsmc_patches`): injected rate of an inflow patch = n c̄ A / 4; injected = leaving through the inlet
patch + outflow face (free-molecular, 1 %); emitter rate = drifting-Maxwellian flux × area; species shares and
configuration errors.

### 11.3 Axisymmetric flow (`dsmc.dimension: axisymmetric`, M7.3)

The plane z = 0 of the box is the half-plane (x, r = y) of an axisymmetric flow (SPARTA's scheme). Requirements:
`dsmc.boundary: specular`, a box with `y_min = 0` (the axis, face `y_min` specular), a thin z range (any, z = const is
used), `cell_size_pilot: false`, one MPI rank. Bodies and walls are the 2D profile of the geometry extruded in z across
the whole box (`domain.clip_geometry: true` if it crosses the z faces); it is the body of revolution.

- **Particles** carry three velocity components and live in the plane z = 0. A step moves them in the (x, y) plane
  (surfaces and faces are hit by the in-plane path) and then rotates the particle about the axis back into the plane:
  r' = sqrt(y² + (w Δt)²), (v_r, w) turned by the angle atan(w Δt / y); the speed is unchanged. For a free flight this
  is exact.
- **Cells** are rings, V = π (r₂² − r₁²) Δx (`DeviceGrid::volume`); the gas fraction of cut cells is sampled in the
  (x, r) plane with equal-area strata in r. The collision volume, the initial fill (r² uniform) and the cell-state
  densities use these volumes.
- **Inflow:** patches and emitters inject through rings (normal x: area π (r₂² − r₁²), positions with r² uniform) or
  cylinders (normal y at radius r: area 2π r Δx); none perpendicular to z. Boundary fluxes are in molecules per second
  of the full ring.
- **Particle weight:** one weight W for the whole domain (`n · V̄_cell / particles_per_cell_target`). The cells near
  the axis hold few particles and the cells far from it many; radial and density-dependent weights follow in M7.4.
- **First-order terms:** surfaces and the outer radius are hit in the plane, the rotation (angle φ = w Δt / r) is
  applied afterwards, so the reflection normal is off by φ: the error is first order in φ. At an outer specular wall
  with φ ≈ 1.7 % the outermost r² bin is 19 % too full, at φ ≈ 0.4 % 4.5 %, at φ ≈ 0.2 % ~1 % (`test_dsmc_axi`); keep
  w Δt ≪ r at every wall. A particle that the rotation moves into a body is counted in `lost_inside_body`.

Verification (`test_dsmc_axi`): ring volumes and the gas volume of a ring-shaped body (1e-9), a free-molecular gas stays
uniform in r² (3 %), conserves particles and kinetic energy (1e-9), the ring emitter injects flux × π (r₂² − r₁²) and
injected = leaving, configuration errors.

### 11.4 Variable particle weights (`dsmc.weights`, M7.4)

For flows whose density varies over orders of magnitude (pump: jet 1.4·10²⁴ m⁻³, background 2.4·10²⁰ m⁻³) and for the
radial weighting of axisymmetric flows. Single MPI rank, `dsmc.boundary: specular`.

```yaml
dsmc:
  particles_per_cell_target: 20    # at the reference weight / radius
  weights:
    radial: true                   # axisymmetric only: W proportional to the radius
    reference_radius_m: 0.002      # W = reference weight at this radius (default: y_max of the box)
    reference_weight: 1.0e7        # optional; default from particles_per_cell_target
    regions:                       # factors multiply; a cell belongs to a region if its centre is inside
      nozzle: {x: [0.0135, 0.0160], y: [0, 0.0005], factor: 1.0e-3}
```

- **Field:** W(cell) = reference weight × (r_cell / reference radius, if radial) × Π factors of the regions that contain
  the cell centre. The collision kernel reads W per cell (identical for uniform weights, bit for bit).
- **Cell changes:** after the move a particle of weight w in a cell of weight W becomes k = ⌊w/W + U⌋ particles of
  weight W (k = 0: deleted, k ≥ 2: cloned; U from the stream (particle id, step)). Molecules are conserved on average;
  `counters.weight_clones` / `weight_deleted` count the changes. Keep the weight ratio of neighbouring cells moderate
  (about ≤ 3) — a large step clones many particles into one cell and correlates them.
- **Injection:** the candidates of a channel represent the smallest weight W_min of the cells it touches and survive
  with probability W_min / W(cell) (thinning), so a patch or emitter may span cells of different weights. Fill: per
  cell n V / W(cell) particles.
- **Tallies** (forces, heat, wall faces, boundary fluxes, surface fields) carry the weight of each particle; for uniform
  weights the unit-weight sums times W as before. The cell-state densities use W(cell).
- Not supported: free-stream (open) boundary, several MPI ranks, `set_particles` (tests).

Verification (`test_dsmc_weights`): radial weights keep the physical density uniform and the particles uniform in r,
molecules conserved (3 %); regions of weight 0.1: equal physical density, particle numbers in the ratio 10:1;
thinned injection through a patch over two weights: rate = n c̄ A / 4 and injected = leaving; collision frequency per
molecule independent of the weight (5 %).


## 8. Recorded study results

Generated with `scripts/dsmc_studies.py build/cpu-release/vleo_solver <dir>`
(2026-11-12, cpu-release, 12 OpenMP threads; 400 warm-up + 4000 sampled steps,
automatic cell size and time step, 30 particles per cell).

### Dilution (M3.16): DSMC → TPMC as n → 0

TPMC reference (free-molecular): C_D = 2.9125 ± 0.0008.

| n∞ [m⁻³] | λ∞ | collisions / particle / step | C_D (DSMC) | ΔC_D vs. TPMC |
| -------- | -- | ---------------------------- | ---------- | ------------- |
| 1e14 | 50 km | 0 | 2.9114 ± 0.0015 | −0.04 % (0.6 σ) |
| 1e17 | 50 m | 1.8e-4 | 2.9096 ± 0.0015 | −0.10 % |
| 1e18 | 5 m | 1.9e-3 | 2.8954 ± 0.0015 | −0.59 % |
| 1e19 | 0.5 m | 0.025 | 2.8510 ± 0.0014 | −2.1 % |
| 1e20 | 5 cm | 0.14 | 2.4673 ± 0.0009 | −15.3 % |

In the free-molecular limit DSMC reproduces TPMC within the statistical
error; with increasing density the drag decreases monotonically (shielding
by the compressed gas in front of the body), as expected in the transitional
regime.

### Cell size, time step, particles per cell (M3.17)

Run on the `hip-gfx1101` build (2× Radeon PRO W7700, HIP 6.3.1), 2026-11-13;
same cube case at n∞ = 1e19 (λ∞ = 0.50 m, τ∞ = 2.3e-4 s, Kn ≈ 1 based on the
cube edge). Each parameter is varied with the other two fixed; ΔC_D is relative
to the most refined case of the study.

**Cell size** (Δt = 2 µs, 30 particles per cell target):

| Δx | Δx / λ∞ | C_D | Q̇ [W] | ΔC_D | particles / gas cell | collisions / particle / step |
| -- | ------- | --- | ----- | ---- | -------------------- | ---------------------------- |
| 0.2 m | 0.40 | 3.0752 ± 0.0071 | 4888 ± 11 | +8.06 % | 53.3 | 0.0459 |
| 0.1 m | 0.20 | 2.9471 ± 0.0020 | 4566 ± 3.9 | +3.56 % | 51.9 | 0.0516 |
| 0.05 m | 0.10 | 2.8528 ± 0.0011 | 4393 ± 1.8 | +0.24 % | 59.2 | 0.0532 |
| 0.025 m | 0.05 | 2.8458 ± 0.0004 | 4355 ± 0.61 | 0 | 58.7 | 0.0542 |

**Time step** (Δx = 0.05 m, 30 particles per cell target):

| Δt | Δt / τ∞ | C_D | Q̇ [W] | ΔC_D | collisions / particle / step |
| -- | ------- | --- | ----- | ---- | ---------------------------- |
| 8 µs | 0.035 | 2.8551 ± 0.0004 | 4396 ± 0.65 | +0.15 % | 0.213 |
| 4 µs | 0.017 | 2.8537 ± 0.0008 | 4394 ± 1.1 | +0.10 % | 0.107 |
| 2 µs | 0.0087 | 2.8528 ± 0.0011 | 4393 ± 1.8 | +0.07 % | 0.053 |
| 1 µs | 0.0043 | 2.8508 ± 0.0016 | 4393 ± 2.5 | 0 | 0.027 |

**Particles per cell** (Δx = 0.05 m, Δt = 2 µs; "target" refers to the
free-stream density, the actual mean is about twice as high because of the
dense, slow re-emitted gas near the body):

| target | particles / gas cell | C_D | Q̇ [W] | ΔC_D |
| ------ | -------------------- | --- | ----- | ---- |
| 5 | 9.9 | 2.8524 ± 0.0023 | 4394 ± 3.7 | +0.02 % |
| 15 | 29.6 | 2.8529 ± 0.0011 | 4394 ± 1.6 | +0.03 % |
| 45 | 88.8 | 2.8532 ± 0.0008 | 4394 ± 1.3 | +0.05 % |
| 135 | 266.2 | 2.8519 ± 0.0005 | 4392 ± 0.73 | 0 |

**Conclusions**

- **Cell size is the dominant numerical parameter.** C_D and Q̇ converge from
  above; the error is +8 % at Δx = 0.4 λ∞ and +0.24 % at 0.1 λ∞. The reason is
  the compressed gas in front of the body, where the local mean free path is
  far below λ∞ (the run diagnostics report it). A cell size of λ∞/2 is
  therefore **not** sufficient for blunt bodies at Kn ≈ 1; the automatic rule
  min(λ∞/2, L_max/16) happened to give the converged 0.05 m here only through
  the L_max/16 cap. Use the reported `fraction_cells_dx_gt_local_lambda` and a
  cell-size study for production runs (see the open item below).
- **Time step:** weak, monotonic dependence, ≤ 0.15 % up to Δt = 0.035 τ∞
  (CFL ≈ 2 for the fastest particles at 8 µs). The automatic τ∞/10 rule is
  limited by the cell-crossing criterion in such cases.
- **Particles per cell:** no dependence above the statistical noise
  (≤ 0.05 %) from 10 to 266 particles per gas cell; more particles only reduce
  the statistical error.
- Q̇ shows the same behaviour as C_D (cell size +11 % at 0.4 λ∞, otherwise
  ≤ 0.1 %).

**Follow-up (M5, done):** the automatic cell size now depends on the local
mean free path measured by pilot runs (§3.1).

### 11.5 Graded grid (`dsmc.cell_size_profile`, M7.5)

For jets with a density ratio of thousands, a uniform grid at the finest mean free path is out of reach. The collision grid
stays a tensor grid, but every axis may have its own cell size profile: breakpoints `[position, size]`, geometric
interpolation of the size between them (constant outside the first and last). The nodes are generated by marching along the
axis (`x_{i+1} = x_i + h(x_i + h/2)`), the last cell is stretched or merged so that the nodes end exactly on the box face.
Cell lookup is a binary search over the node array; volumes (3D box or axisymmetric ring) come from the nodes.

Consequences:
- NTC, sampling, cut-cell volumes and the cell-state output work per cell on the actual cell box; `cell_size_over_lambda`
  reports the largest edge of each cell. VTKHDF cell-state files carry the node coordinates.
- Cell size and time step: the time step still follows the *smallest* cell (`dx_min`), the cell-size criterion
  (`cell_size_over_lambda`) is evaluated per cell.
- With radial weights (§11.4) a graded grid needs an explicit `reference_weight`.
- Aspect ratios far from 1 degrade NTC (collision partners are chosen within a cell): keep neighbouring cells within a factor
  of ~1.3 in size and the aspect ratio below ~3 where the flow gradient is large.

Tested (`test_dsmc_graded`): node geometry and `cell_of`/`cell_box` consistency, cell volumes sum to the box (3D and
axisymmetric), the collision frequency per molecule on a graded grid equals the uniform-grid value within 5 %, and an
axisymmetric gas on a grid graded in r stays uniform in r².
