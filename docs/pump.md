# Hydrogen jet pump (M7)

Axisymmetric diffusion-pump-like case: a supersonic H2 jet from a nozzle into a background of H2 at ~1 Pa, a cone and a
neck down to a vacuum outlet. Figure of merit: **pumping efficiency** η = Ṅ_bg(outlet) / Ṅ_bg(inlet, entering).
Solver features used: H2/H2_jet species (`docs/species.md`), outflow, patches and emitters (`dsmc.md` §11.2),
axisymmetry (§11.3), variable weights (§11.4), graded grid (§11.5), per-species cell fields.

## Setup

```
python3 scripts/pump_geometry.py examples/pump                  # full resolution: examples/pump/pump_axi.{stl,yaml}
python3 scripts/pump_geometry.py run/pump_c20 --coarse 20 --name pump_c20   # coarse check (cells x20, a few seconds)
vleo_solver -c examples/pump/pump_axi.yaml
python3 scripts/pump_analysis.py results/pump_axi/results.json   # eta, jet source and outlet fluxes
python3 scripts/pump_analysis.py --freejet                       # Ashkenas-Sherman reference of the free jet
```

`pump_geometry.py` prints the cell count, the largest ratio of neighbouring cell sizes and the reference weight; every
length and gas state is a parameter (`--set r_bore=2.5e-4 --set x_nozzle=7e-3 ...`, see `P` in the script).

| Item | Value | Source |
| --- | --- | --- |
| Background | H2, n = 2.414·10²⁰ m⁻³ (1 Pa), T = 300 K, u = 0; annular inlet at x = 0 (patch `inlet`) | sketch |
| Jet | H2_jet, n = 1.4·10²⁴ m⁻³ (5.8 kPa), T = 300 K, u = 1318.5 m/s (Ma ≈ 1), emitter `nozzle` r < r_bore | sketch |
| Walls | diffuse (Maxwell 100 %), 300 K | sketch |
| Outlet | `x_max: outflow` (vacuum, every particle is lost) | assumption |

**Assumptions to confirm** (the sketch is inconsistent): chamber radius 12 vs 14 mm, nozzle exit at 14 or 7 mm,
inlet position, Z_rot = 5 for H2 (rotational relaxation collision number), vacuum at the outlet (a real pump has a
finite back pressure, so the simulated η is an upper bound). The bore of the nozzle tube is not simulated: the exit
state is the boundary condition of the emitter.

## Resolution

λ at the nozzle exit is ≈ 1.9 µm (n = 1.4·10²⁴ m⁻³), in the background ≈ 11 mm. The grid is a graded tensor grid
(0.8 µm at the exit, growing to 0.5 mm; ≈ 4.4·10⁵ cells; `--set cone_cell=2.5e-4 --set neck_cell=1e-4` refines the cone and the neck (500 µm by default); `--set plume_fine=0` gives the first version with 2.7·10⁵ cells, whose cell was 4.7 λ at +0.3 mm behind the nozzle). With a tensor grid the fine cells also exist at the
upstream/lateral side of the exit plane at the same x or r; there the gas is rarefied and the aspect ratio of the
cells is large, which costs particles but not accuracy of the jet.
Weights: radial (W ∝ r, ppc = 20 in a nozzle cell at r = r_bore; the far background then holds ~10² particles per cell). Weight regions are possible; keep the weight ratio of neighbouring cells ≤ 3. With a coarse test (`--coarse`) W becomes so large that the inlet injects only a few particles per run: use it for checks of the setup, not of fluxes.

## Verification and comparison plan

1. **Free jet** (nozzle into an empty box, no walls): centre-line n(x), M(x) against `pump_analysis.py --freejet`
   (Ashkenas–Sherman); the vacuum background (p_b = 1 Pa) puts the Mach disc at x_M ≈ 0.67 D √(p₀/p_b) ≈ 35 mm, i.e.
   outside the 21 mm of the jet region.
2. **Full pump against SPARTA** (the student's setup): same geometry and species data (H2 VHS d = 2.92·10⁻¹⁰ m,
   ω = 0.67, T_ref = 273 K), fields (n, T_trans, u, p) along the axis and across the neck, and η. SPARTA needs weights
   (`fnum`/`weight cell radius` for axisymmetry) and its collision grid must resolve λ in the jet. Building SPARTA is not
   done by default.
3. **Convergence:** cell size (×0.5, ×2), time step (×0.5), particles per cell (×2), warm-up until Ṅ_in = Ṅ_out + Ṅ_wall.
   Report η with its standard error for each step.

Cell-state output (`dsmc.dt_DSMCState_out`) contains, for mixtures, per species number density, translational
temperature and velocity (`temperature_trans_H2_K`, `velocity_H2_jet_mps`, ...); jet and background are distinct
species only as a tag (identical gas data), so the sum is the physical H2 field.

## Free-jet comparison with SPARTA (done, 2026-12-18)

Set-up `scripts/freejet_setup.py` (same case for both codes): sonic H2 jet (r₀ = 0.25 mm, n = 1.4·10²⁴ m⁻³, T = 300 K,
u = 1318.5 m/s) into vacuum, axisymmetric box 4 mm × 2 mm, uniform 2 µm cells (2·10⁶), Δt = 2·10⁻¹⁰ s, radial weights
(≈ 20 particles per cell at r₀/2), 20000 warm-up + 20000 sampled steps; SPARTA 27 Aug 2026 (`weight cell radius`,
`fix emit/face … region`, 6 ranks), vleo_solver cpu-release. Evaluation `scripts/freejet_compare.py`, figures
`scripts/freejet_plots.py` (`docs/freejet_figures/`), start-up video `scripts/freejet_video.py`.

Centre line (mean over r < 50 µm, x ± 10 µm):

| x/D | n vleo [m⁻³] | n SPARTA [m⁻³] | Δn [%] | u vleo / SPARTA [m/s] | T_tr vleo / SPARTA [K] | T isentropic (A–S) [K] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.68e23 | 2.68e23 | 0.0 | 2436 / 2440 | 145.4 / 145.6 | 185 |
| 2 | 7.07e22 | 7.05e22 | 0.3 | 2764 / 2773 | 82.1 / 81.4 | 105 |
| 3 | 2.97e22 | 3.07e22 | −3.2 | 2873 / 2893 | 56.9 / 57.4 | 75 |
| 4 | 1.67e22 | 1.64e22 | 1.7 | 2925 / 2933 | 45.4 / 44.8 | 59 |
| 6 | 6.99e21 | 7.31e21 | −4.4 | 2989 / 2992 | 31.5 / 31.9 | 42 |
| 8 | 3.84e21 | 3.60e21 | 6.8 | 3025 / 3030 | 25.6 / 24.7 | 34 |

Mean |Δn| = 2.8 %, u within 0.7 %, T_tr within 3.5 %; radial n at x = 2 mm agrees to 1–6 % for r ≥ 50 µm. The cells on the
axis itself hold few particles (noise 35 % and more). Both codes lie ~30 % (n) and ~20 % (T) below the isentropic
Ashkenas–Sherman correlation (sonic Maxwell emitter instead of a nozzle flow, frozen rotation): the correlation is an
order of magnitude check, not a reference at this level.

Pitfalls found: SPARTA's `compute grid temp` does not subtract the streaming velocity (use `compute thermal/grid`;
`freejet_compare.py` corrects T = T_kin − m(u²+v²)/3k); `global weight cell radius` multiplies `fnum` by r·Δx and must
follow `create_grid`; `balance_grid rcb cell` broke the weights on the 2·10⁶-cell grid (use `create_grid … block Np 1 1`).
Without HDF5 the cell states are written as CSV.

## Status

Verified: the free jet against SPARTA (above); each M7 feature has its unit tests (`test_dsmc_patches`, `_axi`, `_weights`, `_graded`). The full-resolution
pump run itself (planned on the server hagen), the SPARTA comparison of the full pump and the convergence study have
**not** been performed.
