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
(0.8 µm at the exit, growing to 0.5 mm; ≈ 2.7·10⁵ cells). With a tensor grid the fine cells also exist at the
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

## Status

Verified: each M7 feature has its unit tests (`test_dsmc_patches`, `_axi`, `_weights`, `_graded`). The full-resolution
pump run itself, the SPARTA comparison and the convergence study have **not** been performed (they need the server GPU
and a SPARTA installation).
