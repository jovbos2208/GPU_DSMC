# Capability matrix (Gate M4)

Status of every supported combination and the test that validates it.
✔ = implemented and validated, ◐ = implemented, validation pending, – = not supported.

## Solvers and physics

| Feature | TPMC | DSMC | Validation |
| ------- | ---- | ---- | ---------- |
| Free-molecular flow | ✔ | ✔ (n → 0) | `test_tpmc` flat plate vs. theory; `test_dsmc` DSMC ≡ TPMC; dilution study (dsmc.md §8) |
| Monatomic gases O, N, He, Ar | ✔ | ✔ | `test_tpmc`, `test_dsmc`, `test_mixture` |
| Gas mixtures (≤ 8 species) | ✔ | ✔ | `test_mixture` (pair collision rates, injection shares, relaxation) |
| Molecules N2, O2: rotation | ✔ | ✔ | `test_internal` (equipartition, relaxation rate, wall accommodation, heat balance) |
| Molecules N2, O2: vibration (SHO, quantised) | ✔ | ✔ | `test_internal` (equilibrium levels, relaxation) |
| VHS collisions | – | ✔ | `test_vhs`, `test_dsmc` (collision rate, relaxation) |
| VSS collisions | – | ✔ | `test_internal` (deflection distribution); not part of the SPARTA cases (VHS used there) |
| Chemistry, ionisation, radiation | – | – | not in scope |

## Gas-surface interaction

| Model | Translation | Rotation | Vibration | Validation |
| ----- | ----------- | -------- | --------- | ---------- |
| Maxwell specular (f_d = 0) | ✔ | unchanged ✔ | unchanged ✔ | `test_gsi`, `test_tpmc`, `test_internal` |
| Maxwell diffuse / mixed | ✔ | full accommodation ✔ | full accommodation ✔ | `test_gsi` (KS), flat plate incl. internal energy |
| CLL (α_n, σ_t) | ✔ | α_rot ✔ | α_vib ✔ | `test_gsi` moments/limits, `test_internal`, equilibrium Q̇ = 0 |
| Wall velocity (tangential) | ✔ | – | – | `test_gsi` |
| Per-species model and coefficients (`surface.species.<name>`) | ✔ | as the chosen model | as the chosen model | `test_tpmc` [species_gsi] (plate vs. theory, with and without MD kernel; configuration and round trip) |
| MD kernel for atomic oxygen (TPMC only, `surface.md_kernel`) | ✔ tabulated fragments, adsorption, O → O2 | O2 fragments at T_w | O2 fragments at T_w | `test_tpmc` [md_kernel], `test_transport`; end-to-end against the table ([md_kernel.md](md_kernel.md)); heat rates not validated |

## Geometry and numerics

| Feature | Status | Validation |
| ------- | ------ | ---------- |
| Closed triangulated bodies, several components | ✔ | `test_mesh`, `test_ray`, `test_transport` |
| Open two-sided surfaces (`require_closed: false`) | ✔ | flat plate tests |
| Cut DSMC cells | ✔ | `test_grid` (exact / shell bound) |
| Automatic DSMC cell size | ✔ | pilot runs measure the local mean free path (dsmc.md §3.1, `test_dsmc`); calibrated on the §8 cell study, a cell study is still advised for final numbers |
| Fixed-seed reproducibility | ✔ | bitwise per build (`repro_*` tests); examples against stored references (`examples_fixed_seeds`) |

## Backends

| Backend | Status |
| ------- | ------ |
| CPU Serial / OpenMP | ✔ all tests |
| HIP gfx1103 (Radeon 740M, native), gfx1101 (2× Radeon PRO W7700) | ✔ all tests (M5 state, see building.md) |
| HIP gfx942/gfx90a (MI300/MI250) | ◐ presets available, not run |
| CUDA | ◐ preset available, not run (no hardware) |

## Comparison with SPARTA

✔ Cases S1–S4 (free-molecular Maxwell and CLL, transitional Ar and N2 with
rotation) pass the pre-defined limits; differences ≤ 0.12 % (FM) and
≤ 0.27 % (DSMC), see [sparta.md](sparta.md).
