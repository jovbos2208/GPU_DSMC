# MD scattering kernel (TPMC)

A tabulated gas-surface interaction for **atomic oxygen** built from molecular
dynamics (MD) impacts. It replaces Maxwell/CLL for incident O atoms; all other
species keep the Maxwell/CLL model of the `surface` section. TPMC only.

Implementation: `include/vleo/tpmc/MdKernel.hpp`, `src/tpmc/MdKernel.cpp`;
transport changes in `include/vleo/particles/Transport.hpp`.

## 1. Configuration

```yaml
surface:
  model: cll                 # used for every species except O
  temperature_K: 300
  cll: {alpha_n: 1.0, sigma_t: 1.0}
  md_kernel:
    file: ../kernels/al2o3_ao_8kms.txt   # relative to the file that names it
```

Other species can get their own Maxwell/CLL coefficients with
`surface.species.<name>` (docs/configuration.md), e.g. N2 while no N2 kernel
exists. Checks: `simulation.mode` must be `tpmc`, `gas.species` must contain `O`, and the
file must exist. O2 fragments use the O2 species data; if O2 is not part of the
gas it gets an extra species index used only by the transport (no inflow).

## 2. What happens at a wall hit of an O atom

1. Polar incidence angle θ of the relative velocity c_in = v_in − v_w. One of the
   two neighbouring bins is chosen by linear interpolation between the bin
   centres (clamped below the first and above the last centre).
2. One MD impact of the bin is drawn by its weight.
3. With probability ½ the binormal component is mirrored (b → −b).
4. Its fragments (0, 1, 2, ... fragments of O or O2) are placed in the local
   frame of the hit: t = tangential direction of c_in, b = n × t, n = normal
   into the gas; v = v_t t + v_b b + v_n n + v_w. O2 fragments get rotational
   and vibrational energy sampled at the wall temperature.
5. **Event balance with all fragments:**
   Δp = m_O v_in − Σ_f m_f v_f,
   ΔE = ½ m_O |c_in|² + e_int,in − Σ_f (½ m_f |c_f|² + e_int,f).
6. No fragment: the history ends with status **adsorbed**. Otherwise it
   continues with one fragment chosen uniformly; all later events of the
   history count k times (k = number of fragments). This keeps every expected
   value unbiased without branching histories. Species changes (O → O2) switch
   mass and internal modes of the followed particle.

Maxwell and CLL histories have weight 1 and no species change: their results
are bitwise unchanged.

## 3. File format `vleo_md_kernel 1`

Plain text, `#` starts a comment, blank lines are ignored.

```
vleo_md_kernel 1
incident_species O          # only O is supported
speed_mps 8000              # incident speed of the MD data (informational)
bins B
<theta_centre_deg> <impacts_in_bin>        # B rows, centres increasing in [0, 90)
impacts I                                  # I = sum of impacts_in_bin
<weight> <fragments>                       # I rows, grouped by bin; weights sum to 1 per bin
fragments F                                # F = sum of fragments
<atoms> <v_t> <v_b> <v_n>                  # F rows in impact order; atoms 1 (O) or 2 (O2), v_n > 0
end
```

Every inconsistency (counts, weight sums, atoms, v_n ≤ 0, non-finite values)
stops the run with the file name and line.

`scripts/md_kernel_export.py` writes this format from an `.npz` of a weighted
empirical kernel (arrays `theta_center`, `imp_bin`, `imp_weight`, `frag_start`,
`frag_n_atoms`, `frag_v_local`, `speed`). It splits the rare O3 fragments into
O2 + O with the same velocity and reflects fragments with v_n ≤ 0.

## 4. Results

`results.json` → `diagnostics.adsorbed` (histories that ended on the surface)
and `diagnostics.md_kernel` (file, speed, bins, impacts, fragments). The
particle balance includes the adsorbed histories.

## 5. Validation

| Test | What is checked |
| ---- | --------------- |
| `test_transport` "Particle-changing interactions" | weights 1, 2, 4, 8 multiply the event tallies; species change switches the mass; adsorption ends the history and is counted |
| `test_tpmc` "reading and checking the table" | parser, counts, bin moments, all error messages |
| `test_tpmc` "sampled outcomes reproduce the table" | 400 000 samples at fixed incidence: mean Δp (3 components), ΔE incl. O2 internal energy at T_w, P(adsorbed), P(continue as O2), mean weight — all within 5 SE |
| `test_tpmc` "linear interpolation between bins" | P(adsorbed) below, between and above two bin centres |
| `test_tpmc` "adsorbing surface" | O + He on a flat plate: O deposits its full incident momentum and energy flux, He follows Maxwell; forces and heat within 5 SE of theory |
| `test_tpmc` "configuration checks" | DSMC rejected, gas without O rejected, missing file rejected, path written to the resolved config |

End-to-end with the kernel for AO on α-Al2O3(0001) at steady-state coverage
(Segreto et al. 2026, data doi:10.18419/DARUS-5785; 8000 impacts, 9 bins):
a monoenergetic 8 km/s O beam on a flat plate at the three bin centres gives

| θ | Δp_n/(m V) solver | table | Δp_t/(m V) solver | table | adsorbed / hits |
| - | ----------------- | ----- | ----------------- | ----- | --------------- |
| 5.2° | 1.2003 ± 0.0004 | 1.1997 | 0.0915 ± 0.0001 | 0.0915 | 0.588 |
| 45.2° | 0.9551 ± 0.0004 | 0.9548 | 0.5913 ± 0.0003 | 0.5912 | 0.447 |
| 82.6° | 0.3738 ± 0.0004 | 0.3738 | 0.7095 ± 0.0006 | 0.7100 | 0.405 |

(4·10⁶ histories each, CPU build.)

## 6. Limitations

- The fragment velocities do not depend on the incident speed: the table holds
  MD data at one speed (8 km/s). Thermal spread and other flight speeds use the
  same outgoing distribution.
- Only the translational momentum and energy of the MD fragments are used.
  The chemical energy of O recombination and the rotational/vibrational energy
  of the MD fragments are not in the energy balance (O2 fragments leave with
  equilibrium internal energy at T_w). **Heat rates with an MD kernel are not
  validated**; forces are.
- Azimuthal dependence on the crystal surface is not represented (mirror
  symmetry assumed).
- Not available in DSMC (particles would have to be created at walls).
- GPU backends compile the same code but were not run for this feature yet.
