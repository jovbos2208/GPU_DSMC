#!/usr/bin/env python3
"""Free H2 jet into vacuum (M7.6 verification): identical set-ups for vleo_solver and SPARTA.

Axisymmetric box x in [0, X], r in [0, Rmax]; a sonic jet (n_exit, T, u = 1318.5 m/s, radius r0) is emitted at x = 0
into vacuum (all other faces outflow, the axis is the symmetry axis). The jet species is H2 in both codes.
Gas data (VHS: d = 2.92e-10 m, omega = 0.67, T_ref = 273 K; rotation Z_rot = 5, no vibration) as docs/species.md.

  freejet_setup.py OUTDIR [--cell 2e-6] [--X 4e-3] [--Rmax 2e-3] [--steps 20000] [--dt 2e-10] [--ppc 20]
Writes OUTDIR/{freejet.yaml, freejet.stl, in.freejet, h2.species, h2.vss}.
Run:  vleo_solver -c freejet.yaml          (cell states: results/freejet/dsmc_state/*.csv or .vtkhdf)
      mpirun -np NP spa_mpi -in in.freejet   (dump.grid.*)
Compare: freejet_compare.py OUTDIR
"""
import argparse
import math
import pathlib

K_B = 1.380649e-23


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--cell", type=float, default=2e-6)
    ap.add_argument("--X", type=float, default=4e-3)
    ap.add_argument("--Rmax", type=float, default=2e-3)
    ap.add_argument("--r0", type=float, default=0.25e-3)
    ap.add_argument("--n_exit", type=float, default=1.4e24)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--u", type=float, default=1318.5)
    ap.add_argument("--dt", type=float, default=2e-10)
    ap.add_argument("--steps", type=int, default=20000, help="warm-up steps = sampled steps")
    ap.add_argument("--ppc", type=float, default=20.0, help="particles per cell at r = r0/2 (radial weights)")
    ap.add_argument("--np", type=int, default=6, help="MPI ranks of the SPARTA run (x slabs; rcb balancing breaks the cell weights)")
    ap.add_argument("--fnum", type=float, default=None, help="SPARTA fnum (default: the same particle weight as vleo at r0/2)")
    a = ap.parse_args()
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    nx, ny = round(a.X / a.cell), round(a.Rmax / a.cell)
    r_ref = 0.5 * a.r0
    w_ref = a.n_exit * 2 * math.pi * r_ref * a.cell * a.cell / a.ppc  # real molecules per simulator particle at r_ref
    fnum = a.fnum or w_ref / (r_ref * a.cell)  # SPARTA 'weight cell radius': cell weight = r * dx, fnum multiplies it
    mass = 2.01588 * 1.66053907e-27

    # tiny dummy body (the solver needs a geometry) in the far corner
    c = (0.95 * a.X, 0.95 * a.Rmax, 0.0)
    h = 1e-7
    v = {(i, j, k): (c[0] + (2 * i - 1) * h, c[1] + (2 * j - 1) * h, c[2] + (2 * k - 1) * h)
         for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    quads = [[(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
             [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
             [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]]
    with open(out / "freejet.stl", "w") as f:
        f.write("solid body\n")
        for q in quads:
            p = [v[i] for i in q]
            for t in ((p[0], p[1], p[2]), (p[0], p[2], p[3])):
                f.write(" facet normal 0 0 0\n  outer loop\n")
                for x in t:
                    f.write("   vertex %.9g %.9g %.9g\n" % x)
                f.write("  endloop\n endfacet\n")
        f.write("endsolid body\n")

    hz = 1e-3
    (out / "freejet.yaml").write_text(f"""# Free H2 jet into vacuum (scripts/freejet_setup.py): comparison with SPARTA and Ashkenas-Sherman
simulation: {{name: freejet, mode: dsmc, random_seed: 7}}
geometry: {{file: freejet.stl, units: m}}
reference: {{area_m2: 1.0, length_m: 1.0, moment_center_m: [0, 0, 0], lift_axis_body: [0, 0, 1]}}
domain:
  box_min_m: [0.0, 0.0, {-hz}]
  box_max_m: [{a.X}, {a.Rmax}, {hz}]
gas:                          # residual background, negligible (1e10 m^-3)
  number_density_m3: 1.0e10
  translational_temperature_K: {a.T}
  bulk_velocity_body_mps: [-1.0e-3, 0.0, 0.0]
  species: {{H2: 1.0}}
surface: {{model: maxwell, temperature_K: 300.0, maxwell: {{diffuse_fraction: 1.0}}}}
dsmc:
  boundary: specular
  dimension: axisymmetric
  faces: {{x_min: outflow, x_max: outflow, y_max: outflow}}
  emitters:
    jet:
      axis: x
      direction: '+'
      position_m: {0.5 * a.cell:.6g}
      range: {{y: [0.0, {a.r0}]}}
      temperature_K: {a.T}
      number_density_m3: {a.n_exit:.6g}
      velocity_mps: [{a.u}, 0, 0]
      species: {{H2: 1.0}}
  cell_size_mode: fixed
  cell_size_m: {a.cell}
  timestep_mode: fixed
  timestep_s: {a.dt}
  particles_per_cell_target: {int(a.ppc)}
  weights: {{radial: true, reference_radius_m: {r_ref:.6g}, reference_weight: {w_ref:.6g}}}
  warmup_steps: {a.steps}
  sample_steps: {a.steps}
  blocks: 20
  dt_DSMCState_out: {a.steps * a.dt:.6g}
output: {{directory: results/freejet, format: json, save_surface_fields: false}}
""")

    (out / "h2.species").write_text(
        "# ID molwt(amu) mass(kg) rotdof rotrel(=1/Z_rot) vibdof vibrel vibtemp vibdegen(unused) ... (no vibration)\n"
        f"H2  2.01588  {mass:.5E}  2  0.2  0  0.0  0.0  1.0  0.0\n")
    (out / "h2.vss").write_text("# VHS as VSS with alpha = 1: diameter omega tref alpha\n"
                                "H2   2.92E-10  0.67  273.0  1.0\n")
    (out / "in.freejet").write_text(f"""# Free H2 jet into vacuum, axisymmetric (scripts/freejet_setup.py)
seed                12345
dimension           2
global              gridcut 0.0 comm/sort yes
boundary            o ao p
create_box          0 {a.X} 0 {a.Rmax} -0.5 0.5
create_grid         {nx} {ny} 1 block {a.np} 1 1
global              weight cell radius
global              nrho {a.n_exit:.6g} fnum {fnum:.6g}
species             h2.species H2
mixture             jet H2 vstream {a.u} 0 0 temp {a.T}
collide             vss jet h2.vss
region              nozzle block -1e-5 1e-5 0 {a.r0} -0.5 0.5
fix                 in emit/face jet xlo region nozzle twopass
timestep            {a.dt}
compute             g grid all all nrho u v temp
fix                 ave ave/grid all 10 {a.steps // 10} {a.steps} c_g[*]
dump                1 grid all {a.steps} dump.grid.* id xc yc f_ave[*]
stats               1000
stats_style         step cpu np nattempt ncoll
run                 {2 * a.steps}
""")
    print(f"{nx} x {ny} cells, W(r_ref) = {w_ref:.4g}, SPARTA fnum = {fnum:.4g}")


if __name__ == "__main__":
    main()
