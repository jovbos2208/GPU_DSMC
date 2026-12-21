#!/usr/bin/env python3
"""Hydrogen jet pump (M7): axisymmetric geometry, STL and DSMC configuration generator.

Axis = x, radius = y (half plane z = 0, the solver's `dsmc.dimension: axisymmetric`). All lengths in metres.

  x = 0            back plane: annular background inlet r in [r_tube, R_chamber] (inflow, n_bg, T_bg),
                   the nozzle tube (solid, r < r_tube) sits on the axis
  x = x_nozzle     tube end; emitter `nozzle` (the jet: n_jet, u_jet, T) in front of it, r < r_bore
  x = x_cone       end of the cylindrical chamber (radius R_chamber), start of the cone
  x = x_cone + L_cone   neck, radius R_neck, straight for L_neck
  x = L            outlet (vacuum: outflow) over r < R_neck

The solid is (a) the tube and (b) the wall between the contour and r = r_max. The bore of the tube is not simulated:
the jet state at the exit plane is the boundary condition (emitter). The STL is a z-extruded 2-D profile (half
thickness `half_z`) with closed shells. Both solids reach beyond the box at x = 0 (a specular face, `clip_geometry: true`);
at the outlet face (outflow) the wall ends exactly at x = L, the solver does not allow geometry across it.

Dimensions of the original sketch are inconsistent (0.012 vs 0.014 m, nozzle exit at 7 or 14 mm): every length is a
parameter, defaults are one reading of the sketch.

Usage: pump_geometry.py OUTDIR [--coarse F] [--name NAME] [--set key=value ...]
  --coarse F   multiplies all cell sizes (and sets cheaper particle numbers): quick checks on a laptop
"""
import argparse
import math
import pathlib
import sys

P = dict(
    r_tube=0.75e-3, r_bore=0.25e-3, x_nozzle=14.0e-3, R_chamber=12.0e-3, x_cone=14.0e-3, L_cone=11.0e-3,
    R_neck=2.0e-3, L_neck=10.0e-3, wall_margin=1.0e-3, overshoot=1.0e-3, emitter_offset=2.0e-7,
    T=300.0, T_wall=300.0, n_bg=2.414e20, n_jet=1.4e24, u_jet=1318.5,
    dx_nozzle=0.8e-6, plume_fine=1, cone_cell=500e-6, neck_cell=500e-6, ppc=20, warmup_steps=20000, sample_steps=20000,
)


# ---------------------------------------------------------------- STL --------------------------------------------
def area2(poly):
    return sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
               for i in range(len(poly)))


def ear_clip(poly):
    """Triangulates a simple counter-clockwise polygon (list of (x, y)); returns index triples."""
    idx = list(range(len(poly)))
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-18 and cross(b, c, p) >= -1e-18 and cross(c, a, p) >= -1e-18

    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 10000:
            raise RuntimeError("ear clipping failed (polygon not simple?)")
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 0:
                continue
            if any(inside(poly[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            raise RuntimeError("ear clipping: no ear found")
    tris.append(tuple(idx))
    return tris


def extrude(poly, h):
    """Closed shell of the CCW polygon extruded to z in [-h, h]; outward normals."""
    assert area2(poly) > 0
    t = []
    for i0, i1, i2 in ear_clip(poly):
        a, b, c = poly[i0], poly[i1], poly[i2]
        t.append(((a[0], a[1], h), (b[0], b[1], h), (c[0], c[1], h)))    # top  (+z)
        t.append(((a[0], a[1], -h), (c[0], c[1], -h), (b[0], b[1], -h)))  # bottom (-z)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        t.append(((a[0], a[1], -h), (b[0], b[1], -h), (b[0], b[1], h)))
        t.append(((a[0], a[1], -h), (b[0], b[1], h), (a[0], a[1], h)))
    return t


def normal(t):
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
    u, v = (bx - ax, by - ay, bz - az), (cx - ax, cy - ay, cz - az)
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    m = math.sqrt(sum(c * c for c in n)) or 1.0
    return tuple(c / m for c in n)


def write_stl(path, solids):
    with open(path, "w") as f:
        for name, tris in solids:
            f.write(f"solid {name}\n")
            for t in tris:
                n = normal(t)
                f.write(f" facet normal {n[0]:.9g} {n[1]:.9g} {n[2]:.9g}\n  outer loop\n")
                for v in t:
                    f.write(f"   vertex {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}\n")
                f.write("  endloop\n endfacet\n")
            f.write(f"endsolid {name}\n")


def check_closed(tris):
    """Every edge occurs twice, once in each direction; signed volume positive."""
    edges = {}
    vol = 0.0
    for t in tris:
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            edges[(a, b)] = edges.get((a, b), 0) + 1
        a, b, c = t
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    bad = [e for e, k in edges.items() if k != 1 or edges.get((e[1], e[0]), 0) != 1]
    return not bad, vol


def profiles(p):
    d, ym = p["overshoot"], p["R_chamber"] + p["wall_margin"]
    L = p["x_cone"] + p["L_cone"] + p["L_neck"]
    tube = [(-d, -d), (p["x_nozzle"], -d), (p["x_nozzle"], p["r_tube"]), (-d, p["r_tube"])]
    xc, xn = p["x_cone"], p["x_cone"] + p["L_cone"]
    wall = [(-d, p["R_chamber"]), (xc, p["R_chamber"]), (xn, p["R_neck"]), (L, p["R_neck"]), (L, ym), (-d, ym)]
    return tube, wall, L, ym


# --------------------------------------------------------- cell size profile ---------------------------------------
def march(profile, lo, hi):
    """Replica of the solver's node generator (for the cell count only)."""
    def h(x):
        if x <= profile[0][0]:
            return profile[0][1]
        for (x0, h0), (x1, h1) in zip(profile, profile[1:]):
            if x <= x1:
                return h0 * (h1 / h0) ** ((x - x0) / (x1 - x0))
        return profile[-1][1]
    x, n, hs = lo, 0, []
    while x < hi:
        s = h(x)
        s = h(x + 0.5 * s)
        x += s
        n += 1
        hs.append(s)
    return n, hs


def size_profiles(p, c):
    xn, L, R = p["x_nozzle"], p["x_cone"] + p["L_cone"] + p["L_neck"], p["R_chamber"]

    def sz(x):  # coarsened size, never larger than 1.5 mm
        return min(x * c, 1.5e-3)

    h0 = p["dx_nozzle"] * c
    up = [(0.0, sz(1.5e-3)), (xn - 6.0e-3, sz(1.5e-3)), (xn - 2.0e-3, sz(0.2e-3)), (xn - 0.5e-3, sz(20e-6)), (xn, h0)]
    if p.get("plume_fine", 1):
        # cell <= lambda/2 on the axis of the plume (lambda = 2 um at the exit, 4 um at +0.3 mm, 35 um at +1 mm, 130 um at +2 mm)
        down = [(xn + 0.1e-3, sz(1.2e-6)), (xn + 0.3e-3, sz(2.5e-6)), (xn + 0.5e-3, sz(5e-6)), (xn + 1.0e-3, sz(15e-6)),
                (xn + 2.0e-3, sz(60e-6)), (xn + 4.0e-3, sz(300e-6)), (xn + 6.0e-3, sz(500e-6))]
    else:  # first version (M7.6): cell 25 um at +0.3 mm, 4.7 lambda there
        down = [(xn + 0.3e-3, sz(25e-6)), (xn + 1.5e-3, sz(200e-6)), (xn + 6.0e-3, sz(500e-6))]
    xe = p["x_cone"] + p["L_cone"]  # end of the cone = start of the neck
    far = [(xn + 6.0e-3, sz(p.get("cone_cell", 500e-6))), (xe - 1.0e-3, sz(p.get("cone_cell", 500e-6))),
           (xe + 1.0e-3, sz(p.get("neck_cell", 500e-6))), (L, sz(p.get("neck_cell", 500e-6)))]
    px = up + down[:-1] + far  # down[-1] (xn + 6 mm) is the first point of far
    py = [(0.0, h0), (p["r_bore"], h0), (1.0e-3, sz(25e-6)), (5.0e-3, sz(200e-6)), (R + p["wall_margin"], sz(500e-6))]
    return px, py


# ------------------------------------------------------------- config ---------------------------------------------
def fmt(profile):
    return "[" + ", ".join(f"[{x:.6g}, {h:.6g}]" for x, h in profile) + "]"


def config(p, name, stl, c):
    tube, wall, L, ym = profiles(p)
    px, py = size_profiles(p, c)
    hz = 0.1 * ym
    ref_r = p["r_bore"]
    xe = p["x_nozzle"] + p["emitter_offset"]
    return f"""# Hydrogen jet pump (M7), generated by scripts/pump_geometry.py{' (coarse x%g)' % c if c != 1 else ''}.
# Axisymmetric: x = axis, y = radius. Schema: docs/configuration.md, method: docs/dsmc.md sections 11.2-11.5.
simulation:
  name: {name}
  mode: dsmc
  random_seed: 20260

geometry:
  file: {stl}
  units: m

reference: {{area_m2: 1.0, length_m: 1.0, moment_center_m: [0, 0, 0], lift_axis_body: [0, 0, 1]}}

domain:
  box_min_m: [0.0, 0.0, {-hz:.6g}]
  box_max_m: [{L:.6g}, {ym:.6g}, {hz:.6g}]
  clip_geometry: true

gas:                         # background gas (fill and inlet); the jet species H2_jet enters only via the emitter
  number_density_m3: {p['n_bg']:.6g}
  translational_temperature_K: {p['T']}
  bulk_velocity_body_mps: [-1.0e-3, 0.0, 0.0]   # must be non-zero (drag direction); 1 mm/s = at rest
  species: {{H2: 1.0, H2_jet: 0.0}}

surface:
  model: maxwell
  temperature_K: {p['T_wall']}
  maxwell: {{diffuse_fraction: 1.0}}

dsmc:
  boundary: specular
  dimension: axisymmetric
  faces:
    x_max: outflow           # vacuum outlet: loses every particle (upper bound for the pumping speed)
  patches:
    inlet:                   # annular background inlet around the nozzle tube
      face: x_min
      type: inflow
      range: {{y: [{p['r_tube']:.6g}, {p['R_chamber']:.6g}]}}
      temperature_K: {p['T']}
      number_density_m3: {p['n_bg']:.6g}
      velocity_mps: [0, 0, 0]
      species: {{H2: 1.0}}
  emitters:
    nozzle:                  # exit plane of the supersonic nozzle (Ma ~ 1, p = 5.8 kPa)
      axis: x
      direction: '+'
      position_m: {xe:.9g}
      range: {{y: [0.0, {p['r_bore']:.6g}]}}
      temperature_K: {p['T']}
      number_density_m3: {p['n_jet']:.6g}
      velocity_mps: [{p['u_jet']}, 0, 0]
      species: {{H2_jet: 1.0}}
  cell_size_mode: fixed
  cell_size_m: {p['dx_nozzle'] * c:.6g}
  cell_size_profile:         # graded tensor grid, [position_m, cell size_m]
    x: {fmt(px)}
    y: {fmt(py)}
  timestep_mode: automatic
  particles_per_cell_target: {p['ppc']}   # at the reference weight / radius
  max_particles: {p.get('max_particles', 30000000)}   # the start fill alone needs ~2.4e6; 16 GB hold ~4e7
  weights:
    radial: true
    reference_radius_m: {ref_r:.6g}
    # reference_weight: set from the estimate printed by pump_geometry.py (needed for the graded grid)
    reference_weight: @W_REF@
    # optional regions: name -> x/y range and factor f raise W further (keep neighbouring weights within ~3x)
  warmup_steps: {int(p['warmup_steps'])}
  sample_steps: {int(p['sample_steps'])}
  blocks: 20
  # dt_DSMCState_out: 1.0e-5

statistics: {{confidence_level: 0.95, report_uncertainty: true}}

output:
  directory: results/{name}
  format: json
  save_surface_fields: false
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--coarse", type=float, default=1.0)
    ap.add_argument("--name", default="pump_axi")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    p = dict(P)
    for kv in a.set:
        k, v = kv.split("=")
        if k not in p:
            sys.exit(f"unknown parameter {k}; known: {', '.join(p)}")
        p[k] = float(v)
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tube, wall, L, ym = profiles(p)
    hz = 0.1 * ym
    solids = [("nozzle_tube", extrude(tube, hz)), ("pump_wall", extrude(wall, hz))]
    for n, t in solids:
        ok, vol = check_closed(t)
        if not ok or vol <= 0:
            sys.exit(f"{n}: STL shell not closed or inverted (closed={ok}, volume={vol})")
    stl = out / f"{a.name}.stl"
    write_stl(stl, solids)

    px, py = size_profiles(p, a.coarse)
    nx, hx = march(px, 0.0, L)
    ny, hy = march(py, 0.0, ym)
    ratio = max(max(h2 / h1, h1 / h2) for hs in (hx, hy) for h1, h2 in zip(hs, hs[1:]))
    # reference weight: ppc particles in a nozzle cell at r = reference radius
    r = p["r_bore"]
    v_cell = 2 * math.pi * r * hy[0] * hx[min(range(nx), key=lambda i: abs(sum(hx[:i]) - p["x_nozzle"]))]
    w_ref = p["n_jet"] * v_cell / p["ppc"]
    cfg = config(p, a.name, stl.name, a.coarse).replace("@W_REF@", f"{w_ref:.4g}")
    (out / f"{a.name}.yaml").write_text(cfg)
    print(f"{stl}  ({sum(len(t) for _, t in solids)} triangles)")
    print(f"{out / (a.name + '.yaml')}")
    print(f"grid: {nx} x {ny} = {nx * ny:,} cells (max neighbour size ratio {ratio:.2f}), reference weight {w_ref:.3g}")
    print(f"box: L = {L * 1e3:.2f} mm, r_max = {ym * 1e3:.2f} mm; finest cell {min(hx) * 1e6:.2f} um (x), {min(hy) * 1e6:.2f} um (r)")


if __name__ == "__main__":
    main()
