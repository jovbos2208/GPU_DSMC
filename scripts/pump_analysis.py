#!/usr/bin/env python3
"""Pump case (M7): pumping efficiency and free-jet reference from a vleo_solver results.json.

  pump_analysis.py results.json [--sparta sparta_results.json]   efficiency eta = out(outlet, H2) / in(inlet, H2)
  pump_analysis.py --freejet [--D 0.5e-3] [--n_exit 1.4e24]      Ashkenas-Sherman centre-line n(x), M(x) of the free jet

Efficiency: background molecules (species H2) leaving through the outlet (face x_max) per second divided by those that
entered through the inlet patch. The standard errors are block standard errors; eta is formed from the block means via
Gaussian error propagation (the two estimates are treated as independent: conservative).
The jet species H2_jet is reported separately (it leaves through the outlet too and is not part of eta).
"""
import argparse
import json
import math
import sys


def flux(fluxes, region, species, key):
    for f in fluxes:
        if f["region"] == region and f["species"] == species:
            return f[key]["value"], f[key]["std_error"]
    return 0.0, 0.0


def efficiency(results, inlet="inlet", outlet="x_max", species="H2"):
    fl = results["diagnostics"]["boundary_fluxes"]
    fin, sin = flux(fl, inlet, species, "in_molecules_per_s")
    fout, sout = flux(fl, outlet, species, "out_molecules_per_s")
    if fin <= 0:
        raise SystemExit(f"no {species} inflow through '{inlet}' in the results (regions: {sorted({f['region'] for f in fl})})")
    eta = fout / fin
    err = eta * math.hypot(sout / fout if fout else 0.0, sin / fin)
    jet_out = flux(fl, outlet, "H2_jet", "out_molecules_per_s")
    jet_src = flux(fl, "nozzle", "H2_jet", "in_molecules_per_s")
    return dict(eta=eta, eta_std_error=err, inlet_per_s=fin, outlet_bg_per_s=fout, jet_source_per_s=jet_src[0],
                jet_outlet_per_s=jet_out[0], bg_back_through_inlet_per_s=flux(fl, inlet, species, "out_molecules_per_s")[0])


def freejet(D, n_exit, gamma=1.4, A=3.232, x0=0.075, points=20):
    """Ashkenas & Sherman (1966) centre line of a sonic free jet into vacuum; stagnation density from the exit state
    (Ma = 1: n0 = n_exit (1 + (gamma-1)/2)^(1/(gamma-1)))."""
    n0 = n_exit * (1 + 0.5 * (gamma - 1)) ** (1 / (gamma - 1))
    rows = []
    for k in range(1, points + 1):
        s = 1.0 + 19.0 * (k - 1) / (points - 1)  # x/D from 1 to 20 (the formula is singular near the exit)
        a = A * (s - x0) ** (gamma - 1)
        mach = a - 0.5 * (gamma + 1) / (gamma - 1) / a
        n = n0 * (1 + 0.5 * (gamma - 1) * mach * mach) ** (-1 / (gamma - 1))
        rows.append((s * D, s, mach, n))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?")
    ap.add_argument("--sparta")
    ap.add_argument("--inlet", default="inlet")
    ap.add_argument("--outlet", default="x_max")
    ap.add_argument("--freejet", action="store_true")
    ap.add_argument("--D", type=float, default=0.5e-3)
    ap.add_argument("--n_exit", type=float, default=1.4e24)
    a = ap.parse_args()
    if a.freejet:
        print("   x [m]     x/D     Mach     n [1/m3]  (Ashkenas-Sherman, gamma = 1.4; valid for x/D up to the Mach disc)")
        for x, s, m, n in freejet(a.D, a.n_exit):
            print(f"{x:9.3e} {s:7.2f} {m:8.3f} {n:12.4e}")
        return
    if not a.results:
        ap.error("results.json missing")
    out = {"dsmc": efficiency(json.load(open(a.results)), a.inlet, a.outlet)}
    if a.sparta:  # {"eta": ..., "eta_std_error": ...} written by the SPARTA post-processing
        out["sparta"] = json.load(open(a.sparta))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
