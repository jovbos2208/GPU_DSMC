#!/usr/bin/env python3
"""Write a tabulated MD scattering kernel in the solver format "vleo_md_kernel 1".

Input: an .npz with the arrays of a weighted empirical kernel (per theta bin a set
of MD impacts with weights, each with 0..k fragments in the local impact frame):

    theta_center  (B,)   bin centres [deg], increasing
    imp_bin       (I,)   bin of every impact (impacts grouped by bin, bins ascending)
    imp_weight    (I,)   weight within the bin (sums to 1 per bin)
    frag_start    (I+1,) fragment range of every impact
    frag_n_atoms  (F,)   O atoms per fragment (1, 2 or 3)
    frag_v_local  (F,3)  (v_t, v_b, v_n) [m/s]: t = tangential direction of incidence,
                         b = n x t, n = surface normal into the gas
    speed         ()     incident speed of the MD data [m/s]

Fragments with 3 atoms (O3, rare) are written as one O2 and one O with the same
velocity: mass, momentum and translational energy are conserved.
Fragments with v_n <= 0 (counted above the MD detection plane while drifting
back, very rare and slow) get v_n -> max(|v_n|, 1 m/s) so they can be re-emitted;
their number is reported.

Usage:  python3 scripts/md_kernel_export.py kernel.npz kernel.txt [--note "text"]
Format: docs/md_kernel.md
"""
import argparse
import sys

import numpy as np


def export(npz_path, out_path, note=""):
    z = np.load(npz_path)
    centers = np.asarray(z["theta_center"], float)
    imp_bin = np.asarray(z["imp_bin"], int)
    weight = np.asarray(z["imp_weight"], float)
    start = np.asarray(z["frag_start"], int)
    atoms = np.asarray(z["frag_n_atoms"], int)
    v = np.asarray(z["frag_v_local"], float)
    speed = float(z["speed"])

    if np.any(np.diff(centers) <= 0):
        sys.exit("theta_center must increase")
    if np.any(np.diff(imp_bin) < 0):
        sys.exit("impacts must be grouped by bin in ascending order")
    if set(np.unique(atoms)) - {1, 2, 3}:
        sys.exit("fragments must have 1, 2 or 3 atoms")

    lines = ["vleo_md_kernel 1"]
    if note:
        lines += [f"# {line}" for line in note.splitlines()]
    lines += ["incident_species O", f"speed_mps {speed:.17g}", f"bins {centers.size}"]
    for b, c in enumerate(centers):
        lines.append(f"{c:.17g} {np.sum(imp_bin == b)}")

    frag_rows, imp_rows, n_o3 = [], [], 0
    n_flip = int(np.sum(v[:, 2] <= 0))
    v = v.copy()
    v[:, 2] = np.where(v[:, 2] <= 0, np.maximum(np.abs(v[:, 2]), 1.0), v[:, 2])
    for b in range(centers.size):
        idx = np.flatnonzero(imp_bin == b)
        w = weight[idx] / weight[idx].sum()
        for i, wi in zip(idx, w):
            k = 0
            for f in range(start[i], start[i + 1]):
                vt, vb, vn = v[f]
                parts = [2, 1] if atoms[f] == 3 else [atoms[f]]
                n_o3 += atoms[f] == 3
                for a in parts:
                    frag_rows.append(f"{a} {vt:.17g} {vb:.17g} {vn:.17g}")
                    k += 1
            imp_rows.append(f"{wi:.17g} {k}")
    lines.append(f"impacts {len(imp_rows)}")
    lines += imp_rows
    lines.append(f"fragments {len(frag_rows)}")
    lines += frag_rows
    lines.append("end")
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{out_path}: {centers.size} bins, {len(imp_rows)} impacts, {len(frag_rows)} fragments"
          f" ({n_o3} O3 split into O2 + O, {n_flip} with v_n <= 0 reflected)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--note", default="", help="comment lines written into the header")
    a = ap.parse_args()
    export(a.npz, a.out, a.note)
