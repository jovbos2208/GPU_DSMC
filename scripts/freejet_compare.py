#!/usr/bin/env python3
"""Compares the free H2 jet of vleo_solver and SPARTA (scripts/freejet_setup.py) with Ashkenas-Sherman.

  freejet_compare.py RUNDIR [--vleo DIR] [--sparta DIR] [--png out.png]

RUNDIR holds freejet.yaml/in.freejet; vleo cell states are read from RUNDIR/results/freejet/dsmc_state/ (CSV or, with h5py,
VTKHDF is not read here: configure without HDF5 or convert), SPARTA's from RUNDIR/sparta_run/dump.grid.* (last dump = the
sampling window). Printed: centre line (n, u, T_tr) of both codes with the relative difference, the radial n profile at
x = 2 mm, and A-S n(x), Mach(x) (gamma = 1.4, stagnation n0 = 1.2^2.5 n_exit for the sonic exit, valid for x/D >~ 1).
"""
import argparse
import csv
import glob
import math
import pathlib
import sys

import numpy as np

K_B, M_H2, GAMMA = 1.380649e-23, 2.01588 * 1.66053907e-27, 1.4


def read_vleo(d):
    files = sorted(glob.glob(str(d / "*.csv")))
    if not files:
        sys.exit(f"no vleo cell-state CSV in {d}")
    with open(files[-1]) as f:
        f.readline()
        r = csv.DictReader(f)
        rows = list(r)
    col = lambda k: np.array([float(x[k]) for x in rows])
    return dict(file=files[-1], x=0.5 * (col("x_lo") + col("x_hi")), r=0.5 * (col("y_lo") + col("y_hi")),
                n=col("number_density_m3"), u=col("velocity_mps_x"), T=col("temperature_trans_K"))


def read_sparta(d):
    files = sorted(glob.glob(str(d / "dump.grid.*")), key=lambda s: int(s.rsplit(".", 1)[1]))
    if not files:
        sys.exit(f"no SPARTA dump in {d}")
    lines = open(files[-1]).read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("ITEM: CELLS"))
    data = np.array([[float(v) for v in l.split()] for l in lines[i + 1:] if l.strip()])
    # id xc yc nrho u v temp. SPARTA's compute grid "temp" does NOT subtract the streaming velocity (compute_grid doc):
    # thermal T = T_kin - m (u^2 + v^2) / (3 k_B)  (mean w = 0 in the axisymmetric plane).
    u, v, tk = data[:, 4], data[:, 5], data[:, 6]
    return dict(file=files[-1], x=data[:, 1], r=data[:, 2], n=data[:, 3], u=u, T=tk - M_H2 * (u ** 2 + v ** 2) / (3 * K_B))


def axis(d, rmax):
    m = d["r"] < rmax
    o = np.argsort(d["x"][m])
    return {k: d[k][m][o] for k in ("x", "r", "n", "u", "T")}


def ashkenas(x, D, n_exit, A=3.232, x0=0.075):
    n0 = n_exit * (1 + 0.5 * (GAMMA - 1)) ** (1 / (GAMMA - 1))
    s = x / D
    a = A * (s - x0) ** (GAMMA - 1)
    mach = a - 0.5 * (GAMMA + 1) / (GAMMA - 1) / a
    return n0 * (1 + 0.5 * (GAMMA - 1) * mach ** 2) ** (-1 / (GAMMA - 1)), mach


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rundir")
    ap.add_argument("--D", type=float, default=0.5e-3)
    ap.add_argument("--n_exit", type=float, default=1.4e24)
    ap.add_argument("--png")
    a = ap.parse_args()
    d = pathlib.Path(a.rundir)
    v = read_vleo(d / "results/freejet/dsmc_state")
    s = read_sparta(d / "sparta_run")
    print("vleo  :", v["file"], "\nSPARTA:", s["file"])
    dx = np.min(np.diff(np.unique(v["x"])))
    print("\ncentre line: mean over r < 50 um and x +- 10 um (the cells on the axis itself hold few particles)")
    print("  x/D   x[mm]  n_vleo     n_SPARTA   diff[%]  n_A-S      | u_vleo u_SPARTA | T_vleo T_SPARTA  T_isentropic(A-S)")
    diffs = []
    for xd in (1, 2, 3, 4, 6, 8):
        x = xd * a.D if xd < 8 else 3.95e-3
        pick = lambda dd: [dd[k][(abs(dd["x"] - x) < 10e-6) & (dd["r"] < 50e-6)].mean() for k in ("n", "u", "T")]
        (nv, uv, tv), (ns, us, ts) = pick(v), pick(s)
        nas, mas = ashkenas(x, a.D, a.n_exit)
        diffs.append(100 * (nv / ns - 1))
        print(f"{xd:5.1f} {x * 1e3:6.2f} {nv:10.3e} {ns:10.3e} {diffs[-1]:7.2f} {nas:10.3e} | {uv:6.0f} {us:7.0f} | {tv:6.1f} {ts:7.1f} {360 / (1 + 0.2 * mas ** 2):10.0f}")
    print(f"  mean |dn| = {np.mean(np.abs(diffs)):.2f} %")
    av, asp = axis(v, 1.01 * dx), axis(s, 1.01 * dx)
    print("\nradial n profile at x = 2 mm")
    print("  r[um]   n_vleo     n_SPARTA   diff[%]")
    for r in (0, 50, 100, 150, 200, 300, 500):
        def pick(dd):
            m = abs(dd["x"] - 2e-3) < 1.01 * dx
            k = np.argmin(abs(dd["r"][m] - r * 1e-6))
            return dd["n"][m][k]
        nv, ns = pick(v), pick(s)
        print(f"{r:7d} {nv:10.3e} {ns:10.3e} {100 * (nv / ns - 1):8.2f}")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        xs = av["x"] / a.D
        nas = [ashkenas(x * a.D, a.D, a.n_exit)[0] for x in xs]
        ax[0].semilogy(xs, av["n"], label="vleo")
        ax[0].semilogy(asp["x"] / a.D, asp["n"], "--", label="SPARTA")
        ax[0].semilogy(xs[xs > 1], np.array(nas)[xs > 1], ":", label="Ashkenas-Sherman")
        ax[0].set(xlabel="x/D", ylabel="n on axis [m$^{-3}$]")
        ax[0].legend()
        ax[1].plot(av["x"] / a.D, av["u"])
        ax[1].plot(asp["x"] / a.D, asp["u"], "--")
        ax[1].set(xlabel="x/D", ylabel="u on axis [m/s]")
        ax[2].plot(av["x"] / a.D, av["T"])
        ax[2].plot(asp["x"] / a.D, asp["T"], "--")
        ax[2].set(xlabel="x/D", ylabel="T$_{tr}$ on axis [K]")
        fig.tight_layout()
        fig.savefig(a.png, dpi=140)
        print("wrote", a.png)


if __name__ == "__main__":
    main()
