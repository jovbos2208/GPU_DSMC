#!/usr/bin/env python3
"""Figures of the free-jet comparison (scripts/freejet_setup.py, freejet_compare.py).

  freejet_plots.py RUNDIR [--out DIR]
Writes DIR/freejet_axis.png (centre line n, u, T_tr of vleo and SPARTA, averaged over r < 50 um and 40 um x-bins, with
Ashkenas-Sherman) and DIR/freejet_field.png (vleo cell state: n, T_tr, Mach number, u_x in the (x, r) half plane,
mirrored at the axis).
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import freejet_compare as fc  # noqa: E402


def load_state(path):
    with open(path) as f:
        f.readline()
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=2)
    return {n: data[:, i] for i, n in enumerate(names)}


def binned(d, rband=50e-6, dxbin=40e-6, xmax=4e-3):
    m = d["r"] < rband
    edges = np.arange(0.0, xmax + dxbin, dxbin)
    idx = np.digitize(d["x"][m], edges) - 1
    out = {k: np.full(len(edges) - 1, np.nan) for k in ("x", "n", "u", "T")}
    for i in range(len(edges) - 1):
        s = idx == i
        if s.any():
            out["x"][i] = d["x"][m][s].mean()
            for k in ("n", "u", "T"):
                out[k][i] = d[k][m][s].mean()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rundir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--D", type=float, default=0.5e-3)
    ap.add_argument("--n_exit", type=float, default=1.4e24)
    a = ap.parse_args()
    d = pathlib.Path(a.rundir)
    out = pathlib.Path(a.out) if a.out else d
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    v, s = fc.read_vleo(d / "results/freejet/dsmc_state"), fc.read_sparta(d / "sparta_run")
    bv, bs = binned(v), binned(s)
    x = np.linspace(a.D, 4e-3, 200)
    nas = np.array([fc.ashkenas(xx, a.D, a.n_exit)[0] for xx in x])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (key, lab) in enumerate((("n", "n on axis [m$^{-3}$]"), ("u", "u$_x$ on axis [m/s]"), ("T", "T$_{tr}$ on axis [K]"))):
        ax[k].plot(bv["x"] / a.D, bv[key], "-", lw=2.2, label="vleo (GPU DSMC)")
        ax[k].plot(bs["x"] / a.D, bs[key], "--", lw=1.6, label="SPARTA")
        ax[k].set(xlabel="x/D  (D = 0.5 mm)", ylabel=lab)
        ax[k].grid(alpha=0.3)
    ax[0].set_yscale("log")
    ax[0].plot(x / a.D, nas, ":", color="gray", label="Ashkenas–Sherman (isentropic)")
    ax[0].legend(fontsize=8)
    ax[2].plot(x / a.D, [360 / (1 + 0.2 * fc.ashkenas(xx, a.D, a.n_exit)[1] ** 2) for xx in x], ":", color="gray")
    fig.suptitle("Free H$_2$ jet into vacuum, sonic exit (n = 1.4e24 m$^{-3}$, T = 300 K): mean over r < 50 µm", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "freejet_axis.png", dpi=150)
    print("wrote", out / "freejet_axis.png")

    st = load_state(sorted((d / "results/freejet/dsmc_state").glob("*.csv"))[-1])
    xs, ys = np.unique(st["x_lo"]), np.unique(st["y_lo"])
    ix, iy = np.searchsorted(xs, st["x_lo"]), np.searchsorted(ys, st["y_lo"])
    ext = [0, 1e3 * (xs[-1] + (xs[1] - xs[0])), -1e3 * (ys[-1] + (ys[1] - ys[0])), 1e3 * (ys[-1] + (ys[1] - ys[0]))]

    def grid(key):
        g = np.full((len(ys), len(xs)), np.nan)
        g[iy, ix] = st[key]
        return np.vstack([g[::-1], g])[::-1]  # r > 0 on top, mirrored

    panels = (("number_density_m3", "n [m$^{-3}$]", dict(norm=LogNorm(1e19, 1.5e24), cmap="viridis")),
              ("temperature_trans_K", "T$_{tr}$ [K]", dict(vmin=0, vmax=150, cmap="inferno")),
              ("mach", "Mach number", dict(vmin=0, vmax=9, cmap="coolwarm")),
              ("velocity_mps_x", "u$_x$ [m/s]", dict(vmin=0, vmax=3500, cmap="plasma")))
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
    for axx, (key, lab, kw) in zip(axs.flat, panels):
        im = axx.imshow(grid(key), extent=ext, aspect="equal", origin="upper", **kw)
        axx.set(xlabel="x [mm]", ylabel="r [mm]", title=lab)
        fig.colorbar(im, ax=axx, shrink=0.8)
    fig.suptitle("vleo_solver, free H$_2$ jet: time-averaged cell state (4–8 µs, 2 µm cells, 2·10$^6$ cells; lower half mirrored)", fontsize=10)
    fig.savefig(out / "freejet_field.png", dpi=150)
    print("wrote", out / "freejet_field.png")


if __name__ == "__main__":
    main()
