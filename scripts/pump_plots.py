#!/usr/bin/env python3
"""Plots and video of the hydrogen jet pump from a series of vleo cell states (CSV, dsmc.dt_DSMCState_out).

  pump_plots.py STATE_DIR OUTDIR [--video OUT.mp4] [--fps 4] [--tag NAME]

Writes into OUTDIR (last state of the series):
  pump_overview.png   whole pump (x, r half plane mirrored at the axis): n, p, T_tr, u_x, Mach, jet fraction
  pump_plume.png      the same fields zoomed on the plume behind the nozzle (x = 13.5 ... 26 mm, r < 4 mm)
  pump_axis.png       jet species on the axis (band r < 50 um) at all times: n, T_tr, u_x
  pump_history.png    gas content (H2, H2_jet) and mean pressure per region against time
and with --video a movie over all states (n and p of the whole pump, n and Mach of the plume).
The states are averages over their own window; a state with t = 8 us is the mean over the last window.
Needs numpy and matplotlib (ffmpeg for mp4). Gas-free cells (solid, no particles) stay grey.
"""
import argparse
import pathlib

import numpy as np

COLS = ["x_lo", "x_hi", "y_lo", "y_hi", "number_density_m3", "velocity_mps_x", "temperature_trans_K", "pressure_Pa",
        "mach", "cell_size_over_lambda", "number_density_H2_m3", "number_density_H2_jet_m3",
        "temperature_trans_H2_jet_K", "velocity_H2_jet_mps_x", "particles_per_cell"]

FIELDS = {  # key: (label, kwargs of pcolormesh, transform)
    "n": ("n [m$^{-3}$]", dict(cmap="viridis", norm="log", vmin=1e19, vmax=2e24)),
    "p": ("p [Pa]", dict(cmap="magma", norm="log", vmin=0.3, vmax=500)),
    "T": ("T$_{tr}$ mixture [K]", dict(cmap="inferno", vmin=0, vmax=500)),
    "u": ("u$_x$ [m/s]", dict(cmap="plasma", vmin=-500, vmax=3500)),
    "Ma": ("Mach", dict(cmap="cividis", vmin=0, vmax=12)),
    "jet": ("n$_{jet}$ / n", dict(cmap="coolwarm", vmin=0, vmax=1)),
}


def load(path):
    with open(path) as f:
        head = f.readline()
        names = f.readline().strip().split(",")
    t = float(head.split("TimeValue=")[1].split()[0])
    use = [names.index(c) for c in COLS if c in names]
    data = np.loadtxt(path, delimiter=",", skiprows=2, usecols=use)
    if data.ndim == 1:
        data = data[None, :]
    got = [c for c in COLS if c in names]
    return t, {c: data[:, i] for i, c in enumerate(got)}


class Grid:
    """Tensor grid of the cell states: edges and the (iy, ix) index of every row."""

    def __init__(self, s):
        self.xs, self.ys = np.unique(s["x_lo"]), np.unique(s["y_lo"])
        self.xe = np.append(self.xs, s["x_hi"].max())
        self.ye = np.append(self.ys, s["y_hi"].max())
        self.ix = np.searchsorted(self.xs, s["x_lo"])
        self.iy = np.searchsorted(self.ys, s["y_lo"])
        self.vol = np.pi * (s["y_hi"] ** 2 - s["y_lo"] ** 2) * (s["x_hi"] - s["x_lo"])

    def field(self, s, key):
        g = np.full((len(self.ys), len(self.xs)), np.nan)
        g[self.iy, self.ix] = self.values(s, key)
        return g

    @staticmethod
    def values(s, key):
        n = s["number_density_m3"]
        gas = (s["particles_per_cell"] > 0) & (n > 0)
        if key == "n":
            v = n
        elif key == "p":
            v = s["pressure_Pa"]
        elif key == "T":
            v = s["temperature_trans_K"]
        elif key == "u":
            v = s["velocity_mps_x"]
        elif key == "Ma":
            v = s["mach"]
        elif key == "jet":
            v = s["number_density_H2_jet_m3"] / np.where(n > 0, n, np.nan)
        else:
            raise KeyError(key)
        return np.where(gas & np.isfinite(v), v, np.nan)


def style(kw):
    kw = dict(kw)
    if kw.pop("norm", None) == "log":
        from matplotlib.colors import LogNorm
        kw = dict(cmap=kw["cmap"], norm=LogNorm(kw["vmin"], kw["vmax"]))
    return kw


def draw(ax, grid, s, key, xlim, ylim, colorbar_fig=None):
    """The field, mirrored at the axis; returns the two meshes."""
    label, kw = FIELDS[key]
    g = np.ma.masked_invalid(grid.field(s, key))
    X, Y = grid.xe * 1e3, grid.ye * 1e3
    k = style(kw)
    m1 = ax.pcolormesh(X, Y, g, shading="flat", rasterized=True, **k)
    m2 = ax.pcolormesh(X, -Y, g, shading="flat", rasterized=True, **k)
    ax.set_facecolor("0.82")
    ax.set(xlim=xlim, ylim=ylim, xlabel="x [mm]", ylabel="r [mm]", title=label, aspect="equal")
    if colorbar_fig is not None:
        colorbar_fig.colorbar(m1, ax=ax, shrink=0.8)
    return m1, m2


def figure_fields(plt, grid, s, t, keys, xlim, ylim, out, title):
    ncol = 2
    nrow = (len(keys) + 1) // 2
    w = 6.2 * ncol
    h = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) * (w / ncol) * 0.72 * nrow + 1.0 * nrow
    fig, axs = plt.subplots(nrow, ncol, figsize=(w, max(h, 3.0)), constrained_layout=True, squeeze=False)
    for ax in axs.ravel():
        ax.set_visible(False)
    for ax, key in zip(axs.ravel(), keys):
        ax.set_visible(True)
        draw(ax, grid, s, key, xlim, ylim, colorbar_fig=fig)
    fig.suptitle(f"{title}, t = {t * 1e6:.2f} µs")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def axis_band(grid, s):
    """Volume weighted n and jet-density weighted T, u of the band r < 50 um for every x column."""
    nb = len(grid.xs)
    band = s["y_hi"] <= 50e-6
    ix, V = grid.ix[band], grid.vol[band]
    n = np.nan_to_num(s["number_density_m3"][band])
    nj = np.nan_to_num(s["number_density_H2_jet_m3"][band])
    T = np.nan_to_num(s["temperature_trans_H2_jet_K"][band])
    u = np.nan_to_num(s["velocity_H2_jet_mps_x"][band])
    sv = np.bincount(ix, V, nb)
    sj = np.bincount(ix, nj * V, nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (0.5 * (grid.xs + grid.xe[1:]) * 1e3, np.bincount(ix, n * V, nb) / sv, sj / sv,
                np.bincount(ix, T * nj * V, nb) / sj, np.bincount(ix, u * nj * V, nb) / sj)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state_dir")
    ap.add_argument("outdir")
    ap.add_argument("--video", default=None, help="OUT.mp4 (or .gif)")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--tag", default="vleo_solver")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    files = sorted(pathlib.Path(a.state_dir).glob("dsmc_state_*.csv"))
    if not files:
        raise SystemExit("no dsmc_state_*.csv in " + a.state_dir)
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    print(len(files), "states")

    states = []
    for f in files:
        t, s = load(f)
        states.append((t, s))
        print("  read", f.name, "t = %.2f us" % (t * 1e6), flush=True)
    grid = Grid(states[0][1])
    xmax, ymax = grid.xe[-1] * 1e3, grid.ye[-1] * 1e3
    t_last, s_last = states[-1]

    whole = ((0, xmax), (-ymax, ymax))
    plume = ((13.5, 26.0), (-4.0, 4.0))
    figure_fields(plt, grid, s_last, t_last, ["n", "p", "T", "u", "Ma", "jet"], *whole, out / "pump_overview.png", a.tag)
    figure_fields(plt, grid, s_last, t_last, ["n", "T", "u", "Ma"], *plume, out / "pump_plume.png", a.tag + ", plume")

    # axis profiles over time
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    cm = plt.get_cmap("viridis")
    for k, (t, s) in enumerate(states):
        x, n, nj, T, u = axis_band(grid, s)
        c = cm(k / max(len(states) - 1, 1))
        lab = f"{t * 1e6:.1f} µs" if k in (0, len(states) - 1) else None
        axs[0].semilogy(x, nj, color=c, label=lab)
        axs[1].plot(x, T, color=c)
        axs[2].plot(x, u, color=c)
    axs[0].set(xlabel="x [mm]", ylabel="n$_{jet}$ [m$^{-3}$] (r < 50 µm)", xlim=(13.8, xmax), ylim=(1e19, 3e24))
    axs[1].set(xlabel="x [mm]", ylabel="T$_{tr}$ jet [K]", xlim=(13.8, xmax), ylim=(0, 500))
    axs[2].set(xlabel="x [mm]", ylabel="u$_x$ jet [m/s]", xlim=(13.8, xmax), ylim=(-500, 3600))
    axs[0].legend()
    fig.suptitle(f"{a.tag}: jet species on the axis, one line per state (dark = early)")
    fig.savefig(out / "pump_axis.png", dpi=140)
    plt.close(fig)

    # history of gas content and pressure per region
    ts = np.array([t for t, _ in states]) * 1e6
    regions = [("x < 14 mm (chamber)", 0.0, 14.0), ("14-25 mm (cone)", 14.0, 25.0), ("x > 25 mm (neck)", 25.0, 1e3)]
    xc = 0.5 * (states[0][1]["x_lo"] + states[0][1]["x_hi"]) * 1e3
    NH, NJ = [], []
    P = {r[0]: [] for r in regions}
    for t, s in states:
        NH.append(np.nansum(s["number_density_H2_m3"] * grid.vol))
        NJ.append(np.nansum(s["number_density_H2_jet_m3"] * grid.vol))
        p = s["pressure_Pa"]
        ok = np.isfinite(p) & (s["particles_per_cell"] > 0)
        for name, lo, hi in regions:
            m = ok & (xc >= lo) & (xc < hi)
            P[name].append(np.sum(p[m] * grid.vol[m]) / max(np.sum(grid.vol[m]), 1e-300))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axs[0].plot(ts, np.array(NH) / 1e15, "o-", label="H$_2$ (background)")
    axs[0].plot(ts, np.array(NJ) / 1e15, "s-", label="H$_2$ jet")
    axs[0].set(xlabel="t [µs]", ylabel="molecules in the domain [10$^{15}$]")
    axs[0].legend()
    for name, _, _ in regions:
        axs[1].plot(ts, P[name], "o-", label=name)
    axs[1].set(xlabel="t [µs]", ylabel="mean pressure [Pa]")
    axs[1].legend()
    fig.suptitle(f"{a.tag}: filling of the pump")
    fig.savefig(out / "pump_history.png", dpi=140)
    plt.close(fig)
    print("wrote 4 figures to", out)

    if a.video:
        fig = plt.figure(figsize=(14, 7.5), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        spec = [(gs[0, 0], "n", whole), (gs[0, 1], "p", whole), (gs[1, 0], "n", plume), (gs[1, 1], "Ma", plume)]
        meshes = []
        for pos, key, (xl, yl) in spec:
            ax = fig.add_subplot(pos)
            m1, m2 = draw(ax, grid, states[0][1], key, xl, yl, colorbar_fig=fig)
            meshes.append((m1, m2, key))
        title = fig.suptitle("")

        def update(i):
            t, s = states[i]
            for m1, m2, key in meshes:
                g = np.ma.masked_invalid(grid.field(s, key)).ravel()
                m1.set_array(g)
                m2.set_array(g)
            title.set_text(f"{a.tag}: hydrogen jet pump, t = {t * 1e6:.2f} µs")
            return []

        ani = animation.FuncAnimation(fig, update, frames=len(states), blit=False)
        writer = animation.FFMpegWriter(fps=a.fps, bitrate=4000) if a.video.endswith(".mp4") else animation.PillowWriter(fps=a.fps)
        ani.save(a.video, writer=writer, dpi=100)
        print("wrote", a.video, len(states), "frames")


if __name__ == "__main__":
    main()
