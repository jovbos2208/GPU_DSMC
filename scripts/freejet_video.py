#!/usr/bin/env python3
"""Start-up of the free H2 jet as a video from a series of vleo cell states (CSV).

  freejet_video.py STATE_DIR OUT.mp4 [--fps 8]
Run set-up: scripts/freejet_setup.py with a short warm-up and dsmc.dt_DSMCState_out = some 100 steps (every state is
the average over its own window; the first window starts at t = 0). Needs ffmpeg for mp4 (else pass OUT.gif).
Panels: n (log), T_tr, u_x of the (x, r) half plane, mirrored at the axis.
"""
import argparse
import pathlib

import numpy as np


def load(path):
    with open(path) as f:
        head = f.readline()
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=2)
    t = float(head.split("TimeValue=")[1].split()[0])
    return t, {n: data[:, i] for i, n in enumerate(names)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state_dir")
    ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=8)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.colors import LogNorm

    files = sorted(pathlib.Path(a.state_dir).glob("*.csv"))
    t0, st = load(files[0])
    xs, ys = np.unique(st["x_lo"]), np.unique(st["y_lo"])
    hx, hy = xs[1] - xs[0], ys[1] - ys[0]
    ix, iy = np.searchsorted(xs, st["x_lo"]), np.searchsorted(ys, st["y_lo"])
    ext = [0, 1e3 * (xs[-1] + hx), -1e3 * (ys[-1] + hy), 1e3 * (ys[-1] + hy)]

    def grid(s, key):
        g = np.full((len(ys), len(xs)), np.nan)
        g[iy, ix] = s[key]
        return np.vstack([g[::-1], g])[::-1]

    panels = (("number_density_m3", "n [m$^{-3}$]", dict(norm=LogNorm(1e19, 1.5e24), cmap="viridis")),
              ("temperature_trans_K", "T$_{tr}$ [K]", dict(vmin=0, vmax=150, cmap="inferno")),
              ("velocity_mps_x", "u$_x$ [m/s]", dict(vmin=0, vmax=3500, cmap="plasma")))
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True)
    ims = []
    for ax, (key, lab, kw) in zip(axs, panels):
        im = ax.imshow(grid(st, key), extent=ext, aspect="equal", origin="upper", **kw)
        ax.set(xlabel="x [mm]", ylabel="r [mm]", title=lab)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ims.append((im, key))
    title = fig.suptitle("")

    def draw(i):
        t, s = load(files[i])
        for im, key in ims:
            im.set_data(grid(s, key))
        title.set_text(f"free H$_2$ jet into vacuum (vleo_solver), t = {t * 1e6:.2f} µs")
        return [im for im, _ in ims]

    ani = animation.FuncAnimation(fig, draw, frames=len(files), blit=False)
    writer = animation.FFMpegWriter(fps=a.fps, bitrate=3000) if a.out.endswith(".mp4") else animation.PillowWriter(fps=a.fps)
    ani.save(a.out, writer=writer, dpi=110)
    print("wrote", a.out, len(files), "frames")


if __name__ == "__main__":
    main()
