#!/usr/bin/env python3
"""Pump cell states (CSV): gas content, pressure by region, jet profile on the axis. Pure Python."""
import csv, glob, math, sys

def fnum(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None

def load(path):
    with open(path) as f:
        head = f.readline()
        t = float(head.split("TimeValue=")[1].split()[0])
        rd = csv.DictReader(f)
        rows = [r for r in rd]
    return t, rows

def main(d):
    files = sorted(glob.glob(d + "/dsmc_state_*.csv"))
    if not files:
        sys.exit("no dsmc_state_*.csv in " + d)
    regions = [("chamber x<14 mm", 0.0, 14e-3), ("cone 14-25 mm", 14e-3, 25e-3), ("neck x>25 mm", 25e-3, 1.0)]
    print("%8s %12s %12s | %s" % ("t [us]", "N_H2 [1e15]", "N_jet [1e15]", "  ".join("p[Pa] / n[1e21] " + r[0] for r in regions)))
    last = None
    for p in files:
        t, rows = load(p)
        last = (t, rows)
        NH = NJ = 0.0
        gas = coarse1 = coarse05 = 0
        acc = {r[0]: [0.0, 0.0, 0.0] for r in regions}  # volume, p*V, n*V
        for r in rows:
            x0, x1, y0, y1 = (fnum(r[k]) for k in ("x_lo", "x_hi", "y_lo", "y_hi"))
            V = math.pi * (y1 * y1 - y0 * y0) * (x1 - x0)
            nh = fnum(r["number_density_H2_m3"]) or 0.0
            nj = fnum(r["number_density_H2_jet_m3"]) or 0.0
            NH += nh * V
            NJ += nj * V
            cl = fnum(r["cell_size_over_lambda"])
            if cl is not None and (fnum(r["particles_per_cell"]) or 0.0) > 0.0:
                gas += 1
                coarse1 += cl > 1.0
                coarse05 += cl > 0.5
            pr, n = fnum(r["pressure_Pa"]), fnum(r["number_density_m3"])
            if pr is None or n is None:
                continue
            xc = 0.5 * (x0 + x1)
            for name, a, b in regions:
                if a <= xc < b:
                    acc[name][0] += V
                    acc[name][1] += pr * V
                    acc[name][2] += n * V
        cols = "  ".join("%7.1f / %7.2f" % (acc[n][1] / acc[n][0], acc[n][2] / acc[n][0] / 1e21) if acc[n][0] > 0 else "      -" for n, _, _ in regions)
        print("%8.2f %12.3f %12.3f | %s | dx/lambda>1: %.1f %%, >0.5: %.1f %%" % (
            t * 1e6, NH / 1e15, NJ / 1e15, cols, 100.0 * coarse1 / max(gas, 1), 100.0 * coarse05 / max(gas, 1)))
    t, rows = last
    ax = sorted((r for r in rows if fnum(r["y_lo"]) == 0.0), key=lambda r: fnum(r["x_lo"]))
    # band r < 50 um around the axis, volume weighted n, density weighted T, u (less noisy than the single axis cell)
    print("\nBand r < 50 um at t = %.2f us: x, n_total, n_jet, T_jet, u_jet_x" % (t * 1e6))
    cells = [r for r in rows if fnum(r["y_hi"]) is not None and fnum(r["y_hi"]) <= 50e-6]
    for xw in [14.1e-3, 14.3e-3, 14.5e-3, 15e-3, 16e-3, 18e-3, 20e-3, 25e-3]:
        xc = lambda r: 0.5 * (fnum(r["x_lo"]) + fnum(r["x_hi"]))
        x_best = xc(min(cells, key=lambda r: abs(xc(r) - xw)))   # the x column nearest to xw
        sel = [r for r in cells if xc(r) == x_best]
        V = nt = nj = Tw = uw = wj = 0.0
        for r in sel:
            v = math.pi * (fnum(r["y_hi"]) ** 2 - fnum(r["y_lo"]) ** 2) * (fnum(r["x_hi"]) - fnum(r["x_lo"]))
            a, b = fnum(r["number_density_m3"]), fnum(r["number_density_H2_jet_m3"])
            if a is None:
                continue
            V += v
            nt += a * v
            if b:
                nj += b * v
                T, u = fnum(r["temperature_trans_H2_jet_K"]), fnum(r["velocity_H2_jet_mps_x"])
                if T is not None and u is not None:
                    Tw += T * b * v
                    uw += u * b * v
                    wj += b * v
        if V > 0:
            print("%6.2f mm  n=%.2e  n_jet=%.2e  T=%s K  u=%s m/s" % (x_best * 1e3, nt / V, nj / V,
                  "%.0f" % (Tw / wj) if wj > 0 else "-", "%.0f" % (uw / wj) if wj > 0 else "-"))
    print("\nAxis (r = 0) at t = %.2f us: x, n_total, n_jet, T_trans_jet, u_jet_x, Mach, cell/lambda" % (t * 1e6))
    want = [14.1e-3, 14.3e-3, 14.5e-3, 15e-3, 16e-3, 18e-3, 20e-3, 25e-3, 30e-3, 34e-3]
    for xw in want:
        r = min(ax, key=lambda q: abs(0.5 * (fnum(q["x_lo"]) + fnum(q["x_hi"])) - xw))
        g = lambda k: fnum(r[k])
        fmt = lambda v, f: (f % v) if v is not None else "-"
        print("%6.2f mm  n=%s  n_jet=%s  T=%s K  u=%s m/s  Ma=%s  dx/lam=%s" % (
            0.5 * (g("x_lo") + g("x_hi")) * 1e3, fmt(g("number_density_m3"), "%.2e"), fmt(g("number_density_H2_jet_m3"), "%.2e"),
            fmt(g("temperature_trans_H2_jet_K"), "%.0f"), fmt(g("velocity_H2_jet_mps_x"), "%.0f"), fmt(g("mach"), "%.2f"),
            fmt(g("cell_size_over_lambda"), "%.2f")))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_field/dsmc_state")
