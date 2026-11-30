"""Star validation of the package at two cell sizes (8x8 and 16x16 cells per detector), with an
estimate of the measurement noise per cell from two random halves of the detected sources.
Run from the analysis directory after pkg_validate.py (uses its images and catalogues).
With --summary, only print the statistics of an earlier run."""
import sys, os, glob, json, warnings, numpy as np
warnings.simplefilter("ignore")
sys.path.insert(0, "spherex-fpwcs/src")
import spherex_fpwcs as fp
from spherex_fpwcs.solve import celestial_wcs
from astropy.io import fits
from astropy.table import Table
src = open("scripts/measure_resid.py").read().split("\nfor f in sorted(")[0]
ns = {}; exec(compile(src, "m", "exec"), ns); detect, cell_offset, R = ns["detect"], ns["cell_offset"], ns["R"]
rng = np.random.default_rng(1)

def measure(w, cat, xs, ys, ncell):
    e = np.linspace(0, 2040, ncell + 1)
    cx, cy = w.all_world2pix(cat["ra"], cat["dec"], 0, quiet=True)
    ok = (cx > -R) & (cx < 2040+R) & (cy > -R) & (cy < 2040+R); cx, cy = np.asarray(cx[ok])[:25000], np.asarray(cy[ok])[:25000]
    n = min(len(xs), int(1.5*len(cx))); x, y = xs[:n], ys[:n]; half = rng.random(n) < 0.5; res = []
    for iy in range(ncell):
        for ix in range(ncell):
            md = (x >= e[ix]) & (x < e[ix+1]) & (y >= e[iy]) & (y < e[iy+1])
            mc = (cx >= e[ix]-R) & (cx < e[ix+1]+R) & (cy >= e[iy]-R) & (cy < e[iy+1]+R)
            row = []
            for sel in (md, md & half, md & ~half):
                ddx = (x[sel][:, None]-cx[mc][None, :]).ravel(); ddy = (y[sel][:, None]-cy[mc][None, :]).ravel()
                k = (np.abs(ddx) < R) & (np.abs(ddy) < R); row += list(cell_offset(ddx[k], ddy[k])[:3])
            res.append(row)
    return np.array(res, float)       # dx, dy, nmatch for all / half A / half B

def summary(out, nmin=30):
    """Offsets over cells with at least nmin matched stars; noise from the two half samples."""
    for nc in (8, 16):
        for lab in ("fpwcs", "header"):
            a = np.concatenate([np.array(r[f"{lab}{nc}"]) for r in out]); ok = a[:, 2] >= nmin; m = np.hypot(a[:, 0], a[:, 1])[ok]
            okn = ok & (a[:, 5] >= nmin/2) & (a[:, 8] >= nmin/2); d = (a[okn, 3:5] - a[okn, 6:8]) / 2; nz = np.sqrt(np.mean((d**2).sum(1)))
            rms = np.sqrt(np.mean(m**2))
            print(f"{lab:6s} {nc:2d}x{nc:<2d} cells used {ok.sum()}/{len(a)}  matches/cell {np.median(a[ok, 2]):.0f}  median {np.median(m):.3f} "
                  f"p95 {np.percentile(m, 95):.3f} p99 {np.percentile(m, 99):.3f} max {m.max():.3f} rms {rms:.3f}  noise rms {nz:.3f}  "
                  f"noise-subtracted rms {np.sqrt(max(rms**2 - nz**2, 0)):.3f}")
if "--summary" in sys.argv:
    summary(json.load(open("out/pkg_validate_cells.json"))); sys.exit()

names = set()
for g in ("w13", "epochs", "epochs2", "multi"):
    for r in json.load(open(f"out/pkg_validate_{g}.json")):
        if np.isfinite(r["header"]["max"]): names.add(r["file"])
out = []
for name in sorted(names):
    f = (glob.glob(f"data/spot/{name}") + glob.glob(f"data/dr1/*/{name}"))[0]
    with fits.open(f) as h: hdr = h[1].header; img = h[1].data.astype(float)
    cat = Table.read(f"cat/pk_{name[:-5]}.fits"); cat.sort("k_m"); xs, ys, _ = detect(img)
    w0 = celestial_wcs(hdr); w1 = celestial_wcs(fp.solve(f).header); row = dict(file=name)
    for nc in (8, 16):
        for lab, w in (("header", w0), ("fpwcs", w1)):
            row[f"{lab}{nc}"] = measure(w, cat, xs, ys, nc).tolist()
    out.append(row)
    a = np.array(row["fpwcs16"]); m = np.hypot(a[:, 0], a[:, 1])
    print(f"{name[7:26]} 16x16: valid {np.isfinite(m).sum()}/256  median matches/cell {np.nanmedian(a[:, 2]):.0f}  rms {np.sqrt(np.nanmean(m**2)):.3f}  max {np.nanmax(m):.3f}", flush=True)
json.dump(out, open("out/pkg_validate_cells.json", "w"))
summary(out)
