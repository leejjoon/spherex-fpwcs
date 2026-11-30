"""Report sections 1.5, 2.2 and 2.3 recomputed with the package and its shipped template
(they were first obtained with the exploratory scripts and a one-week template).
Run from the analysis directory; needs out/week_headers.jsonl and out/pkg_week.json."""
import json, sys, collections, warnings, numpy as np
warnings.simplefilter("ignore")
sys.path.insert(0, "spherex-fpwcs/src")
import spherex_fpwcs as fp
S = __import__("importlib").import_module("spherex_fpwcs.solve")
from scipy.optimize import least_squares
T = fp.load_template()
out = {}

# ---- 1.5 header keywords against the package metric
pk = {r["key"]: r for r in json.load(open("out/pkg_week.json"))}
hk = {}
for l in open("out/week_headers.jsonl"):
    h = json.loads(l); hk[h["_key"]] = h
keys = list(pk); mx = np.array([pk[k]["max"] for k in keys]); det = np.array([pk[k]["det"] for k in keys])
g = lambda name: np.array([np.nan if hk[k].get(name) is None else hk[k][name] for k in keys], float)
con, dax, qs = g("CONTRAST"), g("DAXIS"), g("QS_NMATCH_VAR")
dmed = np.array([np.nanmedian(dax[det == d]) for d in range(1, 7)])[det - 1]
bad, clean = mx > 1, mx < 0.3
print(f"1.5  files={len(keys)} bad(>1px)={bad.sum()} clean(<0.3px)={clean.sum()}")
out["keywords"] = dict(nbad=int(bad.sum()), nclean=int(clean.sum()), cuts=[])
for lab, m in (("CONTRAST < 40", con < 40), ("CONTRAST < 50", con < 50), ("DAXIS > band median + 0.15", dax > dmed + 0.15),
               ("DAXIS > band median + 0.25", dax > dmed + 0.25), ("QS_NMATCH_VAR > 0.10", qs > 0.10)):
    print(f"   {lab:28s} bad caught {int((m & bad).sum()):3d} of {bad.sum()}   clean flagged {int((m & clean).sum()):5d} ({100*(m & clean).sum()/clean.sum():.1f}%)")
    out["keywords"]["cuts"].append(dict(cut=lab, bad=int((m & bad).sum()), clean=int((m & clean).sum())))

# ---- 2.2 one polynomial per focal plane, on the shipped template (12x12 grid including corners)
gg = np.linspace(0, 2039, 12); GX, GY = (a.ravel() for a in np.meshgrid(gg, gg)); NP = len(GX)
pix = np.c_[GX - 1019.5, GY - 1019.5]
def terms(u, v, order): return np.stack([u**p * v**q for p in range(order+1) for q in range(order+1-p)], 1)
def decomp(dets, order):
    tgt = np.concatenate([T.plane(d, GX, GY) / T.pixel_rad for d in dets]); tgt = tgt - tgt.mean(0)
    def place(p):
        o = []
        for k in range(len(dets)):
            x0, y0, th = p[3*k:3*k+3]; c, s = np.cos(th), np.sin(th)
            o.append(np.c_[c*pix[:, 0]-s*pix[:, 1]+x0, s*pix[:, 0]+c*pix[:, 1]+y0])
        return np.concatenate(o)
    def resid(p):
        A = terms(*(place(p).T/1000.), order); return (tgt - A @ np.linalg.lstsq(A, tgt, rcond=None)[0]).ravel()
    cen = np.array([T.plane(d, GX, GY).mean(0) / T.pixel_rad for d in dets]); cen -= cen.mean(0); best = None
    for th0 in (0, np.pi/2, np.pi, -np.pi/2):
        s = least_squares(resid, np.concatenate([[c[0], c[1], th0] for c in cen]), x_scale=np.tile([10, 10, 1e-3], len(dets)))
        if best is None or s.cost < best.cost: best = s
    r = np.hypot(*best.fun.reshape(-1, 2).T).reshape(len(dets), NP)
    nfree = (order+1)*(order+2) + 3*len(dets) - 3           # polynomial + placements - (global shift, rotation)
    return {d: (float(np.sqrt((r[k]**2).mean())), float(r[k].max())) for k, d in enumerate(dets)}, nfree
out["decomp"] = []
for dets, lab in (((1, 2, 3), "bands 1-3"), ((4, 5, 6), "bands 4-6"), ((1, 2, 3, 4, 5, 6), "all six")):
    for order in (3, 4, 5):
        r, nfree = decomp(dets, order)
        print(f"2.2  {lab:9s} order {order} ({nfree} free): " + "  ".join(f"D{d} {v[0]:.3f}/{v[1]:.3f}" for d, v in r.items()))
        out["decomp"].append(dict(dets=dets, order=order, nfree=nfree, res=r))

# ---- 2.3 rigidity: leave-one-out prediction of clean files under three per-exposure models
def affine(pg, ps, w, fit_scale=True):
    sw = w / w.sum(); mg, ms = (pg*sw[:, None]).sum(0), (ps*sw[:, None]).sum(0); q = np.sqrt(w)[:, None]
    m = np.linalg.lstsq((pg-mg)*q, (ps-ms)*q, rcond=None)[0].T
    return m, ms - m @ mg, float(np.sqrt(abs(np.linalg.det(m))))
exps = collections.defaultdict(dict)
for l in open("out/week_headers.jsonl"):
    h = json.loads(l); k = h["_key"]; n = k.split("/")[-1].split("_"); ex = n[3] + "_" + n[4][0]; d = int(n[4][2])
    if d not in exps[ex] or "retry" not in k: exps[ex][d] = h
sim = S._similarity; res = collections.defaultdict(list)
for j, (ex, hd) in enumerate(exps.items()):
    if len(hd) < 4: continue
    ws = {d: S.celestial_wcs(h) for d, h in hd.items()}
    for kind in ("rigid", "similarity", "affine"):
        S._similarity = affine if kind == "affine" else sim
        for d, h in hd.items():
            if pk[h["_key"]]["max"] >= 0.3: continue
            res[kind].append(fp.fit_attitude(ws, T, exclude=(d,), fit_scale=kind != "rigid").residuals[d]["max"])
S._similarity = sim; out["rigidity"] = {}
for kind, v in res.items():
    v = np.array(v); out["rigidity"][kind] = dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)))
    print(f"2.3  {kind:10s} n={len(v)} median={np.median(v):.3f} p90={np.percentile(v,90):.3f} p99={np.percentile(v,99):.3f}")
json.dump(out, open("out/pkg_rerun.json", "w"))
