"""Second pass: back-dated drops, axis clipping, per-arm lower limit. Writes curves2.csv, overlay2 sheets."""
import csv, os, numpy as np
from PIL import Image, ImageDraw
from digitize import mask_of, runs, GRID, U
YL = dict(Toci_Atezo=556)
def trace(a, r, jig=(0, 0, 0, 0)):
    x0, x1, y1, y0 = [float(r[k]) for k in ("x0", "x1", "y1", "y0")]; x0 += jig[0]; x1 += jig[1]; y1 += jig[2]; y0 += jig[3]
    m = mask_of(a.astype(float), r["sel"]); H, W = m.shape; pxu = (x1 - x0) / (float(r["t1"]) - float(r["t0"])); xe = int(min(W - 1, x0 + pxu * 372 / U[r["unit"]], x1 - 3))
    lim = min(y0 - max(2, .006 * (y0 - y1)), YL.get(r["id"], 1e9)); top = max(0, int(y1) - 9); y = y1; P = []; pend = None; z0 = [k for xx in range(int(round(x0)) + 1, int(round(x0)) + 9) for k in runs(m[top:int(y1) + 12, xx])]; y = float(np.median([(p + q) / 2 + top for p, q in z0])) if len(z0) >= 3 and r["mode"] != "low" else y1
    for x in range(int(round(x0)) + 1, xe + 1):
        rs = [(p + top, q + top) for p, q in runs(m[top:int(lim) + 1, x])]
        if r["mode"] == "low":
            if rs: y = max(y, rs[-1][1] - 1)
        else:
            near = [k for k in rs if k[0] - 3 <= y <= k[1] + 3]; below = [k for k in rs if k[0] > y + 3]
            if near:
                k = near[0]; y = max(y, k[1] - 1) if k[1] - k[0] > 4 else max(y, min((k[0] + k[1]) / 2, y + 4)); pend = None
            elif below:
                k = below[0]; c = (k[0] + k[1]) / 2
                if pend and c >= pend[0] - 4:
                    pend = [c, pend[1] + 1, pend[2]]
                    if pend[1] >= 4:
                        for i in range(len(P)):
                            if P[i][0] >= pend[2][0][0]: P[i] = (P[i][0], max(P[i][1], min(v for u, v in pend[2] if u <= P[i][0])))
                        y = k[1] - 1; pend = None
                    else: pend[2].append((x, c))
                else: pend = [c, 1, [(x, c)]]
        P.append((x, y))
    xs = np.array([p[0] for p in P]); ys = np.maximum.accumulate([p[1] for p in P]); t = (float(r["t0"]) + (xs - x0) / pxu) * U[r["unit"]]; S = np.clip((y0 - ys) / (y0 - y1), 0, 1)
    ix = np.searchsorted(t, GRID, side="right") - 1; return np.where(ix < 0, 1., S[ix.clip(0)]), list(zip(xs.tolist(), ys.tolist()))
if __name__ == "__main__":
    os.makedirs("overlay2", exist_ok=True); R = list(csv.DictReader(open("arms.csv"))); rng = np.random.default_rng(1); out = []; rep = []
    for r in R:
        a = np.array(Image.open("figs/" + r["fig"]).convert("RGB")); K, P = trace(a, r); J = np.array([trace(a, r, rng.normal(0, 1.2, 4))[0] for _ in range(8)])
        im = Image.fromarray(a); ImageDraw.Draw(im).line(P, fill=(255, 0, 255), width=1); bx = (max(0, int(float(r["x0"])) - 30), max(0, int(float(r["y1"])) - 15), min(a.shape[1], int(P[-1][0]) + 60), min(a.shape[0], int(float(r["y0"])) + 25)); c = im.crop(bx); k = max(1, 420 / c.size[0]); c.resize((int(c.size[0] * k), int(c.size[1] * k))).save("overlay2/%s.png" % r["id"])
        s = float(np.interp(182, GRID, K)); rep.append((r["id"], r["n"], round(100 * s, 1), r["pfs6_reported"], round(float(100 * np.interp(182, GRID, J.std(0))), 2), round(float(100 * J.std(0).mean()), 2))); out.append([r["id"]] + [round(float(v), 4) for v in K])
    csv.writer(open("curves2.csv", "w", newline="")).writerows([["id"] + list(GRID)] + out)
    for z in rep: print(z)
    for g in ("rGBM", "MEN"):
        e = np.array([p[2] - float(p[3]) for p, r in zip(rep, R) if p[3] not in ("", None) and r["group"] == g]); print(g, "n", len(e), "bias", e.mean().round(2), "MAE", abs(e).mean().round(2), "max", abs(e).max().round(1))
    print("mean redigitise SD at 182 d", np.mean([z[4] for z in rep]).round(2), "curve mean", np.mean([z[5] for z in rep]).round(2))
    T = ["ANG1005_A1", "ANG1005_A3", "Cabo_naive100", "Cabo_prior100", "Cediranib", "CediGefit", "GLOBE_Bev", "Metro_Etop", "Metro_Temo", "STELLAR_lom1", "STELLAR_lom2", "Toci_Atezo"]; sh = Image.new("RGB", (1290, 1080), "white"); d = ImageDraw.Draw(sh)
    for q, f in enumerate(T):
        im = Image.open("overlay2/%s.png" % f); im.thumbnail((420, 250)); sh.paste(im, ((q % 3) * 430, (q // 3) * 268 + 14)); d.text(((q % 3) * 430 + 4, (q // 3) * 268), f, fill="blue")
    sh.save("sheet2.png")
