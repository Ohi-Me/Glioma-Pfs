"""First digitisation pass: trace each arm with colour or line-style masks and write curves.csv and overlay sheets for checking."""
import csv, os, numpy as np
from PIL import Image, ImageDraw
os.makedirs("overlay", exist_ok=True); GRID = np.arange(3.5, 365, 3.5); U = dict(m=30.4375, w=7., d=1.)
def mask_of(a, sel):
    g = a.mean(2); sp = a.max(2) - a.min(2)
    if sel[0] == "g":
        lo, hi = map(int, sel[1:].split("-")); return (g >= lo) & (g <= hi) & (sp < 45)
    r, gg, b, t = map(int, sel[1:].split("-")); return np.sqrt(((a - np.array([r, gg, b])) ** 2).sum(2)) < t
def runs(col):
    z = np.where(col)[0]
    if not len(z): return []
    return [(k[0], k[-1]) for k in np.split(z, np.where(np.diff(z) > 2)[0] + 1)]
def trace(a, r, jig=(0, 0, 0, 0)):
    x0, x1, y1, y0 = [float(r[k]) for k in ("x0", "x1", "y1", "y0")]; x0 += jig[0]; x1 += jig[1]; y1 += jig[2]; y0 += jig[3]
    m = mask_of(a.astype(float), r["sel"]); H, W = m.shape; pxu = (x1 - x0) / (float(r["t1"]) - float(r["t0"])); tmax = 372 / U[r["unit"]]
    xe = int(min(W - 1, x0 + pxu * tmax)); lim = y0 - max(2, .006 * (y0 - y1)); y = y1; path = []; pend = None; lw = 2.; top = max(0, int(y1) - 6)
    for x in range(int(round(x0)) + 1, xe + 1):
        rs = [(p + top, q + top) for p, q in runs(m[top:int(lim) + 1, x])]
        if r["mode"] == "low":
            if rs: y = max(y, rs[-1][1] - lw / 2)
        else:
            near = [k for k in rs if k[0] - 3 <= y <= k[1] + 3]
            if near:
                k = near[0]; y = max(y, k[1] - lw / 2) if k[1] - k[0] > 4 else max(y, min((k[0] + k[1]) / 2, y + 4)); pend = None
            else:
                below = [k for k in rs if k[0] > y]
                if below:
                    k = below[0]; c = (k[0] + k[1]) / 2
                    if pend and abs(pend[0] - c) < 4:
                        pend = (c, pend[1] + 1)
                        if pend[1] >= 4: y = k[1] - lw / 2; pend = None
                    else: pend = (c, 1)
        path.append((x, y))
    xs = np.array([p[0] for p in path]); ys = np.array([p[1] for p in path]); t = (float(r["t0"]) + (xs - x0) / pxu) * U[r["unit"]]; S = np.clip((y0 - ys) / (y0 - y1), 0, 1)
    ix = np.searchsorted(t, GRID, side="right") - 1; return np.where(ix < 0, 1., S[ix.clip(0)]), path, (t, S)
if __name__ == "__main__":
    out = []; rep = []; R = list(csv.DictReader(open("arms.csv"))); rng = np.random.default_rng(0)
    for r in R:
        a = np.array(Image.open("figs/" + r["fig"]).convert("RGB")); K, path, _ = trace(a, r)
        J = np.array([trace(a, r, rng.normal(0, 1.2, 4))[0] for _ in range(8)])
        im = Image.fromarray(a); d = ImageDraw.Draw(im); d.line(path, fill=(255, 0, 255), width=1)
        bx = (max(0, int(float(r["x0"])) - 30), max(0, int(float(r["y1"])) - 15), min(a.shape[1], path[-1][0] + 60), min(a.shape[0], int(float(r["y0"])) + 25)); c = im.crop(bx); k = max(1, 420 / c.size[0]); c.resize((int(c.size[0] * k), int(c.size[1] * k))).save("overlay/%s.png" % r["id"])
        s182 = np.interp(182, GRID, K); rep.append((r["id"], r["n"], round(100 * s182, 1), r["pfs6_reported"], round(100 * np.interp(182, GRID, J.std(0)), 2))); print(rep[-1], flush=True)
        out.append([r["id"]] + [round(float(v), 4) for v in K])
    csv.writer(open("curves.csv", "w", newline="")).writerows([["id"] + list(GRID)] + out)
    e = np.array([p[2] - float(p[3]) for p in rep if p[3] not in ("", None)]); print("vs reported PFS6: n", len(e), "mean diff", e.mean().round(2), "MAE", abs(e).mean().round(2), "max", abs(e).max())
    import openpyxl
    ws = openpyxl.load_workbook("supp/PMC11662161__vdae186_suppl_Supplementary_Table.xlsx", data_only=True).worksheets[0]; rows = list(ws.iter_rows(values_only=True)); print(rows[0]); H = list(rows[0])
    j = H.index("PFS (days)"); print([(x[0], x[1], x[j], x[j + 1:j + 5]) for x in rows[1:6]])
    for arm in ("Arm 1", "Arm 2", "Arm 3"):
        v = [float(x[j]) for x in rows[1:] if x[1] == arm and isinstance(x[j], (int, float))]; print(arm, "IPD n", sum(x[1] == arm for x in rows[1:]), "with PFS", len(v), sorted(v))
    tiles = sorted(os.listdir("overlay")); W = 430
    for p in range(0, len(tiles), 12):
        sh = Image.new("RGB", (W * 3, 1080), "white"); d = ImageDraw.Draw(sh)
        for q, f in enumerate(tiles[p:p + 12]):
            im = Image.open("overlay/" + f); im.thumbnail((W - 10, 250)); sh.paste(im, ((q % 3) * W, (q // 3) * 268 + 14)); d.text(((q % 3) * W + 4, (q // 3) * 268), f, fill="blue")
        sh.save("sheet_%d.png" % (p // 12))
