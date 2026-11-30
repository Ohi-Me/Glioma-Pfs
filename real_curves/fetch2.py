"""Download open-access figures (and supplementary tables) of the candidate reports from the PubMed Central open-access subset."""
import csv, json, os, re, time, requests
H = {"User-Agent": "Mozilla/5.0 (research script)"}
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
def get(u):
    for i in range(3):
        try:
            r = requests.get(u, headers=H, timeout=60)
            if r.status_code == 200: return r
            if r.status_code in (403, 404): return None
        except Exception: pass
        time.sleep(2)
for d in ("figs", "pdf", "supp"): os.makedirs(d, exist_ok=True)
rows = [r for r in csv.DictReader(open("candidates.csv", encoding="utf8")) if r["fulltext"] == "True"]
log = []
for r in rows:
    p = r["pmcid"]; x = get(S3 + "?list-type=2&prefix=" + p + ".&max-keys=200"); keys = re.findall(r"<Key>([^<]+)</Key><LastModified>[^<]*</LastModified>.*?<Size>(\d+)</Size>", x.text if x else "")
    want = {n.split("/")[-1].rsplit(".", 1)[0] for n, _ in json.loads(r["figs"])}; nf = np_ = ns = 0
    for k, s in keys:
        b = k.split("/")[-1]; ext = b.rsplit(".", 1)[-1].lower()
        if ext == "pdf" and b.startswith(p): tgt = "pdf/" + p + ".pdf"; np_ += 1
        elif ext in ("jpg", "jpeg", "png", "tif") and b.rsplit(".", 1)[0] in want: tgt = "figs/%s__%s" % (p, b); nf += 1
        elif ext in ("xlsx", "xls", "csv", "zip") and int(s) < 4e7: tgt = "supp/%s__%s" % (p, b); ns += 1
        else: continue
        if not os.path.exists(tgt):
            g = get(S3 + k)
            if g: open(tgt, "wb").write(g.content)
    if want and nf == 0:
        h = get("https://pmc.ncbi.nlm.nih.gov/articles/%s/" % p)
        if h:
            for u in set(re.findall(r"https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^\"\x27 ]+", h.text)):
                if u.split("/")[-1].rsplit(".", 1)[0] in want:
                    g = get(u)
                    if g: open("figs/%s__%s" % (p, u.split("/")[-1]), "wb").write(g.content); nf += 1
        time.sleep(1)
    log.append([p, r["group"], r["first"], r["year"], len(keys), np_, nf, len(want), ns]); print(log[-1], flush=True)
csv.writer(open("fetch2_log.csv", "w", newline="")).writerows(log)
with open("summary.txt", "w", encoding="utf8") as f:
    for r in rows:
        if int(r["nfig"]) == 0: continue
        f.write("\n## %s %s %s %s | %s\n" % (r["pmcid"], r["group"], r["first"], r["year"], r["title"][:110]))
        f.write("SCHED: %s\nPFS6: %s\n" % (r["schedule"][:420], r["pfs6"][:420]))
        for n, c in json.loads(r["figs"]): f.write("FIG %s: %s\n" % (n, c[:170]))
import fitz
out = []
for fn in sorted(os.listdir("pdf")):
    d = fitz.open("pdf/" + fn)
    for i, pg in enumerate(d):
        t = pg.get_text()
        if re.search(r"(Fig|FIG)", t) and re.search(r"[Pp]rogression-?\s?free|PFS", t) and re.search(r"Kaplan|urvival", t):
            dr = pg.get_drawings(); seg = sum(len(x["items"]) for x in dr); big = max([len(x["items"]) for x in dr] or [0])
            out.append([fn[:-4], i, len(dr), seg, big, len(pg.get_images())])
csv.writer(open("vector_pages.csv", "w", newline="")).writerows(out)
print("pages", len(out), "vector-rich", sum(o[3] > 150 for o in out), "pdfs", len(os.listdir("pdf")), "figs", len(os.listdir("figs")), "supp", len(os.listdir("supp")))
