"""Download the LUMIERE rating, demographic and completeness tables from figshare into data/ (imaging is not needed)."""
import requests, json, os
H = {"User-Agent": "Mozilla/5.0 (research)"}; os.makedirs("data", exist_ok=True)
arts = requests.get("https://api.figshare.com/v2/collections/5904905/articles?page_size=100", headers=H, timeout=60).json()
for a in arts:
    fs = requests.get("https://api.figshare.com/v2/articles/%d/files" % a["id"], headers=H, timeout=60).json()
    for f in fs:
        print(a["title"][:60], "|", f["name"], f["size"])
        if f["size"] < 5e7 and f["name"].lower().endswith((".csv", ".xlsx", ".txt", ".md", ".pdf")):
            open("data/" + f["name"], "wb").write(requests.get(f["download_url"], headers=H, timeout=120).content)
for fn in sorted(os.listdir("data")):
    if fn.endswith(".csv"):
        L = open("data/" + fn, encoding="utf8", errors="ignore").read().splitlines(); print("\n##", fn, len(L)); print("\n".join(l[:200] for l in L[:6]))
