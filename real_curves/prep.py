"""Add pixel rulers to downloaded figures (ruler/) for manual axis calibration."""
import os, glob, re
from PIL import Image, ImageDraw
import openpyxl, numpy as np
os.makedirs("ruler", exist_ok=True)
for f in sorted(glob.glob("figs/*")):
    im = Image.open(f).convert("RGB"); w, h = im.size
    out = Image.new("RGB", (w + 44, h + 24), "white"); out.paste(im, (44, 24)); d = ImageDraw.Draw(out)
    for x in range(0, w, 50): d.line([(44 + x, 16 if x % 100 else 10), (44 + x, 24)], fill="red"); (x % 100 == 0) and d.text((44 + x - 8, 0), str(x), fill="red")
    for y in range(0, h, 50): d.line([(38 if y % 100 else 34, 24 + y), (44, 24 + y)], fill="red"); (y % 100 == 0) and d.text((2, 24 + y - 6), str(y), fill="red")
    out.save("ruler/" + os.path.basename(f).rsplit(".", 1)[0] + ".png"); print(os.path.basename(f), w, h)
for f in sorted(glob.glob("supp/*.xlsx")):
    wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
    print("XLSX", f)
    for s in wb.worksheets:
        rows = [[("" if c is None else str(c)[:22]) for c in r[:12]] for r in s.iter_rows(min_row=1, max_row=5, values_only=True)]
        print("  ", s.title, s.max_row, s.max_column, rows)
