"""List the contents of the run-3 zip without extracting."""
import sys
import zipfile
from collections import Counter

zp = sys.argv[1]
with zipfile.ZipFile(zp) as z:
    infos = z.infolist()
    tot = sum(i.file_size for i in infos)
    comp = sum(i.compress_size for i in infos)
    print(f"n entries {len(infos)}  uncompressed {tot/1e9:.3f} GB  compressed {comp/1e9:.3f} GB")
    exts = Counter()
    dirs = Counter()
    for i in infos:
        n = i.filename
        exts[n.rsplit(".", 1)[-1] if "." in n.split("/")[-1] else "<none>"] += 1
        dirs["/".join(n.split("/")[:-1])] += 1
        if ".." in n or n.startswith("/") or ":" in n:
            print("SUSPICIOUS PATH", n)
    print("extensions", dict(exts))
    print("dirs:")
    for d, c in sorted(dirs.items()):
        print(f"  {c:6d}  {d}")
    print("first 40 entries:")
    for i in infos[:40]:
        print(f"  {i.file_size:12d}  {i.filename}")
    print("last 20 entries:")
    for i in infos[-20:]:
        print(f"  {i.file_size:12d}  {i.filename}")
    big = sorted(infos, key=lambda i: -i.file_size)[:10]
    print("largest:")
    for i in big:
        print(f"  {i.file_size:12d}  {i.filename}")
