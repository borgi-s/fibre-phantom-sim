"""Count files by tag in the run-3 zip and extract into an empty dir (safe paths only)."""
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict

zp, out = sys.argv[1], sys.argv[2]
pat = re.compile(r"^(?P<tag>.+?)_e(?P<exp>\d+)s_(?P<ts>\d\d_\d\d_\d\d_\d\d_\d\d_\d\d)_(?P<kind>iToT|Event)\.txt(?P<dsc>\.dsc)?$")
with zipfile.ZipFile(zp) as z:
    names = [i.filename for i in z.infolist()]
    tags = Counter()
    first = {}
    last = {}
    for n in names:
        b = n.split("/")[-1]
        m = pat.match(b)
        if not m:
            if b:
                print("UNMATCHED", b)
            continue
        if m["kind"] == "Event" and not m["dsc"]:
            k = (m["tag"], m["exp"])
            tags[k] += 1
            first.setdefault(k, m["ts"])
            last[k] = m["ts"]
    for k in sorted(tags, key=lambda k: first[k]):
        print(f"{k[0]:20s} e{k[1]}s  n={tags[k]:4d}  first {first[k]}  last {last[k]}")
    if len(sys.argv) > 3 and sys.argv[3] == "extract":
        os.makedirs(out, exist_ok=False)
        root = os.path.realpath(out)
        for info in z.infolist():
            dest = os.path.realpath(os.path.join(out, info.filename))
            if not dest.startswith(root):
                raise SystemExit(f"unsafe path {info.filename}")
        z.extractall(out)
        print("extracted to", out)
