import glob, os, re
D = os.path.join(os.environ.get("PLENO_DATA_DIR", "data"), "Calibration", "260507_Geometry_Pin")
ev = sorted(glob.glob(os.path.join(D, "*_Event.txt")))
for i, f in enumerate(ev, 1):
    stem = os.path.basename(f).replace("_Event.txt", "")
    pl = os.path.join(D, "ADVACAM_LOG", stem + ".poslog")
    mot = {}
    with open(pl, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.split()
            if len(p) == 3:
                try:
                    mot[p[0]] = (float(p[1]), float(p[2]))
                except ValueError:
                    pass
            if line.startswith("Filename"):
                fn = line.strip()
    dsc = open(f + ".dsc", encoding="utf-8", errors="replace").read()
    m = re.search(r"Start time \(string\).*?\n.*?\n(.*)\n", dsc)
    st = m.group(1).strip() if m else "?"
    at = re.search(r'"Acq time".*?\n.*?\n(.*)\n', dsc).group(1).strip()
    print(i, stem, "| dsc start:", st, "| acq", at, "|", " ".join(f"{k}={mot[k][0]:g}" for k in ["xs", "ys", "zs", "yd", "zd", "xd", "zx"]),
          "| dial xs", mot["xs"][1], "ys", mot["ys"][1])
