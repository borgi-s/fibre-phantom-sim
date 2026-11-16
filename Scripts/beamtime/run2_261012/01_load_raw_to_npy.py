"""Load a beamtime exp1 run (261008 or 261012) into indexed .npy stacks.

Output (OUT dir):
  flats.npy        (21,21,256,256) uint16, index [iz,iy] from zd,yd
  proj_T{t}_e{EE}.npy (21,21,256,256) uint16
  cflats.npy       (7,256,256), cflat_names.json
  meta.json        per-image: tag, exp, iz, iy, motors, acq_time, start_time
  misc/*.npy       corners/edges images with their motors
"""
import json, os, re, sys, glob
import numpy as np

ROOT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "misc"), exist_ok=True)

MOT = ("ys", "zs", "yd", "zd", "xs", "xd", "s1hg", "s1vg")


def read_img(p):
    with open(p, "r", encoding="utf-8") as f:
        a = np.array(f.read().split(), dtype=np.int64)
    return a.reshape(256, 256)


def read_dsc(p):
    txt = open(p, "r", encoding="utf-8", errors="replace").read()
    out = {}
    m = re.search(r'"Acq time".*?\n.*?\n([0-9.eE+-]+)', txt)
    out["acq_time"] = float(m.group(1)) if m else None
    m = re.search(r'"Start time" .*?\n.*?\n([0-9.eE+-]+)', txt)
    out["start_time"] = float(m.group(1)) if m else None
    m = re.search(r'"Threshold".*?\n.*?\n([0-9.eE+-]+)', txt)
    out["thr"] = float(m.group(1)) if m else None
    return out


def read_poslog(p):
    out = {}
    for line in open(p, "r", encoding="utf-8", errors="replace"):
        s = line.split()
        if len(s) == 3 and s[0] in MOT:
            out[s[0]] = float(s[1])
        if line.startswith("Number counts"):
            out["ncount"] = int(line.split(":")[1])
        if line.startswith("Acquisition time"):
            out["frame_t"] = float(line.split(":")[1])
        if line.startswith("Source setpoint current"):
            out["uA"] = float(line.split(":")[1])
        if line.startswith("Source setpoint voltage"):
            out["kV"] = float(line.split(":")[1])
    return out


def poslog_for(evpath):
    d, b = os.path.split(evpath)
    stem = b.replace("_Event.txt", "")
    p = os.path.join(d, "ADVACAM_LOG", stem + ".poslog")
    return p if os.path.exists(p) else None


meta = []
full = glob.glob(os.path.join(ROOT, "*_plen_fullrun"))[0]
stacks = {}
cfl, cfl_names = [], []
for ev in sorted(glob.glob(os.path.join(full, "*_Event.txt"))):
    b = os.path.basename(ev)
    m = re.match(r"(.+?)_e(\d+)s_(\d\d_\d\d_\d\d_\d\d_\d\d_\d\d)_Event\.txt", b)
    if not m:
        print("skip", b)
        continue
    tag, ee, ts = m.group(1), m.group(2), m.group(3)
    pl = poslog_for(ev)
    pos = read_poslog(pl) if pl else {}
    dsc = read_dsc(ev + ".dsc")
    img = read_img(ev)
    rec = dict(file=b, tag=tag, exp=int(ee), ts=ts, **pos, **dsc)
    if tag.startswith("CFlat") or tag == "Test":
        if tag.startswith("CFlat"):
            cfl.append(img)
            cfl_names.append(tag + "_" + ts)
        rec["kind"] = tag
    else:
        iy = int(round(pos["yd"] / 19.0)) + 10
        iz = int(round(pos["zd"] / 19.0)) + 10
        key = f"{tag}_e{ee}"
        if key not in stacks:
            stacks[key] = np.zeros((21, 21, 256, 256), np.uint16)
            stacks[key + "_n"] = np.zeros((21, 21), np.int32)
        stacks[key][iz, iy] = img
        stacks[key + "_n"][iz, iy] += 1
        rec.update(iy=iy, iz=iz)
    meta.append(rec)

for k, v in stacks.items():
    if k.endswith("_n"):
        print(k, "min", v.min(), "max", v.max())
        continue
    name = "flats" if k.startswith("Flat") else "proj_" + k
    np.save(os.path.join(OUT, name + ".npy"), v)
order = np.argsort(cfl_names)
np.save(os.path.join(OUT, "cflats.npy"), np.array(cfl)[order])
json.dump([cfl_names[i] for i in order], open(os.path.join(OUT, "cflat_names.json"), "w", encoding="utf-8"))

# misc folders: corners / edges
for d in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(d) or d.endswith("fullrun"):
        continue
    imgs, recs = [], []
    for ev in sorted(glob.glob(os.path.join(d, "*_Event.txt"))):
        pl = poslog_for(ev)
        pos = read_poslog(pl) if pl else {}
        imgs.append(read_img(ev))
        recs.append(dict(file=os.path.basename(ev), **pos, **read_dsc(ev + ".dsc")))
    nm = os.path.basename(d)
    np.save(os.path.join(OUT, "misc", nm + ".npy"), np.array(imgs))
    json.dump(recs, open(os.path.join(OUT, "misc", nm + ".json"), "w", encoding="utf-8"), indent=1)
    print(nm, len(imgs))

json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"))
print("images", len(meta))
