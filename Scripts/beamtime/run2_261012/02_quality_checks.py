"""QC of 261008 exp1: completeness, timing, drift, flats, exposure linearity, transmission."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
FIG = sys.argv[2]
os.makedirs(FIG, exist_ok=True)
meta = json.load(open(os.path.join(D, "meta.json"), encoding="utf-8"))
res = {}

# timing
st = np.array([m["start_time"] for m in meta if m.get("start_time")])
res["t_first"] = float(st.min()); res["t_last"] = float(st.max())
res["duration_h"] = float((st.max() - st.min()) / 3600)
acq = {}
for m in meta:
    acq.setdefault(m["exp"], []).append(m["acq_time"])
res["acq_time_by_exp"] = {k: [float(np.median(v)), float(np.min(v)), float(np.max(v))] for k, v in acq.items()}
res["ncount_set"] = sorted({(m["exp"], m.get("ncount")) for m in meta if "ncount" in m})
res["kV_uA"] = sorted({(m.get("kV"), m.get("uA")) for m in meta})
res["xs_set"] = sorted({m.get("xs") for m in meta})
res["xd_set"] = sorted({m.get("xd") for m in meta})
res["thr_set"] = sorted({round(m.get("thr") or 0, 2) for m in meta})

# per-block timing
blocks = {}
for m in meta:
    k = m["tag"]
    blocks.setdefault(k, []).append(m["start_time"])
res["blocks_h"] = {k: [round((min(v) - st.min()) / 3600, 2), round((max(v) - min(v)) / 3600, 2)] for k, v in blocks.items()}

# centre flats
cf = np.load(os.path.join(D, "cflats.npy")).astype(float)
names = json.load(open(os.path.join(D, "cflat_names.json"), encoding="utf-8"))
c = slice(64, 192)
cfm = [float(np.median(x[c, c])) for x in cf]
res["cflat"] = dict(zip(names, cfm))

# flats grid
F = np.load(os.path.join(D, "flats.npy")).astype(float)
fmed = np.median(F[:, :, c, c], axis=(2, 3))
res["flat_med_min_max_mean"] = [float(fmed.min()), float(fmed.max()), float(fmed.mean())]
res["flat_rel_spread_pct"] = float(100 * (fmed.max() - fmed.min()) / fmed.mean())
Fsum = F.sum(axis=(0, 1))
gain = Fsum / np.median(Fsum)
dead = (gain < 0.5) | (gain > 1.5)
res["bad_pixels"] = int(dead.sum())
np.save(os.path.join(D, "badpix.npy"), dead)
res["flat_px_cv_pct"] = float(100 * np.std(F[10, 10][~dead]) / np.mean(F[10, 10][~dead]))

# exposure linearity + transmission
tr = {}
lin = {}
for t in (1, 2, 3, 4):
    P30 = np.load(os.path.join(D, f"proj_Proj_T{t}_e30.npy")).astype(float)
    T = np.median(P30[:, :, c, c], axis=(2, 3)) / fmed
    tr[t] = T
    for e in (1, 5, 10):
        P = np.load(os.path.join(D, f"proj_Proj_T{t}_e{e:02d}.npy")).astype(float)
        r = P.sum(axis=(2, 3)) / P30.sum(axis=(2, 3))
        lin[(t, e)] = [float(np.median(r) * 30 / e), float(r.min() * 30 / e), float(r.max() * 30 / e)]
res["linearity_rel_to_30s"] = {f"T{t}_e{e}": v for (t, e), v in lin.items()}
res["transmission_T_median_by_tile"] = {t: [float(np.median(v)), float(v.min()), float(v.max())] for t, v in tr.items()}
json.dump(res, open(os.path.join(FIG, "qc.json"), "w", encoding="utf-8"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))

# figure: flats map, cflat drift, transmission maps
fig, ax = plt.subplots(1, 6, figsize=(24, 4))
im = ax[0].imshow(fmed, origin="lower", cmap="viridis"); ax[0].set_title("Flat counts (30 s) per grid position"); plt.colorbar(im, ax=ax[0])
ax[0].set_xlabel("detector y index"); ax[0].set_ylabel("detector z index")
ax[1].plot(range(len(cfm)), np.array(cfm) / cfm[0], "o-"); ax[1].set_xticks(range(len(cfm))); ax[1].set_xticklabels([n.split("_")[1] for n in names], rotation=45)
ax[1].set_title("Centre flat vs first (drift)"); ax[1].grid(alpha=.3)
for t in (1, 2, 3, 4):
    im = ax[1 + t].imshow(tr[t], origin="lower", cmap="magma", vmin=0, vmax=1); ax[1 + t].set_title(f"Tile {t}: transmission (30 s)")
plt.colorbar(im, ax=ax[5])
plt.tight_layout(); plt.savefig(os.path.join(FIG, "qc_overview.png"), dpi=90)

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
im = ax[0].imshow(F[10, 10], cmap="gray"); ax[0].set_title("Flat, centre position, 30 s"); plt.colorbar(im, ax=ax[0])
im = ax[1].imshow(gain, cmap="gray", vmin=0.8, vmax=1.2); ax[1].set_title(f"Pixel gain (sum of 441 flats), {int(dead.sum())} bad px"); plt.colorbar(im, ax=ax[1])
P30 = np.load(os.path.join(D, "proj_Proj_T1_e30.npy")).astype(float)
im = ax[2].imshow(P30[10, 10] / F[10, 10].clip(1), cmap="gray"); ax[2].set_title("Tile 1 centre: raw / flat"); plt.colorbar(im, ax=ax[2])
plt.tight_layout(); plt.savefig(os.path.join(FIG, "qc_pixels.png"), dpi=90)
