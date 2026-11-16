"""Figures and a 3D view from a reconstruction (vol_ds2.npy = 2x binned, 4 um voxels).

Volume axes: dim 0 = along the beam (+ towards the detector), dim 1 = sample y, dim 2 = sample z.
Outputs in <out>: recon_sections.png, recon_tilt_hist.png, recon3d.html, recon_tracks.json
usage: 14_recon_figures_3d.py <run dir> <out dir> <label>
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import marching_cubes
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

rd, out, label = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
v = np.load(f"{rd}/vol_ds2.npy").astype(np.float32)
summ = json.load(open(f"{rd}/summary.json", encoding="utf-8"))
vox = 2 * summ["args"]["vox_um"]
z0, z1 = (int(summ["zr"][0]) // 2 + 3, int(summ["zr"][1]) // 2 - 3)  # inside the cube faces
nz, ny, nx = v.shape
st = summ["stats"]
lo, hi = np.percentile(v[z0:z1], [1, 99.5])

# ---------- cross-sections + side cuts ----------
fig = plt.figure(figsize=(20, 11))
zs = np.linspace(z0 + 5, z1 - 5, 6).astype(int)
for i, k in enumerate(zs):
    a = fig.add_subplot(2, 4, i + 1 if i < 3 else i + 2)
    a.imshow(v[k], cmap="gray", vmin=lo, vmax=hi, extent=[0, nx * vox, ny * vox, 0])
    a.set_title(f"cross-section {(k - z0) * vox:.0f} um into the cube", fontsize=10)
    a.set_xlabel("sample z (um)"); a.set_ylabel("sample y (um)")
a = fig.add_subplot(2, 4, 4)
a.imshow(v[z0:z1, :, nx // 2].T, cmap="gray", vmin=lo, vmax=hi, aspect="equal", extent=[0, (z1 - z0) * vox, ny * vox, 0])
a.set_title("side cut: along beam (right) vs sample y", fontsize=10); a.set_xlabel("along beam (um)")
a = fig.add_subplot(2, 4, 8)
a.imshow(v[z0:z1, ny // 2, :].T, cmap="gray", vmin=lo, vmax=hi, aspect="equal", extent=[0, (z1 - z0) * vox, nx * vox, 0])
a.set_title("side cut: along beam (right) vs sample z", fontsize=10); a.set_xlabel("along beam (um)")
fig.suptitle(f"{label}. Bright = glass fibre. Voxel {vox:.0f} um (2x binned from 2 um).", fontsize=13)
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(f"{out}/recon_sections.png", dpi=70)

# ---------- fibre tracking through the depth ----------
sm = np.stack([ndi.gaussian_filter(s, 1.0) for s in v])
jm = (z0 + z1) // 2
inside = ndi.binary_erosion(sm[jm] > np.percentile(sm[z0:z1], 5), iterations=8)  # cube interior, away from its sides
seeds = peak_local_max(sm[jm], min_distance=3, threshold_abs=st["otsu"], labels=inside.astype(int))
tracks = []
for r, c in seeds:
    pts = {jm: (float(r), float(c))}
    for d in (1, -1):
        rr, cc = int(r), int(c)
        j = jm + d
        while z0 <= j < z1:
            if not (3 <= rr < ny - 3 and 3 <= cc < nx - 3):
                break
            win = sm[j, rr - 2:rr + 3, cc - 2:cc + 3]
            dr, dc = np.unravel_index(np.argmax(win), win.shape)
            if win[dr, dc] < st["otsu"]:
                break
            rr, cc = rr - 2 + dr, cc - 2 + dc
            pts[j] = (rr, cc)
            j += d
    if len(pts) >= 0.8 * (z1 - z0):
        js = np.array(sorted(pts))
        tracks.append((js, np.array([pts[k] for k in js], float)))
ty = np.array([np.polyfit(js * vox, rc[:, 0] * vox, 1)[0] for js, rc in tracks])
tz = np.array([np.polyfit(js * vox, rc[:, 1] * vox, 1)[0] for js, rc in tracks])
ay, az = np.degrees(np.arctan(ty)), np.degrees(np.arctan(tz))
tot = np.degrees(np.arctan(np.hypot(ty, tz)))
res = {"n_seeds": int(len(seeds)), "n_tracks": len(tracks), "tilt_y_median": float(np.median(ay)),
       "tilt_y_p10_p90": [float(np.percentile(ay, 10)), float(np.percentile(ay, 90))],
       "tilt_z_median": float(np.median(az)), "tilt_z_p10_p90": [float(np.percentile(az, 10)), float(np.percentile(az, 90))],
       "tilt_total_median": float(np.median(tot))}
json.dump(res, open(f"{out}/recon_tracks.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].hist(ay, bins=40, color="tab:green"); ax[0].set_title(f"tilt towards +y (median {np.median(ay):+.1f} deg)")
ax[1].hist(az, bins=40, color="tab:purple"); ax[1].set_title(f"tilt towards +z (median {np.median(az):+.1f} deg)")
ax[2].scatter(ay, az, s=4, alpha=0.5); ax[2].set_xlabel("tilt y (deg)"); ax[2].set_ylabel("tilt z (deg)")
ax[2].set_title(f"{len(tracks)} fibres traced through the cube"); ax[2].axhline(0, c="k", lw=.5); ax[2].axvline(0, c="k", lw=.5)
for a in ax[:2]:
    a.set_xlabel("degrees from the beam direction")
plt.tight_layout(); plt.savefig(f"{out}/recon_tilt_hist.png", dpi=80)

# ---------- 3D view ----------
fig3 = go.Figure()
s2 = 2
Y, Z = np.meshgrid(np.arange(0, ny, s2) * vox, np.arange(0, nx, s2) * vox, indexing="ij")
for k, name in ((z0 + 5, "entry-side cross-section"), (z1 - 5, "exit-side cross-section")):
    fig3.add_trace(go.Surface(x=Y, y=Z, z=np.full(Y.shape, k * vox), surfacecolor=v[k, ::s2, ::s2], colorscale="gray",
                              cmin=lo, cmax=hi, showscale=False, name=name, opacity=1.0 if k > jm else 0.85))
D, Yd = np.meshgrid(np.arange(z0, z1) * vox, np.arange(0, ny, s2) * vox, indexing="ij")
fig3.add_trace(go.Surface(x=Yd, y=np.full(Yd.shape, nx * vox), z=D, surfacecolor=v[z0:z1, ::s2, -1 - 20], colorscale="gray",
                          cmin=lo, cmax=hi, showscale=False, name="side cut"))
rng = np.random.default_rng(0)
xs, ys_, zs_ = [], [], []
for i in rng.choice(len(tracks), size=min(400, len(tracks)), replace=False):
    js, rc = tracks[i]
    xs += list(rc[::3, 0] * vox) + [None]; ys_ += list(rc[::3, 1] * vox) + [None]; zs_ += list(js[::3] * vox) + [None]
fig3.add_trace(go.Scatter3d(x=xs, y=ys_, z=zs_, mode="lines", line=dict(color="orange", width=2), name="traced fibres"))
# small solid block of fibres (0.15 x 0.15 x 0.3 mm) next to the volume corner for a surface look
b0y, b0z, bz0 = ny // 2 - 19, nx // 2 - 19, jm - 37
blk = ndi.gaussian_filter(v[bz0:bz0 + 75, b0y:b0y + 38, b0z:b0z + 38], 0.8)
verts, faces, _, _ = marching_cubes(blk, level=st["otsu"])
off = np.array([bz0, b0y, b0z]) * vox
vt = verts * vox + off
shift_y = -(ny * vox) * 0.75  # place the block beside the cube so it is not hidden
fig3.add_trace(go.Mesh3d(x=vt[:, 1] + shift_y, y=vt[:, 2], z=vt[:, 0], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                         color="lightsteelblue", opacity=1.0, flatshading=False, name="fibres, solid (block from the centre)"))
fig3.add_trace(go.Scatter3d(x=[ny * vox / 2] * 2, y=[nx * vox / 2] * 2, z=[(z0 - 30) * vox, (z0 - 5) * vox], mode="lines+text",
                            line=dict(color="deepskyblue", width=8), text=["beam", ""], name="beam direction"))
fig3.update_layout(title=f"{label}: traced fibres median tilt {np.median(ay):+.1f} deg (y), {np.median(az):+.1f} deg (z)",
                   scene=dict(xaxis_title="sample y (um)", yaxis_title="sample z (um)", zaxis_title="along beam (um)", aspectmode="data"),
                   margin=dict(l=0, r=0, t=40, b=0))
fig3.write_html(f"{out}/recon3d.html", include_plotlyjs="cdn")
print("written", out, "mesh triangles", len(faces))
