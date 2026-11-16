"""3D view of the refocused mosaic: orthogonal slices + automatic fibre tracks.

Mosaic axes: (depth, row, col); +sample y -> -row, +sample z -> -col.
Plot axes: X = sample y (um), Y = sample z (um), Z = along the beam (um, + towards detector).
"""
import sys, os, json, numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
import plotly.graph_objects as go

S, OUT, EXP = sys.argv[1], sys.argv[2], int(sys.argv[3])
mos = np.load(os.path.join(S, f"mosaic_e{EXP:02d}.npy"))
meta = json.load(open(os.path.join(S, "stack_meta.json"), encoding="utf-8"))
dep = np.array(meta["depth_um"]); px = meta["px_um"]
nd, H, W = mos.shape
bp = np.stack([ndi.gaussian_filter(s, 1.2) - ndi.gaussian_filter(s, 6) for s in mos])
inside = ndi.gaussian_filter(mos.mean(0), 6) > 0.3
sharp = np.array([b[inside].var() for b in bp])
# depth range of the sample: slices with sharpness above half-way between min and max
cs_ = np.array(meta['cs']); sp = sharp.copy(); spike = np.abs(cs_) <= 0.5; sp[spike] = np.interp(cs_[spike], cs_[~spike], sharp[~spike]); sharp = sp
thr = sharp.min() + 0.5 * (sharp.max() - sharp.min())
ins = np.where(sharp > thr)[0]
j0, j1 = int(ins.min()), int(ins.max())
print("sample depth slices", j0, j1, "depth um", dep[j0], dep[j1], "thickness", abs(dep[j1] - dep[j0]))

# fibre tracking from the middle slice outwards
jm = (j0 + j1) // 2
jm = jm + 2 if abs(cs_[jm]) <= 0.5 else jm
seeds = peak_local_max(bp[jm], min_distance=3, threshold_abs=0.02, labels=inside.astype(int))
tracks = []
for r, c in seeds:
    pts = {jm: (float(r), float(c))}
    for direction in (1, -1):
        rr, cc = float(r), float(c)
        j = jm + direction
        while j0 <= j <= j1:
            r0, c0 = int(round(rr)), int(round(cc))
            if not (4 <= r0 < H - 4 and 4 <= c0 < W - 4):
                break
            win = bp[j, r0 - 3:r0 + 4, c0 - 3:c0 + 4]
            dr, dc = np.unravel_index(np.argmax(win), win.shape)
            if win[dr, dc] < 0.01:
                break
            rr, cc = r0 - 3 + dr, c0 - 3 + dc
            pts[j] = (rr, cc)
            j += direction
    if len(pts) >= 0.7 * (j1 - j0 + 1):
        js = np.array(sorted(pts)); rc = np.array([pts[k] for k in js])
        tracks.append((js, rc))
print("tracks", len(tracks), "of seeds", len(seeds))

# per-track slopes (sample-y and sample-z per um depth)
ty, tz = [], []
for js, rc in tracks:
    d = dep[js]
    yv = rc[:, 0] * px; zv = rc[:, 1] * px
    ty.append(np.polyfit(d, yv, 1)[0]); tz.append(np.polyfit(d, zv, 1)[0])
ty, tz = np.array(ty), np.array(tz)
angy, angz = np.degrees(np.arctan(ty)), np.degrees(np.arctan(tz))
tot = np.degrees(np.arctan(np.hypot(ty, tz)))
stats = dict(n_tracks=len(tracks), tilt_y_median=float(np.median(angy)), tilt_y_iqr=[float(np.percentile(angy, 25)), float(np.percentile(angy, 75))],
             tilt_z_median=float(np.median(angz)), tilt_z_iqr=[float(np.percentile(angz, 25)), float(np.percentile(angz, 75))],
             tilt_total_median=float(np.median(tot)), depth_range_um=[float(dep[j0]), float(dep[j1])], sharp=sharp.tolist())
json.dump(stats, open(os.path.join(OUT, f"tracks_e{EXP:02d}.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "sharp"}, indent=1))

# plot
yax = np.arange(H) * px; zax = np.arange(W) * px
yc, zc = yax.mean(), zax.mean()
yax -= yc; zax -= zc
st = 2
vmin, vmax = np.percentile(mos[jm][inside], [1, 99])
cs = "gray"
fig = go.Figure()
Yg, Zg = np.meshgrid(yax[::st], zax[::st], indexing="ij")
for j, op in ((jm, 1.0),):
    fig.add_trace(go.Surface(x=Yg, y=Zg, z=np.full(Yg.shape, dep[j]), surfacecolor=mos[j, ::st, ::st], colorscale=cs,
                             cmin=vmin, cmax=vmax, showscale=False, opacity=op, name="mid-depth slice"))
# side slices through the centre
rcn, ccn = H // 2, W // 2
D2, Ys = np.meshgrid(dep[j0:j1 + 1], yax[::st], indexing="ij")
fig.add_trace(go.Surface(x=Ys, y=np.full(Ys.shape, zax[ccn]), z=D2, surfacecolor=mos[j0:j1 + 1, ::st, ccn], colorscale=cs,
                         cmin=vmin, cmax=vmax, showscale=False, name="side slice (y vs beam)"))
D3, Zs = np.meshgrid(dep[j0:j1 + 1], zax[::st], indexing="ij")
fig.add_trace(go.Surface(x=np.full(Zs.shape, yax[rcn]), y=Zs, z=D3, surfacecolor=mos[j0:j1 + 1, rcn, ::st], colorscale=cs,
                         cmin=vmin, cmax=vmax, showscale=False, name="side slice (z vs beam)"))
rng = np.random.default_rng(0)
sel = rng.choice(len(tracks), size=min(250, len(tracks)), replace=False)
xs, ys, zs = [], [], []
for i in sel:
    js, rc = tracks[i]
    xs += list(rc[:, 0] * px - yc) + [None]; ys += list(rc[:, 1] * px - zc) + [None]; zs += list(dep[js]) + [None]
fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="orange", width=3), name="fibre tracks"))
L = abs(dep[j1] - dep[j0])
z_lo = min(dep[j0], dep[j1])
fig.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[z_lo, z_lo + L], mode="lines+text", line=dict(color="deepskyblue", width=8),
                           text=["", "beam direction"], name="beam direction"))
my, mz = np.median(ty), np.median(tz)
fig.add_trace(go.Scatter3d(x=[0, my * L], y=[0, mz * L], z=[z_lo, z_lo + L], mode="lines+text", line=dict(color="red", width=8),
                           text=["", f"median fibre ({np.median(tot):.1f} deg)"], name="median fibre direction"))
fig.update_layout(title=f"261012 (run 2, aligned) glass cube, shift-and-add refocus ({EXP} s/view), 4 tiles stitched. Fibres median tilt {np.median(angy):+.1f} deg in y, {np.median(angz):+.1f} deg in z",
                  scene=dict(xaxis_title="sample y (um)", yaxis_title="sample z (um)", zaxis_title="along beam (um, + towards detector)",
                             aspectmode="data"), margin=dict(l=0, r=0, t=40, b=0))
fig.write_html(os.path.join(OUT, f"cube3d_e{EXP:02d}.html"), include_plotlyjs="cdn")
print("html written")
