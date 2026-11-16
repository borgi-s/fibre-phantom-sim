"""Independent M check on the 250905 plenoptic scan (110 kV, xs=130..131.5).

Within a ys-sweep (fixed zs, zd) the detector steps yd by 19 mm and the sample
ys by 2.2 mm. A sample point images to M*ys - yd (lab y on the detector), so
the image drifts by (2.2*M - 19) mm per step. Registration between consecutive
frames gives the drift, and M = (19 + s*drift)/2.2 with s the detector
row-direction sign. Same for zs/zd sweeps along the other axis.
"""
import glob, os
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter

D = os.path.join(os.environ.get("PLENO_DATA_DIR", "data"), "Data", "250905_Plenoptic_Scan_Glassfiber_Cube_Al0p5mm")
OUT = os.path.dirname(os.path.abspath(__file__))
PIX = 0.055
fs = sorted(glob.glob(os.path.join(D, "ADVACAM_LOG", "*.poslog")))
a = np.load(os.path.join(OUT, "scan250905_motors.npy"))
stems = [os.path.basename(f)[:-7] for f in fs]
cache = {}


def load(i):
    if i not in cache:
        im = np.loadtxt(os.path.join(D, stems[i] + "_Event.txt"))
        mf = median_filter(im, 3)
        badp = np.abs(im - mf) > 6 * np.sqrt(np.maximum(mf, 4)) + 10
        im[badp] = mf[badp]
        A = -np.log(np.maximum(im, 1) / np.percentile(im, 95))
        cache[i] = A
    return cache[i]


def xcorr_shift(A, B, win):
    """sub-pixel shift (drow, dcol) such that B(r,c) ~ A(r-drow, c-dcol) via phase correlation"""
    r0, r1, c0, c1 = win
    a_ = A[r0:r1, c0:c1]; b_ = B[r0:r1, c0:c1]
    a_ = gaussian_filter(a_, 1.0) - gaussian_filter(a_, 8); b_ = gaussian_filter(b_, 1.0) - gaussian_filter(b_, 8)
    h = np.hanning(a_.shape[0])[:, None] * np.hanning(a_.shape[1])[None, :]
    Fa = np.fft.fft2(a_ * h); Fb = np.fft.fft2(b_ * h)
    R = Fb * np.conj(Fa); R /= np.abs(R) + 1e-9
    cc = np.real(np.fft.ifft2(R))
    k = np.unravel_index(np.argmax(cc), cc.shape)
    n0, n1 = cc.shape
    def sub(c, km, k0, kp):
        d = (km - kp) / (2 * (km - 2 * k0 + kp))
        return d
    dy = sub(None, cc[(k[0] - 1) % n0, k[1]], cc[k], cc[(k[0] + 1) % n0, k[1]])
    dx = sub(None, cc[k[0], (k[1] - 1) % n1], cc[k], cc[k[0], (k[1] + 1) % n1])
    sh = np.array([k[0] + dy, k[1] + dx])
    sh[0] = sh[0] - n0 if sh[0] > n0 / 2 else sh[0]
    sh[1] = sh[1] - n1 if sh[1] > n1 / 2 else sh[1]
    return sh


def centroid(A, win):
    r0, r1, c0, c1 = win
    w = np.clip(A[r0:r1, c0:c1], 0, None)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    return np.array([(w * rr).sum() / w.sum(), (w * cc).sum() / w.sum()])


win = (40, 216, 60, 200)
for xs in (130.0, 130.5, 131.0, 131.5):
    # y sweeps: fixed zd, varying yd (use three zd rows)
    res_y = []
    for zd in (-95.0, 0.0, 95.0):
        idx = np.where((a[:, 0] == xs) & (a[:, 4] == zd) & (a[:, 3] != 0) | ((a[:, 0] == xs) & (a[:, 4] == zd) & (np.abs(a[:, 1] + 0.4) < 1e-6)))[0]
        idx = idx[np.argsort(a[idx, 3])]
        sh = [xcorr_shift(load(i), load(j), win) for i, j in zip(idx[:-1], idx[1:])]
        sh = np.array(sh)
        dys = np.diff(a[idx, 1]); dyd = np.diff(a[idx, 3])
        res_y.append((sh, dys, dyd))
    sh = np.vstack([r[0] for r in res_y]); dys = np.concatenate([r[1] for r in res_y]); dyd = np.concatenate([r[2] for r in res_y])
    ok = (np.abs(dys - 2.2) < 0.05) & (np.abs(dyd - 19) < 0.01)
    drow = np.median(sh[ok, 0]); dcol = np.median(sh[ok, 1])
    Mp = (19 + drow * PIX) / 2.2; Mm = (19 - drow * PIX) / 2.2
    print(f"xs={xs}: y-sweep per step: drow={drow:+.3f} px (std {sh[ok,0].std():.3f}), dcol={dcol:+.3f} px  -> M(s=+1)={Mp:.4f}  M(s=-1)={Mm:.4f}  n={ok.sum()}")
    # z sweeps: fixed yd, varying zd
    res = []
    for yd in (-95.0, 0.0, 95.0):
        idx = np.where((a[:, 0] == xs) & (a[:, 3] == yd) & (a[:, 4] != 0) | ((a[:, 0] == xs) & (a[:, 3] == yd) & (np.abs(a[:, 2] + 3.75) < 1e-6)))[0]
        idx = idx[np.argsort(a[idx, 4])]
        s2 = [xcorr_shift(load(i), load(j), win) for i, j in zip(idx[:-1], idx[1:])]
        res.append((np.array(s2), np.diff(a[idx, 2]), np.diff(a[idx, 4])))
    sh = np.vstack([r[0] for r in res]); dzs = np.concatenate([r[1] for r in res]); dzd = np.concatenate([r[2] for r in res])
    ok = (np.abs(dzs - 2.2) < 0.05) & (np.abs(dzd - 19) < 0.01)
    drow = np.median(sh[ok, 0]); dcol = np.median(sh[ok, 1])
    print(f"        z-sweep per step: drow={drow:+.3f} px, dcol={dcol:+.3f} px (std {sh[ok,1].std():.3f}) -> M(+)={(19 + dcol*PIX)/2.2:.4f}  M(-)={(19 - dcol*PIX)/2.2:.4f}  n={ok.sum()}")
