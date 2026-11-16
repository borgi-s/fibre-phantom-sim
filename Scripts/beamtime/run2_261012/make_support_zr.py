"""Restrict a support to the cube depth found by shift-and-add refocusing.

The automatic outline from a first CG pass finds the cube's sides well but not its
entry / exit faces (limited angles smear structure along the beam). The refocus stack
(07_refocus_stacks.py) puts the cube between -564 and +432 um along the beam (relative
to the commanded plane, SDD 1124.46). Depth scales with SDD at fixed M.
Volume: nz voxels of vox um centred at depth_off.
usage: make_support_zr.py <support.npz in> <out.npz> <sdd> [nz vox_um depth_off_um [front_um back_um]]
front/back default to run 1 (-564, +432 at SDD 1124.46); run 2 passes its own refocus plateau.
"""
import sys

import numpy as np

src, dst, sdd = sys.argv[1], sys.argv[2], float(sys.argv[3])
nz, vox, off = (int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 4 else (650, 2.0, -66.0)
k = sdd / 1124.46
front, back = (float(sys.argv[7]), float(sys.argv[8])) if len(sys.argv) > 8 else (-564.0, 432.0)
front, back = front * k, back * k
z0 = int(round(nz / 2 + (front - off) / vox))
z1 = int(round(nz / 2 + (back - off) / vox))
s = np.load(src)["support"].copy()
foot = s.max(axis=0)
s[:] = 0
s[z0:z1] = foot
np.savez_compressed(dst, support=s, z0=z0, z1=z1)
print(dst, "z", z0, z1, "thickness um", (z1 - z0) * vox, "footprint", foot.mean())
