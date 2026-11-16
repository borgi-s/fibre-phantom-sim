"""Sub-pixel scan-position refinement by Fourier shift (port of notebook cell 68).

The frequency mesh is divided by voxel_size=(1e-6,1e-6), so a shift parameter s moves the
image by s / 1e-6 pixels of the oversampled sinogram (s = k * 1e-6 is k pixels). The
oversampled (356,356) result is cropped [50:-50, 50:-50] to (256,256).
Device follows the input tensor.
"""
from __future__ import annotations

import torch


def create_freq_mesh(voxel_size, shape, device=None):
    u = torch.fft.fftfreq(shape[1], device=device)
    v = torch.fft.fftfreq(shape[0], device=device)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    vv = vv / voxel_size[0]
    uu = uu / voxel_size[1]
    return uu, vv


def sino_fourier_shift(inputprobe, shift_amount_vert=0, shift_amount_hor=0, slab_thickness=1,
                       voxel_size=(1e-6, 1e-6)):
    probe_F = torch.fft.fft2(inputprobe)
    xx, yy = create_freq_mesh(voxel_size, (probe_F.size(0), probe_F.size(1)), device=probe_F.device)
    m1 = torch.exp(-1j * 2 * torch.pi * (xx * shift_amount_hor + yy * shift_amount_vert))
    probe_shifted = torch.real(torch.fft.ifft2(probe_F * m1))
    return probe_shifted[50:-50, 50:-50]


def position_refinement(sino_in, sino_out_size, shifts_vert, shifts_hor):
    sino_out = torch.zeros(tuple(sino_out_size), device=sino_in.device)
    for n1 in range(sino_out.size(1)):
        sino_out[:, n1, :] = sino_fourier_shift(sino_in[:, n1, :], shift_amount_vert=shifts_vert[n1],
                                                shift_amount_hor=shifts_hor[n1], slab_thickness=1,
                                                voxel_size=(1e-6, 1e-6))
    return sino_out
