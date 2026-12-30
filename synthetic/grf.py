"""Gaussian random fields on a regular grid by circulant embedding (fast Fourier transform)."""
import numpy as np
from scipy import fft


def spherical(h):
    return np.where(h < 1, 1 - 1.5 * h + 0.5 * h ** 3, 0.0)


def gaussian_field(shape, spacing, ranges, rng):
    """One stationary field with mean 0, variance 1 and a spherical correlogram, float32, shape (nz, ny, nx).
    spacing: cell sizes (dz, dy, dx); ranges: (vertical, along y, along x). Negative eigenvalues are set to zero."""
    size = [fft.next_fast_len(int(n + np.ceil(r / d)) + 1) for n, d, r in zip(shape, spacing, ranges)]
    lags = [np.minimum(np.arange(m), m - np.arange(m)) * d / r for m, d, r in zip(size, spacing, ranges)]
    h = np.sqrt(lags[0][:, None, None] ** 2 + lags[1][None, :, None] ** 2 + lags[2][None, None, :] ** 2)
    eigenvalues = np.maximum(fft.fftn(spherical(h)).real, 0)
    noise = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    field = fft.fftn(np.sqrt(eigenvalues / np.prod(size)) * noise)
    return field.real[tuple(slice(0, n) for n in shape)].astype(np.float32)
