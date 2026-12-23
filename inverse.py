import numpy as np
from skimage.metrics import peak_signal_noise_ratio as _psnr
from blur import psf_to_otf

EPS_GRID = np.logspace(-4, 0, 25)


def inverse_filter(g, psf, mode="naive", eps=0.1, radius=30):
    H = psf_to_otf(psf, g.shape)
    G = np.fft.fft2(g)

    if mode == "naive":
        Hs = np.where(np.abs(H) < 1e-12, 1e-12, H)
        F = G / Hs
    elif mode == "threshold":
        keep = np.abs(H) >= eps
        F = np.where(keep, G / np.where(keep, H, 1.0), 0.0)
    elif mode == "radius":
        rows, cols = g.shape
        u = np.fft.fftfreq(rows) * rows
        v = np.fft.fftfreq(cols) * cols
        D = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
        keep = (D <= radius) & (np.abs(H) > 1e-8)
        F = np.where(keep, G / np.where(keep, H, 1.0), 0.0)
    else:
        raise ValueError("mode must be 'naive', 'threshold' or 'radius'")

    return np.clip(np.real(np.fft.ifft2(F)), 0.0, 1.0)


def best_eps(f, g, psf, grid=EPS_GRID):
    scores = [_psnr(f, inverse_filter(g, psf, "threshold", eps=e), data_range=1.0) for e in grid]
    return float(grid[int(np.argmax(scores))])
