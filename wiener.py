import numpy as np
from skimage.metrics import peak_signal_noise_ratio as _psnr
from blur import psf_to_otf

K_GRID = np.logspace(-6, 0, 25)

DEFAULT_K = {
    "motion":   {"none": 1e-6, "low": 0.02, "medium": 0.05, "high": 0.1,  "sp": 0.1},
    "gaussian": {"none": 1e-6, "low": 0.01, "medium": 0.02, "high": 0.05, "sp": 0.05},
}


def default_K(blur, noise):
    return DEFAULT_K[blur][noise]


def wiener_filter(g, psf, K=0.01):
    H = psf_to_otf(psf, g.shape)
    G = np.fft.fft2(g)
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return np.clip(np.real(np.fft.ifft2(W * G)), 0.0, 1.0)


def best_K(f, g, psf, grid=K_GRID):
    scores = [_psnr(f, wiener_filter(g, psf, K), data_range=1.0) for K in grid]
    return float(grid[int(np.argmax(scores))])
