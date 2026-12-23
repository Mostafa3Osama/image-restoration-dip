import numpy as np


def add_gaussian_noise(img, sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0.0, sigma, img.shape), 0.0, 1.0)


def add_salt_pepper_noise(img, amount=0.02, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape)
    out[mask < amount / 2] = 0.0                      
    out[(mask >= amount / 2) & (mask < amount)] = 1.0  
    return out


def add_poisson_noise(img, peak=100.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.poisson(img * peak) / peak, 0.0, 1.0)

NOISE_LEVELS = {"low": 0.01, "medium": 0.03, "high": 0.06}
