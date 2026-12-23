import numpy as np
import cv2

def gaussian_psf(size=15, sigma=3.0):
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return psf / psf.sum()


def motion_psf(length=15, angle=30.0):
    size = length if length % 2 == 1 else length + 1
    psf = np.zeros((size, size), dtype=np.float64)
    psf[size // 2, :] = 1.0                       
    rot = cv2.getRotationMatrix2D((size // 2, size // 2), angle, 1.0)
    psf = cv2.warpAffine(psf, rot, (size, size), flags=cv2.INTER_LINEAR)
    return psf / psf.sum()


def psf_to_otf(psf, shape):
    padded = np.zeros(shape, dtype=np.float64)
    ph, pw = psf.shape
    padded[:ph, :pw] = psf
    padded = np.roll(padded, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


def apply_blur(img, psf):
    H = psf_to_otf(psf, img.shape)
    blurred = np.real(np.fft.ifft2(np.fft.fft2(img) * H))
    return np.clip(blurred, 0.0, 1.0)

BLUR_PRESETS = {
    "motion":   lambda: motion_psf(length=15, angle=30.0),
    "gaussian": lambda: gaussian_psf(size=15, sigma=3.0),
}
