import numpy as np
import cv2


def _to_u8(img):
    return np.clip(np.round(np.clip(img, 0, 1) * 255), 0, 255).astype(np.uint8)

def apply_histogram_equalization(img):
    return cv2.equalizeHist(_to_u8(img)).astype(np.float64) / 255.0

def apply_clahe(img, clip_limit=2.0, tile_grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(_to_u8(img)).astype(np.float64) / 255.0

SHARPEN_KERNEL = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]], dtype=np.float64)


def apply_sharpening(img):
    return np.clip(cv2.filter2D(np.clip(img, 0, 1), -1, SHARPEN_KERNEL), 0, 1)
