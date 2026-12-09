"""Hand-crafted features for the classical models (HOG + colour + LBP), as in Phase 1."""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def handcrafted(rgb: np.ndarray, size: int = 128) -> np.ndarray:
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h = hog(grey, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hist = np.concatenate([np.histogram(hsv[..., c], bins=32, range=(0, 256 if c else 180))[0] for c in range(3)])
    hist = hist / hist.sum() * 3
    f = img.reshape(-1, 3).astype(np.float32) / 255.0
    stats = np.concatenate([f.mean(0), f.std(0)])
    lbp = local_binary_pattern(grey, P=8, R=1, method="uniform")
    lbph = np.histogram(lbp, bins=10, range=(0, 10))[0].astype(np.float32)
    lbph /= lbph.sum()
    return np.concatenate([h, hist, stats, lbph]).astype(np.float32)   # 1764+96+6+10 = 1876
