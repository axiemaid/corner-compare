"""
Screen angle extraction — FFT-based halftone screen angle fingerprinting.

Extracts the halftone screen angle from a black channel image.
The screen angle is set by the printing press and identifies the print run.
"""

import numpy as np
import cv2
from scipy.ndimage import maximum_filter


def extract_screen_angle(black_channel, mask=None, viz=False):
    """
    Extract halftone screen angle from black channel via FFT.

    Returns dict with angle (deg, 0-90 mod), period (px), magnitude, snr.
    """
    img = black_channel.astype(np.float64)
    h, w = img.shape

    if mask is not None:
        if mask.shape != img.shape:
            mask = cv2.resize(mask.astype(np.uint8), (w, h)).astype(bool)
        img[~mask] = img[mask].mean() if mask.any() else img.mean()

    img = img - img.mean()
    img *= np.outer(np.hanning(h), np.hanning(w))

    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    cy, cx = h // 2, w // 2
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((y_grid - cy)**2 + (x_grid - cx)**2)

    # Halftone band: periods 20-60px
    min_dist = min(h, w) / 60
    max_dist = min(h, w) / 20
    magnitude[dist_from_center < min_dist] = 0
    magnitude[dist_from_center > max_dist] = 0

    # Find peaks
    local_max = maximum_filter(magnitude, size=20)
    peak_mask = (magnitude == local_max) & (magnitude > magnitude.max() * 0.15)
    peak_coords = np.argwhere(peak_mask)
    peak_vals = magnitude[peak_mask]
    peak_order = np.argsort(-peak_vals)

    best_idx = peak_order[0]
    py, px = peak_coords[best_idx]
    best_angle = np.degrees(np.arctan2((py - cy) / h, (px - cx) / w)) % 90

    # 45° artifact check: if top peak is ~45°, look for a competing non-45° peak
    if 43 <= best_angle <= 47 and len(peak_order) > 1:
        for idx in peak_order[1:]:
            py2, px2 = peak_coords[idx]
            alt_angle = np.degrees(np.arctan2((py2 - cy) / h, (px2 - cx) / w)) % 90
            alt_mag = magnitude[py2, px2]
            if alt_mag > magnitude[py, px] * 0.9 and not (43 <= alt_angle <= 47):
                py, px = py2, px2
                best_angle = alt_angle
                break

    fy = (py - cy) / h
    fx = (px - cx) / w
    freq_r = np.sqrt(fx**2 + fy**2)

    if freq_r < 1e-6:
        angle, period, peak_mag = 0.0, 0.0, 0.0
    else:
        angle = float(best_angle)
        period = 1.0 / freq_r
        peak_mag = magnitude[py, px]

    median_mag = np.median(magnitude[magnitude > 0]) if np.any(magnitude > 0) else 1
    snr = peak_mag / (median_mag + 1e-8)

    result = {'angle': float(angle), 'period': float(period),
              'magnitude': float(peak_mag), 'snr': float(snr)}

    if viz:
        viz_img = _fft_viz(magnitude, (py, px), cy, cx, h, w, angle)
        return result, viz_img
    return result


def _fft_viz(magnitude, peak_idx, cy, cx, h, w, angle):
    mag_log = np.log(magnitude + 1)
    mag_norm = cv2.normalize(mag_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    viz = cv2.resize(mag_norm, (512, 512), interpolation=cv2.INTER_CUBIC)
    viz = cv2.cvtColor(viz, cv2.COLOR_GRAY2BGR)

    py, px = peak_idx
    pk_x = int(px * 512.0 / w)
    pk_y = int(py * 512.0 / h)

    cv2.line(viz, (256, 256), (pk_x, pk_y), (0, 0, 255), 2)
    cv2.circle(viz, (pk_x, pk_y), 8, (0, 255, 0), 2)
    cv2.circle(viz, (256, 256), 4, (255, 0, 0), -1)
    cv2.putText(viz, f"{angle:.1f}°", (pk_x + 12, pk_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return viz


def angular_distance(angle_a, angle_b):
    """Distance mod 90° (halftone rosette symmetry). Returns 0-45°."""
    diff = abs(angle_a - angle_b) % 90
    return min(diff, 90 - diff)
