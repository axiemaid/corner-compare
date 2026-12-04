"""
Corner Morphology — extract print-level features from card corner images.

Input: aligned 1200×1200 image (from corner-align)
Output: morphology fingerprint (NCC similarity + Hu moments + stroke stats)

The card corner contains:
- Inner art border (decorative frame, identical across cards in a set)
- Card code (printed text, e.g. C15)
- Halftone artwork (surrounding card art)
- Physical card edge (bottom of frame)

Features extracted per region:
1. Art border corner — NCC + Hu moments (print run fingerprint)
2. Card code — NCC + stroke stats (code printing quality)
3. Overall ink density and uniformity

Usage:
    python3 morph.py <aligned.png> [--output morph.json]
"""

import numpy as np
import cv2
import json
import os

# Corner-aligned frame is 1200×1200
# Border corner anchor at (360, 900) — 30% from top, centered horizontally
# Art border occupies roughly the upper 60% of the frame
# Card code sits just inside the art border, around 40-55% height
# Physical card edge is in the bottom 25%

# Region definitions in the 900×900 aligned frame
REGIONS = {
    'full':       (0, 1200, 0, 1200),      # entire frame
    'art_border': (300, 1000, 200, 1100),  # art border around anchor (360,900)
    'code':       (450, 650, 700, 1100),   # card code below/right of border
    'artwork':    (400, 800, 300, 900),    # halftone artwork inside border
    'card_edge':  (0, 300, 900, 1200),    # physical card edge (left/bottom)
}


def extract_black(aligned_bgr):
    """LAB inversion: L channel inverted = ink density. Contrast stretch."""
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float64)
    black = 255.0 - lab[:, :, 0]
    lo, hi = np.percentile(black, [1, 99])
    if hi - lo > 1:
        black = np.clip((black - lo) / (hi - lo) * 255.0, 0, 255)
    return black.astype(np.uint8)


def extract_morphology(aligned_bgr, black_channel=None):
    """
    Extract morphological features from card corner regions.

    Args:
        aligned_bgr: (900, 900, 3) BGR — aligned corner image
        black_channel: optional (1200, 1200) — pre-extracted black channel

    Returns:
        dict with per-region features:
            hu_moments: 7 Hu moment shape descriptors (log scale)
            stroke_width: median stroke width in pixels
            density: ink density in region
            ink_mean: mean ink intensity
            ink_cv: coefficient of variation of ink intensity
            crops: dict of region crops (for NCC comparison)
    """
    if black_channel is None:
        black = extract_black(aligned_bgr)
    else:
        black = black_channel

    result = {
        'regions': {},
        'crops': {},
    }

    for region_name, (y0, y1, x0, x1) in REGIONS.items():
        crop = black[y0:y1, x0:x1]
        result['crops'][region_name] = crop.astype(np.float64)

        # Threshold to isolate ink
        _, binary = cv2.threshold(crop, 128, 255, cv2.THRESH_BINARY)

        # Find largest contour
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            result['regions'][region_name] = None
            continue

        largest = max(contours, key=cv2.contourArea)
        m = cv2.moments(largest)
        hu = cv2.HuMoments(m).flatten()
        hu_log = (-np.sign(hu) * np.log10(np.abs(hu) + 1e-10)).tolist()

        # Bounding box
        ys, xs = np.where(binary > 0)
        if len(xs) == 0:
            result['regions'][region_name] = None
            continue
        bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = bx1 - bx0, by1 - by0
        aspect = float(bw) / float(bh) if bh > 0 else 0.0

        roi = binary[by0:by1, bx0:bx1]
        density = float(np.count_nonzero(roi)) / float(roi.size) if roi.size > 0 else 0.0

        # Stroke width via distance transform
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        ink_dists = dist[binary > 0]
        stroke_width = float(2 * np.median(ink_dists)) if len(ink_dists) > 0 else 0.0

        # Ink uniformity
        ink_vals = crop[binary > 0]
        ink_mean = float(ink_vals.mean()) if len(ink_vals) > 0 else 0.0
        ink_std = float(ink_vals.std()) if len(ink_vals) > 0 else 0.0
        ink_cv = ink_std / (ink_mean + 1e-8)

        result['regions'][region_name] = {
            'hu_moments': hu_log,
            'aspect': aspect,
            'density': density,
            'stroke_width': stroke_width,
            'ink_mean': ink_mean,
            'ink_cv': ink_cv,
            'bbox': [bx0, by0, bx1, by1],
            'crop_size': [bw, bh],
        }

    return result


def _ncc(a, b):
    """Single NCC computation between two equal-shaped float arrays."""
    na = (a - a.mean()) / (a.std() + 1e-8)
    nb = (b - b.mean()) / (b.std() + 1e-8)
    return float(np.mean(na * nb))


def best_ncc(a, b, angle_range=2.0, angle_step=0.1):
    """
    NCC with rotational refinement.

    Rotates image B across -angle_range to +angle_range in angle_step increments,
    returns the highest NCC found and the best angle.
    """
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = cv2.resize(a, (w, h))
        b = cv2.resize(b, (w, h))

    h, w = b.shape
    best_val = -2.0
    best_angle = 0.0

    # Try 0° first
    val = _ncc(a, b)
    if val > best_val:
        best_val = val
        best_angle = 0.0

    # Try rotations
    angles = np.arange(-angle_range, angle_range + angle_step, angle_step)
    for angle in angles:
        if angle == 0.0:
            continue
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        b_rot = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        val = _ncc(a, b_rot)
        if val > best_val:
            best_val = val
            best_angle = angle

    return best_val, best_angle


def compare_morphology(feat_a, feat_b, region='art_border'):
    """
    Compare two morphology feature sets for a specific region.

    Args:
        feat_a, feat_b: dicts from extract_morphology
        region: which region to compare ('art_border', 'code', 'artwork', 'full')

    Returns:
        {
            'ncc': float — best NCC after rotational refinement (-1 to 1)
            'best_angle': float — rotation that maximized NCC
            'ncc_raw': float — NCC without rotation
            'hu_distance': float — Euclidean distance between Hu vectors
            'stroke_width_diff': float
            'density_diff': float
        }
    """
    a = feat_a['crops'].get(region)
    b = feat_b['crops'].get(region)

    if a is None or b is None:
        return None

    # Raw NCC
    ncc_raw = _ncc(a, b)

    # Best NCC with rotation
    ncc_best, best_angle = best_ncc(a, b, angle_range=2.0, angle_step=0.1)

    # Hu moment distance
    ra = feat_a['regions'].get(region)
    rb = feat_b['regions'].get(region)
    hu_dist = None
    stroke_diff = None
    density_diff = None

    if ra and rb:
        hu_a = np.array(ra['hu_moments'])
        hu_b = np.array(rb['hu_moments'])
        hu_dist = float(np.sqrt(np.sum((hu_a - hu_b) ** 2)))
        stroke_diff = abs(ra['stroke_width'] - rb['stroke_width'])
        density_diff = abs(ra['density'] - rb['density'])

    return {
        'ncc': ncc_best,
        'best_angle': best_angle,
        'ncc_raw': ncc_raw,
        'hu_distance': hu_dist,
        'stroke_width_diff': stroke_diff,
        'density_diff': density_diff,
    }


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 morph.py <aligned.png> [--output morph.json]")
        sys.exit(1)

    inp = sys.argv[1]
    img = cv2.imread(inp)
    if img is None:
        print(f"Error: cannot read {inp}")
        sys.exit(1)

    feat = extract_morphology(img)

    # Print summary per region
    for region_name in REGIONS:
        r = feat['regions'].get(region_name)
        if r is None:
            print(f"\n{region_name}: no features")
            continue
        print(f"\n{region_name}:")
        print(f"  Hu moments: {['%.3f' % h for h in r['hu_moments'][:4]]}")
        print(f"  Aspect:     {r['aspect']:.3f}")
        print(f"  Density:    {r['density']:.3f}")
        print(f"  Stroke:     {r['stroke_width']:.1f}px")
        print(f"  Ink mean:   {r['ink_mean']:.1f}")
        print(f"  Ink CV:     {r['ink_cv']:.3f}")

    # Save
    out = None
    for i, a in enumerate(sys.argv):
        if a == '--output' and i + 1 < len(sys.argv):
            out = sys.argv[i + 1]
    if not out:
        out = os.path.splitext(inp)[0] + '-morph.json'

    # Strip crops for JSON
    json_feat = {
        'regions': feat['regions'],
    }
    with open(out, 'w') as f:
        json.dump(json_feat, f, indent=2)
    print(f"\nSaved: {out}")
