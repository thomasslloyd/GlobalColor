"""Colour measurement.

All averaging and clustering is done in Oklab, a perceptual colour space:
equal distances there look like roughly equal colour differences to the
eye, so a mean is the colour a person would call "in between" rather than
the muddy result of averaging raw RGB values.

Oklab axes: L = lightness (0 black .. 1 white), a = green(-)..red(+),
b = blue(-)..yellow(+). Chroma = sqrt(a^2 + b^2) is how colourful it is.
"""

import cv2
import numpy as np

from . import config

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def srgb_to_oklab(rgb):
    """rgb: array (..., 3) of 0-255 sRGB values. Returns Oklab floats."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(linear @ _M1.T)
    return lms @ _M2.T


def oklab_to_srgb(lab):
    """lab: array (..., 3) of Oklab. Returns 0-255 sRGB ints (clipped)."""
    lms = (np.asarray(lab, dtype=np.float64) @ _M2_INV.T) ** 3
    linear = np.clip(lms @ _M1_INV.T, 0.0, 1.0)
    c = np.where(linear <= 0.0031308, linear * 12.92,
                 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.clip(np.round(c * 255), 0, 255).astype(int)


def to_hex(lab):
    r, g, b = oklab_to_srgb(lab)
    return '#%02x%02x%02x' % (r, g, b)


def chroma(lab):
    lab = np.asarray(lab)
    return np.hypot(lab[..., 1], lab[..., 2])


def analyse_pixels(lab):
    """Mean colour, colourfulness and dominant-colour palette of Oklab pixels."""
    k = min(config.PALETTE_SIZE, len(lab))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(lab.astype(np.float32), k, None, criteria,
                                    3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=k) / len(lab)
    order = np.argsort(-shares)
    return {
        'mean': lab.mean(axis=0).tolist(),
        'chroma': float(chroma(lab).mean()),
        'palette': [{'lab': centres[i].astype(float).tolist(),
                     'share': float(shares[i])} for i in order],
    }


def analyse_image(bgr):
    """Measure one street-level image (OpenCV BGR array).

    Colour is measured in the middle band of the frame (see config); the
    exposure figures used by the night/over-exposure filter are measured
    over the whole frame.
    """
    lab = srgb_to_oklab(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    lightness = lab[..., 0]
    h = bgr.shape[0]
    band = lab[int(h * config.BAND_TOP):int(h * config.BAND_BOTTOM)].reshape(-1, 3)

    result = analyse_pixels(band)
    result['exposure'] = {
        'mean': float(lightness.mean()),
        'dark': float((lightness < 0.2).mean()),
        'bright': float((lightness > 0.95).mean()),
        'spread': float(lightness.std()),
    }
    return result


def exposure_problem(result):
    """Why an image is unusable ('night', 'overexposed', 'blank'), or None."""
    e = result['exposure']
    if e['spread'] < config.MIN_LIGHTNESS_SPREAD:
        return 'blank'
    if e['mean'] < config.MIN_MEAN_LIGHTNESS or e['dark'] > config.MAX_DARK_FRACTION:
        return 'night'
    if e['bright'] > config.MAX_BRIGHT_FRACTION:
        return 'overexposed'
    return None


def weighted_kmeans(points, weights, k, iterations=30, seed=0):
    """Small weighted k-means. Returns (centres, total weight per centre)."""
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    k = min(k, len(np.unique(points, axis=0)))
    rng = np.random.default_rng(seed)

    # k-means++ style start: heavy points first, then points far from those.
    centres = [points[np.argmax(weights)]]
    while len(centres) < k:
        d2 = np.min([((points - c) ** 2).sum(axis=1) for c in centres], axis=0)
        p = d2 * weights
        centres.append(points[rng.choice(len(points), p=p / p.sum())])
    centres = np.array(centres)

    for _ in range(iterations):
        d2 = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        new = centres.copy()
        for j in range(k):
            m = labels == j
            if weights[m].sum() > 0:
                new[j] = np.average(points[m], axis=0, weights=weights[m])
        if np.allclose(new, centres, atol=1e-6):
            break
        centres = new

    totals = np.array([weights[labels == j].sum() for j in range(k)])
    return centres, totals


# How strongly the character palette favours saturated colours. A colour's
# pixel share is multiplied by (CHROMA_FLOOR + its chroma), so greys still
# count but vivid colours count for more.
CHROMA_FLOOR = 0.02


def summarise_cell(image_results):
    """Combine the per-image results of one map cell.

    Returns:
      average  - mean colour of the cell (mean of image means, Oklab)
      chroma   - mean colourfulness
      palette  - "character" colours: clusters of the images' dominant
                 colours, weighted towards saturated ones
    """
    means = np.array([r['mean'] for r in image_results])
    average = means.mean(axis=0)

    points, weights = [], []
    for r in image_results:
        for p in r['palette']:
            points.append(p['lab'])
            weights.append(p['share'] * (CHROMA_FLOOR + chroma(np.array(p['lab']))))
    centres, totals = weighted_kmeans(points, weights, config.PALETTE_SIZE)
    order = [i for i in np.argsort(-totals) if totals[i] > 0]
    total = totals.sum()

    return {
        'average': average.tolist(),
        'chroma': float(np.mean([r['chroma'] for r in image_results])),
        'palette': [{'lab': centres[i].tolist(), 'weight': float(totals[i] / total)}
                    for i in order],
    }
