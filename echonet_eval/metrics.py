"""Spatial localization, spatial references, and map sensitivity."""

import cv2
import numpy as np
from scipy.special import softmax

from .data import array_hash, seed_for

METRICS = ('lfor', 'acs', 'fwiou', 'bdi')


def normalize_frame(frame):
    heat = cv2.GaussianBlur(np.power(np.maximum(frame, 0), .6), (9, 9), 1.5)
    lo, hi = float(heat.min()), float(heat.max())
    return (heat-lo)/(hi-lo) if hi > lo else heat


def normalize(volume):
    return np.stack([normalize_frame(frame) for frame in volume])


def valid_frames(volume):
    flat = volume.reshape(len(volume), -1)
    return np.isfinite(flat).all(axis=1) & (flat.max(axis=1) > flat.min(axis=1))


def regions(raw, radius=2):
    def kernel(r):
        return np.ones((2*r+1, 2*r+1), np.uint8)

    raw = raw.astype(np.uint8, copy=False)
    ring = cv2.dilate(raw, kernel(10)) & (1-cv2.erode(raw, kernel(5)))
    return cv2.dilate(ring, kernel(radius)), cv2.dilate(raw, kernel(radius))


def exact_support(heat, fraction=.20):
    flat = heat.ravel()
    chosen = np.argsort(-flat, kind='stable')[:int(np.ceil(fraction*flat.size))]
    mask = np.zeros(flat.size, dtype=bool)
    mask[chosen] = True
    return mask.reshape(heat.shape)


def coverage(support, region):
    return float(np.count_nonzero(support & region) / region.sum()) if region.any() else np.nan


def weighted_iou(heat, support, region):
    if not region.any():
        return np.nan
    return float(heat[support & region.astype(bool)].sum(dtype=np.float64) /
                 np.count_nonzero(support | region))


def uniform_weighted_reference(pixels, count, area, mean_intensity):
    overlaps = np.arange(max(0, count+area-pixels), min(count, area)+1)
    i = overlaps[:-1]
    ratios = np.log(area-i) + np.log(count-i) - np.log(i+1) - np.log(pixels-area-count+i+1)
    probabilities = softmax(np.r_[0, np.cumsum(ratios)])
    return float(mean_intensity * np.dot(probabilities, overlaps/(count+area-overlaps)))


def translated_reference(heat, support, region, rng):
    yy, xx = np.where(region)
    height, width = region.shape
    shifts = [(dy, dx) for dy in range(-yy.min(), height-yy.max())
              for dx in range(-xx.min(), width-xx.max()) if dy or dx]
    if not shifts:
        return np.nan, np.nan
    counts, weighted = [], []
    for index in rng.choice(len(shifts), min(100, len(shifts)), replace=False):
        dy, dx = shifts[index]
        ids = yy+dy, xx+dx
        taken = support[ids]
        hits = int(taken.sum())
        counts.append(hits/len(yy))
        weighted.append(heat[ids][taken].sum(dtype=np.float64)/(support.sum()+len(yy)-hits))
    return float(np.mean(counts)), float(np.mean(weighted))


def frame_scores(heat, raw, source_frame, references=False, radius=2):
    ring, cavity = regions(raw, radius)
    if not valid_frames(heat[None])[0] or not ring.any() or not cavity.any():
        return {'valid':False}
    s = exact_support(heat)
    n, k = heat.size, int(s.sum())
    row = dict(valid=True, lfor=coverage(s, ring), acs=coverage(s, cavity),
               acs_raw=coverage(s, raw), fwiou=weighted_iou(heat, s, ring),
               acs_ring=coverage(s, ring), fwiou_cavity=weighted_iou(heat, s, cavity),
               zero_selected=int(np.count_nonzero(s & (heat == 0))),
               selected_fraction=k/n)
    if references:
        if radius == 2:
            rng = np.random.default_rng(seed_for(f'20261222|{source_frame}|{array_hash(raw)}'))
            row['translated_lfor'], row['translated_fwiou'] = translated_reference(heat, s, ring, rng)
            row['translated_acs'], _ = translated_reference(heat, s, cavity, rng)
        row.update(null_lfor=k/n, null_acs=k/n,
                   null_fwiou=uniform_weighted_reference(n, k, int(ring.sum()), heat[s].mean(dtype=np.float64)))
    return row


def perturbations(video_id):
    rng = np.random.default_rng(seed_for(f'42|{video_id}|roll'))
    draw = (0, 0, 0)
    while not any(draw):
        draw = (int(rng.integers(-1, 2)), int(rng.integers(-2, 3)), int(rng.integers(-2, 3)))
    return [draw, (0, -1, 2), (1, 0, 0)]


def bdi(volumes):
    if len(volumes) != 4:
        raise ValueError('Expected original and three shifted maps')
    if not all(valid_frames(volume).all() for volume in volumes):
        return np.nan
    differences = np.abs(volumes[0]-volumes[1:])
    return float(differences.mean(axis=(2,3),dtype=np.float64).mean())


def similarity(a, b):
    if not valid_frames(a).all() or not valid_frames(b).all():
        return np.nan, np.nan
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))), float(np.corrcoef(a,b)[0,1])
