"""Read the authorized EchoNet-Dynamic export and derive evaluation cohorts."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.draw import polygon


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def seed_for(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def read_frames(path, indices):
    indices = list(indices)
    needed = set(indices)
    capture = cv2.VideoCapture(str(path))
    frames = {}
    try:
        for i in range(max(needed) + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError('UNREADABLE_OR_SHORT_VIDEO')
            if i in needed:
                if frame.shape[:2] != (112, 112):
                    raise ValueError('UNEXPECTED_VIDEO_RESOLUTION')
                frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()
    return np.stack([frames[i] for i in indices])


def cavity_mask(group):
    points = group[['X1', 'Y1', 'X2', 'Y2']].to_numpy(float)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('Invalid tracing polygon coordinates')
    x = np.r_[points[1:, 0], points[1:, 2][::-1]]
    y = np.r_[points[1:, 1], points[1:, 3][::-1]]
    rows, cols = polygon(np.rint(y).astype(int), np.rint(x).astype(int), (112, 112))
    mask = np.zeros((112, 112), np.uint8)
    mask[rows, cols] = 1
    if not mask.any():
        raise ValueError('Empty tracing polygon')
    return mask


class EchoNet:
    def __init__(self, root, hashes):
        self.root = Path(root)
        for name in ('FileList.csv', 'VolumeTracings.csv'):
            if file_hash(self.root / name) != hashes[name]:
                raise ValueError(f'{name} differs from the configured dataset version')
        tr = pd.read_csv(self.root / 'VolumeTracings.csv')
        tr['video_id'] = tr.FileName.str.removesuffix('.avi')
        self.tracings = {vid: list(group.groupby('Frame', sort=False))
                         for vid, group in tr.groupby('video_id', sort=False)}
        data = pd.read_csv(self.root / 'FileList.csv')
        data = data.loc[data.Split.isin(['VAL', 'TEST'])].rename(columns={
            'FileName': 'video_id', 'EF': 'ef_true', 'NumberOfFrames': 'source_total_frames'})
        data['split'] = data.Split.str.lower()
        data['stratum'] = np.select([data.ef_true < 40, data.ef_true <= 50], ['<40', '40-50'], '>50')
        data['matched'] = data.video_id.map(
            lambda vid: tuple(int(f) for f, _ in self.tracings.get(vid, []) if 0 <= int(f) < 32))
        self.cohort = data.sort_values(['split', 'video_id']).reset_index(drop=True)

    def annotations(self, video_id):
        groups = self.tracings.get(video_id, [])
        return {int(frame): (cavity_mask(group), ('ES', 'ED')[i] if len(groups) == 2 else 'unknown')
                for i, (frame, group) in enumerate(groups)}

    def frames(self, video_id, indices):
        return read_frames(self.root / 'Videos' / f'{video_id}.avi', indices)


def validation_subsets(cohort, seed=20261222):
    val = cohort[cohort.split == 'val']
    traced = val[val.matched.map(bool)]
    untraced = val[~val.matched.map(bool)]
    quotas = untraced.groupby('stratum').size() * (200 - len(traced)) / len(untraced)
    sizes = np.floor(quotas).astype(int)
    for band in (quotas-sizes).sort_values(ascending=False).index[:200-len(traced)-sizes.sum()]:
        sizes[band] += 1
    rng = np.random.default_rng(seed)
    roster = pd.concat([traced] + [group.iloc[rng.choice(len(group), sizes[band], False)]
                                   for band, group in untraced.groupby('stratum')])
    roster = roster.iloc[rng.permutation(len(roster))].reset_index(drop=True)
    temporal = traced.assign(anchor=traced.matched.map(min))
    temporal = temporal[temporal.source_total_frames > 93 + temporal.anchor % 3]
    temporal = temporal.iloc[rng.permutation(len(temporal))[:40]]
    return roster, roster[roster.matched.map(bool)].head(50), temporal
