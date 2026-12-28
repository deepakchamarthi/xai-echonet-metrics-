"""Evaluate an explicitly supplied dataset and fixed checkpoint."""

import argparse
import json
import math
import os
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import pandas as pd
import torch

from .attribution import GradCAM, IGMaps, input_tensor, make_model, map_series
from .data import EchoNet, file_hash, validation_subsets
from .metrics import bdi, frame_scores, normalize, similarity


def prepare_jobs(data, mode, seed):
    roster, ig, temporal = validation_subsets(data.cohort, seed)
    if mode == 'main':
        return data.cohort
    if mode == 'ig':
        return ig
    if mode == 'ig-benchmark':
        return ig.head(6)
    if mode == 'weights':
        return roster
    return temporal


def score_frames(base, indices, annotations, reference, radius):
    rows = [dict(source_frame=int(f), phase=annotations[f][1],
                 **frame_scores(h, annotations[f][0], f, reference, radius))
            for f, h in zip(indices, base) if f in annotations]
    usable = pd.DataFrame([row for row in rows if row['valid']])
    mean = (usable.drop(columns=['source_frame', 'valid']).mean(numeric_only=True).to_dict()
            if len(usable) else {})
    mean.update(eligible_frames=len(rows), evaluable_frames=len(usable),
                spatial_exclusion=('NO_TRACING_IN_INPUT' if not rows else
                                   'INVALID_MATCHED_MAP' if usable.empty else ''))
    return mean, rows


def append(store, key, row):
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, np.generic):
            value = value.item()
        return None if isinstance(value, float) and not math.isfinite(value) else value

    payload = json.dumps(clean(row), allow_nan=False)
    with store:
        store.execute('INSERT INTO scores VALUES (?, ?)', (key, payload))


def init_store(path, manifest):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS manifest (payload TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            previous = db.execute('SELECT payload FROM manifest').fetchone()
            payload = json.dumps(manifest, sort_keys=True)
            if previous is None:
                db.execute('INSERT INTO manifest VALUES (?)', (payload,))
            elif previous[0] != payload:
                raise ValueError('Use a new output directory for a different run configuration')
    except Exception:
        db.close()
        raise
    return db


def export(store, output):
    rows = [json.loads(payload) for (payload,) in store.execute('SELECT payload FROM scores ORDER BY rowid')]
    frames = []
    for row in rows:
        for frame in row.pop('frames', []):
            frames.append({k:row[k] for k in ('video_id','split','condition','seed','stride','radius')} | frame)
    pd.DataFrame(rows).to_csv(output/'scores.csv', index=False)
    if frames:
        pd.DataFrame(frames).to_csv(output/'frames.csv', index=False)


def benchmark(model, frames, device):
    x = input_tensor(frames, device)
    maps, rows = {}, []
    for steps in (32, 64, 128):
        method = IGMaps(model, steps, batch=8)
        raw, prediction = method(x)
        maps[steps] = normalize(raw[0])
        rows.append({'steps':steps, 'prediction':float(prediction[0]),
                     'ig_completeness_relative':method.relative_residual,
                     'ig_completeness_abs_ef':method.absolute_residual})
    for row in rows[:-1]:
        steps = row['steps']
        row['cosine_to_double'] = similarity(maps[steps], maps[2*steps])[0]
    return rows


def jobs_for_video(mode, row):
    if mode == 'temporal':
        return [(stride, np.arange(row.anchor % stride, row.anchor % stride + 32*stride, stride))
                for stride in (1, 2, 3)]
    return [(1, np.arange(32))]


def inference(store, data, roster, mode, state, device, seeds, tolerance):
    cam_model = make_model(state, device)
    cam = GradCAM(cam_model)
    ig_model = (make_model(state, device, separable=True)
                if mode in ('ig','ig-benchmark') else None)
    ig = IGMaps(ig_model, 128, 8) if mode == 'ig' else None
    arms = [('trained', 0, cam)]
    if mode == 'ig':
        arms.append(('integrated_gradients',0,ig))
    if mode == 'weights':
        arms.extend((condition, seed, None) for condition in ('head','layer4_head','full_random') for seed in seeds)
    done = {key for key, in store.execute('SELECT id FROM scores')}
    try:
        for row in roster.itertuples(index=False):
            video_jobs = jobs_for_video(mode, row)
            radii = (0,1,2,3) if tolerance else (2,)
            id_prefix = f'{row.split}|{row.video_id}'
            if mode == 'ig-benchmark':
                identifiers = [f'{id_prefix}|{steps}' for steps in (32,64,128)]
            else:
                identifiers = [f'{id_prefix}|{stride}|{condition}|{seed}|{r}'
                               for stride,_ in video_jobs for condition,seed,_ in arms for r in radii]
            if all(key in done for key in identifiers):
                continue
            common = set(video_jobs[0][1]).intersection(*(g for _,g in video_jobs))
            all_annotations = data.annotations(row.video_id)
            annotations = {f:a for f,a in all_annotations.items() if f in common}
            base = dict(video_id=row.video_id, split=row.split, stratum=row.stratum, ef_true=row.ef_true,
                        directly_annotated_frames=len(all_annotations))
            try:
                all_frames = data.frames(row.video_id, range(max(max(g) for _,g in video_jobs)+1))
            except (ValueError, cv2.error):
                for key in identifiers:
                    if key not in done:
                        failed = dict(base, input_exclusion='UNREADABLE_OR_SHORT_VIDEO')
                        if mode == 'ig-benchmark':
                            failed['steps'] = int(key.rsplit('|', 1)[-1])
                        else:
                            _, stride, condition, seed, radius = key.rsplit('|', 4)
                            failed.update(stride=int(stride), condition=condition, seed=int(seed),
                                          radius=int(radius), eligible_frames=len(annotations),
                                          evaluable_frames=0, spatial_exclusion='INPUT_UNAVAILABLE')
                        append(store, key, failed)
                continue
            if mode == 'ig-benchmark':
                for key, report in zip(identifiers, benchmark(ig_model, all_frames, device)):
                    if key not in done:
                        append(store, key, base | report)
                continue
            for stride, indices in video_jobs:
                reference = None
                for condition, seed, method in arms:
                    task = f'{id_prefix}|{stride}|{condition}|{seed}'
                    if all(f'{task}|{r}' in done for r in radii) and condition != 'trained':
                        continue
                    transient = method is None
                    if transient:
                        method = GradCAM(make_model(state, device, condition, seed))
                    try:
                        maps, pred, extra = map_series(method, all_frames[indices], device, row.video_id)
                    finally:
                        if transient:
                            method.close()
                    cosine, pearson = (1.,1.) if reference is None else similarity(maps[0], reference)
                    if condition == 'trained':
                        reference = maps[0]
                    for radius in radii:
                        if f'{task}|{radius}' in done:
                            continue
                        scores, frames = score_frames(maps[0], indices, annotations,
                                                      reference=mode=='main', radius=radius)
                        if not all_annotations:
                            scores['spatial_exclusion'] = 'NO_TRACING'
                        result = dict(base, stride=stride, condition=condition, seed=seed, radius=radius,
                                      input_exclusion='',
                                      bdi=bdi(maps), prediction=pred, mae_ef=abs(pred-row.ef_true),
                                      cosine=cosine, pearson=pearson, frames=frames)
                        append(store, f'{task}|{radius}', result | scores | extra)
    finally:
        cam.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['main','ig','ig-benchmark','weights','temporal'])
    parser.add_argument('--data', type=Path, required=True, help='Authorized EchoNet-Dynamic root')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/evaluation.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','cuda'])
    parser.add_argument('--mask-tolerance', action='store_true', help='Report final dilation radii 0, 1, 2 and 3 in main mode')
    args = parser.parse_args()
    if args.mask_tolerance and args.mode != 'main':
        parser.error('--mask-tolerance is only supported in main mode')
    device = args.device or ('cpu' if args.mode == 'weights' else 'cuda')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if file_hash(args.checkpoint) != config['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the configured predictor')
    data = EchoNet(args.data, config['dataset_sha256'])
    roster = prepare_jobs(data, args.mode, config['cohort_seed'])
    expected_size = {'main':2565,'weights':200,'ig':50,'ig-benchmark':6,'temporal':40}[args.mode]
    if len(roster) != expected_size:
        raise ValueError('Unexpected cohort size')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = dict(protocol=config, mode=args.mode, device=device, tolerance=args.mask_tolerance,
                    torch=torch.__version__)
    args.output.mkdir(parents=True, exist_ok=True)
    db = init_store(args.output/'evaluation.sqlite3', manifest)
    try:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model']
        inference(db, data, roster, args.mode, state, device, config['weight_seeds'], args.mask_tolerance)
        export(db, args.output)
    finally:
        db.close()


if __name__ == '__main__':
    main()
