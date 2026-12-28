"""Compute video-level summaries and paired comparisons from local scores."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon

from .data import seed_for
from .metrics import METRICS

LABELS = dict(lfor='LFOR', acs='ACS', fwiou='FW-IoU', bdi='BDI', mae_ef='Absolute EF error',
              acs_raw='Raw cavity ACS')


def summary(values, key):
    values = pd.Series(values).dropna().astype(float)
    n = len(values)
    lo, hi = np.nan, np.nan
    if n:
        rng = np.random.default_rng(seed_for('20261227|'+key))
        v = values.to_numpy()
        rng_means = np.concatenate([v[rng.integers(n, size=(250,n))].mean(axis=1) for _ in range(20)])
        lo, hi = np.quantile(rng_means, [.025,.975])
    q1, q3 = values.quantile(.25), values.quantile(.75)
    return dict(n=n, mean=values.mean(), median=values.median(), sd=values.std(),
                q1=q1, q3=q3, iqr=q3-q1, ci_low=lo, ci_high=hi)


def paired(table, left, right, family, key):
    a = table[[left,right]].dropna()
    d = a[left]-a[right]
    v = d[d != 0].to_numpy()
    effect = pval = np.nan
    if len(v):
        ranks = rankdata(abs(v))
        effect = float(np.dot(ranks,np.sign(v))/ranks.sum())
        pval = float(wilcoxon(d).pvalue)
    elif len(d):
        effect, pval = 0., 1.
    return dict(family=family, comparison=key, observed_mean=a[left].mean(),
                reference_mean=a[right].mean(), **summary(d,f'{family}|{key}'),
                p_value=pval, rank_biserial=effect)


def holm(table, group='family'):
    if table.empty:
        return table
    table['p_holm'] = np.nan
    for _, part in table.groupby(group):
        pvals = part.p_value.dropna().sort_values()
        table.loc[pvals.index,'p_holm'] = np.minimum(
            1, np.maximum.accumulate(pvals.to_numpy()*np.arange(len(pvals),0,-1)))
    return table


def main_comparisons(scores):
    rows = []
    for (split, radius), s in scores.groupby(['split','radius']):
        for metric in METRICS[:3]:
            for ref in ('null_', 'translated_'):
                if ref+metric in s:
                    rows.append(paired(s, metric, ref+metric, f'{split}|{radius}', ref+metric))
    return holm(pd.DataFrame(rows))


def arm_comparisons(scores, mode):
    endpoints = list(METRICS) + (['acs_raw'] if mode=='ig' else ['mae_ef'])
    data = scores.dropna(subset=['condition']).reindex(columns=['video_id','condition','stride',*endpoints])
    key, control = ('stride',1) if mode=='temporal' else ('condition','trained')
    reference = data.loc[data[key].eq(control)].set_index('video_id')[endpoints]
    rows = []
    for arm, part in data.groupby(key, sort=False):
        if arm == control:
            continue
        observed = part.groupby('video_id', sort=False)[endpoints].mean()
        pairs = observed.join(reference, lsuffix='_arm', rsuffix='_control', how='inner')
        for metric in endpoints:
            family = ('ig50_raw' if metric=='acs_raw' else 'ig50') if mode=='ig' else mode
            label = LABELS[metric] if mode=='ig' else f'{arm} {LABELS[metric]}'
            rows.append(paired(pairs, metric+'_arm', metric+'_control', family, label))
    return holm(pd.DataFrame(rows))


def rank_associations(scores):
    ig = scores[scores.condition.eq('integrated_gradients')].set_index('video_id')
    cam = scores[scores.condition.eq('trained')].set_index('video_id')
    pairs = ig.join(cam, lsuffix='_ig', rsuffix='_cam', how='inner')
    rows = []
    for i,x in enumerate(('ig_completeness_relative','ig_completeness_abs_ef')):
        for j,y in enumerate(METRICS):
            d = (pairs[y+'_ig']-pairs[y+'_cam']).rename('metric_difference')
            a = pd.concat([ig.loc[pairs.index,x],d], axis=1).dropna()
            x_values, y_values = a[x].to_numpy(), a.metric_difference.to_numpy()
            rho = ci_low = ci_high = p = np.nan
            if len(a) >= 3 and a[x].nunique() > 1 and a.metric_difference.nunique() > 1:
                rho = float(rank_correlation(x_values,y_values))
                rng = np.random.default_rng(np.random.SeedSequence([20261229,i,j,2]))
                boot = rng.integers(len(a),size=(5000,len(a)))
                estimates = rank_correlation(x_values[boot],y_values[boot])
                ci_low,ci_high = np.nanquantile(estimates,[.025,.975])
                perms = np.array([rng.permutation(len(a)) for _ in range(19999)])
                null = rank_correlation(x_values,y_values[perms])
                p = (1+np.count_nonzero(abs(null)>=abs(rho)-1e-14))/20000
            rows.append(dict(family='completeness_exploratory', residual=x, metric=y, n=len(a),
                             rho=rho, ci_low=ci_low, ci_high=ci_high, p_value=p))
    return holm(pd.DataFrame(rows))


def rank_correlation(a,b):
    x,y = rankdata(a,axis=-1),rankdata(b,axis=-1)
    x -= x.mean(axis=-1,keepdims=True)
    y -= y.mean(axis=-1,keepdims=True)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (x*y).sum(axis=-1)/np.sqrt((x*x).sum(axis=-1)*(y*y).sum(axis=-1))


def correlations(scores):
    rows = []
    for split, part in scores[scores.radius.eq(2)].groupby('split'):
        for x,y in combinations([*METRICS,'mae_ef'],2):
            a=part[[x,y]].dropna()
            result=spearmanr(a[x],a[y])
            rows.append(dict(family=split, x=x, y=y, n=len(a), rho=result.statistic, p_value=result.pvalue))
    return holm(pd.DataFrame(rows))


def describe(scores, mode):
    fields = ['split','stratum','radius'] if mode=='main' else ['condition','stride','seed']
    rows = []
    for group, part in scores.groupby(fields, dropna=False):
        for endpoint in (*METRICS,'acs_raw','mae_ef','cosine','pearson'):
            if endpoint in part:
                rows.append(dict(zip(fields,group),metric=endpoint,total=len(part),
                                 **summary(part[endpoint],f'{mode}|{group}|{endpoint}')))
    return pd.DataFrame(rows)


def phases(input_frames):
    frames = pd.read_csv(input_frames)
    frames = frames[frames.valid & frames.radius.eq(2)]
    rows = []
    for (split, phase), group in frames.groupby(['split','phase']):
        for metric in ('lfor','acs','acs_raw','fwiou','fwiou_cavity'):
            by_video = group.groupby('video_id')[metric].mean()
            rows.append(dict(split=split,phase=phase,metric=metric,frames=len(group),
                             **summary(by_video,f'{split}|{phase}|{metric}')))
    pairs = []
    for split, group in frames.groupby('split'):
        for metric in ('acs','acs_raw'):
            wide = group.pivot_table(index='video_id', columns='phase', values=metric)
            if {'ES','ED'} <= set(wide.columns):
                pairs.append(paired(wide,'ES','ED',split,f'{metric} ES minus ED'))
    return pd.DataFrame(rows), holm(pd.DataFrame(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['main','ig','weights','temporal'])
    parser.add_argument('--input', type=Path, required=True, help='Directory containing evaluation CSVs')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    scores = pd.read_csv(args.input/'scores.csv')
    if args.mode == 'main':
        phase_summary, phase_paired = phases(args.input/'frames.csv')
        tables = {'comparisons':main_comparisons(scores), 'correlations':correlations(scores),
                  'phases':phase_summary, 'phase_paired':phase_paired}
    else:
        tables = {'comparisons':arm_comparisons(scores,args.mode)}
        if args.mode == 'ig':
            tables['completeness_exploratory'] = rank_associations(scores)
    tables['strata' if args.mode=='main' else 'summary'] = describe(scores,args.mode)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output/f'{name}.csv', index=False)


if __name__ == '__main__':
    main()
