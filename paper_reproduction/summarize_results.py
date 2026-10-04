"""Regenerate compact paper tables and figures only from frozen experiment CSVs."""
import sys,pathlib,json,hashlib,argparse
sys.dont_write_bytecode=True
import numpy as np,pandas as pd,yaml
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_localization import sha

def main(config_path):
    cfg=yaml.safe_load(pathlib.Path(config_path).read_text());q=pathlib.Path(cfg['paths']['output_dir']);w=pathlib.Path(config_path).parent.parent;r=w/'Review_Materials';fig=r/'q3q4_figures';fig.mkdir(exist_ok=True)
    for p,h in cfg['freeze_hashes'].items():assert sha(p)==h,p
    parts=[pd.read_csv(q/f'{s}_results.csv') for s in ['val','test']];results=pd.concat(parts,ignore_index=True)
    cohort=pd.read_csv(cfg['paths']['cohort_file']);assert not results.duplicated(['split','video_id']).any()
    assert set(zip(results.split,results.video_id))==set(zip(cohort.split,cohort.video_id))
    frames=pd.concat([pd.read_csv(q/f'{s}_frame_metrics.csv') for s in ['val','test']],ignore_index=True)
    validframes=frames[frames.frame_status=='EVALUABLE']
    for k in cfg['metrics']['thresholds']:
        t=int(k*100);assert (validframes[f'support_count_{t}']==int(np.ceil(12544*k))).all()
    assert results.loc[results.status!='EVALUABLE','mass_inside_lv'].isna().all()
    tags=['mass_inside_lv','iou_10','iou_20','iou_30'];rows=[];denoms=[]
    for split in ['val','test']:
        allrows=results[results.split==split];a=allrows[allrows.status=='EVALUABLE'];n=len(a);assert n>0
        eligible=allrows.precheck_status=='ELIGIBLE'
        denoms.append({'split':split,'predictor_cohort_n':len(allrows),'annotation_eligible_n':int(eligible.sum()),'final_evaluable_n':n,'matched_annotation_n':int(allrows.loc[eligible,'matched_annotations'].sum()),'evaluable_annotation_n':int(a.evaluable_annotations.sum()),'degenerate_cam_frames_n':int(((frames.split==split)&(frames.frame_status=='NOT_EVALUABLE_DEGENERATE_CAM')).sum()),'not_evaluable_outside_input_n':int((allrows.precheck_status=='NOT_EVALUABLE_NO_ANNOTATION_IN_INPUT').sum()),'other_exclusions_n':int((~eligible&(allrows.precheck_status!='NOT_EVALUABLE_NO_ANNOTATION_IN_INPUT')).sum()),'evaluable_fraction':n/len(allrows),'cohort_mean_reference_ef':float(allrows.ef_reference.mean()),'evaluable_mean_reference_ef':float(a.ef_reference.mean())})
        rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']+(0 if split=='val' else 1));idx=rng.integers(0,n,size=(cfg['statistics']['bootstrap_replicates'],n))
        for tag in tags:
            o=a[tag].to_numpy(float);nu=a[f'null_{tag}'].to_numpy(float);d=o-nu
            assert np.isfinite(o).all() and np.isfinite(nu).all();assert ((o>=0)&(o<=1+1e-12)&(nu>=0)&(nu<=1+1e-12)).all()
            ob=o[idx].mean(1);nb=nu[idx].mean(1);db=d[idx].mean(1)
            tolerance=cfg['statistics']['zero_difference_tolerance'];wins=int((d>tolerance).sum());losses=int((d<-tolerance).sum());ties=n-wins-losses
            primary=tag in ['mass_inside_lv','iou_20'];p=binomtest(wins,wins+losses,.5).pvalue if primary and wins+losses else np.nan
            sd=d.std(ddof=1)
            rows.append({'split':split,'metric':tag,'primary_endpoint':primary,'n_videos':n,'n_annotations':int(a.evaluable_annotations.sum()),'observed_mean':float(o.mean()),'observed_ci_low':float(np.quantile(ob,.025)),'observed_ci_high':float(np.quantile(ob,.975)),'observed_sd':float(o.std(ddof=1)),'observed_median':float(np.median(o)),'observed_q25':float(np.quantile(o,.25)),'observed_q75':float(np.quantile(o,.75)),'observed_zero_n':int((o==0).sum()),'null_mean':float(nu.mean()),'null_ci_low':float(np.quantile(nb,.025)),'null_ci_high':float(np.quantile(nb,.975)),'paired_mean_difference':float(d.mean()),'difference_ci_low':float(np.quantile(db,.025)),'difference_ci_high':float(np.quantile(db,.975)),'paired_difference_sd':float(sd),'paired_cohen_dz':float(d.mean()/sd) if sd>0 else np.nan,'positive_difference_n':wins,'negative_difference_n':losses,'tied_difference_n':ties,'positive_difference_fraction':wins/(wins+losses) if wins+losses else np.nan,'exact_sign_test_p':p,'holm_adjusted_p':np.nan})
    summary=pd.DataFrame(rows)
    for split in ['val','test']:
        ids=summary.index[(summary.split==split)&summary.primary_endpoint].tolist();ids=sorted(ids,key=lambda i:summary.loc[i,'exact_sign_test_p']);prior=0.
        for rank,i in enumerate(ids):
            v=min(1,float(summary.loc[i,'exact_sign_test_p'])*(len(ids)-rank));prior=max(prior,v);summary.loc[i,'holm_adjusted_p']=prior
    results.sort_values(['split','video_id']).to_csv(r/'q3q4_reconstruction_results.csv',index=False,float_format='%.17g')
    summary.to_csv(r/'q3q4_reconstruction_summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(denoms).to_csv(r/'q3q4_reconstruction_denominators.csv',index=False,float_format='%.17g')
    frames.to_csv(q/'all_frame_metrics.csv',index=False,float_format='%.17g')
    pd.concat([pd.read_csv(q/f'{s}_null_shifts.csv') for s in ['val','test']]).to_csv(q/'all_null_shifts.csv',index=False)

    # Two standalone figures: primary paired localization and fixed sensitivity.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    f,axes=plt.subplots(1,2,figsize=(8.5,3.7),constrained_layout=True)
    colors={'val':'#245b83','test':'#98522c'}
    for ax,tag,label in zip(axes,['mass_inside_lv','iou_20'],['Attribution mass inside LV','IoU at top 20%']):
        for i,split in enumerate(['val','test']):
            a=results[(results.split==split)&(results.status=='EVALUABLE')];obs=a[tag].to_numpy(float);nu=a[f'null_{tag}'].to_numpy(float)
            xs=[i*3,i*3+1];jitter=np.random.default_rng(cfg['random_seed']+i).uniform(-.1,.1,len(a))
            for j in range(len(a)):ax.plot(np.array(xs)+jitter[j],[obs[j],nu[j]],color=colors[split],alpha=.10,lw=.5)
            ax.scatter(xs[0]+jitter,obs,s=8,color=colors[split],alpha=.35);ax.scatter(xs[1]+jitter,nu,s=8,color=colors[split],alpha=.35)
            sr=summary[(summary.split==split)&(summary.metric==tag)].iloc[0]
            for x,prefix in zip(xs,['observed','null']):
                mean=sr[f'{prefix}_mean'];lo=sr[f'{prefix}_ci_low'];hi=sr[f'{prefix}_ci_high'];ax.errorbar(x,mean,yerr=[[mean-lo],[hi-mean]],color='black',fmt='s',ms=4,capsize=3,zorder=5)
        ax.set_xticks([0,1,3,4],['Val\nObserved','Val\nNull','Test\nObserved','Test\nNull']);ax.set_ylabel(label);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
    for ext in ['png','pdf']:f.savefig(fig/f'Figure1_primary_localization.{ext}',dpi=300)
    plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(7.6,3.5),sharey=True,constrained_layout=True)
    for ax,split in zip(axes,['val','test']):
        a=summary[(summary.split==split)&summary.metric.str.startswith('iou_')].copy();a['budget']=a.metric.str.split('_').str[-1].astype(int);a=a.sort_values('budget')
        for prefix,style,label in [('observed','-o','Observed'),('null','--s','Translated-mask null')]:
            means=a[f'{prefix}_mean'].to_numpy();lo=a[f'{prefix}_ci_low'].to_numpy();hi=a[f'{prefix}_ci_high'].to_numpy();ax.errorbar(a.budget,means,yerr=[means-lo,hi-means],fmt=style,color=colors[split] if prefix=='observed' else '#555555',capsize=3,label=label)
        ax.set_title(f'{"Validation" if split=="val" else "Available test"}, n={int(a.n_videos.iloc[0])}');ax.set_xticks([10,20,30]);ax.set_xlabel('Attribution budget (%)');ax.grid(axis='y',alpha=.2);ax.set_ylim(bottom=0)
    axes[0].set_ylabel('IoU');axes[1].legend(frameon=False,fontsize=8)
    for ext in ['png','pdf']:f.savefig(fig/f'Figure2_threshold_sensitivity.{ext}',dpi=300)
    plt.close(f)
    tables='# Verified tables for the V3 manuscript\n\nGenerated from q3q4_reconstruction_results.csv under the frozen protocol. All localization quantities are conditional on frame-matched evaluability.\n\n'
    tables+='## Table 1. Cohort and evaluability\n\n'+pd.DataFrame(denoms).to_markdown(index=False)+'\n\n'
    primary=summary[summary.primary_endpoint][['split','metric','n_videos','observed_mean','null_mean','paired_mean_difference','difference_ci_low','difference_ci_high','paired_cohen_dz','positive_difference_fraction','exact_sign_test_p','holm_adjusted_p']]
    tables+='## Table 2. Primary localization and matched spatial control\n\n'+primary.to_markdown(index=False,floatfmt='.6g')+'\n\n'
    tables+='Exact sign-test p-values concern the sign/median tendency of video-level differences; bootstrap intervals concern the paired mean. The control averages 100 area-/shape-preserving translations per video on the full image grid. Threshold sensitivity is descriptive and is plotted in Figure 2. Neither table supports causal faithfulness or external clinical validity.\n'
    (r/'q3q4_reconstruction_tables.md').write_text(tables,encoding='utf-8')
    (q/'summary_generation.json').write_text(json.dumps({'result_sha256':sha(r/'q3q4_reconstruction_results.csv'),'summary_sha256':sha(r/'q3q4_reconstruction_summary.csv'),'config_sha256':sha(config_path),'code_sha256':sha(__file__),'denominators':denoms,'primary':primary.to_dict('records')},indent=2))
    print(json.dumps({'denominators':denoms,'primary':primary.to_dict('records')},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();main(a.config)
