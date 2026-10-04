"""Independent post-execution audit of cached maps, masks and CSV equations.

This file checks the frozen experiment; it does not choose or change its protocol.
"""
import os,sys,pathlib,json,hashlib,argparse
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np,pandas as pd,yaml,torch
from skimage.draw import polygon

def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def arrdigest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def main(config,splits):
    cfg=yaml.safe_load(pathlib.Path(config).read_text());q=pathlib.Path(cfg['paths']['output_dir'])
    assert digest(config)=='9f1d91e096924b419f0821d9b1fbdab65ca022e556d651f0c776ce5b05c89d6b'
    for p,h in cfg['freeze_hashes'].items():assert digest(p)==h,p
    assert digest(cfg['checkpoint']['path'])==cfg['checkpoint']['sha256']
    cohort=pd.read_csv(cfg['paths']['cohort_file']);ledger=pd.read_csv(cfg['paths']['frame_ledger'])
    traces=pd.read_csv(cfg['dataset']['volume_tracings']);traces['video_id']=traces.FileName.str.replace('.avi','',regex=False)
    assert set(cohort[cohort.split=='val'].video_id).isdisjoint(cohort[cohort.split=='test'].video_id)
    report={'config_sha256':digest(config),'splits':{},'maximum_metric_absolute_difference':0.,'maximum_interpolation_absolute_difference':0.}
    for split in splits:
        df=pd.read_csv(q/f'{split}_results.csv');co=cohort[cohort.split==split]
        assert len(df)==len(co) and set(df.video_id)==set(co.video_id) and not df.video_id.duplicated().any()
        assert df.loc[df.status!='EVALUABLE',['mass_inside_lv','iou_10','iou_20','iou_30']].isna().all().all()
        elig=df[df.precheck_status=='ELIGIBLE'];nframes=0;zero_selected={10:0,20:0,30:0}
        for _,row in elig.iterrows():
            z=np.load(q/'maps'/split/f'{row.video_id}.npz',allow_pickle=False)
            assert np.array_equal(z['source_frames'],np.arange(32))
            native=z['native_cam'];cams=z['input_cam'];assert native.shape==(16,28,28) and cams.shape==(32,112,112)
            interpolated=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None],size=(32,112,112),mode='trilinear',align_corners=False)[0,0].numpy()
            idiff=float(abs(interpolated-cams).max());report['maximum_interpolation_absolute_difference']=max(report['maximum_interpolation_absolute_difference'],idiff)
            assert np.allclose(interpolated,cams,rtol=1e-5,atol=1e-9)
            lf=ledger[(ledger.video_id==row.video_id)&(ledger.frame_status=='MATCHED')]
            assert np.array_equal(z['annotation_frames'],lf.source_frame.astype(int).to_numpy())
            masks=[]
            for j,(_,fr) in enumerate(lf.iterrows()):
                f=int(fr.source_frame);assert 0<=f<32 and f==int(fr.input_frame_position)
                u=float(np.clip((f+.5)/2-.5,0,15));assert abs(u-fr.cam_time_coordinate)<1e-12
                t=traces[(traces.video_id==row.video_id)&(traces.Frame==f)]
                x=np.rint(np.r_[t.X1.to_numpy()[1:],t.X2.to_numpy()[1:][::-1]]).astype(int)
                y=np.rint(np.r_[t.Y1.to_numpy()[1:],t.Y2.to_numpy()[1:][::-1]]).astype(int)
                rr,cc=polygon(y,x,(112,112));m=np.zeros((112,112),np.uint8);m[rr,cc]=1
                assert np.array_equal(m,z['reference_masks'][j]) and arrdigest(m)==fr.mask_sha256
                masks.append(m)
            yy,xx=np.nonzero(np.any(masks,axis=0))
            placements=[(dy,dx) for dy in range(-int(yy.min()),112-int(yy.max())) for dx in range(-int(xx.min()),112-int(xx.max())) if dy or dx]
            seed=int.from_bytes(hashlib.sha256(f"{cfg['random_seed']}|{split}|{row.video_id}|translated_mask".encode()).digest()[:8],'little')
            expected=np.array([placements[i] for i in np.random.default_rng(seed).integers(0,len(placements),100)])
            assert np.array_equal(expected,z['translation_shifts'])
            observed=[];null=[]
            for f,m in zip(z['annotation_frames'],masks):
                h=np.maximum(cams[int(f)].astype(np.float64),0)
                if h.sum()<=0 or h.max()==h.min():continue
                nframes+=1;h/=h.sum();ranking=np.argsort(-h.ravel(),kind='stable');supports=[]
                for k in [.1,.2,.3]:
                    e=np.zeros(12544,bool);e[ranking[:int(np.ceil(k*12544))]]=True;e=e.reshape(112,112);supports.append(e)
                    zero_selected[int(k*100)]+=int(np.count_nonzero(e&(h==0)))
                def metrics(mm):
                    b=mm.astype(bool)
                    return [float(h[b].sum())]+[float(np.logical_and(e,b).sum()/np.logical_or(e,b).sum()) for e in supports]
                observed.append(metrics(m));rep=[]
                my,mx=np.nonzero(m)
                for dy,dx in expected:
                    assert ((my+dy>=0)&(my+dy<112)&(mx+dx>=0)&(mx+dx<112)).all()
                    shifted=np.zeros((112,112),bool);shifted[my+dy,mx+dx]=True;assert shifted.sum()==m.sum()
                    rep.append(metrics(shifted))
                null.append(rep)
            assert len(observed)==int(row.evaluable_annotations)
            if not observed:assert row.status=='NOT_EVALUABLE_DEGENERATE_CAM';continue
            oo=np.mean(observed,axis=0);nn=np.mean(null,axis=0)
            assert np.allclose(nn,z['null_replicate_values'],rtol=0,atol=1e-12)
            for j,tag in enumerate(['mass_inside_lv','iou_10','iou_20','iou_30']):
                for prefix,value in [('',oo[j]),('null_',nn[:,j].mean()),('difference_',oo[j]-nn[:,j].mean())]:
                    diff=abs(value-row[prefix+tag]);report['maximum_metric_absolute_difference']=max(report['maximum_metric_absolute_difference'],float(diff));assert diff<=1e-10
        report['splits'][split]={'cohort_n':len(df),'annotation_eligible_n':len(elig),'evaluable_n':int((df.status=='EVALUABLE').sum()),'evaluable_annotation_n':nframes,'selected_zero_saliency_pixels_across_frames':zero_selected,'status_counts':df.status.value_counts().to_dict()}
    report['passed']=True
    out=q/('independent_audit_'+('_'.join(splits))+'.json');out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--splits',nargs='+',default=['val','test']);a=p.parse_args();main(a.config,a.splits)
