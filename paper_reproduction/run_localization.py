"""One frozen frame-matched EchoNet Grad-CAM localization experiment.

Run from a frozen YAML with --phase validation, test, or verify. No training,
historical custom metrics, or old processed masks are imported.
"""
import os,sys,pathlib,json,hashlib,argparse,time,importlib.util
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np,pandas as pd,torch,cv2,yaml
import torch.nn.functional as F
from skimage.draw import polygon

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def official_mask(group,shape=(112,112)):
    a=group[['X1','Y1','X2','Y2']].to_numpy(float)
    if len(a)<3 or not np.isfinite(a).all():raise ValueError('invalid_polygon_coordinates')
    xx=np.concatenate((a[1:,0],a[1:,2][::-1]))
    yy=np.concatenate((a[1:,1],a[1:,3][::-1]))
    rr,cc=polygon(np.rint(yy).astype(np.int64),np.rint(xx).astype(np.int64),shape)
    m=np.zeros(shape,np.uint8);m[rr,cc]=1
    if not m.any():raise ValueError('empty_official_polygon')
    return m

def read_first32(path):
    cap=cv2.VideoCapture(str(path));frames=[]
    for i in range(32):
        ok,f=cap.read()
        if not ok:break
        if f.shape[:2]!=(112,112):raise ValueError('unexpected_raw_resolution')
        frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames)!=32:raise ValueError('fewer_than_32_real_frames')
    return np.stack(frames).astype(np.uint8)

def input_tensor(a,device):
    # Preserve verified predictor's CPU division before transfer to CUDA.
    return (torch.from_numpy(a).float()[None,None]/255.).to(device)

def normalize_positive(h):
    h=np.maximum(np.asarray(h,dtype=np.float64),0)
    if not np.isfinite(h).all() or h.sum()<=0:return None
    if h.max()==h.min():return None
    return h/h.sum()

def support(h,k):
    n=int(np.ceil(float(k)*h.size));flat=h.ravel()
    # Stable descending ranking resolves ties by ascending raster index.
    ranks=np.argsort(-flat,kind='stable');e=np.zeros(flat.size,np.uint8);e[ranks[:n]]=1
    return e.reshape(h.shape)

def mass(h,m):return float(np.sum(h*m,dtype=np.float64))
def iou(e,m):
    inter=int(np.count_nonzero(e&m));union=int(np.count_nonzero(e|m))
    return inter/union if union else np.nan

def allowed_translations(masks):
    union=np.any(np.stack(masks),axis=0);yy,xx=np.nonzero(union)
    return [(dy,dx) for dy in range(-int(yy.min()),112-int(yy.max()))
                    for dx in range(-int(xx.min()),112-int(xx.max())) if (dy,dx)!=(0,0)]

def translate(m,dy,dx):
    yy,xx=np.nonzero(m);a=np.zeros_like(m)
    assert np.all((yy+dy>=0)&(yy+dy<112)&(xx+dx>=0)&(xx+dx<112))
    a[yy+dy,xx+dx]=1;assert a.sum()==m.sum()
    return a

def video_seed(seed,split,vid):
    return int.from_bytes(hashlib.sha256(f'{seed}|{split}|{vid}|translated_mask'.encode()).digest()[:8],'little')

def evaluate_maps(cams,masks,frames,shifts,thresholds):
    obs=[];null=[];fr=[]
    for frame,m in zip(frames,masks):
        h=normalize_positive(cams[frame])
        if h is None:
            fr.append({'source_frame':frame,'frame_status':'NOT_EVALUABLE_DEGENERATE_CAM'})
            continue
        es=[support(h,k) for k in thresholds]
        oo=[mass(h,m)]+[iou(e,m) for e in es]
        nn=[]
        for dy,dx in shifts:
            mm=translate(m,int(dy),int(dx));nn.append([mass(h,mm)]+[iou(e,mm) for e in es])
        obs.append(oo);null.append(nn)
        r={'source_frame':frame,'frame_status':'EVALUABLE','mass_inside_lv':oo[0],'null_mass_inside_lv':float(np.mean(nn,axis=0)[0]),'mask_area_px':int(m.sum()),'positive_saliency_pixels':int(np.count_nonzero(h))}
        for j,k in enumerate(thresholds):
            tag=int(k*100);r[f'iou_{tag}']=oo[j+1];r[f'null_iou_{tag}']=float(np.mean(nn,axis=0)[j+1]);r[f'support_count_{tag}']=int(es[j].sum());r[f'selected_zero_saliency_{tag}']=int(np.count_nonzero(es[j]&(h==0)))
        fr.append(r)
    if not obs:return None,None,fr
    return np.mean(obs,axis=0),np.mean(null,axis=0),fr

class GradCAM:
    def __init__(self,model):
        self.model=model;self.activation=None
        self.handle=model.backbone.layer2[1].conv2.register_forward_hook(self._hook)
    def _hook(self,module,inputs,out):self.activation=out;out.retain_grad()
    def __call__(self,x):
        self.model.zero_grad(set_to_none=True);pred,_=self.model(x)
        pred.sum().backward();a=self.activation;g=a.grad
        weights=g.mean((2,3,4),keepdim=True)
        raw=torch.relu((weights*a).sum(1,keepdim=True))
        assert tuple(raw.shape)==(1,1,16,28,28),raw.shape
        up=F.interpolate(raw,size=(32,112,112),mode='trilinear',align_corners=False)
        return raw[0,0].detach().cpu().numpy(),up[0,0].detach().cpu().numpy(),float(pred[0].detach().cpu())

def selfcheck():
    h=np.arange(1,12545,dtype=float).reshape(112,112);h=h/h.sum();m=np.zeros_like(h,np.uint8);m[20:40,30:55]=1
    assert abs(mass(h,np.ones_like(m))-1)<1e-12
    assert mass(h,np.zeros_like(m))==0
    e=support(h,.2);assert iou(e,e)==1 and iou(e,1-e)==0
    for k in [.1,.2,.3]:assert support(h,k).sum()==int(np.ceil(12544*k))
    assert support(np.zeros((112,112)),.2).ravel()[:2509].all()
    assert normalize_positive(np.zeros((112,112))) is None
    assert normalize_positive(np.ones((112,112))) is None
    for dy,dx in allowed_translations([m])[::100]:assert translate(m,dy,dx).sum()==500
    # Temporal coordinate check for align_corners=False.
    z=torch.arange(16,dtype=torch.float32)[None,None,:,None,None]
    out=F.interpolate(z,size=(32,1,1),mode='trilinear',align_corners=False)[0,0,:,0,0].numpy()
    expected=np.clip((np.arange(32)+.5)*16/32-.5,0,15)
    assert np.array_equal(out,expected)
    print('Equation, budget, translation and temporal interpolation checks passed.',flush=True)

def run(cfg,phase):
    q=pathlib.Path(cfg['paths']['output_dir']);q.mkdir(parents=True,exist_ok=True)
    for p,h in cfg['freeze_hashes'].items():assert sha(p)==h,('Frozen artifact changed',p)
    torch.manual_seed(cfg['random_seed']);torch.cuda.manual_seed_all(cfg['random_seed']);np.random.seed(cfg['random_seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    assert sha(cfg['checkpoint']['path'])==cfg['checkpoint']['sha256']
    device=cfg['compute']['device'];assert device=='cuda' and torch.cuda.is_available()
    spec=importlib.util.spec_from_file_location('frozen_model',cfg['paths']['model_source']);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    model=mod.EFRegressor().to(device);ck=torch.load(cfg['checkpoint']['path'],map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model'],strict=True);model.eval();cam=GradCAM(model)
    cohort=pd.read_csv(cfg['paths']['cohort_file']);frames=pd.read_csv(cfg['paths']['frame_ledger']);tr=pd.read_csv(cfg['dataset']['volume_tracings'])
    tr['video_id']=tr.FileName.str.replace('.avi','',regex=False)
    th=cfg['metrics']['thresholds'];tags=['mass_inside_lv']+[f'iou_{int(k*100)}' for k in th]
    splits=['val'] if phase in ['validation','smoke'] else ['test']
    if phase=='verify':splits=['val','test']
    if phase=='test':assert (q/'validation_completed.json').exists(),'Validation must pass before test execution'
    results=[];frame_results=[];shifts_rows=[];start=time.time()
    for split in splits:
        sub=cohort[cohort.split==split]
        if phase=='smoke':sub=pd.concat([sub[sub.precheck_status=='ELIGIBLE'].head(3),sub[sub.precheck_status!='ELIGIBLE'].head(1)])
        if phase=='verify':
            original=pd.read_csv(q/f'{split}_results.csv');ids=original.loc[original.status=='EVALUABLE','video_id'].iloc[np.linspace(0,(original.status=='EVALUABLE').sum()-1,10,dtype=int)].tolist();sub=sub[sub.video_id.isin(ids)]
        for _,r in sub.iterrows():
            row=r.to_dict();row['status']=r.precheck_status;row['evaluable_annotations']=0
            for tag in tags:row[tag]=np.nan;row['null_'+tag]=np.nan;row['difference_'+tag]=np.nan
            if r.precheck_status!='ELIGIBLE':results.append(row);continue
            a=read_first32(r.raw_video_path);assert array_sha(a)==r.input_array_sha256
            assert sha(r.raw_video_path)==r.raw_video_sha256
            ff=frames[(frames.video_id==r.video_id)&(frames.frame_status=='MATCHED')];anns=ff.source_frame.astype(int).tolist()
            mm=[]
            for _,f in ff.iterrows():
                g=tr[(tr.video_id==r.video_id)&(tr.Frame==f.source_frame)];m=official_mask(g)
                assert array_sha(m)==f.mask_sha256;mm.append(m)
            choices=allowed_translations(mm);assert choices
            vs=video_seed(cfg['random_seed'],split,r.video_id);rng=np.random.default_rng(vs)
            shifts=[choices[i] for i in rng.integers(0,len(choices),size=cfg['null_control']['replicates'])]
            raw,cams,pred=cam(input_tensor(a,device))
            assert abs(pred-r.verified_predictor_prediction)<=cfg['quality_checks']['predictor_absolute_tolerance']
            observed,null,fr=evaluate_maps(cams,mm,anns,shifts,th)
            row.update(fresh_predictor_prediction=pred,predictor_abs_difference=abs(pred-r.verified_predictor_prediction),null_seed=vs,null_legal_translations=len(choices),matched_annotations=len(anns),evaluable_annotations=sum(f['frame_status']=='EVALUABLE' for f in fr))
            for f in fr:f.update(video_id=r.video_id,split=split);frame_results.append(f)
            if observed is None:row['status']='NOT_EVALUABLE_DEGENERATE_CAM'
            else:
                row['status']='EVALUABLE'
                for j,tag in enumerate(tags):row[tag]=float(observed[j]);row['null_'+tag]=float(null[:,j].mean());row['difference_'+tag]=row[tag]-row['null_'+tag]
            for j,(dy,dx) in enumerate(shifts):shifts_rows.append({'split':split,'video_id':r.video_id,'replicate':j,'dy':dy,'dx':dx})
            if phase not in ['smoke','verify']:
                cache=q/'maps'/split;cache.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(cache/f'{r.video_id}.npz',native_cam=raw,input_cam=cams,source_frames=np.arange(32),annotation_frames=np.array(anns),reference_masks=np.stack(mm),translation_shifts=np.array(shifts),null_replicate_values=null if null is not None else np.empty((0,4)),prediction=np.array(pred))
            results.append(row)
            if len([z for z in results if z['status']=='EVALUABLE'])%20==0:print(phase,split,'processed',len(results),'elapsed',round(time.time()-start,1),flush=True)
        df=pd.DataFrame(results);df=df[df.split==split]
        if phase=='verify':
            merged=df.merge(original,on=['split','video_id'],suffixes=('_repeat','_original'))
            delta={tag:float(abs(merged[f'{tag}_repeat']-merged[f'{tag}_original']).max()) for tag in tags+[f'null_{t}' for t in tags]}
            assert max(delta.values())<=cfg['quality_checks']['metric_absolute_tolerance'],delta
            (q/f'{split}_repeat_verification.json').write_text(json.dumps({'n':len(df),'max_absolute_differences':delta,'passed':True},indent=2))
            continue
        prefix='smoke' if phase=='smoke' else split
        df.to_csv(q/f'{prefix}_results.csv',index=False,float_format='%.17g')
        pd.DataFrame([f for f in frame_results if f['split']==split]).to_csv(q/f'{prefix}_frame_metrics.csv',index=False,float_format='%.17g')
        pd.DataFrame([f for f in shifts_rows if f['split']==split]).to_csv(q/f'{prefix}_null_shifts.csv',index=False)
        if phase!='smoke':(q/f'{"validation" if split=="val" else "test"}_completed.json').write_text(json.dumps({'phase':phase,'split':split,'frozen_config_sha256':sha(cfg['paths']['config_file']),'result_sha256':sha(q/f'{split}_results.csv'),'cohort_n':len(df),'evaluable_n':int((df.status=='EVALUABLE').sum()),'elapsed_seconds':time.time()-start},indent=2))
    cam.handle.remove()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--phase',choices=['selfcheck','smoke','validation','test','verify'],required=True);args=ap.parse_args()
    cfg=yaml.safe_load(pathlib.Path(args.config).read_text());selfcheck()
    if args.phase!='selfcheck':run(cfg,args.phase)
