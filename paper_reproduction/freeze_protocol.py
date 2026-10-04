"""Pre-execution data/config freeze. Does not calculate Grad-CAM outcomes."""
import sys,pathlib,json,hashlib,datetime,shutil
sys.dont_write_bytecode=True
import numpy as np,pandas as pd,yaml,torch,torchvision,cv2,skimage,scipy
from run_localization import sha,array_sha,official_mask,read_first32,allowed_translations

W=pathlib.Path(r'D:\Writing\P5_XAI_EchoNet_VideoModel_Dec25')
B=pathlib.Path(r'D:\Project\XAI\XAI\echonetxai_snalpshot_1')
A=W/'analysis/q3q4_reconstruction';C=W/'configs';R=W/'Review_Materials';Q=W/'publication_q3_final/build/q3q4_reconstruction_v1'
cfg_path=C/'q3q4_reconstruction_v1.yaml'
if cfg_path.exists():raise FileExistsError('Frozen configuration already exists; do not overwrite it')
shutil.copy2(B/'src/models/r2p1d.py',A/'model_recovered.py')
shutil.copy2(W/'publication_q3_final/build/upstream_recovery_2026-10-03/official_echo_loader.py',A/'official_echo_loader_snapshot.py')
cp=B/'results/checkpoints/best.pt';cp_sha=sha(cp)
assert cp_sha=='fe2d4cb465c39f4634b548d31b9f6af8da6e4ec2c47c75022fef69013b8c1771'
fl=pd.read_csv(B/'data/EchoNetDynamic/FileList.csv');fl['video_id']=fl.FileName.str.replace('.avi','',regex=False);fl['split']=fl.Split.str.lower()
meta=pd.read_csv(B/'data/processed_repaired/meta.csv')
co=fl[fl.split.isin(['val','test'])&fl.video_id.isin(meta.video_id)].sort_values(['split','video_id']).copy()
assert len(co[co.split=='val'])==1288 and len(co[co.split=='test'])==1276
for split in ['val','test']:
    co.loc[co.split==split,['video_id','split','EF']].rename(columns={'EF':'ef_reference'}).to_csv(C/f'q3q4_{split}_ids.csv',index=False,float_format='%.17g')
tr=pd.read_csv(B/'data/EchoNetDynamic/VolumeTracings.csv');tr['video_id']=tr.FileName.str.replace('.avi','',regex=False)
grouped={key:g for key,g in tr[tr.video_id.isin(co.video_id)].groupby(['video_id','Frame'],sort=False)}
allframes=tr.groupby('video_id').Frame.unique().to_dict()
pred=pd.read_csv(R/'recovered_predictor_check.csv').set_index('video_id')
cohort=[];ledger=[];precheck_errors=[]
for _,row in co.iterrows():
    vid=row.video_id;split=row.split;anns=sorted(int(f) for f in allframes.get(vid,[]))
    rec={'split':split,'video_id':vid,'ef_reference':float(row.EF),'raw_video_path':str(B/'data/EchoNetDynamic/Videos'/f'{vid}.avi'),'input_source_start':0,'input_source_end':31,'input_source_count':32,'all_annotation_frames':json.dumps(anns),'matched_annotation_count':0,'verified_predictor_prediction':float(pred.loc[vid,'fresh_prediction']),'precheck_status':'NOT_EVALUABLE_NO_ANNOTATION_IN_INPUT'}
    masks=[];matched=[]
    for frame in anns:
        lr={'split':split,'video_id':vid,'source_frame':frame,'input_source_start':0,'input_source_end':31,'frame_status':'NOT_EVALUABLE_OUTSIDE_INPUT'}
        if 0<=frame<32:
            try:
                m=official_mask(grouped[(vid,frame)]);yy,xx=np.nonzero(m);u=(frame+.5)*16/32-.5;uc=float(np.clip(u,0,15));lo=int(np.floor(uc));hi=int(np.ceil(uc))
                lr.update(frame_status='MATCHED',input_frame_position=frame,cam_time_unclamped=u,cam_time_coordinate=uc,cam_lower_index=lo,cam_upper_index=hi,cam_upper_weight=uc-lo,mask_area_px=int(m.sum()),mask_sha256=array_sha(m),mask_bbox_xmin=int(xx.min()),mask_bbox_xmax=int(xx.max()),mask_bbox_ymin=int(yy.min()),mask_bbox_ymax=int(yy.max()))
                masks.append(m);matched.append(frame)
            except Exception as e:lr['frame_status']='EXCLUDED_INVALID_POLYGON';lr['error']=str(e)
        ledger.append(lr)
    rec['matched_annotation_count']=len(matched);rec['matched_annotation_frames']=json.dumps(matched)
    if matched:
        try:
            a=read_first32(rec['raw_video_path']);old=np.load(B/'data/processed_repaired/clips'/f'{vid}.npy',allow_pickle=False)[:32]
            if not np.array_equal(a,old):raise ValueError('raw_first32_not_equal_verified_processed_input')
            shifts=allowed_translations(masks)
            if not shifts:raise ValueError('no_nonidentity_shape_preserving_translation')
            rec.update(precheck_status='ELIGIBLE',input_array_sha256=array_sha(a),raw_video_sha256=sha(rec['raw_video_path']),null_legal_translations=len(shifts))
        except Exception as e:
            rec.update(precheck_status='EXCLUDED_PRECHECK_ERROR',precheck_error=str(e));precheck_errors.append({'split':split,'video_id':vid,'error':str(e)})
    cohort.append(rec)
pd.DataFrame(cohort).to_csv(C/'q3q4_cohort.csv',index=False,float_format='%.17g')
pd.DataFrame(ledger).to_csv(C/'q3q4_frame_eligibility.csv',index=False,float_format='%.17g')
frozen_files=[C/'q3q4_val_ids.csv',C/'q3q4_test_ids.csv',C/'q3q4_cohort.csv',C/'q3q4_frame_eligibility.csv',A/'run_localization.py',A/'model_recovered.py',A/'official_echo_loader_snapshot.py',A/'summarize_results.py',B/'data/EchoNetDynamic/FileList.csv',B/'data/EchoNetDynamic/VolumeTracings.csv',B/'data/processed_repaired/meta.csv',R/'recovered_predictor_check.csv']
cfg={'experiment_id':'q3q4_reconstruction_v1','frozen_at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5,minutes=30))).isoformat(timespec='seconds'),'status':'FROZEN_BEFORE_CAM_EXECUTION','random_seed':20261003,'checkpoint':{'path':str(cp),'sha256':cp_sha,'architecture':'torchvision R(2+1)D18, 1-channel stem, 512->256->1 head with ReLU and dropout .2','epoch':2},'paths':{'config_file':str(cfg_path),'model_source':str(A/'model_recovered.py'),'cohort_file':str(C/'q3q4_cohort.csv'),'frame_ledger':str(C/'q3q4_frame_eligibility.csv'),'validation_ids':str(C/'q3q4_val_ids.csv'),'test_ids':str(C/'q3q4_test_ids.csv'),'output_dir':str(Q/'execution')},'dataset':{'filelist':str(B/'data/EchoNetDynamic/FileList.csv'),'volume_tracings':str(B/'data/EchoNetDynamic/VolumeTracings.csv'),'validation_cohort_n':1288,'available_predictor_test_n':1276,'canonical_test_n':1277,'excluded_test_id':'0X5DD5283AC43CCDD1','frame_indexing':'zero-based CSV Frame directly indexes decoded video','input_rule':'first 32 consecutive real source frames 0..31; no resampling or full-video projection','preprocessing':'raw 112x112 BGR->OpenCV grayscale uint8; torch float32 division by 255 on CPU; input B=1,C=1,T=32,H=W=112','annotation':'X1/Y1 rows [1:] followed by reversed X2/Y2 rows [1:]; np.rint; skimage.draw.polygon; binary LV cavity','short_video_policy':'exclude if fewer than 32 real frames; do not map to padding'},'gradcam':{'target_layer':'backbone.layer2[1].conv2','native_shape':[16,28,28],'target':'scalar predicted EF','channel_weights':'mean output gradient over native T,H,W','activation':'ReLU of weighted feature sum','upsampling':'trilinear to 32x112x112; align_corners=False','temporal_coordinate':'u=clip((input_position+0.5)*16/32-0.5,0,15)','normalization':'per matched frame: positive interpolated CAM divided by its spatial sum','gamma':1.0,'smoothing':'none','zero_or_spatially_constant_cam':'frame not evaluable; report separately; never force a localization score'},'metrics':{'continuous':'attribution mass inside matched LV = sum_p S_p M_p; S=C_+/sum_p C_+','overlap':'standard IoU = |E_k intersect M| / |E_k union M|','thresholds':[.1,.2,.3],'primary_threshold':.2,'support_rule':'exact ceil(k*12544) pixels; descending stable sort, raster-index tie break','aggregation':'mean across valid matched annotated frames within video; then equal-weight video analysis','legacy_metrics':'not imported; no LFOR/ACS/FW-IoU/BDI labels'},'null_control':{'type':'integer translated reference masks','replicates':100,'placement':'uniform over all nonidentity translations keeping the union bounding box of matched masks entirely inside 112x112','geometry':'identical area and shape; no cropping, wraparound or interpolation','pairing':'same dx/dy per replicate for every matched reference frame in a video','seed_derivation':'first 8 SHA256 bytes of seed|split|video_id|translated_mask, little endian; NumPy PCG64','video_null':'mean metric across annotated frames for each replicate, then mean of 100 replicates','restriction':'full image grid, not ultrasound-sector-constrained; report limitation'},'statistics':{'unit':'video; no frame pseudoreplication','bootstrap_replicates':5000,'bootstrap':'paired video resampling; percentile 95% CI for means and mean observed-minus-null','bootstrap_seed':20261004,'effect_sizes':['paired mean difference','paired Cohen dz = mean difference / sample SD difference','proportion of positive paired differences'],'primary_test':'two-sided exact binomial sign test on observed-minus-average-null, dropping absolute differences <=1e-12; tests sign/median tendency, not equality of means','multiplicity':'Holm across mass and IoU20 within each split','sensitivity':'IoU10 and IoU30 are descriptive; no threshold selection or p-value search','zero_difference_tolerance':1e-12,'test_no_tuning':'run identical frozen protocol after validation succeeds; do not alter definitions on test outcomes'},'quality_checks':{'predictor_absolute_tolerance':5e-5,'metric_absolute_tolerance':1e-10,'repeat_check':'10 evenly spaced evaluable IDs per split; repeat native CAM, metrics and seeded controls','step1_pass':'all freeze, frame/mask, cohort, equation, deterministic repetition and val/test execution checks pass; null/sensitivity available; outcome need not be positive'},'compute':{'device':'cuda','batch_size':1,'torch_deterministic_algorithms':True,'cudnn_benchmark':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'environment':{'python':sys.version,'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'numpy':np.__version__,'pandas':pd.__version__,'opencv':cv2.__version__,'skimage':skimage.__version__,'scipy':scipy.__version__,'cuda_runtime':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0)},'freeze_hashes':{str(p):sha(p) for p in frozen_files},'scope_exclusions':['new training','hyperparameter optimization','BDI','ring metrics','multiple explainers','faithfulness programme','external dataset','legacy-value reconstruction']}
cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
counts={}
df=pd.DataFrame(cohort);lf=pd.DataFrame(ledger)
for split in ['val','test']:
    g=df[df.split==split];f=lf[lf.split==split];counts[split]={'cohort_n':len(g),'annotation_eligible_video_n':int((g.precheck_status=='ELIGIBLE').sum()),'matched_annotation_n':int((f.frame_status=='MATCHED').sum()),'not_evaluable_video_n':int((g.precheck_status=='NOT_EVALUABLE_NO_ANNOTATION_IN_INPUT').sum()),'precheck_error_n':int((g.precheck_status=='EXCLUDED_PRECHECK_ERROR').sum())}
(Q/'preexecution_freeze.json').write_text(json.dumps({'configuration_sha256':sha(cfg_path),'frozen_at':cfg['frozen_at'],'counts':counts,'precheck_errors':precheck_errors},indent=2))
protocol=f'''# Frozen corrected localization protocol: q3q4_reconstruction_v1

Frozen before Grad-CAM outcomes at {cfg['frozen_at']}. Configuration: `configs/q3q4_reconstruction_v1.yaml`; SHA256 `{sha(cfg_path)}`. This is a separate corrected experiment, not reconstruction of the legacy custom metric table. V2 stays unchanged.

## Fixed predictor and data

Checkpoint `{cp}`; SHA256 `{cp_sha}`. R(2+1)D18 with one input channel and 512→256→1 head, epoch 2. Exact validation/test IDs and per-video eligibility are frozen in `configs/q3q4_val_ids.csv`, `q3q4_test_ids.csv`, `q3q4_cohort.csv`; every annotation's correspondence is in `q3q4_frame_eligibility.csv`. All these files, raw reference CSVs, model source and execution/summary code have SHA256 recorded in the YAML. Each eligible video's raw-file and decoded-input hashes and each eligible mask's hash are also frozen.

Validation predictor n=1,288. Available repaired predictor test n=1,276; canonical test n=1,277. Test ID `0X5DD5283AC43CCDD1` is absent from this available subset. No model training or published predictor-performance substitution. Preserve the previously verified MAE/RMSE/R²/bias: validation 6.907068/8.903865/0.476412/−3.411268; available test 7.201203/9.322881/0.418774/−2.925057. The machine-readable predictor evidence remains the authoritative precise source.

Inputs are precisely real source frames 0..31, decoded to 112×112 grayscale uint8, converted to float32 and divided by 255 on CPU. Source-frame index equals input position. All eligible raw first-32-frame arrays are checked against the inputs used in predictor reproduction. A video with fewer than 32 real frames is excluded, with its reason recorded.

## Frame-matched reference and CAM

Use the [official EchoNet loader](https://github.com/echonet/dynamic/blob/master/echonet/datasets/echo.py) convention: CSV Frame directly indexes the decoded zero-based video. Construct the LV cavity polygon from X1/Y1 excluding the first row, followed by reversed X2/Y2 excluding the first row; round with np.rint, then skimage.draw.polygon. Source snapshot is preserved and hashed. No old processed masks are read. A reference at source frame outside 0..31 is NOT EVALUABLE for this input; it does not become zero localization. No full-video ED/ES projection is used.

Grad-CAM target is `backbone.layer2[1].conv2`, native size 16×28×28. Channel weights are the mean gradient of scalar predicted EF over native time/space. ReLU the weighted sum. Upsample the entire CAM to 32×112×112 with trilinear interpolation and align_corners=False. For input time t, native coordinate is u=clip((t+0.5)×16/32−0.5,0,15); the ledger stores lower/upper bins and interpolation weight. Spatial coordinates use the same pixel-centre rule. This geometric interpolation associates saliency with an input frame; temporal convolution receptive fields overlap, so it is not exact isolation of one frame's causal contribution.

For each matched frame, define nonnegative interpolated CAM C and S_p=C_p/sum_q C_q. No smoothing, gamma remapping or min–max subtraction. Zero-mass or spatially constant CAM frames are NOT EVALUABLE and reported separately; a video needs at least one valid matched frame. Distinguish annotation eligibility from final saliency evaluability.

## Exact equations, budgets and analysis unit

Attribution mass inside LV: A=Σ_p S_p M_p, where M is the matched binary cavity mask and Σ_p S_p=1. It is continuous and threshold independent.

For k∈{{0.10,0.20,0.30}}, E_k selects exactly ceil(k×12,544) pixels by descending saliency with a stable raster-index tie break. Standard IoU: I_k=|E_k∩M|/|E_k∪M|. Primary k=.20. Zero-valued saliency pixels selected to complete the budget are counted explicitly. Mean valid annotated-frame metrics within each video; equal video weight thereafter. No historical LFOR/ACS/FW-IoU/BDI names or values enter these outputs. No ring metric, centre prior, BDI or faithfulness extension.

## One matched spatial null

100 integer translations per video. Uniformly sample nonidentity dx/dy placements keeping the union bounding box of all matched reference masks inside the image. Apply the same shift to every reference frame of a video. Preserve each mask's shape and pixel area exactly: no cropping, wraparound or interpolation. Saliency and attribution budgets remain fixed. Video null is the mean over matched frames and 100 draws. Master seed=20261003; per-video PCG64 seed derives from SHA256 of master seed|split|ID|translated_mask. All realized shifts are saved.

This controls anatomical-region size/shape while replacing its location on the full image grid. It is not a control conditioned on the ultrasound sector or on physiologically possible LV locations. Finite 100-draw variability and conditional first-32-frame eligibility are limitations; no inference of causal faithfulness, clinical utility or general explainer quality follows.

## Frozen statistics and gates

Report validation and held-out test separately. For A and IoU20, report observed and null means, paired observed-minus-null mean, percentile bootstrap 95% CI from 5,000 paired video resamples (seed=20261004), paired Cohen dz when defined, and the fraction of positive paired differences. Use a two-sided exact sign test of equal positive/negative probability, excluding absolute differences ≤1e-12. It tests sign/median tendency, not a paired mean null, and requires independent video units. Holm-adjust the two primary endpoints within each split. IoU10/30 sensitivity is descriptive, with the same evaluable N and CIs; do not choose an optimal threshold. Patient-level clustering remains unverified.

Only validation outcomes are read before the identical frozen test run. Step 1 passes on technical validity and reproducibility, not on significant or favorable localization. Run equation/translation/interpolation checks and a validation-only smoke check, then full validation, then held-out test. Recompute 10 evenly spaced evaluable videos per split with identical seeds; require absolute metric discrepancy ≤1e-10. Regenerate result CSV and all summary tables/figures from code, and preserve checkpoint/config/data/source hashes. Any implementation repair must be documented and its original error/output preserved. Do not silently change scientific choices.

Pre-execution annotation eligibility, before any CAM outcome:

| Split | Predictor cohort | Annotation-eligible videos | Matched annotation frames | No annotation in input | Precheck error |
|---|---:|---:|---:|---:|---:|
| Validation | {counts['val']['cohort_n']} | {counts['val']['annotation_eligible_video_n']} | {counts['val']['matched_annotation_n']} | {counts['val']['not_evaluable_video_n']} | {counts['val']['precheck_error_n']} |
| Available test | {counts['test']['cohort_n']} | {counts['test']['annotation_eligible_video_n']} | {counts['test']['matched_annotation_n']} | {counts['test']['not_evaluable_video_n']} | {counts['test']['precheck_error_n']} |

Final denominators will report any degenerate CAM exclusions in addition to these metadata-defined counts. The hypothesis is narrow: whether localization within this eligible subset exceeds this specific translated-mask average and whether that observation is consistent at the frozen thresholds and on the available test subset.
'''
(R/'q3q4_reconstruction_protocol.md').write_text(protocol,encoding='utf-8')
print(json.dumps({'frozen_config':str(cfg_path),'sha256':sha(cfg_path),'counts':counts,'precheck_errors':precheck_errors},indent=2))
