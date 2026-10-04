"""Make the Step-1 acceptance record and compact evidence/code bundle."""
import pathlib,json,hashlib,zipfile,datetime
import pandas as pd,yaml

W=pathlib.Path(r'D:\Writing\P5_XAI_EchoNet_VideoModel_Dec25');Q=W/'publication_q3_final/build/q3q4_reconstruction_v1';R=W/'Review_Materials';A=W/'analysis/q3q4_reconstruction'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
cfg=W/'configs/q3q4_reconstruction_v1.yaml';c=yaml.safe_load(cfg.read_text());base=read(Q/'preservation_baseline.json')
assert sha(cfg)=='9f1d91e096924b419f0821d9b1fbdab65ca022e556d651f0c776ce5b05c89d6b'
for p,h in c['freeze_hashes'].items():assert sha(p)==h
assert sha(c['checkpoint']['path'])==c['checkpoint']['sha256']
v2=W/'publication_q3_final/manuscript/final_manuscript_JournalReview_V2.docx';legacy=W/'val_metrics.xlsx'
assert sha(v2)==base['V2_sha256'] and sha(legacy)==base['historical_table_sha256']
repeats=[read(Q/f'execution/{s}_repeat_verification.json') for s in ['val','test']]
assert all(x['passed'] and x['n']==10 for x in repeats)
audit=read(Q/'execution/independent_audit_val_test.json');assert audit['passed']
regen=read(Q/'summary_regeneration_check.json');assert all(regen.values())
seedrepair=read(Q/'seed_encoding_repair.json');assert seedrepair['all_other_field_strings_identical']
summary=pd.read_csv(R/'q3q4_reconstruction_summary.csv');denoms=pd.read_csv(R/'q3q4_reconstruction_denominators.csv')
actual=pd.read_csv(R/'q3q4_reconstruction_results.csv',dtype={'null_seed':str});assert len(actual)==2564
assert actual.loc[actual.precheck_status=='ELIGIBLE','null_seed'].str.fullmatch(r'0x[0-9a-f]{16}').all()
for split in ['val','test']:
    completed=read(Q/f'execution/{"validation" if split=="val" else "test"}_completed.json')
    assert sha(Q/f'execution/{split}_results.csv')==completed['result_sha256']
    assert completed['frozen_config_sha256']==sha(cfg)
accept={'decision':'STEP_1_PASS','meaning':'Technical execution and evidence audit pass. Anatomical localization superiority over this translated-mask control is not supported. V3 must retain the negative result.','accepted_at':datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'config_sha256':sha(cfg),'checkpoint_sha256':c['checkpoint']['sha256'],'v2_unchanged_sha256':sha(v2),'historical_workbook_unchanged_sha256':sha(legacy),'denominators':denoms.to_dict('records'),'primary_results':summary[summary.primary_endpoint].to_dict('records'),'sensitivity':json.loads(summary[~summary.primary_endpoint].to_json(orient='records',double_precision=15)),'independent_audit':audit,'repeat_checks':repeats,'byte_identical_regeneration':regen,'seed_encoding_repair':seedrepair,'quality_gates':{'freeze_unchanged':True,'checkpoint_unchanged':True,'exact_cohort_ids_and_video_disjointness':True,'official_masks_and_source_frame_correspondence':True,'per_video_equations_independently_recomputed':True,'all_realized_translations_independently_reproduced':True,'validation_before_test':True,'no_test_tuning':True,'outside_input_is_not_zero':True,'legacy_values_not_imported':True,'v2_and_legacy_workbook_preserved':True,'figures_visually_inspected':True},'scope_limits':['134/1288 validation and 149/1276 available test videos are XAI-evaluable','first32 input and overlapping temporal CAM receptive fields','full-image translation control is not ultrasound-sector conditioned','finite 100 translations per video','patient-level clustering unverified','no causal faithfulness or external clinical validation','available test is not complete 1277-video cohort'],'next_task':'create Manuscript/final_manuscript_JournalReady_V3.docx using only the verified reconstructed experiment and recovered predictor evidence.'}
(R/'q3q4_reconstruction_acceptance.json').write_text(json.dumps(accept,indent=2,allow_nan=False),encoding='utf-8')

files=[]
for p in sorted((W/'configs').glob('q3q4*')):files.append((p,p.relative_to(W).as_posix()))
for p in sorted(A.iterdir()):
    if p.suffix in ['.py','.md']:files.append((p,p.relative_to(W).as_posix()))
for n in ['q3q4_reconstruction_protocol.md','q3q4_reconstruction_results.csv','q3q4_reconstruction_summary.csv','q3q4_reconstruction_denominators.csv','q3q4_reconstruction_tables.md','q3q4_reconstruction_acceptance.json','recovered_predictor_check.csv']:
    p=R/n;files.append((p,p.relative_to(W).as_posix()))
for p in sorted((R/'q3q4_figures').iterdir()):files.append((p,p.relative_to(W).as_posix()))
for n in ['preexecution_freeze.json','preservation_baseline.json','summary_regeneration_before.json','summary_regeneration_check.json','seed_encoding_repair.json']:
    files.append((Q/n,'audit/'+n))
for n in ['validation_completed.json','test_completed.json','val_repeat_verification.json','test_repeat_verification.json','independent_audit_val_test.json','summary_generation.json','all_frame_metrics.csv','all_null_shifts.csv']:
    files.append((Q/'execution'/n,'audit/'+n))
manifest={'files':[{'path':name,'bytes':p.stat().st_size,'sha256':sha(p)} for p,name in files],'excluded':['checkpoint','raw videos','CAM caches','manuscripts','historical custom metric workbook'],'note':'Original YAML is immutable; repair_seed_encoding.py is a documented serialization-only postprocessor. summary_generation.json identifies its intermediate CSV before this repair.'}
bundle=R/'q3q4_reconstruction_evidence_bundle.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p,n in files:z.write(p,n)
    z.writestr('bundle_manifest.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
    for f in manifest['files']:assert hashlib.sha256(z.read(f['path'])).hexdigest()==f['sha256']
(Q/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'decision':'STEP_1_PASS','bundle_bytes':bundle.stat().st_size,'bundle_sha256':sha(bundle),'files':len(files)},indent=2))
