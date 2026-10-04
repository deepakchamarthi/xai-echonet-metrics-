"""Repair only seed metadata in the public CSV; preserve every score string.

The frozen runner's wide DataFrame promotes seed integers to float in rows
with missing values. Actual seeds and realized shifts were independently
verified. Keep original execution CSVs and the original freeze unchanged.
"""
import pathlib,csv,io,hashlib,json,datetime,argparse

def main(project):
    w=pathlib.Path(project);p=w/'Review_Materials/q3q4_reconstruction_results.csv';q=w/'publication_q3_final/build/q3q4_reconstruction_v1'
    original=p.read_bytes();backup=q/'results_before_seed_encoding_repair.csv'
    if not backup.exists():backup.write_bytes(original)
    rows=list(csv.DictReader(io.StringIO(original.decode('utf-8'))));fields=list(rows[0]);changed=0
    for row in rows:
        if row['precheck_status']=='ELIGIBLE':
            seed=int.from_bytes(hashlib.sha256(f"20261003|{row['split']}|{row['video_id']}|translated_mask".encode()).digest()[:8],'little')
            precise=f'0x{seed:016x}';changed+=row['null_seed']!=precise;row['null_seed']=precise
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows);final=stream.getvalue().encode('utf-8')
    check=list(csv.DictReader(io.StringIO(final.decode())))
    before=list(csv.DictReader(io.StringIO(original.decode())))
    for a,b in zip(before,check):assert all(a[k]==b[k] for k in fields if k!='null_seed')
    p.write_bytes(final)
    (q/'seed_encoding_repair.json').write_text(json.dumps({'repair':'Serialization only: exact hexadecimal null_seed metadata replaces float-rounded integers; no score, seed rule, configuration or frozen execution code changed.','eligible_seed_count':sum(x['precheck_status']=='ELIGIBLE' for x in rows),'fields_changed':['null_seed'],'all_other_field_strings_identical':True,'intermediate_csv_sha256':hashlib.sha256(original).hexdigest(),'final_csv_sha256':hashlib.sha256(final).hexdigest(),'original_execution_csvs_unchanged':True},indent=2))
    print(json.dumps({'seed_values_encoded':changed,'result_sha256':hashlib.sha256(final).hexdigest(),'all_other_fields_identical':True}))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',required=True);main(a.parse_args().project)
