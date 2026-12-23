"""Rebuild the clean dataset from included raw downloads, or verify it read-only."""
from pathlib import Path
import argparse,hashlib,io,json,sys,zipfile
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from clean_demand import clean_caiso_demand

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();config=json.loads((ROOT/'config.json').read_text())
    manifest=json.loads((ROOT/'data/raw/manifest.json').read_text());frames=[]
    for entry in manifest:
        path=ROOT/'data/raw'/entry['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Raw hash mismatch: '+path.name)
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith('.csv'):frames.append(pd.read_csv(archive.open(name)))
    clean,audit=clean_caiso_demand(pd.concat(frames,ignore_index=True),config)
    audit['excluded_earlier_source_gap']='2024-08-31 17:00 UTC; confirmed absent in narrow recovery query. Contiguous analysis starts 2024-09-01; no values filled.'
    serialized=clean.to_csv().encode()
    if args.verify:
        existing=(ROOT/'data/processed/demand_hourly.csv').read_bytes()
        if hashlib.sha256(serialized).digest()!=hashlib.sha256(existing).digest():raise ValueError('Clean CSV differs from frozen dataset')
        print('Verified raw hashes and exact clean CSV:',len(clean),'observed hours; evaluation hours:',int((clean.split=='test').sum()))
    else:
        output=args.output_dir or ROOT/'data/processed'
        if output.resolve()==(ROOT/'data/processed').resolve() and (ROOT/'data/processed/annual/protocol.json').exists():
            raise ValueError('Dataset is frozen. Use --verify or --output-dir pointing to a fresh directory.')
        output.mkdir(parents=True,exist_ok=True);(output/'demand_hourly.csv').write_bytes(serialized)
        (output/'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print('Wrote observed dataset to',output)

if __name__=='__main__':main()
