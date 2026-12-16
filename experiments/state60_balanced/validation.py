"""Frozen 60-state validation for a supplied table, without training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import config
from evaluate import digest
from train_multidemand import csv_write,dump
from experiments.state60.validation import run_validation


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--table',type=Path,required=True)
    parser.add_argument('--output-prefix',required=True)
    args=parser.parse_args()
    if Path(args.output_prefix).name!=args.output_prefix:raise ValueError('Prefix must be a filename stem.')
    root=Path(__file__).resolve().parent
    manifest=root/'data/manifest.json'
    cases=[c for c in json.loads(manifest.read_text())['cases'] if c['split']=='validation']
    if any(digest(config.PROJECT_DIR/c['route'])!=c['route_sha256'] for c in cases):raise ValueError('Demand changed.')
    output=root/'results/validation'
    target=output/(args.output_prefix+'_cases.csv')
    if target.exists():raise FileExistsError(target)
    before=digest(args.table)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run_validation,[(c,args.table,'q_learning') for c in cases]))
    assert digest(args.table)==before
    csv_write(target,rows)
    dump(output/(args.output_prefix+'_settings.json'),dict(status='complete',checkpoint_sha256=before,
        manifest_sha256=digest(manifest),cases=len(rows),learning=False,epsilon=0))
    print('Frozen validation complete:',target)


if __name__=='__main__':main()
