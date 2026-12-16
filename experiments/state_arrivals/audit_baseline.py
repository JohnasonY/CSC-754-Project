"""Confirm cached fixed-time metrics are unchanged by the arrival sensor."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import config
from train_multidemand import METRICS,dump
from .validation import run_validation


def main():
    root=Path(__file__).resolve().parent
    cases=[c for c in json.loads((root/'data/manifest.json').read_text())['cases'] if c['split']=='validation']
    with (root/'results/validation/fixed_time.csv').open(newline='') as f:cached=list(csv.DictReader(f))
    table=root/'results/checkpoints/reference_zero.npy'
    with ProcessPoolExecutor(max_workers=4) as pool:
        measured=list(pool.map(run_validation,[(c,table,'fixed_time') for c in cases]))
    for r in measured:
        previous=next(v for v in cached if v['case_id']==r['case_id'])
        assert all(abs(float(r[k])-float(previous[k]))<1e-8 for k in (*METRICS,'not_departed','unfinished_demand'))
    dump(root/'results/baseline_audit.json',dict(status='passed',cases=len(cases),
        all_metrics_identical=True,arrival_sensor_does_not_change_physics=True))
    print('All 45 cached baselines reproduced, including directional waits, maximum wait and throughput.')


if __name__=='__main__':main()
