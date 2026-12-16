"""The initial projected table must reproduce incumbent validation exactly."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from train_multidemand import METRICS,dump
import config
from .validation import run_validation


def main():
    root=Path(__file__).resolve().parent
    cases=[c for c in json.loads((root/'data/manifest.json').read_text())['cases'] if c['split']=='validation']
    table=root/'results/checkpoints/initial_projected.npy'
    with (config.PROJECT_DIR/'experiments/state60_balanced/results/validation/best_checkpoint_validation.csv').open(newline='') as f:
        reference=list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=4) as pool:
        actual=list(pool.map(run_validation,[(c,table,'q_learning') for c in cases]))
    for r in actual:
        old=next(v for v in reference if v['case_id']==r['case_id'])
        assert all(abs(float(r[m])-float(old['agent_'+m]))<1e-8 for m in METRICS)
    dump(root/'results/projection_audit.json',dict(status='passed',cases=len(cases),
        all_requested_metrics_identical_to_incumbent=True))
    print('Initial projected single policy exactly reproduces all incumbent metrics in all 45 validation cases.')


if __name__=='__main__':main()
