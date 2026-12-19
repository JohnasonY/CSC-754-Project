"""Replay the exact one-table qualified artifact and reconcile all CSV metrics."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import config
from evaluate import digest
from train_multidemand import dump,METRICS
from .validation import run_validation
from .selection import assess


def main():
    root=Path(__file__).resolve().parent;review=root/'results/review'
    selection=json.loads((review/'selection.json').read_text())
    assert selection['qualified_replacement']
    table=root/'results/qualified_controller.npy'
    assert digest(table)==selection['review_candidate_sha256']
    cases=[c for c in json.loads((root/'data/manifest.json').read_text())['cases'] if c['split']=='validation']
    def read(p):
        with p.open(newline='') as f:return list(csv.DictReader(f))
    expected=read(review/'case_metrics.csv')
    with ProcessPoolExecutor(max_workers=4) as pool:
        actual=list(pool.map(run_validation,[(c,table,'q_learning') for c in cases]))
    for r in actual:
        record=next(v for v in expected if v['case_id']==r['case_id'])
        assert all(abs(float(r[m])-float(record['candidate_'+m]))<1e-8 for m in METRICS)
    baseline=[{k:(v if k in ('case_id','scenario','controller') else float(v)) for k,v in r.items()}
              for r in read(root/'results/validation/fixed_time.csv')]
    inc=read(config.PROJECT_DIR/'experiments/state60_balanced/results/validation/best_checkpoint_summary.csv')
    reference={(int(r['demand']),r['scenario']):float(r['agent_average_queue']) for r in inc}
    score,groups=assess(actual,baseline,reference)
    assert score['accepted'] and score['protected_pass'] and score['other_six_no_regression']
    assert digest(table)==selection['review_candidate_sha256']
    result=dict(status='passed',cases=45,one_q_table=True,all_requested_metrics_reproduced=True,
        protected_groups_preserved=True,other_six_no_regression=True,other_groups_improved=sum(g['agent_queue']<g['incumbent_queue']-1e-9 for g in groups if not g['protected']),
        all_nine_below_fixed_time=score['all_nine_improved'],score=score,
        model_sha256=digest(table),test_performance_evaluation_executed=False)
    dump(review/'reproduction.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
