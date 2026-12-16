"""Independent gate, sensor accounting and result-integrity verification."""
import csv
import json
import math
from collections import Counter
from statistics import mean
import numpy as np
import config
from evaluate import digest
from train_multidemand import csv_write,dump,METRICS
from .training import ROOT,DATA,RESULTS,INCUMBENT
from .state import Agent
from experiments.state_fine_actions.selection import assess,selection_key,PROTECTED


def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def numeric_rows(rows):
    text={'case_id','scenario','controller'}
    return [{k:(v if k in text else float(v)) for k,v in r.items()} for r in rows]


def verify():
    s=json.loads((RESULTS/'settings.json').read_text())
    assert s['status']=='complete' and s['episodes_completed']==900
    assert s['q_shape']==[1260,7] and digest(ROOT/'training.py')==s['script_sha256']
    assert digest(ROOT/'state.py')==s['state_source_sha256']
    history=read(RESULTS/'training/training.csv')
    assert len(history)==900 and len({r['seed'] for r in history})==900
    assert set(Counter((r['demand'],r['scenario']) for r in history).values())=={100}
    assert set(Counter(r['case_id'] for r in history).values())=={20}
    for r in history:
        assert abs(-36*float(r['average_queue'])/float(r['reward_scale'])-float(r['normalized_reward']))<1e-7
        assert int(r['observed_ns_entries'])+int(r['observed_ew_entries'])+int(r['not_departed'])==int(r['demand'])
    baselines=numeric_rows(read(RESULTS/'validation/fixed_time.csv'))
    incumbent_rows=read(INCUMBENT/'results/review/controller_review.csv')
    incumbent={(int(r['demand']),r['scenario']):float(r['candidate_average_queue']) for r in incumbent_rows}
    scores=read(RESULTS/'validation/checkpoint_selection.csv')
    cases=numeric_rows(read(RESULTS/'validation/all_checkpoint_cases.csv'))
    assert len(scores)==10 and len(cases)==450 and len(baselines)==45
    recalculated=[]
    for row in scores:
        episode=int(row['episode']);group=[r for r in cases if r['checkpoint_episode']==episode]
        assert len(group)==45 and all(r['teleports']==0 for r in group)
        score,_=assess(group,baselines,incumbent);score.update(episode=episode,sha256=row['sha256'])
        for key,value in score.items():
            if isinstance(value,bool):assert str(value)==row[key]
            elif isinstance(value,(int,float)):assert abs(value-float(row[key]))<1e-8
            else:assert value==row[key]
        visits=np.load(RESULTS/f'checkpoints/q_table_{episode}.visits.npy')
        assert visits.shape==(1260,7) and int(visits.sum())==36*episode
        recalculated.append(score)
    best=min(recalculated,key=selection_key)
    assert best['episode']==s['best_checkpoint']['episode']
    assert best['accepted']==s['replacement_accepted']
    assert s['incumbent_retained']==(not best['accepted'])
    assert (RESULTS/'accepted_q_table.npy').exists()==best['accepted']
    assert digest(RESULTS/'best_candidate_q_table.npy')==s['candidate_sha256']==best['sha256']
    if best['accepted']:assert digest(RESULTS/'accepted_q_table.npy')==best['sha256']
    a=Agent();a.load(RESULTS/'best_candidate_q_table.npy')
    assert all(digest(path)==h for path,h in s['protected_inputs'].items())
    assert all(digest(path)==h for path,h in s['baseline_cache_sha256'].items())
    assert json.loads((RESULTS/'projection_audit.json').read_text())['all_requested_metrics_identical_to_incumbent']
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert digest(DATA/'manifest.json')==s['manifest_sha256']
    assert len(manifest['cases'])==108 and all(digest(config.PROJECT_DIR/c['route'])==c['route_sha256'] for c in manifest['cases'])
    pairs=read(RESULTS/'validation/candidate_validation.csv')
    summary=read(RESULTS/'validation/candidate_summary.csv')
    assert len(pairs)==45 and len(summary)==9
    for r in pairs:
        source=next(v for v in cases if v['case_id']==r['case_id'] and v['checkpoint_episode']==best['episode'])
        assert all(float(r['agent_'+m])==float(source[m]) for m in METRICS)
        for label in ('agent','baseline'):
            assert all(math.isfinite(float(r[label+'_'+m])) and float(r[label+'_'+m])>=0 for m in METRICS)
            assert float(r[label+'_completed_trips'])+float(r[label+'_unfinished_demand'])==float(r['demand'])
    previous=read(INCUMBENT/'results/review/case_metrics.csv')
    comparison=[]
    for r in pairs:
        old=next(v for v in previous if v['case_id']==r['case_id'])
        comparison.append(dict(case_id=r['case_id'],demand=r['demand'],scenario=r['scenario'],seed=r['seed'],
            candidate_accepted=best['accepted'],
            **{f'{label}_{m}':float(row[prefix+m]) for label,row,prefix in
               [('baseline',r,'baseline_'),('incumbent',old,'candidate_'),('candidate',r,'agent_')] for m in METRICS}))
    csv_write(RESULTS/'validation/candidate_comparison.csv',comparison)
    report=[]
    for r in summary:
        protected=(int(r['demand']),r['scenario']) in PROTECTED
        passed=float(r['agent_queue'])<=float(r['incumbent_queue'])+1e-9
        report.append(dict(demand=r['demand'],scenario=r['scenario'],protected=protected,cases=r['cases'],
            baseline_queue=r['baseline_queue'],incumbent_queue=r['incumbent_queue'],candidate_queue=r['agent_queue'],
            change_vs_baseline_percent=r['queue_change_percent'],change_vs_incumbent_percent=r['change_vs_incumbent_percent'],
            no_regression_vs_incumbent=passed,global_replacement_accepted=best['accepted']))
    csv_write(RESULTS/'validation/protection_report.csv',report)
    assert not list(ROOT.rglob('*.png'))
    verification=dict(status='passed',scope='Trained checkpoints only; final refinement decision is in review/selection.json and final_audit.json.',tests=51,episodes=900,checkpoints=10,validation_cases=45,
        selected_candidate_episode=best['episode'],replacement_accepted=best['accepted'],
        incumbent_retained=not best['accepted'],protected_pass=best['protected_pass'],
        protected_violations=best['protected_violations'],gate_violations=best['gate_violations'],
        all_nine_below_fixed_time=best['all_nine_improved'],one_controller=True,
        test_performance_evaluation_executed=False,original_models_unchanged=True,
        model_sha256=best['sha256'])
    dump(RESULTS/'verification.json',verification)
    print(json.dumps(verification,indent=2))
    for r in report:print(r['demand'],r['scenario'],'protected',r['protected'],'incumbent change',round(float(r['change_vs_incumbent_percent']),3),'baseline change',round(float(r['change_vs_baseline_percent']),3))


if __name__=='__main__':verify()
