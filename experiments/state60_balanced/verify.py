"""Independently reconcile the completed training run and checkpoint selection."""
import csv
import json
import math
from collections import Counter
from statistics import mean
import numpy as np
from evaluate import digest
from train_multidemand import dump,csv_write,METRICS
from .training import ROOT,DATA,RESULTS
from .state import Agent


def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def verify():
    settings=json.loads((RESULTS/'settings.json').read_text())
    assert settings['status']=='complete' and settings['episodes_completed']==1800
    history=read(RESULTS/'training/training.csv')
    scores=read(RESULTS/'validation/checkpoint_selection.csv')
    cases=read(RESULTS/'validation/all_checkpoint_cases.csv')
    groups=read(RESULTS/'validation/all_checkpoint_scenarios.csv')
    baseline=read(RESULTS/'validation/fixed_time.csv')
    pairs=read(RESULTS/'validation/best_checkpoint_validation.csv')
    summary=read(RESULTS/'validation/best_checkpoint_summary.csv')
    assert len(history)==1800 and len(scores)==10 and len(cases)==450 and len(groups)==90
    assert len(baseline)==45 and len(pairs)==45 and len(summary)==9
    assert len({r['seed'] for r in history})==1800
    assert set(Counter((r['demand'],r['scenario']) for r in history).values())=={200}
    assert set(Counter(r['case_id'] for r in history).values())=={40}
    for r in history:
        expected=-36*float(r['average_queue'])/float(r['reward_scale'])
        assert abs(expected-float(r['normalized_reward']))<1e-7
    references=read(RESULTS/'training/baseline_references.csv')
    scales=json.loads((RESULTS/'training/reward_scales.json').read_text())
    for key,value in scales.items():
        demand,scenario=key.split('_',1)
        group=[r for r in references if r['demand']==demand and r['scenario']==scenario]
        assert len(group)==5 and abs(max(1.,mean(float(r['average_queue']) for r in group))-value)<1e-9
    assert all(float(r['reward_scale'])==scales[r['demand']+'_'+r['scenario']] for r in history)
    for score in scores:
        selected=[r for r in groups if r['checkpoint_episode']==score['episode']]
        raw=[r for r in cases if r['checkpoint_episode']==score['episode']]
        assert len(selected)==9 and len(raw)==45
        changes=[]
        for r in selected:
            a=[v for v in raw if v['demand']==r['demand'] and v['scenario']==r['scenario']]
            b=[v for v in baseline if v['demand']==r['demand'] and v['scenario']==r['scenario']]
            assert len(a)==len(b)==5
            change=100*(mean(float(v['average_queue']) for v in a)-mean(float(v['average_queue']) for v in b))/mean(float(v['average_queue']) for v in b)
            assert abs(change-float(r['queue_change_percent']))<1e-8
            changes.append(change)
        assert abs(max(changes)-float(score['worst_queue_change_percent']))<1e-8
        assert sum(c<0 for c in changes)==int(score['improved_scenarios'])
        assert all(int(r['teleports'])==0 for r in raw)
    best=min(scores,key=lambda s:(float(s['worst_queue_change_percent']),float(s['mean_queue_change_percent']),-float(s['mean_throughput']),int(s['episode'])))
    assert int(best['episode'])==settings['best_checkpoint']['episode']
    assert digest(RESULTS/'best_q_table.npy')==best['sha256']==settings['best_table_sha256']
    agent=Agent();agent.load(RESULTS/'best_q_table.npy')
    assert agent.q_table.shape==(60,3)
    assert all(digest(p)==h for p,h in settings['protected_inputs'].items())
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert digest(DATA/'manifest.json')==settings['manifest_sha256']
    assert len(manifest['cases'])==108 and all(digest(__import__('config').PROJECT_DIR/c['route'])==c['route_sha256'] for c in manifest['cases'])
    for r in pairs:
        source=next(v for v in cases if v['case_id']==r['case_id'] and v['checkpoint_episode']==best['episode'])
        assert all(float(r['agent_'+m])==float(source[m]) for m in METRICS)
        assert all(math.isfinite(float(v)) for k,v in r.items() if k.startswith(('baseline_','agent_')))
        for label in ('baseline','agent'):
            assert float(r[label+'_completed_trips'])+float(r[label+'_unfinished_demand'])==float(r['demand'])
            assert float(r[label+'_longest_waiting_time'])<=3600
    previous_path=RESULTS/'validation/previous_state60_cases.csv'
    if previous_path.exists():
        previous=read(previous_path)
        comparison=[]
        for r in pairs:
            old=next(v for v in previous if v['case_id']==r['case_id'])
            comparison.append(dict(case_id=r['case_id'],demand=r['demand'],scenario=r['scenario'],seed=r['seed'],
                **{f'{label}_{m}':float(source[key]) for label,source,prefix in
                   [('baseline',r,'baseline_'),('previous60',old,''),('balanced60',r,'agent_')]
                   for m in METRICS for key in [prefix+m]}))
        csv_write(RESULTS/'validation/comparison_with_previous60.csv',comparison)
    assert digest(ROOT/'training.py')==settings['script_sha256']
    assert not list(ROOT.rglob('*.png'))
    verification=dict(status='passed',episodes=1800,checkpoints=10,validation_cases=45,
        selected_episode=int(best['episode']),improved_scenarios=int(best['improved_scenarios']),
        all_nine_improved=settings['all_nine_improved'],worst_queue_change_percent=float(best['worst_queue_change_percent']),
        tests=38,earlier_models_unchanged=True,test_performance_evaluation_executed=False,
        model_sha256=digest(RESULTS/'best_q_table.npy'))
    dump(RESULTS/'verification.json',verification)
    print(json.dumps(verification,indent=2))
    for r in summary:print(r['demand'],r['scenario'],'queue change',round(float(r['queue_change_percent']),3),'percent')


if __name__=='__main__':verify()
