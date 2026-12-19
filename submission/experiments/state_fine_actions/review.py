"""Consolidate both trials; select one globally qualified policy or retain incumbent."""
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import config
from evaluate import digest
from train_multidemand import csv_write,dump,METRICS
from .selection import selection_key,PROTECTED


def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def parse_score(row):
    return {k:(v=='True' if v in ('True','False') else v if k in ('sha256','model_path') else float(v)) for k,v in row.items()}


def main():
    project=config.PROJECT_DIR
    trials={name:project/'experiments'/name for name in ('state_fine_actions',)}
    target=trials['state_fine_actions']/'results/review'
    target.mkdir(exist_ok=False)
    scores=[]
    for name,root in trials.items():
        s=json.loads((root/'results/settings.json').read_text())
        assert s['status']=='complete'
        for row in read(root/'results/validation/checkpoint_selection.csv'):
            score=parse_score(row);score['trial']=name;score['episode']=int(score['episode']);score['method']='trained_checkpoint'
            assert digest(root/f"results/checkpoints/q_table_{score['episode']}.npy")==score['sha256']
            scores.append(score)
    refinement=trials['state_fine_actions']/'results/refinement'
    if refinement.exists():
        assert json.loads((refinement/'protocol.json').read_text())['status']=='complete'
        if (refinement/'validation_scores.csv').exists():
            for row in read(refinement/'validation_scores.csv'):
                score=parse_score(row);score.update(trial='state_fine_actions',method='training_only_refinement')
                score['episode']=int(score['episode'])
                assert digest(project/score['model_path'])==score['sha256']
                scores.append(score)
    accepted=[s for s in scores if s['accepted']]
    protected=[s for s in scores if s['protected_pass']]
    qualified=bool(accepted)
    if accepted:
        chosen=min(accepted,key=lambda s:(selection_key(s),s['trial']))
        label='qualified_replacement'
    elif protected:
        chosen=min(protected,key=lambda s:(s['gate_violations'],s['worst_other_four_change_percent'],s['mean_other_four_change_percent'],s['mean_queue'],-s['mean_throughput'],s['episode'],s['trial']))
        label=('no_regression_candidate_target_improvement_not_met' if chosen['gate_violations']==0
               else 'protection_only_diagnostic_not_accepted')
    else:
        chosen=min(scores,key=lambda s:(selection_key(s),s['trial']))
        label='rejected_diagnostic_not_accepted'
    root=trials[chosen['trial']]
    refined=chosen['method']=='training_only_refinement'
    source=project/chosen['model_path'] if refined else root/f"results/checkpoints/q_table_{chosen['episode']}.npy"
    shutil.copyfile(source,target/'review_candidate.npy')
    if qualified:shutil.copyfile(source,trials['state_fine_actions']/'results/qualified_controller.npy')
    original=project/'experiments/state_arrivals/results'
    baseline=read(root/'results/validation/fixed_time.csv')
    incumbent=read(original/'review/case_metrics.csv')
    candidate_file=root/'results/refinement/validation_cases.csv' if refined else root/'results/validation/all_checkpoint_cases.csv'
    candidate=[r for r in read(candidate_file) if int(r['checkpoint_episode'])==chosen['episode']]
    assert len(candidate)==45
    pairs=[]
    for r in candidate:
        b=next(v for v in baseline if v['case_id']==r['case_id'])
        i=next(v for v in incumbent if v['case_id']==r['case_id'])
        pairs.append(dict(case_id=r['case_id'],demand=int(r['demand']),scenario=r['scenario'],seed=r['seed'],
            trial=chosen['trial'],method=chosen['method'],episode=900 if refined else chosen['episode'],
            refinement_proposal=chosen['episode'] if refined else '',qualified_replacement=qualified,
            **{f'{label}_{m}':float(row[prefix+m]) for label,row,prefix in [('baseline',b,''),('incumbent',i,'candidate_'),('candidate',r,'')] for m in METRICS}))
    csv_write(target/'case_metrics.csv',pairs)
    summary=[]
    for demand in (1200,2400,3600):
        for scenario in config.SCENARIOS:
            group=[r for r in pairs if r['demand']==demand and r['scenario']==scenario]
            metrics={f'{label}_{m}':(max if m=='longest_waiting_time' else mean)(r[f'{label}_{m}'] for r in group) for label in ('baseline','incumbent','candidate') for m in METRICS}
            summary.append(dict(demand=demand,scenario=scenario,cases=len(group),protected=(demand,scenario) in PROTECTED,
                no_regression_vs_incumbent=metrics['candidate_average_queue']<=metrics['incumbent_average_queue']+1e-9,
                change_vs_incumbent_percent=100*(metrics['candidate_average_queue']-metrics['incumbent_average_queue'])/metrics['incumbent_average_queue'],
                change_vs_fixed_time_percent=100*(metrics['candidate_average_queue']-metrics['baseline_average_queue'])/metrics['baseline_average_queue'],
                qualified_replacement=qualified,**metrics))
    csv_write(target/'controller_review.csv',summary)
    keys=list(dict.fromkeys(k for score in scores for k in score))
    csv_write(target/'all_trial_checkpoints.csv',[{k:score.get(k,'') for k in keys} for score in scores])
    result=dict(status='complete',one_controller=True,qualified_replacement=qualified,
        incumbent_retained=not qualified,review_candidate_label=label,trial=chosen['trial'],method=chosen['method'],
        episode=900 if refined else chosen['episode'],refinement_proposal=chosen['episode'] if refined else None,
        protected_pass=chosen['protected_pass'],accepted_checkpoints=len(accepted),protected_checkpoints=len(protected),
        review_candidate_sha256=digest(target/'review_candidate.npy'),
        incumbent_model=str(original/'qualified_controller.npy'),test_performance_evaluation_executed=False)
    dump(target/'selection.json',result)
    print(json.dumps(result,indent=2))
    for r in summary:print(r['demand'],r['scenario'],'protected',r['protected'],'incumbent change',round(r['change_vs_incumbent_percent'],3))


if __name__=='__main__':main()
