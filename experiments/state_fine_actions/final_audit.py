"""Replay the selected single table and independently verify refinement decisions."""
from concurrent.futures import ProcessPoolExecutor
import csv,json
from pathlib import Path
from statistics import mean
import numpy as np
import config
import train_multidemand as base
from evaluate import digest
from train_multidemand import csv_write,dump,METRICS
from .state import Agent,Environment
from .selection import assess

ROOT=Path(__file__).resolve().parent

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

class CountingAgent(Agent):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.counts=[0]*7;CountingAgent.latest=self
    def select_action(self,*a,**kw):
        action=super().select_action(*a,**kw);self.counts[action]+=1;return action

def replay(args):
    base.Agent=CountingAgent;base.Environment=Environment
    row=base.run_validation(args)
    row.update({f'action_{i}':v for i,v in enumerate(CountingAgent.latest.counts)})
    return row

def grouped(rows):
    return {(d,s):mean(float(r['average_queue']) for r in rows if int(r['demand'])==d and r['scenario']==s) for d in (1200,2400,3600) for s in config.SCENARIOS}

def main():
    results=ROOT/'results';review=results/'review'
    selection=json.loads((review/'selection.json').read_text())
    table=review/'review_candidate.npy';sha=digest(table)
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    cases=[c for c in manifest['cases'] if c['split']=='validation']
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(replay,[(c,table,'q_learning') for c in cases]))
    recorded=read(review/'case_metrics.csv')
    for r in rows:
        old=next(x for x in recorded if x['case_id']==r['case_id'])
        assert all(abs(float(old['candidate_'+m])-r[m])<1e-8 for m in METRICS)
        assert sum(r[f'action_{i}'] for i in range(7))==36 and r['teleports']==0
    baselines=[{k:v if k in ('case_id','scenario','controller') else float(v) for k,v in r.items()} for r in read(results/'validation/fixed_time.csv')]
    incumbent={(int(r['demand']),r['scenario']):float(r['candidate_average_queue']) for r in read(config.PROJECT_DIR/'experiments/state_arrivals/results/review/controller_review.csv')}
    score,_=assess(rows,baselines,incumbent)
    assert score['accepted']==selection['qualified_replacement']
    if score['accepted']:assert digest(results/'qualified_controller.npy')==sha
    assert digest(table)==sha and np.load(table).shape==(1260,7)
    csv_write(review/'replayed_case_metrics.csv',rows)
    csv_write(review/'action_usage.csv',[dict(demand=d,scenario=s,**{f'action_{i}':sum(r[f'action_{i}'] for r in rows if r['demand']==d and r['scenario']==s) for i in range(7)}) for d in (1200,2400,3600) for s in config.SCENARIOS])
    folder=results/'refinement';protocol=json.loads((folder/'protocol.json').read_text())
    assert protocol['status']=='complete'
    source=results/'checkpoints/q_table_900.npy'
    assert digest(source)==protocol['source_sha256']
    trained=np.load(source);current_table=np.load(results/'checkpoints/initial_projected.npy')
    visits=np.load(source.with_suffix('.visits.npy'))
    changed=np.flatnonzero(current_table.argmax(axis=1)!=trained.argmax(axis=1))
    order=sorted(map(int,changed),key=lambda i:((i//9)%7>=3,-int(visits[i].sum()),i))[:30]
    assert order==protocol['state_rows']
    current=grouped(read(folder/'initial_training_cases.csv'))
    commits=0
    for r in read(folder/'training_proposals.csv'):
        number=int(r['proposal']);groups=grouped(read(folder/f'proposal_{number:02}_training_cases.csv'))
        row=int(r['state_row']);assert row==order[number-1]
        proposal=current_table.copy();proposal[row]=trained[row]
        assert np.array_equal(proposal,np.load(folder/f'proposal_{number:02}_row_{row}.npy'))
        expected=all(groups[k]<=current[k]+1e-9 for k in groups) and any(groups[k]<current[k]-1e-9 for k in groups)
        assert expected==(r['committed']=='True')
        if expected:current=groups;current_table=proposal;commits+=1
    assert commits==protocol['commits']
    dump(results/'final_audit.json',dict(status='passed',one_controller=True,replayed_cases=45,
        all_requested_metrics_reproduced=True,refinement_commits_verified=commits,
        qualified_replacement=score['accepted'],protected_pass=score['protected_pass'],
        model_sha256=sha,fine_action_decisions=sum(r[f'action_{i}'] for r in rows for i in range(3,7)),
        graphs=False,test_performance_evaluation_executed=False))
    print(json.dumps(score,indent=2))

if __name__=='__main__':main()
