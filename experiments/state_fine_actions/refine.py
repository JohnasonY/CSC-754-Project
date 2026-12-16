"""Training-only conservative policy refinement, then frozen validation gates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import numpy as np
import config
from evaluate import digest
from train_multidemand import csv_write,dump
from experiments.state_fine_actions.selection import assess,selection_key
from .validation import run_validation


def group_queues(rows):
    return {(d,s):mean(r['average_queue'] for r in rows if r['demand']==d and r['scenario']==s)
            for d in (1200,2400,3600) for s in config.SCENARIOS}


def run():
    root=Path(__file__).resolve().parent
    settings=json.loads((root/'results/settings.json').read_text())
    assert settings['status']=='complete'
    folder=root/'results/refinement';folder.mkdir(exist_ok=False)
    manifest=json.loads((root/'data/manifest.json').read_text())
    training=[c for c in manifest['cases'] if c['split']=='training']
    validation=[c for c in manifest['cases'] if c['split']=='validation']
    import csv
    def read(path):
        with path.open(newline='') as f:return list(csv.DictReader(f))
    incumbent_path=config.PROJECT_DIR/'experiments/state_arrivals/results/review/controller_review.csv'
    incumbent={(int(r['demand']),r['scenario']):float(r['candidate_average_queue']) for r in read(incumbent_path)}
    baseline=[{k:(v if k in ('case_id','scenario','controller') else float(v)) for k,v in r.items()}
              for r in read(root/'results/validation/fixed_time.csv')]
    initial=root/'results/checkpoints/initial_projected.npy'
    source=root/'results/checkpoints/q_table_900.npy'
    current=np.load(initial);trained=np.load(source)
    visits=np.load(source.with_suffix('.visits.npy'))
    changed=np.flatnonzero(current.argmax(axis=1)!=trained.argmax(axis=1))
    order=sorted(map(int,changed),key=lambda i:((i//9)%7>=3,-int(visits[i].sum()),i))[:30]
    protocol=dict(status='running',source='Fixed final 900-episode table, not the validation-selected table.',
        source_sha256=digest(source),initial_sha256=digest(initial),
        rule='One pass, at most 30 changed states, prioritizing the original three previous-plan states, then training visit count. Commit only if all nine training group queues are no higher than the current policy and at least one strictly improves. No validation outcomes affect commits.',
        state_rows=order,all_changed_rows=len(changed),training_cases=len(training),validation_cases=len(validation),
        validation_rule='Same incumbent-protection and remaining-four no-regression gate as the trained checkpoints.',
        one_controller=True,graphs=False,commits=0,tests=51)
    dump(folder/'protocol.json',protocol)
    history=[];scores=[];all_val=[];all_groups=[]
    table=folder/'current.npy';np.save(table,current,allow_pickle=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        metrics=list(pool.map(run_validation,[(c,table,'q_learning') for c in training]))
        current_groups=group_queues(metrics)
        csv_write(folder/'initial_training_cases.csv',metrics)
        for number,row in enumerate(order,1):
            proposal=current.copy();proposal[row]=trained[row]
            path=folder/f'proposal_{number:02}_row_{row}.npy';np.save(path,proposal,allow_pickle=False)
            measured=list(pool.map(run_validation,[(c,path,'q_learning') for c in training]))
            groups=group_queues(measured)
            commit=all(groups[k]<=current_groups[k]+1e-9 for k in groups) and any(groups[k]<current_groups[k]-1e-9 for k in groups)
            record=dict(proposal=number,state_row=row,training_visits=int(visits[row].sum()),
                previous_action=int(current[row].argmax()),proposed_action=int(proposal[row].argmax()),
                maximum_training_queue_change=max(groups[k]-current_groups[k] for k in groups),
                improved_training_groups=sum(groups[k]<current_groups[k]-1e-9 for k in groups),committed=commit)
            history.append(record);csv_write(folder/'training_proposals.csv',history)
            csv_write(folder/f'proposal_{number:02}_training_cases.csv',measured)
            if commit:
                current=proposal;current_groups=groups;protocol['commits']+=1
                frozen=list(pool.map(run_validation,[(c,path,'q_learning') for c in validation]))
                score,by_group=assess(frozen,baseline,incumbent)
                score.update(episode=number,proposal=number,state_row=row,sha256=digest(path),model_path=str(path.relative_to(config.PROJECT_DIR)))
                scores.append(score)
                for r in frozen:r['checkpoint_episode']=number
                for r in by_group:r['checkpoint_episode']=number
                all_val.extend(frozen);all_groups.extend(by_group)
                csv_write(folder/'validation_scores.csv',scores)
                csv_write(folder/'validation_cases.csv',all_val)
                csv_write(folder/'validation_groups.csv',all_groups)
            dump(folder/'protocol.json',protocol)
            print('Refinement',number,'/',len(order),'state',row,'commit',commit,'validation accepted',scores[-1]['accepted'] if commit else 'not evaluated',flush=True)
    if scores:
        best=min(scores,key=selection_key)
        protocol['best_validated_refinement']=best
        if best['accepted']:
            import shutil
            shutil.copyfile(config.PROJECT_DIR/best['model_path'],folder/'accepted_q_table.npy')
    protocol['status']='complete';dump(folder/'protocol.json',protocol)


if __name__=='__main__':run()
