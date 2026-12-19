"""python -m experiments.state_fine_actions.training -- prepares and runs the experiment."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import copy
import csv
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import xml.etree.ElementTree as ET
import numpy as np
import libsumo
import config
from evaluate import digest
from prepare_evaluation_cases import xml_bytes
from train_multidemand import allocate,csv_write,dump,METRICS
from .validation import run_validation
from .selection import assess,selection_key
from .state import Agent,Environment,project,PLANS,PREVIOUS_PRIOR

ROOT=config.PROJECT_DIR/'experiments/state_fine_actions'
INCUMBENT=config.PROJECT_DIR/'experiments/state_arrivals'
DATA=ROOT/'data'
RESULTS=ROOT/'results'
EPISODES=900
SEED=20261221


def save_config(route,seed):
    root=ET.Element('configuration');inputs=ET.SubElement(root,'input')
    ET.SubElement(inputs,'net-file',value=os.path.relpath(config.NET_FILE,route.parent).replace('\\','/'))
    ET.SubElement(inputs,'route-files',value=route.name)
    time=ET.SubElement(root,'time')
    for key,value in [('begin',0),('end',3600),('step-length',1)]:ET.SubElement(time,key,value=str(value))
    ET.SubElement(ET.SubElement(root,'random_number'),'seed',value=str(seed))
    ET.SubElement(ET.SubElement(root,'processing'),'time-to-teleport',value='-1')
    path=route.with_name(route.name.replace('.rou.xml','.sumocfg'));path.write_bytes(xml_bytes(root))
    return str(path.relative_to(config.PROJECT_DIR))


def prepare():
    if DATA.exists() or RESULTS.exists():raise FileExistsError('Existing experiment is never overwritten.')
    DATA.mkdir();RESULTS.mkdir()
    for split in ('training','validation','test'):(DATA/split).mkdir()
    for folder in ('training','validation','checkpoints'):(RESULTS/folder).mkdir()
    source=config.PROJECT_DIR/'experiments/state60/data/manifest.json'
    manifest=json.loads(source.read_text());cases=manifest['cases']
    for case in cases:
        original=config.PROJECT_DIR/case['route']
        assert digest(original)==case['route_sha256']
        route=DATA/case['split']/original.name;shutil.copyfile(original,route)
        case['route']=str(route.relative_to(config.PROJECT_DIR));case['sumocfg']=save_config(route,case['seed'])
    template=ET.parse(config.SCENARIOS['balanced']).getroot()
    for demand in (1200,2400,3600):
        for scenario,shares in [('balanced',[.25]*4),('ns_heavy',[.35,.35,.15,.15]),('ew_heavy',[.15,.15,.35,.35])]:
            for variant in (3,4,5):
                seed=6100+sum(c['split']=='validation' for c in cases)
                rng=np.random.default_rng(seed)
                counts=allocate(demand,np.asarray(shares)+rng.uniform(-.012,.012,4))
                root=ET.Element('routes')
                for element in template:
                    if element.tag in ('vType','route'):root.append(copy.deepcopy(element))
                flows=[]
                for direction,count in zip('NSEW',counts):
                    for movement,number in zip(('straight','left','right'),allocate(count,[.7,.15,.15])):
                        for segment,amount in enumerate(allocate(number,rng.uniform(.85,1.15,6))):
                            flows.append(ET.Element('flow',id=f'flow_{direction}_{movement}_{segment}',type='car',route=f'{direction}_{movement}',begin=str(segment*600+int(rng.integers(0,6))),end=str((segment+1)*600),number=str(amount),departLane='best',departSpeed='max'))
                for flow in sorted(flows,key=lambda f:float(f.get('begin'))):root.append(flow)
                name=f'{demand}_{scenario}_{variant:02}'
                route=DATA/'validation'/(name+'.rou.xml');route.write_bytes(xml_bytes(root))
                cases.append(dict(id='validation_'+name,split='validation',demand=demand,scenario=scenario,seed=seed,
                    route=str(route.relative_to(config.PROJECT_DIR)),route_sha256=digest(route),sumocfg=save_config(route,seed),approach_counts=counts))
    assert len(cases)==108 and len({c['route_sha256'] for c in cases})==108
    dump(DATA/'manifest.json',dict(cases=cases,network_sha256=digest(config.NET_FILE),source_manifest_sha256=digest(source),test_executed=False))
    dump(ROOT/'state_definition.json',dict(q_shape=[1260,7],state_shape=[4,5,7,3,3],
        features=['queue_congestion','queue_imbalance','previous_actual_plan','arrival_volume','arrival_imbalance'],
        queue_congestion_edges=[10,18,30],queue_imbalance_edges=[-.3,-.1,.1,.3],arrival_window_seconds=300,
        arrival_volume_edges=[1800,3000],arrival_imbalance_edges=[-.15,.15],initial_state=[0,2,0,0,1],
        timing_plans=PLANS,previous_plan_initial_prior=PREVIOUS_PRIOR,
        arrival_measure='Actual upstream entries over previous three completed cycles; no scenario labels or future demand are policy inputs.',
        initialization='Original action values copied from the qualified 540x3 model. New-action interpolated priors are capped 0.01 below the best original value. Initial greedy behavior is identical; new previous-plan states use nearest-plan priors, with directional ties mapped to the favoring family.',
        cycle_seconds=100,yellow_seconds=3,all_red_seconds=2,one_controller=True,
        protected_groups=['1200_ns_heavy','1200_ew_heavy','2400_ns_heavy','3600_ns_heavy','3600_ew_heavy'],
        protection_metric='Mean validation queue against the current qualified arrival controller; remaining four must not regress and at least one must improve. Other metrics reported separately.'))
    csv_write(ROOT/'timing_choices.csv',[dict(action=i,NS_left=p[0],NS_green=p[1],EW_left=p[2],EW_green=p[3],cycle_seconds=100) for i,p in PLANS.items()])
    return cases


def score_checkpoint(rows,baselines):
    with (INCUMBENT/'results/review/controller_review.csv').open(newline='') as f:
        incumbent={(int(r['demand']),r['scenario']):float(r['candidate_average_queue']) for r in csv.DictReader(f)}
    return assess(rows,baselines,incumbent)


def run():
    protected={str(p):digest(p) for p in [config.NET_FILE,config.PROJECT_DIR/'config.py',
        config.PROJECT_DIR/'experiments/state60/results/best_q_table.npy',
        config.PROJECT_DIR/'results/multidemand_v2/best_q_table.npy',INCUMBENT/'results/qualified_controller.npy',*sorted((config.PROJECT_DIR/'Q-tables').glob('*.npy'))]}
    cases=prepare();training=[c for c in cases if c['split']=='training'];validation=[c for c in cases if c['split']=='validation']
    reference=RESULTS/'checkpoints/reference_zero.npy';Agent().save(reference)
    settings=dict(status='preparing_baselines',episodes_requested=EPISODES,episodes_completed=0,
        state_definition_sha256=digest(ROOT/'state_definition.json'),manifest_sha256=digest(DATA/'manifest.json'),
        protected_inputs=protected,training_seed=SEED,learning_rate='max(0.002, 0.01/sqrt(1+state_action_visits/50))',discount_factor=.95,
        epsilon_start=.15,epsilon_min=.03,epsilon_decay=.997,q_shape=[1260,7],sumo_version=libsumo.getVersion(),
        reward='Negative cycle mean queue divided by fixed-time mean queue for the corresponding demand/pattern group. Scales use only 45 training demand files with representative seeds, never validation outcomes.',
        selection='Hard gate: all five protected means and all remaining four must not exceed incumbent (1e-9 numerical tolerance), with at least one remaining group strictly improved. Among accepted models minimize worst other-four baseline regression. Rejected models remain diagnostic only.',
        incumbent_table_sha256=digest(INCUMBENT/'results/qualified_controller.npy'),
        script_sha256=digest(__file__),state_source_sha256=digest(ROOT/'state.py'),
        started_at_utc=datetime.now(timezone.utc).isoformat(),test_executed=False)
    dump(RESULTS/'settings.json',settings)
    previous_manifest=json.loads((INCUMBENT/'data/manifest.json').read_text())
    assert [(c['id'],c['seed'],c['route_sha256']) for c in cases]==[(c['id'],c['seed'],c['route_sha256']) for c in previous_manifest['cases']]
    def cached(path):
        with path.open(newline='') as f:
            return [{k:(v if k in ('case_id','scenario','controller') else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
    baseline_training=cached(INCUMBENT/'results/training/baseline_references.csv')
    baseline_validation=cached(INCUMBENT/'results/validation/fixed_time.csv')
    settings['baseline_cache_sha256']={str(p):digest(p) for p in [INCUMBENT/'results/training/baseline_references.csv',INCUMBENT/'results/validation/fixed_time.csv']}
    csv_write(RESULTS/'training/baseline_references.csv',baseline_training)
    csv_write(RESULTS/'validation/fixed_time.csv',baseline_validation)
    scales={(d,s):max(1.,mean(r['average_queue'] for r in baseline_training if r['demand']==d and r['scenario']==s)) for d in (1200,2400,3600) for s in config.SCENARIOS}
    dump(RESULTS/'training/reward_scales.json',{f'{d}_{s}':v for (d,s),v in scales.items()})
    settings['status']='running';dump(RESULTS/'settings.json',settings)
    agent=Agent(seed=SEED)
    source=np.load(INCUMBENT/'results/qualified_controller.npy',allow_pickle=False)
    assert source.shape==(540,3)
    agent.q_table=project(source)
    agent.epsilon=.15
    agent.save(RESULTS/'checkpoints/initial_projected.npy')
    settings['initialization']='Compatible incumbent action values retained, with conservative interpolated fine-action priors; initial greedy policy preserved. Not an RNG-exact resume.'
    settings['initial_projected_sha256']=digest(RESULTS/'checkpoints/initial_projected.npy')
    dump(RESULTS/'settings.json',settings)
    rng=np.random.default_rng(SEED)
    groups=[[c for c in training if c['demand']==d and c['scenario']==s] for d in (1200,2400,3600) for s in config.SCENARIOS]
    history=[];scores=[];validation_rows=[];group_rows=[]
    try:
        with (RESULTS/'training/training.csv').open('w',newline='') as f:
            writer=None
            for block in range(EPISODES//9):
                for groupindex in rng.permutation(9):
                    case=groups[groupindex][block%5];episode=len(history)+1;seed=40000+episode
                    env=Environment();epsilon=agent.epsilon;scale=scales[case['demand'],case['scenario']];reward=0.;actions=[0]*7
                    try:
                        state=env.reset(config.PROJECT_DIR/case['route'],seed);done=False
                        while not done:
                            action=agent.select_action(state);next_state,raw_reward,done,info=env.step(action)
                            r=raw_reward/scale;agent.update(state,action,r,next_state,done);state=next_state
                            reward+=r;actions[action]+=1
                        assert env.teleports==0
                        row=dict(episode=episode,case_id=case['id'],demand=case['demand'],scenario=case['scenario'],seed=seed,
                            epsilon=epsilon,reward_scale=scale,normalized_reward=reward,average_queue=info['episode_average_queue'],
                            completed_trips=info['total_arrived'],not_departed=case['demand']-info['total_departed'],
                            observed_ns_entries=info['observed_ns_entries'],observed_ew_entries=info['observed_ew_entries'],
                            last_arrival_ns_rate=info['arrival_ns_per_hour'],last_arrival_ew_rate=info['arrival_ew_per_hour'],
                            **{f'action_{i}':n for i,n in enumerate(actions)})
                        history.append(row)
                        if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);f.flush()
                        agent.epsilon=max(.03,agent.epsilon*.997)
                    finally:env.close()
                    if episode%9==0:
                        settings['episodes_completed']=episode;dump(RESULTS/'settings.json',settings)
                        print(f'Episode {episode}/{EPISODES} epsilon={agent.epsilon:.4f}',flush=True)
                    if episode%90==0:
                        table=RESULTS/f'checkpoints/q_table_{episode}.npy';agent.save(table)
                        np.save(table.with_suffix('.visits.npy'),agent.visits,allow_pickle=False)
                        dump(table.with_suffix('.json'),dict(episode=episode,epsilon=agent.epsilon,rng_state=agent.rng.bit_generator.state,sha256=digest(table),state_definition=settings['state_definition_sha256']))
                        with ProcessPoolExecutor(max_workers=4) as pool:
                            rows=list(pool.map(run_validation,[(c,table,'q_learning') for c in validation]))
                        score,by_group=score_checkpoint(rows,baseline_validation)
                        score.update(episode=episode,sha256=digest(table));scores.append(score)
                        for r in rows:r['checkpoint_episode']=episode
                        for r in by_group:r['checkpoint_episode']=episode
                        validation_rows.extend(rows);group_rows.extend(by_group)
                        csv_write(RESULTS/'validation/checkpoint_selection.csv',scores)
                        csv_write(RESULTS/'validation/all_checkpoint_cases.csv',validation_rows)
                        csv_write(RESULTS/'validation/all_checkpoint_scenarios.csv',group_rows)
                        print('Checkpoint',json.dumps(score),flush=True)
        best=min(scores,key=selection_key)
        table=RESULTS/f"checkpoints/q_table_{best['episode']}.npy";shutil.copyfile(table,RESULTS/'best_candidate_q_table.npy')
        if best['accepted']:shutil.copyfile(table,RESULTS/'accepted_q_table.npy')
        rows=[r for r in validation_rows if r['checkpoint_episode']==best['episode']]
        pairs=[]
        for case in validation:
            a=next(r for r in baseline_validation if r['case_id']==case['id']);b=next(r for r in rows if r['case_id']==case['id'])
            pairs.append(dict(case_id=case['id'],demand=case['demand'],scenario=case['scenario'],seed=case['seed'],best_checkpoint_episode=best['episode'],
                **{f'{label}_{m}':r[m] for label,r in [('baseline',a),('agent',b)] for m in METRICS},
                baseline_not_departed=a['not_departed'],agent_not_departed=b['not_departed'],
                baseline_unfinished_demand=a['unfinished_demand'],agent_unfinished_demand=b['unfinished_demand']))
        csv_write(RESULTS/'validation/candidate_validation.csv',pairs)
        summary=[]
        for g in [r for r in group_rows if r['checkpoint_episode']==best['episode']]:
            selected=[r for r in pairs if r['demand']==g['demand'] and r['scenario']==g['scenario']]
            summary.append(dict(**g,cases=len(selected),queue_improved=g['queue_change_percent']<0,
                **{f'{label}_{m}':(max if m=='longest_waiting_time' else mean)(r[f'{label}_{m}'] for r in selected) for label in ('baseline','agent') for m in METRICS}))
        csv_write(RESULTS/'validation/candidate_summary.csv',summary)
        assert all(digest(p)==v for p,v in protected.items())
        settings.update(status='complete',episodes_completed=EPISODES,best_checkpoint=best,
            candidate_sha256=digest(RESULTS/'best_candidate_q_table.npy'),protected_inputs_unchanged=True,
            replacement_accepted=best['accepted'],incumbent_retained=not best['accepted'],
            all_nine_improved=best['all_nine_improved'])
    except BaseException as error:
        settings.update(status='failed',error=repr(error));raise
    finally:
        settings['finished_at_utc']=datetime.now(timezone.utc).isoformat();dump(RESULTS/'settings.json',settings)


if __name__=='__main__':run()
