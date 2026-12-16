"""Prepare native SUMO scenarios, train fresh four-category agent, validate to CSV."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import copy
import csv
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import tempfile
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import libsumo as traci
import traci.constants as tc

import config
from agents.q_learning import QLearningAgent
from environment.environment import SUMOEnvironment
from evaluate import digest, waiting_metrics
from prepare_evaluation_cases import xml_bytes

ROOT = config.RESULTS_DIR / 'multidemand_v2'
DATA = config.PROJECT_DIR / 'simulations/multidemand_v2'
BINS = (1.5, 3.5, 5.5)
METRICS = ('average_queue', 'average_waiting_time',
           *(f'average_waiting_time_{d}' for d in SUMOEnvironment.APPROACHES),
           'longest_waiting_time', 'completed_trips')


class Agent(QLearningAgent):
    N_STATES = 256

    @staticmethod
    def state_index(state):
        if len(state) != 4 or any(not 0 <= x < 4 for x in state):
            raise ValueError('Expected four categories in 0..3.')
        n, s, e, w = state
        return 64*n + 16*s + 4*e + w


class Environment(SUMOEnvironment):
    @staticmethod
    def _state(queues):
        return tuple(sum(q >= edge for edge in BINS) for q in queues)

    def reset(self, route_file, seed, gui=False, tripinfo_output=None):
        start = traci.start
        def launch(command, *args, **kwargs):
            return start([*command, '--time-to-teleport', '-1'], *args, **kwargs)
        with patch('environment.environment.traci', traci), patch.object(traci, 'getConnection', lambda:traci, create=True), patch.object(traci, 'start', launch):
            state = super().reset(route_file, seed, gui, tripinfo_output)
        for lanes in self.approach_lanes.values():
            for lane in lanes:
                self._connection.lane.subscribe(lane, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
        self._connection.simulation.subscribe([tc.VAR_DEPARTED_VEHICLES_NUMBER,
            tc.VAR_ARRIVED_VEHICLES_NUMBER, tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER])
        self.teleports = 0
        return state

    def _queues(self):
        sim = self._connection.simulation.getSubscriptionResults()
        self.teleports += sim[tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER]
        return tuple(sum(self._connection.lane.getSubscriptionResults(lane)[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                         for lane in self.approach_lanes[d]) for d in self.APPROACHES)

    def step(self, action):
        sim = self._connection.simulation
        with patch.object(sim, 'getDepartedNumber', lambda: sim.getSubscriptionResults()[tc.VAR_DEPARTED_VEHICLES_NUMBER]), patch.object(sim, 'getArrivedNumber', lambda: sim.getSubscriptionResults()[tc.VAR_ARRIVED_VEHICLES_NUMBER]):
            return super().step(action)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def allocate(total, weights):
    values = np.asarray(weights) / sum(weights) * total
    counts = np.floor(values).astype(int)
    order = np.argsort(-(values-counts), kind='stable')
    counts[order[:total-int(sum(counts))]] += 1
    return counts.tolist()


def prepare():
    if ROOT.exists() or DATA.exists():
        raise FileExistsError('Experiment exists; preserve it and use a new experiment name.')
    ROOT.mkdir(); DATA.mkdir(parents=True)
    cases = []
    template = ET.parse(config.SCENARIOS['balanced']).getroot()
    for split, variants, seedbase in [('training',5,5000),('validation',2,6000),('test',2,7000)]:
        folder = DATA / split; folder.mkdir()
        for demand in (1200,2400,3600):
            for scenario, shares in [('balanced',[.25]*4),('ns_heavy',[.35,.35,.15,.15]),('ew_heavy',[.15,.15,.35,.35])]:
                for variant in range(variants):
                    index = sum(c['split']==split for c in cases)
                    seed = seedbase+index
                    rng = np.random.default_rng(seed)
                    counts = allocate(demand, np.array(shares)+rng.uniform(-.012,.012,4))
                    root = ET.Element('routes')
                    for element in template:
                        if element.tag in ('vType','route'): root.append(copy.deepcopy(element))
                    for direction, count in zip('NSEW',counts):
                        for movement, number in zip(('straight','left','right'),allocate(count,[.7,.15,.15])):
                            # Separate six numbered flows vary the planned hourly schedule.
                            segments = allocate(number,rng.uniform(.85,1.15,6))
                            for segment, amount in enumerate(segments):
                                ET.SubElement(root,'flow',id=f'flow_{direction}_{movement}_{segment}',
                                    type='car',route=f'{direction}_{movement}',
                                    begin=str(segment*600+int(rng.integers(0,6))),
                                    end=str((segment+1)*600),number=str(amount),
                                    departLane='best',departSpeed='max')
                    flows=root.findall('flow')
                    for flow in flows: root.remove(flow)
                    for flow in sorted(flows,key=lambda f:float(f.get('begin'))): root.append(flow)
                    name=f'{demand}_{scenario}_{variant+1:02}'
                    route=folder/(name+'.rou.xml'); route.write_bytes(xml_bytes(root))
                    cfg=ET.Element('configuration'); inputs=ET.SubElement(cfg,'input')
                    ET.SubElement(inputs,'net-file',value=os.path.relpath(config.NET_FILE,folder).replace('\\','/'))
                    ET.SubElement(inputs,'route-files',value=route.name)
                    time=ET.SubElement(cfg,'time')
                    for key,val in [('begin',0),('end',3600),('step-length',1)]: ET.SubElement(time,key,value=str(val))
                    ET.SubElement(ET.SubElement(cfg,'random_number'),'seed',value=str(seed))
                    ET.SubElement(ET.SubElement(cfg,'processing'),'time-to-teleport',value='-1')
                    cfgpath=folder/(name+'.sumocfg'); cfgpath.write_bytes(xml_bytes(cfg))
                    assert sum(int(f.get('number')) for f in root.findall('flow'))==demand
                    cases.append(dict(id=split+'_'+name,split=split,demand=demand,scenario=scenario,
                        seed=seed,route=str(route.relative_to(config.PROJECT_DIR)),route_sha256=digest(route),
                        sumocfg=str(cfgpath.relative_to(config.PROJECT_DIR)),approach_counts=counts))
    assert len({c['route_sha256'] for c in cases})==len(cases)
    dump(DATA/'manifest.json',dict(cases=cases,thresholds=BINS,network_sha256=digest(config.NET_FILE),
        design='Distinct directional allocations and six-segment numbered arrival schedules; seeds alone are not demand variants.',
        test_policy='Test scenarios prepared but not executed during checkpoint selection.'))
    return cases


def run_validation(args):
    case, table, controller = args
    agent=Agent(); agent.load(table); agent.epsilon=0
    before=agent.q_table.copy()
    env=Environment(); route=config.PROJECT_DIR/case['route']
    with tempfile.TemporaryDirectory() as temporary:
        trip=Path(temporary)/'trips.xml'
        try:
            state=env.reset(route,case['seed'],tripinfo_output=trip); done=False
            while not done:
                state,_,done,info=env.step(0 if controller=='fixed_time' else agent.select_action(state,training=False))
            env.close()
            waits=waiting_metrics(trip,route,info['total_departed'])
            assert np.array_equal(before,agent.q_table) and env.teleports==0
            assert info['total_arrived']<=info['total_departed']<=case['demand']
            return dict(case_id=case['id'],demand=case['demand'],scenario=case['scenario'],seed=case['seed'],
                controller=controller,average_queue=info['episode_average_queue'],**waits,
                completed_trips=info['total_arrived'],expected_vehicles=case['demand'],
                not_departed=case['demand']-info['total_departed'],
                unfinished_demand=case['demand']-info['total_arrived'],teleports=env.teleports)
        finally: env.close()


def run():
    protected={str(p):digest(p) for p in [config.NET_FILE,config.PROJECT_DIR/'config.py',*config.SCENARIOS.values(),*sorted((config.PROJECT_DIR/'Q-tables').glob('*.npy'))]}
    if (ROOT/'settings.json').exists():
        raise FileExistsError('Training results already exist; choose a new experiment name.')
    cases=(json.loads((DATA/'manifest.json').read_text())['cases']
           if (DATA/'manifest.json').exists() else prepare())
    assert all(digest(config.PROJECT_DIR/c['route'])==c['route_sha256'] for c in cases)
    training=[c for c in cases if c['split']=='training']; validation=[c for c in cases if c['split']=='validation']
    checkpoint_dir=ROOT/'checkpoints'; checkpoint_dir.mkdir()
    settings=dict(status='running',started_at_utc=datetime.now(timezone.utc).isoformat(),
        thresholds=BINS,q_shape=[Agent.N_STATES,3],episodes_requested=360,episodes_completed=0,
        learning_rate=.1,discount_factor=.95,epsilon_start=1.,epsilon_min=.05,epsilon_decay=.99,
        selection='Lowest mean validation average_queue over all 18 equally weighted cases; tie: highest completed trips; then earlier episode.',
        protected_inputs=protected,manifest_sha256=digest(DATA/'manifest.json'),
        script_sha256=digest(__file__),training_seed=20261215,sumo_version=traci.getVersion(),
        waiting_definition='Per-departed-vehicle cumulative stopped time, including unfinished trips; excludes insertion delay. Overall is vehicle-weighted across approaches.',
        queue_definition='Mean total stopped incoming vehicles sampled each second over the full hour.',
        max_wait_definition='Maximum cumulative stopped time of any departed vehicle, including unfinished trips.',
        test_executed=False)
    dump(ROOT/'settings.json',settings)
    agent=Agent(seed=20261215); rng=np.random.default_rng(20261215)
    groups=[ [c for c in training if c['demand']==d and c['scenario']==s] for d in (1200,2400,3600) for s in config.SCENARIOS]
    history=[]; scores=[]; all_validation=[]
    try:
        for block in range(40):
            for groupindex in rng.permutation(9):
                group=groups[groupindex]; case=group[block%len(group)]
                episode=len(history)+1; seed=8000+episode
                env=Environment(); counts=[0]*3; reward=0.; epsilon=agent.epsilon
                try:
                    state=env.reset(config.PROJECT_DIR/case['route'],seed);done=False
                    while not done:
                        action=agent.select_action(state); next_state,r,done,info=env.step(action)
                        agent.update(state,action,r,next_state,done);state=next_state
                        counts[action]+=1;reward+=r
                    assert env.teleports==0
                    history.append(dict(episode=episode,case_id=case['id'],demand=case['demand'],scenario=case['scenario'],seed=seed,
                        epsilon=epsilon,reward=reward,average_queue=info['episode_average_queue'],completed_trips=info['total_arrived'],
                        not_departed=case['demand']-info['total_departed'],**{f'action_{i}':n for i,n in enumerate(counts)}))
                    agent.decay_epsilon()
                finally: env.close()
                csv_write(ROOT/'training.csv',history)
                settings['episodes_completed']=episode;dump(ROOT/'settings.json',settings)
                print(f"Episode {episode}/360 {case['demand']} {case['scenario']} queue={history[-1]['average_queue']:.2f} epsilon={epsilon:.3f}",flush=True)
                if episode%90==0:
                    table=checkpoint_dir/f'q_table_{episode}.npy';agent.save(table)
                    dump(table.with_suffix('.json'),dict(episode=episode,thresholds=BINS,epsilon=agent.epsilon,
                        rng_state=agent.rng.bit_generator.state,sha256=digest(table)))
                    with ProcessPoolExecutor(max_workers=4) as pool:
                        rows=list(pool.map(run_validation,[(c,table,'q_learning') for c in validation]))
                    for row in rows: row['checkpoint_episode']=episode
                    all_validation.extend(rows);csv_write(ROOT/'validation_all_checkpoints.csv',all_validation)
                    scores.append(dict(episode=episode,mean_queue=mean(r['average_queue'] for r in rows),
                        mean_throughput=mean(r['completed_trips'] for r in rows),sha256=digest(table)))
                    csv_write(ROOT/'checkpoint_selection.csv',scores)
                    print('Validated checkpoint:',scores[-1],flush=True)
        best=min(scores,key=lambda s:(s['mean_queue'],-s['mean_throughput'],s['episode']))
        table=checkpoint_dir/f"q_table_{best['episode']}.npy"
        shutil.copyfile(table,ROOT/'best_q_table.npy')
        with ProcessPoolExecutor(max_workers=4) as pool:
            baseline=list(pool.map(run_validation,[(c,table,'fixed_time') for c in validation]))
        bestrows=[r for r in all_validation if r['checkpoint_episode']==best['episode']]
        result=[]
        for case in validation:
            a=next(r for r in baseline if r['case_id']==case['id']);b=next(r for r in bestrows if r['case_id']==case['id'])
            result.append(dict(case_id=case['id'],demand_vehicles_per_hour=case['demand'],scenario=case['scenario'],seed=case['seed'],
                best_checkpoint_episode=best['episode'],
                **{f'{label}_{m}':r[m] for label,r in [('baseline',a),('agent',b)] for m in METRICS},
                baseline_not_departed=a['not_departed'],agent_not_departed=b['not_departed'],
                baseline_unfinished_demand=a['unfinished_demand'],agent_unfinished_demand=b['unfinished_demand']))
        csv_write(ROOT/'best_checkpoint_validation.csv',result)
        summary=[]
        for demand in (1200,2400,3600):
            for scenario in config.SCENARIOS:
                group=[r for r in result if r['demand_vehicles_per_hour']==demand and r['scenario']==scenario]
                summary.append(dict(demand_vehicles_per_hour=demand,scenario=scenario,cases=len(group),best_checkpoint_episode=best['episode'],
                    **{f'{label}_{m}':(max if m=='longest_waiting_time' else mean)(r[f'{label}_{m}'] for r in group)
                       for label in ('baseline','agent') for m in METRICS}))
        csv_write(ROOT/'best_checkpoint_summary.csv',summary)
        assert all(digest(p)==h for p,h in protected.items())
        settings.update(status='complete',best_checkpoint=best,protected_inputs_unchanged=True,
            best_table_sha256=digest(ROOT/'best_q_table.npy'))
    except BaseException as error:
        settings.update(status='failed',error=repr(error));raise
    finally:
        settings['finished_at_utc']=datetime.now(timezone.utc).isoformat();dump(ROOT/'settings.json',settings)


if __name__=='__main__': run()
