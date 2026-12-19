"""Run with: python -m experiments.state60.training"""
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import config
from evaluate import digest
import train_multidemand as original
from .state import Agent, Environment, CONGESTION_EDGES, IMBALANCE_EDGES
from .validation import run_validation

EXPERIMENT=config.PROJECT_DIR/'experiments/state60'
DATA=EXPERIMENT/'data'
RESULTS=EXPERIMENT/'results'


def prepare():
    if DATA.exists() or RESULTS.exists():
        raise FileExistsError('State60 experiment already has data or results; preserve it.')
    source=config.PROJECT_DIR/'simulations/multidemand_v2/manifest.json'
    manifest=json.loads(source.read_text())
    DATA.mkdir(); RESULTS.mkdir()
    for split in ('training','validation','test'): (DATA/split).mkdir()
    for case in manifest['cases']:
        route_source=config.PROJECT_DIR/case['route']
        if digest(route_source)!=case['route_sha256']: raise ValueError('Source demand changed.')
        route=DATA/case['split']/route_source.name
        shutil.copyfile(route_source,route)
        cfg=ET.parse(config.PROJECT_DIR/case['sumocfg'])
        cfg.find('input/net-file').set('value',os.path.relpath(config.NET_FILE,route.parent).replace('\\','/'))
        cfg.find('input/route-files').set('value',route.name)
        cfgpath=route.with_name(route.name.replace('.rou.xml','.sumocfg'))
        cfg.write(cfgpath,encoding='utf-8',xml_declaration=True)
        case['route']=str(route.relative_to(config.PROJECT_DIR))
        case['sumocfg']=str(cfgpath.relative_to(config.PROJECT_DIR))
    manifest.pop('thresholds',None)
    manifest.update(source_manifest_sha256=digest(source),state_definition='../state_definition.json',
                    source_routes_identical=True)
    original.dump(DATA/'manifest.json',manifest)
    original.dump(EXPERIMENT/'state_definition.json',dict(
        state_shape=[4,5,3],q_shape=[60,3],
        features=['total_cycle_average_queue_category','relative_NS_minus_EW_queue_category','previous_plan'],
        congestion_edges=CONGESTION_EDGES,imbalance_edges=IMBALANCE_EDGES,
        imbalance_measure='(north+south-east-west)/(north+south+east+west); zero if total queue is zero',
        imbalance_categories=['strong_EW','weak_EW','balanced','weak_NS','strong_NS'],
        imbalance_boundary_rule='Exact +/-0.1 is balanced; exact +/-0.3 is weakly biased.',
        initial_state=[0,2,0],initial_previous_plan_convention='Balanced plan 0 at empty reset',
        index='15*congestion + 3*imbalance + previous_plan',
        congestion_calibration='Post-900-second matched-plan development medians were 6.72,13.91,22.38 total stopped vehicles at low/medium/high demand. Rounded adjacent midpoint boundaries are 10 and 18. Stable high-demand p99 was 25.369; 30 marks a separate elevated-congestion bin.',
        imbalance_calibration='Symmetric +/-0.1 neutral band covers the 90th-percentile absolute balanced-pressure observations at medium/high demand (0.074/0.075). +/-0.3 distinguishes stronger imbalances. Low-demand ratios are noisier (balanced p90=0.256). These are fixed pilot choices, not optimized control thresholds.',
        controls='Same 360 episodes, training seed, schedule, traffic, reward and learning parameters as multidemand_v2; only state representation differs.'))


def run():
    prepare()
    original.ROOT=RESULTS;original.DATA=DATA
    original.Agent=Agent;original.Environment=Environment
    original.BINS={'total_queue':CONGESTION_EDGES,'relative_imbalance':IMBALANCE_EDGES}
    original.run_validation=run_validation
    original.run()
    for name in ('training','validation'): (RESULTS/name).mkdir()
    shutil.move(str(RESULTS/'training.csv'),str(RESULTS/'training/training.csv'))
    for name in ('best_checkpoint_validation.csv','best_checkpoint_summary.csv',
                 'validation_all_checkpoints.csv','checkpoint_selection.csv'):
        shutil.move(str(RESULTS/name),str(RESULTS/'validation'/name))
    settings_path=RESULTS/'settings.json'
    settings=json.loads(settings_path.read_text())
    settings['state_definition_sha256']=digest(EXPERIMENT/'state_definition.json')
    settings['experiment_source_sha256']={p.name:digest(p) for p in EXPERIMENT.glob('*.py')}
    settings['controlled_comparison']='Same training/validation cases, seeds, reward, hyperparameters and 360-episode schedule as multidemand_v2.'
    original.dump(settings_path,settings)


if __name__=='__main__':run()
