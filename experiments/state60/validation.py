"""Frozen validation worker, isolated for Windows multiprocessing."""
from train_multidemand import run_validation as original_validation
import train_multidemand as original
from .state import Agent, Environment


def run_validation(arguments):
    original.Agent=Agent
    original.Environment=Environment
    return original_validation(arguments)


def main():
    import argparse
    import json
    from pathlib import Path
    from concurrent.futures import ProcessPoolExecutor
    from evaluate import digest
    import config
    parser=argparse.ArgumentParser(description='Revalidate the frozen 60-state best checkpoint without training.')
    parser.add_argument('--output-dir',type=Path,required=True,help='Fresh output directory; never overwritten.')
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    settings=json.loads((folder/'results/settings.json').read_text())
    manifest_path=folder/'data/manifest.json'
    if settings['status']!='complete' or digest(manifest_path)!=settings['manifest_sha256']:
        raise ValueError('Require a complete experiment with unchanged data manifest.')
    table=folder/'results/best_q_table.npy'
    if digest(table)!=settings['best_table_sha256']:
        raise ValueError('Checkpoint hash differs from completed experiment.')
    if digest(folder/'state_definition.json')!=settings['state_definition_sha256']:
        raise ValueError('State definition changed.')
    cases=[c for c in json.loads(manifest_path.read_text())['cases'] if c['split']=='validation']
    if any(digest(config.PROJECT_DIR/c['route'])!=c['route_sha256'] for c in cases):
        raise ValueError('Validation demand changed.')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run_validation,[(c,table,controller) for c in cases for controller in ('fixed_time','q_learning')]))
    original.csv_write(args.output_dir/'runs.csv',rows)
    original.dump(args.output_dir/'settings.json',dict(status='complete',learning=False,epsilon=0,
        checkpoint_sha256=digest(table),cases=len(cases),state_definition=settings['state_definition_sha256']))
    print('Saved frozen validation CSV:',args.output_dir/'runs.csv')


if __name__=='__main__':main()
