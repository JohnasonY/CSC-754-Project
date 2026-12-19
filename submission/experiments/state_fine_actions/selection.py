"""Protect the five improved means and require progress in the remaining four."""
from statistics import mean
from experiments.state60_balanced.training import score_checkpoint as queue_score

PROTECTED={(1200,'ns_heavy'),(1200,'ew_heavy'),(2400,'ns_heavy'),(3600,'ns_heavy'),(3600,'ew_heavy')}


def assess(rows,baselines,incumbent):
    score,groups=queue_score(rows,baselines)
    for g in groups:
        key=(g['demand'],g['scenario']);reference=incumbent[key]
        g.update(incumbent_queue=reference,protected=key in PROTECTED,
            change_vs_incumbent_percent=100*(g['agent_queue']-reference)/reference,
            no_regression_vs_incumbent=g['agent_queue']<=reference+1e-9)
    p=[g for g in groups if g['protected']];targets=[g for g in groups if not g['protected']]
    protected_pass=all(g['no_regression_vs_incumbent'] for g in p)
    targets_pass=all(g['no_regression_vs_incumbent'] for g in targets)
    improved=any(g['agent_queue']<g['incumbent_queue']-1e-9 for g in targets)
    score.update(protected_pass=protected_pass,other_four_no_regression=targets_pass,
        at_least_one_other_improved=improved,accepted=protected_pass and targets_pass and improved,
        protected_violations=sum(not g['no_regression_vs_incumbent'] for g in p),
        gate_violations=sum(not g['no_regression_vs_incumbent'] for g in groups),
        maximum_regression_vs_incumbent_percent=max(g['change_vs_incumbent_percent'] for g in groups),
        worst_other_four_change_percent=max(g['queue_change_percent'] for g in targets),
        mean_other_four_change_percent=mean(g['queue_change_percent'] for g in targets))
    return score,groups


def selection_key(s):
    if s['accepted']:return(0,s['worst_other_four_change_percent'],s['mean_other_four_change_percent'],-s['mean_throughput'],s['episode'])
    return(1,s['maximum_regression_vs_incumbent_percent'],s['gate_violations'],s['worst_other_four_change_percent'],s['episode'])
