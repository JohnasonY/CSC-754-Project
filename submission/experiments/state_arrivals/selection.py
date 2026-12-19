"""Hard incumbent-protection gate for one replacement policy."""
from statistics import mean
from experiments.state60_balanced.training import score_checkpoint as queue_score

PROTECTED={(1200,'ns_heavy'),(1200,'ew_heavy'),(3600,'ew_heavy')}
NUMERIC_TOLERANCE=1e-9


def assess(rows,baselines,incumbent):
    score,groups=queue_score(rows,baselines)
    for g in groups:
        key=(g['demand'],g['scenario']);reference=incumbent[key]
        g.update(incumbent_queue=reference,protected=key in PROTECTED,
            change_vs_incumbent_percent=100*(g['agent_queue']-reference)/reference,
            no_regression_vs_incumbent=g['agent_queue']<=reference+NUMERIC_TOLERANCE)
    protected=[g for g in groups if g['protected']]
    others=[g for g in groups if not g['protected']]
    protection_pass=all(g['no_regression_vs_incumbent'] for g in protected)
    others_pass=all(g['no_regression_vs_incumbent'] for g in others)
    other_improvement=any(g['agent_queue']<g['incumbent_queue']-NUMERIC_TOLERANCE for g in others)
    score.update(protected_pass=protection_pass,other_six_no_regression=others_pass,
        at_least_one_other_improved=other_improvement,
        accepted=protection_pass and others_pass and other_improvement,
        protected_violations=sum(not g['no_regression_vs_incumbent'] for g in protected),
        gate_violations=sum(not g['no_regression_vs_incumbent'] for g in groups),
        maximum_regression_vs_incumbent_percent=max(g['change_vs_incumbent_percent'] for g in groups),
        worst_other_six_change_percent=max(g['queue_change_percent'] for g in others),
        mean_other_six_change_percent=mean(g['queue_change_percent'] for g in others))
    return score,groups


def selection_key(score):
    if score['accepted']:
        return (0,score['worst_other_six_change_percent'],score['mean_other_six_change_percent'],-score['mean_throughput'],score['episode'])
    # Rejected models are diagnostic candidates only, never replacements.
    return (1,score['maximum_regression_vs_incumbent_percent'],score['gate_violations'],score['worst_other_six_change_percent'],score['episode'])
