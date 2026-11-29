"""Validate cycle-average queue states for every scenario and timing plan."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from config import CYCLE_SECONDS, QUEUE_THRESHOLDS, RESULTS_DIR, SCENARIOS, TIMING_PLANS
from environment.environment import SUMOEnvironment


def describe_queues(samples):
    """Summarize queue distributions without rounding averages to integers."""
    result = {}
    for index, direction in enumerate(SUMOEnvironment.APPROACHES):
        counts = np.asarray([sample[index] for sample in samples])
        levels = np.searchsorted(QUEUE_THRESHOLDS, counts, side="right")
        result[direction] = {
            "samples": len(counts),
            "mean": round(float(counts.mean()), 3),
            "p10": float(np.percentile(counts, 10)),
            "p50": float(np.percentile(counts, 50)),
            "p90": float(np.percentile(counts, 90)),
            "p95": float(np.percentile(counts, 95)),
            "min": float(counts.min()),
            "max": float(counts.max()),
            "category_percent": {
                label: round(float(np.mean(levels == level) * 100), 2)
                for level, label in enumerate(("low", "medium", "high"))
            },
        }
    return result


def validate_case(scenario, action, seeds, writer):
    cycle_averages, states, rewards, runs = [], [], [], []
    for seed in seeds:
        environment = SUMOEnvironment()
        try:
            state = environment.reset(SCENARIOS[scenario], seed)
            assert state == (0, 0, 0, 0)
            previous_averages = (0.0, 0.0, 0.0, 0.0)
            done = False
            while not done:
                next_state, reward, done, info = environment.step(action)
                samples = info["queue_samples"]
                measured_averages = tuple(
                    sum(sample[i] for sample in samples) / CYCLE_SECONDS
                    for i in range(4)
                )
                assert len(samples) == CYCLE_SECONDS
                assert info["state"] == state
                assert state == environment._state(previous_averages)
                assert info["average_queues"] == measured_averages
                assert next_state == environment._state(measured_averages)
                assert reward == -sum(map(sum, samples)) / CYCLE_SECONDS
                assert np.isclose(reward, -sum(measured_averages), rtol=0, atol=1e-12)
                states.append(state)
                cycle_averages.append(measured_averages)
                rewards.append(reward)
                writer.writerow({
                    "scenario": scenario, "seed": seed,
                    "elapsed_seconds": info["elapsed_seconds"],
                    "state": state, "action": action, "reward": reward,
                    "next_state": next_state, "done": done,
                    "queues": info["queues"],
                    "previous_average_queues": previous_averages,
                    "average_queues": measured_averages,
                })
                state = next_state
                previous_averages = measured_averages
            runs.append({
                "seed": seed,
                "seconds": info["elapsed_seconds"],
                "decisions": info["decisions"],
                "departed": info["total_departed"],
                "arrived": info["total_arrived"],
                "vehicles_in_network": info["vehicles_in_network"],
                "pending_vehicles": info["pending_vehicles"],
            })
        finally:
            environment.close()
    stats = describe_queues(cycle_averages)
    flags = [
        f"{direction}: {label} occupies {percent}% of cycle-average observations"
        for direction, summary in stats.items()
        for label, percent in summary["category_percent"].items()
        if percent >= 80
    ]
    result = {
        "runs": runs,
        "average_total_queue": round(-float(np.mean(rewards)), 3),
        "cycle_average": stats,
        "pre_action_state_counts": {
            str(state): count for state, count in sorted(Counter(states).items())
        },
        "distinct_pre_action_states": len(set(states)),
        "review_flags": flags,
    }
    print(f"\n{scenario}, action {action}: average total queue = {-np.mean(rewards):.3f}; "
          f"distinct pre-action states = {len(set(states))}", flush=True)
    print("Cycle-average queues: mean   p50   p90   max   low%   med%  high%")
    for direction, summary in stats.items():
        occupancy = list(summary["category_percent"].values())
        print(f"  {direction:5} {summary['mean']:7.2f} {summary['p50']:5.2f} "
              f"{summary['p90']:5.2f} {summary['max']:5.2f} "
              + " ".join(f"{value:6.2f}" for value in occupancy))
    return result, cycle_averages


def validate(scenarios, seeds, output_dir, actions):
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "state_definition": "preceding_cycle_average_queue_categories",
        "thresholds": list(QUEUE_THRESHOLDS),
        "approach_order": list(SUMOEnvironment.APPROACHES),
        "initial_state": [0, 0, 0, 0],
        "actions": actions,
        "seeds": seeds,
        "review_note": (
            "Each action is held fixed for a full episode. Review cycle-average "
            "distributions across all cases before final training. A category "
            "above 80% is a review flag, not an automatic failure. State counts "
            "include the initial empty observation. Fixed plans do not cover "
            "every switching policy. Seeds vary driving randomness; the route "
            "files use scheduled flows, so seeds do not randomize arrival schedules."
        ),
        "scenarios": {},
    }
    fields = ["scenario", "seed", "elapsed_seconds", "state", "action",
              "reward", "next_state", "done", "queues",
              "previous_average_queues", "average_queues"]
    all_averages = []
    with (output_dir / "cycles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for scenario in scenarios:
            report["scenarios"][scenario] = {}
            for action in actions:
                result, averages = validate_case(scenario, action, seeds, writer)
                report["scenarios"][scenario][str(action)] = result
                all_averages.extend(averages)
    report["combined_cycle_average"] = describe_queues(all_averages)
    report["approach_lanes"] = SUMOEnvironment().approach_lanes
    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved queue statistics: {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=tuple(SCENARIOS),
                        default=list(SCENARIOS))
    parser.add_argument("--actions", nargs="+", type=int, choices=tuple(TIMING_PLANS),
                        default=list(TIMING_PLANS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output-dir", type=Path,
                        default=RESULTS_DIR / "state_validation")
    args = parser.parse_args()
    validate(args.scenarios, args.seeds, args.output_dir, args.actions)


if __name__ == "__main__":
    main()
