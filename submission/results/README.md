# Results included for the project report

## Final controller results

The report's final tables and policy evidence are in
`../experiments/state_fine_actions/results/`:

- `review/case_metrics.csv`: 45 matched validation cases.
- `review/controller_review.csv`: nine group summaries.
- `review/action_usage.csv`: actions supporting the behavioral analysis.
- `review/selection.json` and `final_audit.json`: selection and replay evidence.
- `training/`, `validation/`, `checkpoints/`, and `refinement/`: evidence for the
  900-episode training run, checkpoint rejection, and selected refinement proposal 4.

## Development studies discussed in the report

- `threshold_calibration_2400/`: proposed versus revised queue bins, including
  the direction-retention percentages in Table 4.
- `demand_screening_3000_3600/`: evidence for choosing 3600 vehicles/hour as high
  demand, including follow-up runs, summaries, routes, and cycle observations.

## Predecessor dependencies

Only the small model artifacts required by protected-input checks are retained in
`multidemand_v2/`, `../experiments/state60/results/`, and
`../experiments/state60_balanced/results/`. The last folder also retains its
`validation/best_checkpoint_summary.csv`, used by successor selection code.

`../experiments/state_arrivals/results/` retains the qualified 540 by 3 predecessor
policy, metadata, and review selection/case/group comparisons. The final controller
initializes from this policy and uses its group results for acceptance checks.

Other historical result sets, legacy plots, and abandoned trial results have been
removed from this submission. Original project results remain in the parent project.
Some historical README links and older verification/training workflows refer to
those omitted results; the final frozen-policy runner is the submission entry point.

Raw logs and archived trip outputs are omitted; the retained CSVs and JSONs contain
the report's relevant summarized evidence.
