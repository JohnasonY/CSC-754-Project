# Queue-category development

This study explains the earlier queue categories discussed in Section 6.1 of the report.
It measures how much traffic information an encoding keeps; it does not test a learned controller.

The original 81-state model used cutoffs (1.5, 2.2) per approach.
An intermediate four-category proposal used (1.5, 3.0, 5.0).
The selected revision used (1.5, 3.5, 5.5), giving 256 states with three actions.

After the first 15 minutes, under pattern-matched fixed plans:

| Demand | Pattern | Proposed bins: direction retained | Revised bins: direction retained |
| --- | --- | ---: | ---: |
| 2400 | EW-heavy | 49.4% | 100.0% |
| 3600 | Balanced | 4.1% | 63.3% |

Direction is retained when the categories keep which road pair has the larger queue.
The comparison considers differences of at least 0.5 vehicle per approach; categorical ties count as lost information.
The highest category can still hide differences between very large queues.

The analysis combines 2448 cycles, including 27 new medium-demand runs.
Full-hour results and post-15-minute diagnostics are kept separately.
See [threshold_comparison.csv](threshold_comparison.csv), [protocol.json](protocol.json),
and [recommended_state_definition.json](recommended_state_definition.json).

The [final model](../../experiments/state_fine_actions/README.md) later replaces these separate approach bins
with total queue, imbalance, plan history, and arrival features.
Calibration percentages are not queue reductions or final-test results.
