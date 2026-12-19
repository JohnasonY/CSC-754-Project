# Earlier arrival-aware transfer trial

This is a separate 540-state, three-action trial using the same traffic and acceptance rule as
[the arrival experiment](../state_arrivals/README.md).
It expands each earlier 60-state Q-table row over the nine arrival substates,
keeping the initial greedy behavior.

Training runs 360 episodes with validation every 90 episodes.
Epsilon starts at 0.1, decays by 0.995, and floors at 0.02.
Alpha is max(0.002, 0.01 / sqrt(1 + visits / 50)); gamma is 0.95.
The reward uses training-only fixed-time queue references.

A bounded refinement starts from the expanded previous controller and tests up to 20 changed rows learned by episode 360.
A row is kept only when no training group mean queue rises and at least one falls.
Validation then checks whole frozen policies against the previous controller.
Proposal 11 qualified and was independently replayed on all 45 validation cases.

See [refinement/protocol.json](results/refinement/protocol.json) and
[the consolidated selection](../state_arrivals/results/review/selection.json).
The accepted 540 × 3 policy is stored in the companion arrival experiment.
The final report later expands it to [seven timing plans](../state_fine_actions/README.md).
The 18 reserved test cases remain outside performance selection.
