# High-demand screening

This development study helped choose 3600 vehicles/hour as the report's high-demand level,
alongside 1200 low and 2400 medium demand.
It ran fixed timing plans only; no agent was trained.

There were 64 one-hour runs: an initial 54-run comparison and 10 EW-heavy follow-ups.
All start empty and disable jam teleport recovery.
At 3600 vehicles/hour, suitable plans completed about 98.4–98.8% of demand
with no end-of-hour insertion backlog. Poor timing caused severe congestion.
This is not a universal capacity limit.

One 3000-vehicle/hour EW-heavy run also developed severe congestion under an otherwise useful plan.
A smaller demand therefore did not guarantee a stable result on every seed.
All 14 pattern-matched 3600 runs mapped to state 2222 under the legacy (1.5, 2.2) queue bins,
showing why a richer state was needed.

Read [combined_summary.csv](combined_summary.csv), [protocol.json](protocol.json),
and [the follow-up results](ew_followup/runs.csv).
The route files, warning logs, and archived trip records preserve the underlying evidence.
These are development runs, separate from the final controller's validation results in the [main README](../../README.md).
