# Screening 3,000 and 3,600 vehicles/hour

Completed December 14, 2026 (America/New_York). No agent was loaded or trained. All existing Q-tables, original routes and the network retain their original SHA-256 hashes.

## Recommendation

Use **3,600 vehicles/hour as the provisional high-demand training level**, alongside 2,400 medium and 1,200 low. The current network can serve the tested 3,600 demand patterns with appropriate signal timings: matched plans had zero end-of-hour insertion backlog, about 98.4-98.8% trip completion, and less than one vehicle of queue growth between the second and final quarters. Vehicles still inside the network at the one-hour cutoff account for the remaining unfinished trips in these stable runs.

This is conditional on timing choice and the tested synthetic patterns. It is not a measured hard lane-capacity limit or evidence that an untrained agent can choose the required timings. Poor timing caused severe congestion. The 3,000 east-west case also suffered a seed-dependent gridlock under otherwise effective timing, so a smaller demand is not automatically a more robust operating point.

## Protocol

- Initial screen: 54 runs = two demands x three original training patterns x three fixed timing plans x seeds 4100-4102.
- Follow-up: 10 runs = both demands x east-west-heavy x EW-favoring plan 2 x five additional seeds 4103-4107. This was added after the initial screen revealed a non-monotonic, seed-dependent outcome.
- Each run: 3,600 seconds, empty initial network, phase 0, 100-second cycles, one-second queue samples. No warm-up removed from full-hour metrics.
- Automatic jam teleport recovery disabled with `--time-to-teleport -1`. All 64 runs recorded zero teleport starts; jammed vehicles remain in the backlog.
- Original approach shares retained: balanced 25/25/25/25; NS-heavy 35/35/15/15; EW-heavy 15/15/35/35. Exact approach totals, nearest-integer turning allocation within each approach. At 3,000 some ideal turning counts are fractional; each rounded count differs by at most one vehicle.
- Planned arrivals are deterministic. Seeds change SUMO driving behavior, not the planned demand schedule. These screening inputs are development inputs, not a fresh final evaluation split.
- Queue growth is mean stopped incoming vehicles during seconds 2700-3600 minus seconds 900-1800. Also recorded: final-half-hour queue and full-backlog slopes. Full backlog includes vehicles waiting outside the network.

## Pattern-matched plans

Plan 0 = balanced timings (10,30,10,30); plan 1 = NS-favoring (10,40,10,20); plan 2 = EW-favoring (10,20,10,40). Columns are NS protected left, NS normal, EW protected left, EW normal green seconds.

| Demand | Pattern | Plan | Seeds | Mean queue | Completion range | Worst insertion backlog | Runs with insertion backlog | Worst queue growth |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 3000 | balanced | 0 | 3 | 18.96 | 98.67-98.67% | 0 | 0/3 | 0.20 |
| 3000 | ns_heavy | 1 | 3 | 16.87 | 98.50-98.53% | 0 | 0/3 | 0.20 |
| 3000 | ew_heavy | 2 | 8 | 38.72 | 38.00-98.87% | 1510 | 1/8 | 264.02 |
| 3600 | balanced | 0 | 3 | 23.14 | 98.50-98.53% | 0 | 0/3 | 0.12 |
| 3600 | ns_heavy | 1 | 3 | 20.56 | 98.39-98.44% | 0 | 0/3 | 0.47 |
| 3600 | ew_heavy | 2 | 8 | 22.09 | 98.64-98.75% | 0 | 0/8 | 0.57 |

At 3,600, the original balanced plan produced stable balanced and NS-heavy runs; plan 1 also served NS-heavy demand with lower mean queue. EW-heavy demand required plan 2 in the tested runs: plans 0 and 1 both produced insertion backlog in all three initial seeds, while plan 2 remained stable across all eight tested seeds.

At 3,000 EW-heavy demand, plan 0 had backlog in 1/3 seeds, plan 1 in 3/3 seeds, and plan 2 in 1/8 seeds. The failed plan-2 run completed only 1,140 trips and left 1,510 vehicles unable to enter. The exact cause of this seed-dependent gridlock has not been established; it should remain a regression case for later controller development.

## Implication for the agent

For all 14 pattern-matched 3,600 runs (three balanced, three NS-heavy, eight EW-heavy), every completed-cycle observation was state 2222 under the current queue thresholds (1.5, 2.2). The agent therefore cannot distinguish these demand patterns from that observation, even though they need different timing choices. Revise the observation discretization before heavier-demand training. Changing thresholds changes Q-table row meanings, so the old table cannot be treated as an unchanged exact-resume checkpoint under new thresholds.

## Simulator diagnostics and verification

All 64 runs passed per-cycle/full-hour accounting checks. Archived trip records independently reconcile with all recorded departures and completed trips. SUMO logged 3 emergency-braking warnings and 0 collision messages. These warning logs are retained. The network, original demand files and all four Q-tables were verified unchanged. Existing unit suite: 28 tests passed; all six scaled inputs also passed exact demand/approach-total and non-count-attribute checks.

## Files

- `runs.csv`, `cycles.csv`, `summary.csv`: initial screen.
- `ew_followup/runs.csv`, `ew_followup/cycles.csv`: additional EW seeds.
- `combined_summary.csv`: all 64 runs grouped by demand, pattern and plan; EW plan-2 groups contain eight seeds, others contain three.
- `protocol.json`, `ew_followup/protocol.json`: versions, hashes, seeds and completion metadata.
- `routes/`: six generated screening demands; original inputs untouched.
- `logs/`, `ew_followup/logs/`: warnings and losslessly compressed tripinfo XML with archive hashes.
- `screening_queues.png`: initial-screen queue means with seed ranges. Follow-up seeds are in the combined CSV and table above.

![Initial screening queue trajectories](screening_queues.png)

## Reproduce

From the project root, choose a fresh output directory:

```powershell
.\.venv\Scripts\python.exe screen_demand.py --output-dir results/demand_screening_repeat --workers 4
```

`screen_demand_followup.py` reproduces the fixed five-seed follow-up against the default completed initial-screen directory; it refuses to overwrite an existing follow-up directory. Training remains unstarted.
