# Traffic demand files

The original balanced.rou.xml, ns_heavy.rou.xml, and ew_heavy.rou.xml files support earlier 1200-vehicle/hour experiments.
The validation and evaluation folders here also belong to that earlier protocol.
See [simulations](../../simulations/README.md) before using them.

The final report uses separate traffic files in
[experiments/state_fine_actions/data](../../experiments/state_fine_actions/data/manifest.json).
They cover 1200, 2400, and 3600 vehicles/hour, with balanced, NS-heavy, and EW-heavy patterns.
There are 45 training, 45 validation, and 18 reserved test cases.

Target shares in north/south/east/west order are 25/25/25/25%, 35/35/15/15%, and 15/15/35/35%.
Variants change shares slightly and vary arrivals across six 600-second periods.
Turning shares target 70% straight, 15% left, and 15% right, with rounding.

Both controllers use the same traffic file and SUMO seed within each comparison.
Driving seeds do not create a new planned arrival schedule.
The final experiment's reserved tests remain unused; older evaluation files have already been run.
