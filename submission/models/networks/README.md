# Intersection networks

[intersection_fixed_trafficLight.net.xml](intersection_fixed_trafficLight.net.xml) is the network used in the final report.
[intersection_without_trafficLight.net.xml](intersection_without_trafficLight.net.xml) is an earlier reference network.

The four-way intersection has three incoming lanes east/west and four north/south.
The leftmost incoming lane serves left turns; the rightmost permits straight and right turns.
Junction centers are 200 m apart.
Usable lane lengths, excluding the central junction, are 183.20 m east/west and 186.40 m north/south.

The fixed-time baseline has 100-second cycles:
two 10-second protected-left greens, two 30-second normal greens,
four 3-second yellow intervals, and four 2-second all-red intervals.
The learned policy changes the normal-green split while retaining the full cycle and clearances.

The network stays the same for paired comparisons.
Traffic files belong under [routes](../routes/README.md) or the matching experiment's data folder.
See the [main README](../../README.md) for the simplified report.
