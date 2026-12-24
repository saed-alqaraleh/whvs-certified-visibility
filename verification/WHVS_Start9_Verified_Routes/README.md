# Start 9 alternative verified weight schedules

All certificates share the original start-9 center, coordinate half-width 1e-6, the ideal Case 1a model and a 20 ms pose-coordinate hold. Each row of branches.json defines a route. The first early_updates use arbitrary squared weights in the recorded interval, the remaining initial-phase updates use 50, followed by the certified radial and terminal schedules. All ten tested routes certified positive intersample visibility and terminal entry. The largest entry time among these routes is 4.06 s.

Notable alternatives are [35,35.01] for the first update, [35,35.001] for five initial updates, and [36,36.001] or [40,40.001] for 26 initial updates. Every weight sequence admitted by a selected route is covered by that route's successor enclosures. An online supervisor can select a route at the start and vary weights within its allowed intervals. Cross-route switching after the initial choice and arbitrary weights between intervals are outside the proof.

Reproduce with Python, NumPy and mpmath using python branches.py. Every branch JSON contains the interval propagation and full hold visibility checks. The interval propagation uses the earlier refined velocity enclosures and transported basis. No new target geometry, sensing error or hardware was tested.
