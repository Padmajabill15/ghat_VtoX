# Check of the assumed pull-outs and the hairpins against the hill-road code

Figures read from IRC:52-2019 (Recommendations about the alignment survey and geometric design of hill roads), clauses 6.10 and 6.11,
via https://law.resource.org/pub/in/bis/irc/irc.gov.in.052.2019.pdf. The text of IRC:SP:48-1998 (Hill Road Manual) could not be read
here (the PDF text is empty), so verify the same clauses in the SP:48 book before quoting it.

| Item | Code value | Agumbe (agumbe_v30) | Devimane | Charmadi |
|---|---|---|---|---|
| Passing places per km (single lane) | 2 to 3 per km (6.11.1) | 1.36 (11 in 8.1 km) | 1.87 | 1.01 |
| Passing place length | 30 m on the inside edge, 20 m on the far side; 3.75 m wide (6.11.2) | 25 to 30 m (median 30) | 15 to 30 m | 15 to 30 m |
| Hairpin minimum inner radius | 14 m (6.10.1c) | 7.4 m minimum; all 14 hairpins below 14 m | all 4 below 14 m | 9 of 12 below 14 m |
| Gap between successive hairpins | at least 60 m (6.10.2) | all 13 gaps at least 60 m | all at least 60 m | all at least 60 m |
| Hairpin gradient | 1 in 40 maximum (2.5 %) (6.10.1e) | not checked | not checked | not checked |
| Single-lane carriageway | 3.75 m (clause 2.15) | not modelled | not modelled | not modelled |

What it means: the assumed pull-outs are sparser than the code asks for (about half the 2 to 3 per km). That makes the simulated roads
harder for who-yields than a road built to the code. The hairpin radii come from a smoothed OpenStreetMap centreline, so they are
estimates, and the real road is older than the code; do not call the road non-compliant, only that the simulated bends are tighter
than the code minimum.
