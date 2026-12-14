# Cross-verification on the pseudo dataset

PSEUDO data: a made-up road and made-up traffic built by `scripts/make_pseudo_dataset.py` (fixed seeds).
It tests that the code behaves as designed. It says nothing about real traffic.
Planted-bug test: run scripts/mutation_test_pseudo.py (results in mutation_test.md).

**HARD checks (must hold): 58/58 passed.**  
**TREND checks (expected on average): 16/16 seen.**

Dataset: 89 scenarios, 540 simulated vehicles, 300 radio messages, 400 give-way situations, 5 weather readings, 800 messages in 80 message sequences; road 3.62 km with 10 built-in hairpins.

| # | Feature | Check | Type | Result | Detail |
|---|---|---|---|---|---|
| 1 | 1 Road analysis | hairpins found (recall) | HARD | PASS | 10/10 built-in hairpins detected |
| 2 | 1 Road analysis | no false hairpins (precision) | HARD | PASS | 10/10 detections match a built-in hairpin |
| 3 | 1 Road analysis | every hairpin is marked blind | HARD | PASS | 10/10 hairpins blind |
| 4 | 1 Road analysis | crest hides oncoming traffic | TREND | PASS | blind within 60 m of crest at 876 m |
| 5 | 2 Pull-outs | pull-outs at least 300 m apart | HARD | PASS | min gap 300 m over 10 pull-outs |
| 6 | 2 Pull-outs | pull-outs only on gentle, clear road | HARD | PASS | 10/10 on radius >= 150 m with clear sight |
| 7 | 0 Simulator | basic rules hold in every run | HARD | PASS | 89 scenarios, 540 vehicles; problems: none |
| 8 | 3 Warning systems | V2V + roadside units: no more collisions than no warning | HARD | PASS | collisions over 15 pairs: cautious 3, no_warning 3, v2v_no_rsu 0, v2v_rsu 0 |
| 9 | 3 Warning systems | no single pair is worse with V2V + roadside units | TREND | PASS | 0 of 15 pairs worse |
| 10 | 3 Warning systems | meetings in V2V modes are warned before contact | TREND | PASS | 30/30 V2V meetings warned |
| 11 | 3 Warning systems | no radio warnings in non-radio modes | HARD | PASS | 30 runs checked |
| 12 | 4 Alerts | one COLLISION alert per collision | HARD | PASS | 29 collisions in all runs |
| 13 | 4 Alerts | V2V runs with meetings produce driver warnings | TREND | PASS | COLLISION MAY OCCUR IN x m messages present |
| 14 | 5 Who gives way | ambulance does not give way (priority rules on) | TREND | PASS | 0 of 8 give-way decisions made the ambulance yield |
| 15 | 6 Diversion | jam limit 0 turns diversions off | HARD | PASS | 0 diverted |
| 16 | 6 Diversion | every diverted vehicle was beyond the limit | HARD | PASS | 46 diversions checked |
| 17 | 6 Diversion | diverted vehicles never enter the ghat | HARD | PASS | t_enter empty for all diverted |
| 18 | 6 Diversion | wait = time at entrance + detour | HARD | PASS | detour 900 s added |
| 19 | 6 Diversion | smaller limit never diverts fewer vehicles | HARD | PASS | diverted by limit 0 m: 0, 500 m: 25, 1000 m: 21, 2000 m: 0 |
| 20 | 6 Diversion | a diversion alert appears whenever vehicles divert | HARD | PASS | alerts match |
| 21 | 6 Diversion | every diversion has a checked reason (chain of thought) | HARD | PASS | 46/46 reasoning chains use only the record's numbers and a true comparison |
| 22 | 6 Diversion | the limit actually triggers on this traffic | TREND | PASS | 46 diversions in total |
| 23 | 7 IRC:52 option | at least 2 passing places per km | HARD | PASS | 10 -> 20 passing places (5.5/km, largest gap 340 m) |
| 24 | 7 IRC:52 option | a passing place at every hairpin | HARD | PASS | 10/10 hairpins |
| 25 | 7 IRC:52 option | more passing places: shorter average wait | TREND | PASS | wait 146 -> 107 s, deadlocks 2.0 -> 2.0 (3 seeds) |
| 26 | 8 Weather | rain lowers grip, fog caps sight | HARD | PASS | 5/5 weather cases as expected |
| 27 | 8 Weather | wet / foggy road is not safer than dry | TREND | PASS | dry: 23 close calls+crashes, heavy rain + fog: 38 close calls+crashes, rain: 22 close calls+crashes |
| 28 | 9 Radio realism | message loss/delay never changes the traffic itself | HARD | PASS | 14 identical arrivals in 3 runs |
| 29 | 9 Radio realism | no collisions even with 60% loss + 2 s delay | TREND | PASS | loss0_delay0: 0, loss30_delay0: 0, loss60_delay2: 0 |
| 30 | 10 Keep left | keep_left rule is active and reads pull-out sides | HARD | PASS | 56 yields into pull-outs logged |
| 31 | 10 Keep left | most yields use a bay on the yielder's left | TREND | PASS | 55/56 (98%) on the left |
| 32 | 11 Cartoon view | recording the animation does not change results | HARD | PASS | 17 runs re-run without recording, identical |
| 33 | 11 Cartoon view | animation data is complete and valid | HARD | PASS | positions/states aligned, diversions match, JSON valid |
| 34 | 12 Message trust | fake / broken radio messages rejected, good ones accepted | HARD | PASS | accuracy 100.0% on 300 messages; bad messages let through: 0 |
| 35 | 12 Message trust | step-by-step check: no false alarms on honest messages | HARD | PASS | 0 of 750 honest messages rejected |
| 36 | 12 Message trust | step-by-step check catches every planted attack | HARD | PASS | ghost_offroad 100%, replay 100%, speed_lie 100%, stale 100%, teleport 100% |
| 37 | 12 Message trust | the step-by-step check adds value over the single-message check | TREND | PASS | single-message check alone: ghost_offroad 100%, replay 0%, speed_lie 62%, stale 100%, teleport 0% |
| 38 | 13 Chain of thought | a faithful reasoning chain is accepted and gives the rule's answer | HARD | PASS | 150 saved meetings, k=3 |
| 39 | 13 Chain of thought | a reasoning chain with a wrong conclusion is never acted on | HARD | PASS | 150/150 fell back to rule v2, 0 wrong chains acted on |
| 40 | 13 Chain of thought | when the chains disagree the system says unsure and uses rule v2 | HARD | PASS | 50/50 cases with only 1 of 3 valid chains fell back to the rule |
| 41 | 13 Chain of thought | a chain with an invented number is rejected | HARD | PASS | number 4321 not in row |
| 42 | 13 Explanation | decision is always physically possible | HARD | PASS | 396 of 400 situations decided |
| 43 | 13 Explanation | every explanation passes the checker | HARD | PASS | 396 explanations validated |
| 44 | 13 Explanation | wrong explanations are rejected | HARD | PASS | 792 corrupted texts rejected |
| 45 | 13 Explanation | ambulance goes first whenever the other can yield | HARD | PASS | 32 ambulance situations |
| 46 | 13 Explanation | AI wording used only when it passes the check | HARD | PASS | good text shown; wrong text and no model fall back to the template |
| 47 | 14 Fuel | tracking fuel does not change the results | HARD | PASS | same scenario with and without fuel tracking |
| 48 | 14 Fuel | refuel warning exactly for vehicles that cannot finish the ghat | HARD | PASS | 4 of 44 vehicles short of fuel, all warned, none wrongly |
| 49 | 14 Fuel | fuel balance: start = used + left for every vehicle | HARD | PASS | 44 vehicles |
| 50 | 14 Fuel | climbing uses more fuel than descending (same type, same road) | HARD | PASS | car climb 0.35 L vs descent 0.16 L |
| 51 | 15 More chain of thought | every crash / close-call cause chain passes its checker | HARD | PASS | 4 incidents in no-warning runs, each with a V2X replay |
| 52 | 15 More chain of thought | the replay is the real simulation (same outcome as the V2X run) | HARD | PASS | 4 replays match the scenario's own V2V + roadside-unit run |
| 53 | 15 More chain of thought | every deadlock cause chain (with IRC:52 replay) passes its checker | HARD | PASS | 8 deadlocks checked |
| 54 | 15 More chain of thought | 'take the other route' advice matches the vehicles really diverted | HARD | PASS | 44 vehicles advised; 19 told to divert, 21 diverted |
| 55 | 15 More chain of thought | 'refuel first' advice exactly for the vehicles short of fuel | HARD | PASS | 4 vehicles |
| 56 | 15 More chain of thought | witness check: at least 97% of honest vehicles accepted | TREND | PASS | 21 of 1000 honest messages rejected (limit of 1-D ranging: a vehicle within ~25 m of an attacker's transmitter cannot be told apart from it) |
| 57 | 15 More chain of thought | witness check catches at least 95% of ghosts and Sybil identities | TREND | PASS | ghost 97.5%, sybil 95.8% caught (a witness midway between the claim and the real transmitter measures the same distance either way) |
| 58 | 15 More chain of thought | every witness rejection is backed by the readings | HARD | PASS | 107 rejections re-checked from the raw readings |
| 59 | 15 More chain of thought | Sybil grouping catches identities that cross-checking alone would pass | TREND | PASS | 52 Sybil identities passed cross-checking (they claimed their real position); grouping flagged 47 of them |
| 60 | 15 More chain of thought | 'why not the other options' explanations pass the checker | HARD | PASS | 396/396 situations |
| 61 | 16 Conditions & prevention | with every new option off the results are unchanged | HARD | PASS | same jam scenario |
| 62 | 16 Conditions & prevention | every safe-speed chain passes its checker (4 weathers x with/without rough road) | HARD | PASS | 376 chains |
| 63 | 16 Conditions & prevention | worse weather and rough road give lower safe speeds | HARD | PASS | mean safe speed (km/h): 0.38/-/paved 26.5, 0.38/-/rough 23.8, 0.30/-/paved 26.0, 0.30/-/rough 23.4, 0.25/120.0/paved 25.5, 0.25/120.0/rough 23.1, 0.25/40.0/paved 25.5, 0.25/40.0/rough 23.1 |
| 64 | 16 Conditions & prevention | fair turns + look-ahead: no deadlock in any v2v_rsu scenario | HARD | PASS | 38 scenarios: deadlocks 363 without -> 0 with |
| 65 | 16 Conditions & prevention | prevention adds no collisions | HARD | PASS | collisions 0 without -> 0 with |
| 66 | 16 Conditions & prevention | every look-ahead / entry-turn decision passes its checker | HARD | PASS | 73 decisions |
| 67 | 16 Conditions & prevention | every route diversion is faster and its sums check | HARD | PASS | 22 route diversions |
| 68 | 16 Conditions & prevention | every spoken voice line uses only numbers from its alert and is short | HARD | PASS | 97 lines |
| 69 | 16 Conditions & prevention | driving to the conditions does not add collisions in bad weather | TREND | PASS | 2 weather scenarios: collisions 10 -> 3 |
| 70 | 17 Ambulance priority | no collisions and no deadlocks in any extreme case | HARD | PASS | 5 cases: collisions 0, deadlocks 0 (without: 0 / 81) |
| 71 | 17 Ambulance priority | every ambulance reaches the end of the ghat | HARD | PASS | 6 ambulances |
| 72 | 17 Ambulance priority | the first ambulance is faster than without priority | TREND | PASS | back of a slow queue: 758 -> 682 s; behind convoy, oncoming convoy: 1859 -> 621 s; two ambulances face to face: 1492 -> 604 s; back of a busy entrance queue: 2180 -> 806 s; downhill behind 10 vehicles: 536 -> 536 s |
| 73 | 17 Ambulance priority | every ambulance instruction passes its checker and its voice line | HARD | PASS | 32 instructions |
| 74 | 17 Ambulance priority | the pseudo ambulance scenarios get no extra collisions | HARD | PASS | 8 scenarios: collisions 0 -> 0 |
