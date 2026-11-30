# Cross-verification on the pseudo dataset

PSEUDO data: a made-up road and made-up traffic built by `scripts/make_pseudo_dataset.py` (fixed seeds).
It tests that the code behaves as designed. It says nothing about real traffic.

**HARD checks (must hold): 28/28 passed.**  
**TREND checks (expected on average): 10/10 seen.**

Dataset: 89 scenarios, 540 simulated vehicles, 300 radio messages, 400 give-way situations, 5 weather readings; road 3.62 km with 10 built-in hairpins.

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
| 21 | 6 Diversion | the limit actually triggers on this traffic | TREND | PASS | 46 diversions in total |
| 22 | 7 IRC:52 option | at least 2 passing places per km | HARD | PASS | 10 -> 20 passing places (5.5/km, largest gap 340 m) |
| 23 | 7 IRC:52 option | a passing place at every hairpin | HARD | PASS | 10/10 hairpins |
| 24 | 7 IRC:52 option | more passing places: shorter average wait | TREND | PASS | wait 146 -> 107 s, deadlocks 2.0 -> 2.0 (3 seeds) |
| 25 | 8 Weather | rain lowers grip, fog caps sight | HARD | PASS | 5/5 weather cases as expected |
| 26 | 8 Weather | wet / foggy road is not safer than dry | TREND | PASS | dry: 23 close calls+crashes, heavy rain + fog: 38 close calls+crashes, rain: 22 close calls+crashes |
| 27 | 9 Radio realism | message loss/delay never changes the traffic itself | HARD | PASS | 14 identical arrivals in 3 runs |
| 28 | 9 Radio realism | no collisions even with 60% loss + 2 s delay | TREND | PASS | loss0_delay0: 0, loss30_delay0: 0, loss60_delay2: 0 |
| 29 | 10 Keep left | keep_left rule is active and reads pull-out sides | HARD | PASS | 56 yields into pull-outs logged |
| 30 | 10 Keep left | most yields use a bay on the yielder's left | TREND | PASS | 55/56 (98%) on the left |
| 31 | 11 Cartoon view | recording the animation does not change results | HARD | PASS | 17 runs re-run without recording, identical |
| 32 | 11 Cartoon view | animation data is complete and valid | HARD | PASS | positions/states aligned, diversions match, JSON valid |
| 33 | 12 Message trust | fake / broken radio messages rejected, good ones accepted | HARD | PASS | accuracy 100.0% on 300 messages; bad messages let through: 0 |
| 34 | 13 Explanation | decision is always physically possible | HARD | PASS | 396 of 400 situations decided |
| 35 | 13 Explanation | every explanation passes the checker | HARD | PASS | 396 explanations validated |
| 36 | 13 Explanation | wrong explanations are rejected | HARD | PASS | 792 corrupted texts rejected |
| 37 | 13 Explanation | ambulance goes first whenever the other can yield | HARD | PASS | 32 ambulance situations |
| 38 | 13 Explanation | AI wording used only when it passes the check | HARD | PASS | good text shown; wrong text and no model fall back to the template |

## Does this verifier catch real bugs? (mutation test)

Two bugs were planted on purpose and the verifier was run again:

| Planted bug | What the verifier said |
|---|---|
| Diversion rule uses a tenth of the jam limit | FAIL: "every diverted vehicle was beyond the limit" (82 diversions checked) |
| Message check accepts stale messages | FAIL: message trust accuracy 93.0%, 21 bad messages let through |

So a passing run here means the features behave as designed, not that the checks are too loose to fail.
