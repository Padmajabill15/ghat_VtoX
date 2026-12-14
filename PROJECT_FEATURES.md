# ghat-v2x — full feature list (rebuilt from the code on 22 Nov 2026)

Use this file to restart work with Claude: "Read PROJECT_FEATURES.md first."
README.md covers work up to 20 Oct only; sections 7-10 below were added later (26 Oct - 21 Nov) and are NOT in README yet.
Everything is simulation on assumed parameters. Road data (c) OpenStreetMap contributors (ODbL); elevation from Open-Meteo.

## 1. Road download and analysis (ghat/osm.py, elevation.py, geometry.py, blindspots.py)
- Download a ghat road from OpenStreetMap by **place + road ref** (e.g. NH 766E) or by **two lat,lon points** (reliable way).
  Fixes: clear geocoder error, Overpass retries, simplify=False.
- Elevation from Open-Meteo (~90 m model); falls back to bends-only if unreachable.
- Per 5 m segment: curvature, gradient, visible distance each way (horizontal = hillside on inside of bend,
  vertical = crest), with linear interpolation inside steps (fixes the old "20 m floor" artifact).
- Blind = visible distance < stopping distance uphill + downhill. Hairpin detection.
- Options: --speed, --setback (sensitivity 2/3/5/8 m printed), --z-smooth, --no-vertical, --to-km (cut after computing).
- Outputs per road: blindspots.csv/.geojson, segments.csv, hairpins.csv, summary.json, map.png, profile.png.
- Roads in project: agumbe, devimane (climb to 7.3 km), charmadi (probe, to 13 km), synthetic_ghat (test road, 8 hairpins).

## 2. Assumed pull-outs (ghat/pullouts.py)
- Rule: radius >= 150 m, clear sight both ways, run >= 15 m, >= 300 m apart. pullouts.csv + pullouts_map.png.

## 3. Traffic simulator (ghat/sim.py)
- One lane, two-way, 0.5 s step, fixed seed, Poisson arrivals or a hand-made schedule.
- Vehicle types: car, two-wheeler (squeezes past), truck, bus (need pull-out >= 20 m), ambulance.
- 4 warning modes: no_warning, cautious, v2v_no_rsu (300 m radio, blocked by blind road), v2v_rsu (roadside units, default at hairpins).
- Yielding into pull-outs or reversing; deadlock warning at 60 s, deadlock at 180 s then creep past.
- Logs meetings, near-misses, collisions, deadlocks, waits; time-space diagram.
- Who yields: simulator default, priority.yaml, or Rule v2.

## 4. priority.yaml (ghat/priority.py) — all "unverified vs IRC:SP:48"
emergency_first -> smaller_convoy_yields (40 m gap) -> uphill_priority -> nearer_to_pullout_yields; keep_left (not modelled); hold_at_entry.

## 5. Dataset + ML (ghat/dataset.py, scripts/make_dataset.py, train_models.py, ml_checks.py)
- Each meeting labelled by **counterfactual replay** of every feasible action (who yields, which pull-out); cheapest = label.
- 5,813 meetings on 3 roads; 1,659 with >= 2 feasible actions. Dataset for any road (resumable, parallel workers).
- Logistic regression and XGBoost vs baselines: no clear win -> **honest negative result, ML stopped**. Label-stability checks.

## 6. Rule v2 + explanation (ghat/explain.py)
- decide(): ambulance first; else downhill yields; pull-out behind if feasible else ahead; else uphill yields. decide_v1 kept.
- explain(): numbered plain-language steps (fixed template "chain of thought").
- validate(): rejects an explanation that contradicts the decision or uses numbers not in the situation.
- trust_check(): ignores implausible V2V messages (off road, speed out of range, older than 10 s, bad/non-finite field).

## 7. Alerts and driver warnings (ghat/alerts.py, added 26 Oct)
- Safety stats: vehicles collided, collisions warned vs unwarned, mean warning lead time, deadlock warnings.
- Alerts ranked by severity: COLLISION / DEADLOCK / DEADLOCK WARNING / CLOSE CALL, each with an action instruction.
- Driver warnings before meeting: "COLLISION MAY OCCUR IN x m", closing speed, time to contact, who should pull in,
  "too late" flag when gap < combined stopping distance; shown on screen during playback.

## 8. Newer V2X features in the simulator (27 Oct - 21 Nov)
- **Minimum warning distance** (min_warn_m, slider, default 200 m design target): v2v drivers warned at least this far apart.
- **Hold at entry**: a vehicle at a road end waits if warned of an oncoming vehicle (logged as holds).
- **Queue relay** (queue_gap_m): a warned vehicle forwards the warning to the vehicle behind it (logged as relays).
- **Radio realism** (21 Nov): message loss %, radio delay, extra delay per relay hop, radio tolerance through blind road.
  Separate random stream, so traffic is identical when loss changes.
- Presets incl. jams: convoy vs convoy, ambulance stuck behind a queue, jammed queue vs ambulance, rush hour (8 vehicles).

## 9. Experiments and checks (scripts/)
- compare_modes.py: 4 modes x many seeds, mean +/- SE.
- vanet_experiments.py -> outputs/vanet_summary.md (Agumbe, 107 runs): E1 RSU layouts (none/hairpins/every 500 m/every 250 m),
  E1b blind tolerance 100 m, E2 radio range 100-1000 m, E3 loss/delay/hop delay.
  Findings: RSUs every 500 m -> 0 collisions; V2V-only warns only ~46 m ahead; radio range alone changes nothing
  because the hillside (blind road) is the limit; with relay + 200 m target, 60% loss and 2 s delay still gave 0 collisions.
- compare_model_vs_rules.py -> outputs/ml/model_vs_rules.md: leave-one-road-out + grouped 5-fold, bootstrap intervals over
  simulated hours, paired difference vs rule v2. Rule v2 regret 289 s; logreg 271/259; no method clearly better than rule v2.
- test_matrix.py -> outputs/test_matrix.csv: 96 runs (scenarios x roads x weather x random) checking invariants: 0 problems.
- outputs/irc_check.md: pull-outs and hairpins vs IRC:52-2019 (passing places 2-3/km asked, model has 1.0-1.9/km;
  hairpin inner radius >= 14 m asked, most modelled ones smaller; hairpin gaps >= 60 m all OK). SP:48 text not read.

## 10. Streamlit app (app.py)
Sidebar: road, warning system, who yields, RSU positions, my vehicles / random traffic, duration, seed, live weather,
minimum warning distance, radio realism, add a new road (quick ghat finder, deeper discover by height gain + bends,
"use my location", place name or two points), build dataset in background.
Main: 1 choose vehicles (presets) -> 2 run / compare all 4 systems -> 2b comparison table + chart ->
3 result: metrics, safety stats, alerts, driver warnings, relays/holds, animated map with play + speed, jump to meeting,
plain-language log, time-space diagram, vehicle table, CSV download -> 4 explain a decision (from this run or saved dataset)
+ trust_check form.
Other: weather.py (rain -> friction 0.30/0.25, fog -> sight cap), suggest.py, discover.py, geo/index.html (browser location).

## 11. Tests
76 unit tests in tests/ (geometry, pipeline, sim, dataset, explain, alerts, min-warn, radio, discover, suggest, weather).
Run: .venv\Scripts\Activate.ps1 ; python -m unittest discover -s tests

## 12. Housekeeping / open items
- README.md needs sections 7-9 added.
- Backups to tidy: app_*.bak, app_v1_backup.py, ghat/sim_*.bak, zz_demo_pack.tgz, zz_update.tgz, tmp_pack/, nested outputs/devimane/devimane.
- Known limits: all simulated, assumed parameters, rules unverified vs IRC:SP:48, explanation is a template (LLM paraphrase = future work).

## 13. Jam limit, diversion, keep_left, IRC option, AI wording (28 Nov 2026)
- **Jam limit + diversion** (sim.py): a stand-off starts when two facing vehicles stand still 10 s (jam_after_s).
  Jam = all vehicles behind it. A vehicle at the entrance that would join the jam > jam_limit_m (2 km) behind is
  told to take the other route and never enters (state "diverted", Sim.diversions). Its wait = time at the
  entrance + detour_s (ASSUMED 15 min); counted in mean_wait_s. Summary has "diverted". Alert kind "diversion".
- App: sidebar "Jam limit and diversion" (0.5-5 km, detour 0-60 min); preset "Long jam -> diversion (44 vehicles)".
- **keep_left** (priority.yaml, now modelled): prefer the vehicle with the pull-out on its left. Side from a
  'left_of' column in pullouts.csv, else ASSUMED alternating by id.
- **IRC:52 option** (pullouts.irc_pullouts, sidebar checkbox): passing place at every hairpin + at least 2/km.
  Sight unchanged. Agumbe: 11 -> 31 passing places; 2-seed check mean wait 76 s -> 24 s.
- **AI wording** (explain.paraphrase): local Ollama model rewords the template; shown only if validate() passes,
  else template kept. App checkbox in "explain a decision". Setup: install Ollama, `ollama pull llama3.2:1b`.
- Tests: tests/test_diversion.py, tests/test_irc_keepleft_ai.py.

## 14. Cartoon view (optional, 28 Nov 2026)
- ghat/anim.py + one marked block in app.py ("cartoon view") after the result metrics; toggle "Show the cartoon view".
- Side view of the hill: cartoon car / two-wheeler / truck / bus / ambulance move uphill (left->right) and downhill,
  pull into green pull-out bays, queue at the entrances, and turn off onto "other route" when diverted.
- Bubbles: warning sent, I will give way, close call, stuck / deadlock, COLLISION, take other route, wait at entrance.
- Play / pause, speed 1-60x, time slider, zoom (whole road / 2 km / 600 m), follow the action, drag to pan.
- Works for any run (preset, own vehicles, random traffic). Read-only: tests/test_anim.py checks results are unchanged.
- To remove: delete ghat/anim.py, the marked block, the cartoon.attach() lines in run_one and the import.
## 15. Pseudo dataset + cross-verification (30 Nov 2026)
- scripts/make_pseudo_dataset.py -> data/pseudo/ (CSV/JSON only): made-up road with known hairpins + crest (run through the
  normal pipeline into outputs/pseudo_ghat_v30), 89 scenarios, 312 scheduled vehicles (+ random traffic), 300 radio
  messages with injected faults, 400 give-way situations, 5 weather readings. Fixed seeds.
- scripts/verify_pseudo.py -> outputs/pseudo_verification/{report.md, checks.csv, scenario_results.csv, v2v_message_results.csv}.
  38 checks over 13 features (28 HARD must-hold, 10 TREND). Result: 28/28 HARD passed, 10/10 TREND seen.
- Mutation test: planting a diversion bug or a message-trust bug makes the matching check FAIL.

## 16. Chain of thought, checked (30 Nov 2026)
- ghat/cot.py (optional; nothing else depends on it except one diversion line in alerts.py):
  1. cot_decide(): a local AI model (Ollama) reasons step by step to a who-gives-way decision. Every chain is checked by
     validate(): no invented numbers, only usable pull-outs, conclusion = decision. Prompt styles: open (goals only), rules.
  2. Self-consistency: k chains, majority of the CHECKED ones; agreement < 60% -> "unsure" -> rule v2. Model down -> rule v2.
  3. trust_chain()/trust_track(): step-by-step V2V message check against the same sender's earlier accepted message
     (replay/out-of-order, position jump, claimed speed vs movement; 3 m GPS error allowed, >= 2 s baseline).
  4. diversion_chain(): the reason for each diversion, shown in the diversion alert, numbers checked by check_diversion_chain().
- App: "Explain a decision" -> "Step-by-step AI reasoning" (chains, pass/reject, agreement, fallback);
  "Test a warning message" -> "Check it against the same vehicle's previous message (step by step)".
- scripts/cot_experiment.py: AI chain of thought vs rule v2 on the 1,659 saved meetings (accuracy, regret with 95% CI,
  valid-chain rate, "right answer, rejected reasoning" rate, fallback rate). Resumable. Needs Ollama for real results;
  --backend noisy is a STAND-IN (pipeline test only): outputs/cot/noisy_open_k5_n200/report.md.
- Pseudo data: data/pseudo/pseudo_v2v_tracks.csv (80 senders, 800 messages, planted teleport/speed lie/replay/ghost/stale).
  verify_pseudo.py now has 46 checks: 35/35 HARD pass, 11/11 TREND seen. Step-by-step trust: 0/750 false alarms,
  100% of each attack caught (single-message check alone: 0% teleport, 0% replay, 62% speed lie).
- scripts/mutation_test_pseudo.py: 4 planted bugs, each caught by its check (outputs/pseudo_verification/mutation_test.md).
- tests/test_cot.py (10 tests). Full suite: 99 tests pass.

## 17. Fuel range + nearby places (1-3 Dec 2026, optional add-on)
- ghat/fuel.py: per-type fuel model (ASSUMED: km/l, tank, idling L/h; +8% per % climb, -6% per % descent, floor 30%);
  slope from elevation smoothed over 200 m, capped +-15 %. attach() tracks fuel per vehicle (results unchanged) and adds
  notices: REFUEL BEFORE ENTERING (cannot finish the ghat with 15% reserve), LOW FUEL (range < limit, default 20 km,
  at the slope still ahead), OUT OF FUEL (warning only). Each names the nearest fuel station ahead/behind.
- ghat/pois.py + scripts/fetch_pois.py: fuel stations and tourist places (viewpoints, waterfalls, peaks, attractions,
  museums, historic sites) from OpenStreetMap (Overpass), saved to <road dir>/pois.csv. Needs internet once:
  python scripts/fetch_pois.py --road-dir outputs/agumbe_v30 --radius 5000  (or the sidebar button).
- Tourist notices only BEFORE entering or WHILE WAITING (stopped >= 2 min), never while driving (distraction).
- App: "fuel (%)" column in the vehicle table (empty = random), sidebar "Fuel and nearby places" (low-fuel km, find
  places), results section "Fuel and nearby places" (notices, per-vehicle table, litres climbing/descending/idling chart,
  places list), cartoon view: fuel/place markers and bubbles.
- Tests: tests/test_fuel.py (6). verify_pseudo.py section 14 (4 checks): 39/39 HARD pass, 11/11 TREND seen.

## 18. More chain of thought, checked (3 Dec 2026, optional add-on: ghat/cot_plus.py)
1. Why did it happen? incident_chain(): cause chain for every collision / close call / deadlock from the records
   (sight, first-known gap, stopping distance, who gave way, deadlock timers) + COUNTERFACTUAL REPLAY: same vehicles and
   seed re-simulated with V2V + roadside units (crashes) or IRC:52 passing places (deadlocks). check_incident_chain()
   verifies every number and comparison. It caught a wrong claim in an early version ("gap too short" when it was not):
   the chain now says when it cannot name one cause.
2. Should I enter now? attach_entry(): advice for every arriving vehicle (fuel -> REFUEL FIRST, jam over the limit ->
   TAKE THE OTHER ROUTE, stand-off -> WAIT, known oncoming within 200 m -> WAIT ~x s, rain/fog -> ENTER SLOWLY, else
   ENTER) with steps; entry_table() adds what really happened. Advisory only.
3. Witnesses: corroborate() checks a V2V message against roadside units and nearby vehicles (heard? distance matches the
   claim?); sybil_groups() flags several identities sent from one transmitter.
4. Why not? why_not(): why every other give-way option lost or was impossible; check_why_not().
- App: "Why did it happen?" (with Replay button), "Should I enter the ghat now?", "Why not the other options?",
  "Cross-check it with witnesses".
- Pseudo data: pseudo_v2v_witness.csv (1,160 messages: honest, ghost, Sybil) + readings.
  verify_pseudo.py section 15 (10 checks): 46/46 HARD pass, 14/14 TREND seen. Witness results: 21/1000 honest rejected
  (vehicle within ~25 m of an attacker), ghosts 97.5% and Sybil identities 95.8% caught; grouping flagged 47 of 52 Sybil
  identities that cross-checking alone passed. tests/test_cot_plus.py (6); full suite 111 tests pass.

## 19. Weather speed, road surface, deadlock prevention, routing, voice (3 Dec 2026, optional add-on, all off by default)
- ghat/conditions.py: road surface per stretch (asphalt, concrete, paved, potholes, compacted, gravel, unpaved, dirt, mud;
  grip + speed cap ASSUMED). Grip = surface grip x weather (friction / 0.38). The simulator now brakes with the grip of the
  segment it is on; no surface = exactly the old constant grip. speed_chain()/check_speed_chain(): checked safe-speed
  reasoning per blind or rough stretch (stopping distance vs sight). SimParams.safe_speed: every driver stops within sight.
  scripts/fetch_surface.py + sidebar button: OpenStreetMap 'surface'/'smoothness' tags -> <road dir>/surface.csv (internet).
  Fix: cautious drivers' speed profile now also respects fog (vis_cap_m).
- Deadlock prevention (ghat/sim.py): SimParams.lookahead = wait in a pull-out before a one-lane stretch with a known
  oncoming vehicle (roadside units share what they see, lookahead_net, ASSUMED); SimParams.entry_turns = enter only when no
  oncoming vehicle is on the road, the other end gets its turn after its first vehicle waited turn_s (120 s).
  Pull-out look-ahead alone barely helps with convoys (a pull-out holds one vehicle); the entrance turns are what stop them.
- Routing: SimParams.route_aware: a waiting vehicle takes the other route when its expected time (driving + estimated wait)
  is longer than the other route's (alt_route_s, from the routes table in the sidebar, ASSUMED unless typed).
- ghat/prevent.py: hold_chain / route_chain + checkers (numbers from the log, comparisons true); compare_routes().
- ghat/voice.py: short spoken lines (browser speech, en-IN), each checked to use only numbers from its alert; voice
  player in the app; '🔊 voice' checkbox in the cartoon view speaks warnings while it plays.
- 'Should I enter?' advice now knows route diversions and entry turns (check_entry still passes).
- Agumbe long-jam preset, 1 h, V2V + RSU: deadlocks 180 -> 0, vehicles finished 2 -> 21, diverted 14 -> 22, mean wait
  (incl. vehicles still waiting) 1001 -> 799 s with turns + look-ahead + routing.
- Tests: tests/test_conditions_prevent.py (7); full suite 118 pass. verify_pseudo.py section 16 (8 checks):
  54/54 HARD, 15/15 TREND (38 v2v_rsu scenarios: deadlocks 363 -> 0, collisions 0 -> 0; 376 speed chains, 73 hold
  decisions, 22 route diversions, 97 voice lines all pass their checkers).

## 20. Ambulance priority, including extreme queues (12 Dec 2026, optional, off by default)
- SimParams.ambulance_priority (sidebar: "🚑 Ambulance priority"): an ambulance waiting at an entrance moves to the front of
  the queue; vehicles ahead of it (same direction, within amb_notify_m = 800 m, ASSUMED siren V2X range) pull into their next
  free pull-out within reach and wait until it has passed; oncoming vehicles pull into a free pull-out before it reaches them;
  the far entrance holds new vehicles while it is on the road. With fair turns the ambulance takes the next turn and may
  enter when every oncoming vehicle has a free pull-out. Vehicles going to such a pull-out still stop for oncoming traffic.
- prevent.amb_chain()/check_amb_chain(): checked reason for every instruction; voice lines ("Ambulance behind you ...");
  cartoon bubbles; app section "🚑 Ambulance priority"; preset "Ambulance at the back of a long queue (extreme)".
- Extreme cases on Agumbe (all options on): ambulance trip behind convoy + oncoming convoy 3580 -> 1688 s, heavy two-way
  traffic never -> 1721 s, back of a busy entrance queue 4617 -> 1998 s; 0 collisions, 0 deadlocks in every case.
  Limit: it can only pass where a vehicle can pull in (12 slow vehicles, 11 pull-outs: little gain; with IRC:52 30% faster).
- Bugs found while building it: vehicles sent to far pull-outs ignored oncoming traffic (collisions) -> pull-out must be
  within 300 m and the oncoming stop rule stays on; two ambulances: one now waits instead of meeting on one lane.
- tests/test_ambulance.py (5); full suite 123 pass. verify_pseudo.py section 17 (5 checks): 58/58 HARD, 16/16 TREND.
