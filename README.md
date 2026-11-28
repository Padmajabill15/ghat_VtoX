# ghat-v2x: V2V/V2X warnings and who-yields decisions on single-lane ghat roads

MCA mini project (BMS College of Engineering). **Everything here is a simulation on assumed parameters, not real
traffic.** Road geometry is real OpenStreetMap data (c) OpenStreetMap contributors (ODbL); pull-out locations,
vehicle behaviour, radio range and priority rules are assumptions. Priority rules are not verified against IRC:SP:48.

## What it does

On a single-lane ghat road two vehicles can meet at a blind bend with no room to pass. The project:

1. downloads a ghat road and its elevation and finds where drivers cannot see each other in time (blind spots, hairpins);
2. chooses assumed pull-outs and simulates traffic in four modes: no warning, cautious drivers, V2V radio only,
   V2V plus roadside units (RSUs) at the hairpins;
3. for each meeting works out what each warning mode would have done, and labels the cheapest way out
   (who yields, and into which pull-out) by replaying the meeting with each option (counterfactual labels);
4. tests whether a machine-learning model can predict that label better than simple rules (it cannot, see below);
5. gives a rule-based who-yields decision with a plain-language, step-by-step explanation (a fixed-template
   "chain of thought"), a validator that rejects an explanation that contradicts the decision, and a trust check
   that ignores an implausible warning message;
6. wraps it in a Streamlit page with a map, an animation, a comparison of the four modes, and an explanation panel.

## Quick start (Windows, VS Code terminal)

```
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests
streamlit run app.py
```

In the page: pick a road (agumbe, devimane, charmadi come with the project), a warning system and some vehicles,
press **Run simulation**, drag the time slider or press **Play from here**, press **Compare all 4 warning systems**,
and open **4. Explain a decision** to read the who-yields reasoning for a meeting (from your run, or from the saved dataset).
**Add a new road** (sidebar, slow, needs internet): choose **Two points** (start and end lat,lon from openstreetmap.org);
it is the reliable way. A place name also needs a road reference such as `NH 75` and may pick the wrong stretch.

## Main results (simulator labels on assumed parameters)

* Dataset: 5,813 simulated meetings on three Karnataka ghat roads; 1,659 had two or more feasible actions and are used for evaluation.
* Machine learning (leave-one-road-out, regret = extra cost vs the best action, lower is better; averaged over the three roads):

  | Method | Mean regret (s) | Accuracy |
  |---|---|---|
  | oracle (the label itself) | 0 | 1.00 |
  | logistic regression | 263 | 0.51 |
  | XGBoost | 287 | 0.51 |
  | majority class | 288 | 0.47 |
  | random | 311 | 0.47 |
  | simulator priority rules | 315 | 0.51 |

  Neither model clearly beats the simple baselines, so **ML stops here** (an honest negative result). Label-stability
  re-checks (re-seeded futures, files in `outputs/ml/`) were also run; the slowest meetings did not finish, so they are slightly optimistic.
* Rule v2 (`ghat/explain.py`): per-road regret 283 / 297 / 301 s (devimane / agumbe / charmadi), close to the majority-class
  baseline (292 / 283 / 288 s), worse than logistic regression on agumbe and charmadi, and better than rule v1 on all three roads.
  Its point is a decision a person can read and check, not a lower regret. The rule choices were picked
  looking at all three roads, so these numbers are slightly optimistic. A cap on far pull-outs was tested and made it worse, so it was not kept.

## Limitations (say these in the report and the viva)

* All behaviour is simulated; no real traffic or field data. Pull-out positions, setback (3 m), reaction time (2.5 s),
  friction (0.38), radio range and priority rules are assumptions.
* Labels come from a cost function in the simulator; the ambulance rule is a safety policy that the cost cannot validate.
* The explanation is a fixed template, not a language model. A local language-model paraphrase checked by the validator is future work.
* The trust-check message format is assumed. Elevation is a coarse terrain model.
* The road download step needs internet and the free OpenStreetMap and Open-Meteo services.

## Features added in the final stage

* **Dataset for any road.** `python scripts/make_dataset.py --road <folder in outputs/> --seeds 3 --workers 4` appends labelled
  meetings to `data/datasets/<road>_meetings.csv` (finished seeds are skipped on a re-run). In the app, the button
  "Build dataset for this road (slow)" under "Add a new road" starts it in the background and shows a meeting count.
* **Who yields: priority.yaml or Rule v2.** Sidebar switch. Rule v2 is `ghat/explain.py decide()`. On agumbe and devimane
  (10 seeds) the two methods give about the same collisions and near-misses (differences under one event per run, not
  tested against the standard errors); no_warning and cautious are identical because drivers only choose after both have stopped.
* **Current weather (needs internet).** Sidebar checkbox. Reads rain and visibility from the free Open-Meteo service,
  maps rain to lower braking grip (0.30 rain, 0.25 heavy rain; dry 0.38) and fog to a shorter sight limit. The mapping is
  an assumption. It changes the simulation only, not the blind-spot map or the dataset.
* **Explain a decision from your own run.** Section 4 can replay the run above (same settings, including who-yields and
  weather) and explain its meetings. Meetings from a run have no cost comparison.
* **Finding ghat stretches.** Two finders under "Add a new road": a quick one (roads with "ghat" in the name) and a deeper one
  (height gain and sharp bends, `ghat/discover.py`). Both use the free OpenStreetMap (Overpass) servers, which can be slow:
  the deeper search timed out at 120 s on 19-20 Oct 2026 when tried for Agumbe, so it is tested on a synthetic graph only.
  The dependable way to add a road is "Two points" (start and end lat,lon), which was run end to end for real.

## Folder layout (project)

```
app.py            Streamlit page (app_v1_backup.py = first version)
ghat/             road, blind spots, pull-outs, simulator, dataset, rule + explanation (explain.py)
scripts/          fetch_road, detect_blindspots, run_sim, compare_modes, make_dataset, train_models, ml_checks, eval_rule
tests/            automatic checks (python -m unittest discover -s tests)
data/roads/       downloaded roads;  data/datasets/  labelled meetings
outputs/          per-road results (blind spots, pull-outs) and outputs/ml/ (model results)
priority.yaml     assumed priority rules (unverified)
```

---

# Detailed notes: steps 1 to 3 and rule v2

## Folder layout (code)

```
ghat-v2x/
  ghat/        the code (geometry, blind-spot detector, OpenStreetMap + elevation download)
  scripts/     the three commands you run
  tests/       checks against shapes with known answers
  data/roads/  downloaded roads (CSV + a small JSON note about each)
  outputs/     results for each road
```

## 1. Put the files in place

Copy this whole folder to `D:\ghat-v2x` (merge with the folder you already made; keep your `.venv`).
Open a terminal in VS Code in that folder and activate the environment:

```
.venv\Scripts\Activate.ps1
```

## 2. Check everything works (takes seconds, no internet needed)

```
python -m unittest discover -s tests -v
```

You should see `OK` at the end. If any test fails, copy the whole message to Claude.

## 3. Try it on the built-in test road

```
python scripts/make_synthetic.py
python scripts/detect_blindspots.py --road synthetic_ghat
```

Open `outputs\synthetic_ghat_v30\map.png` and `profile.png`. The synthetic road is **made up**
(8 hairpins, one crest) so the code can be checked against a known answer. Never present its numbers as findings.

## 4. Download a real road (needs internet)

Pick the road in one of two ways.

**A. By road reference** (e.g. the Devimane ghat is on NH 766E according to Wikipedia):

```
python scripts/fetch_road.py --name devimane --place "Devimane, Karnataka" --ref "NH 766E" --dist 4000
```

(The geocoder does not know "Devimane Ghat"; it does know the village "Devimane". In OpenStreetMap
the road is tagged `ref=NH766E`, `name=Sirsi - Kumta Highway`. The script ignores spaces in `--ref`.)

**B. By two points.** On openstreetmap.org, right-click the bottom and the top of the ghat, choose
"Show address", and copy the two `lat, lon` pairs:

```
python scripts/fetch_road.py --name myghat --start 14.5000,74.5500 --end 14.5300,74.5800 --dist 5000
```

(Those numbers are placeholders. Use your own.)

Then **check the result**: the script prints the road length; open the road on openstreetmap.org and make
sure it is the stretch you meant. The OSM tag for a road may differ from what you expect; if `--ref` finds nothing, use option B.

If the elevation services are unreachable, the road is still saved and the detector checks bends only.

## 5. Find the blind spots on that road

```
python scripts/detect_blindspots.py --road devimane
```

Options: `--speed 30` (design speed in km/h), `--setback 3` (see below), `--z-smooth 25`, `--no-vertical`,
`--to-km 7.3` (see below).

**Only the climb: `--to-km`.** The Devimane download is about 11.4 km: roughly the first 7.3 km is the ghat climb
(55 m up to about 450 m) and the rest is the plateau towards Sirsi. To report only the climb:

```
python scripts/detect_blindspots.py --road devimane --to-km 7.3 --speed 20
```

The visibility is still worked out on the whole road and only then cut at 7.3 km, so the view from the top of the
climb onto the plateau is the real road (cutting first would make the last ~250 m look falsely visible).

Results appear in `outputs\<road>_v<speed>\`, or `outputs\<road>_to<km>km_v<speed>\` with `--to-km`
(for example `outputs\devimane_to7.3km_v20\`), so runs at different speeds do not overwrite each other.
Runs that differ only in `--setback`, `--z-smooth` or `--no-vertical` still go to the same folder. Each folder contains:

| File | What it is |
|---|---|
| `blindspots.csv` | one row per blind stretch: where, how long, why (bend or crest), which hairpin it is near |
| `segments.csv` | one row per 5 m of road: curvature, gradient, visible distance each way, blind or not |
| `hairpins.csv` | detected hairpins |
| `summary.json` | headline numbers plus every assumption used |
| `map.png`, `profile.png` | the pictures |
| `blindspots.geojson` | open in QGIS (free) to see it on a map |

## How "blind" is decided

* A driver looks ahead along the road. The view is blocked at the first point where the sight line either
  cuts into the hillside on the inside of a bend (**horizontal**) or is cut off by the road rising over a crest (**vertical**).
* Two vehicles meeting on one lane must both be able to stop, so the **required** distance is the stopping
  distance going uphill plus the stopping distance going downhill (about twice the usual stopping distance on flat ground).
* A spot is **blind** when the visible distance is shorter than the required distance.

## Assumptions you must be able to defend

1. **Hillside distance (`--setback`, default 3 m)** is *assumed*. Nobody has measured it for your road. The program prints how the
   answer changes for 2, 3, 5 and 8 m. Report that range, not one number.
2. **Elevation is coarse** (about 90 m terrain model), so gradients and crests on a real road are approximate; results for crests are tentative.
3. **Reaction time (2.5 s), friction (0.38), eye height (1.2 m)** are textbook defaults. Check them against the IRC hill-road
   documents (IRC:52-2019, IRC:SP:48) before quoting them.
4. The first and last ~250 m of a downloaded stretch cannot be judged fully, because the view beyond the ends is unknown.
5. OpenStreetMap data may be incomplete or wrongly traced. Credit it: "Road data (c) OpenStreetMap contributors (ODbL)".
6. **Design speed (`--speed`, default 30 km/h)** is also assumed. The answer depends on it as strongly as on the setback (next section).

## Devimane climb: what the model gives (model outputs, NOT validated findings)

Road: NH766E near Devimane, km 0 to 7.3 (`--to-km 7.3`), default elevation smoothing (25 m).
Assumed, not measured: setback 3 m, reaction time 2.5 s, friction 0.38, eye and object height 1.2 m.
Road data (c) OpenStreetMap contributors (ODbL); elevation from Open-Meteo.

| Design speed | Blind share at 3 m setback | Range for setback 8 m to 2 m |
|---|---|---|
| 20 km/h | 37.2% | 11.5% to 53.7% |
| 30 km/h | 77.5% | 49.4% to 86.7% |

**The blind share depends strongly on both the design speed and the setback.** Going from 30 to 20 km/h roughly halves
it, because the distance two vehicles need to stop falls from about 60 m to about 36 m. Changing the setback moves it
by 35-40 percentage points. So always quote it as a range with the assumptions, never as one number.
The 4 hairpins are near 1.9, 2.3, 2.8 and 5.4 km. Their measured radius (~10 m each) is limited by the
coarse OpenStreetMap tracing and the smoothing, so do not quote it as the real radius.

## Fix (Part A2): the "20 m floor" in sight distance was an artifact

Before this fix, many blind stretches had a smallest visible distance of exactly 20.0 m. It was not physical:

* The visible distance was measured in 5 m steps and always **rounded up** to the end of the first blocked step.
* For a 15 m view, the program only tested the points 5 m and 10 m along it, never the middle (7.5 m) where the
  hillside cuts in deepest, so a 15 m answer was almost impossible.
* Result: on test hairpins of radius 6 to 12 m (true visible distance 12.6 to 17.3 m) the program always said 20 m,
  and on a 25 m-radius bend it said 30 m instead of 24.7 m.

The fix keeps the 5 m steps but finds *where inside the step* the view becomes blocked (linear interpolation; same for crests).
Two new tests check this against exact formulas. What is left: on very tight bends (radius under ~10 m) the visible distance is
still about 2 to 4 m too long, because smoothing the OpenStreetMap line widens a 6 m bend to about 8 m.

Effect on the Devimane climb (same data, same assumptions, before -> after):
20 km/h at 3 m setback 33.6% -> 37.2% (range 9.7-49.1% -> 11.5-53.7%);
30 km/h at 3 m setback 76.5% -> 77.5% (range 46.5-85.6% -> 49.4-86.7%).
The change comes from removing the round-up everywhere (every visible distance was up to 5 m too long), not from the
20 m spots themselves, which were blind before and after. It matters most at 20 km/h because the required distance (~36 m)
is short enough that 5 m makes a difference.

## What has and has not been tested

Tested (17 automatic checks, no internet needed): radius and gradient recovery,
sight-distance formulas (bend, tight bend, hairpin and crest), hairpin detection on a road with known hairpins, road extraction from an
OpenStreetMap-style graph, and the scripts end to end including the "no elevation" fallback.

**Live services:** the download has been run once for real (Devimane, 19 Oct 2026) and worked after three fixes in `ghat/osm.py`:
a clearer error when the geocoder does not know a name, retries when the OpenStreetMap (Overpass) server is busy, and
downloading with `simplify=False` (with simplification, osmnx dropped every road edge of the ghat, because a ghat road has so
few junctions that its edges end outside the search circle). There is no automatic test for the live services.

## Step 3 simulator: assumed pull-outs
`python -m ghat.pullouts --speed 30` (or `--road-dir <folder>`) writes `pullouts.csv` and `pullouts_map.png` into the road folder.
**Real pull-out locations are unknown.** These are *assumed* spots chosen by rule: radius >= `--min-radius` (150 m),
visible > required in both directions, clear run >= `--min-len` (15 m), at least `--spacing` (300 m) apart.
They are not surveyed widenings. Field-check them before trusting any simulation result.

## Step 3 simulator: baseline ("no warning")
`ghat/sim.py`: one lane, both directions, 0.5 s step, fixed seed, Poisson arrivals at both ends.
A driver knows about an oncoming vehicle only when the gap is less than the visible distance.
Speed is limited by curvature and gradient only. Drivers do NOT slow down for short sight, so blind
bends give near-misses. A pull-out holds one vehicle; trucks and buses need >= 20 m.
Simplifications: two-wheelers squeeze past, and a stand-off of 180 s counts as a deadlock, then both creep past.
All numbers are assumed. This is a simulation, not real traffic.

## Step 3 simulator: warning modes and priority rules
Modes: `no_warning`, `cautious` (slow before blind bends), `v2v_no_rsu` (300 m radio, blocked by blind
segments), `v2v_rsu` (plus roadside units, default at the hairpins). `priority=True` uses `priority.yaml`.
**Every priority rule is unverified vs IRC:SP:48.** Compare with
`python scripts/compare_modes.py --speed 30 --rate 10 --n-seeds 10` (mean +/- standard error).

## Step 5A: rule-based who-yields + explanation (`ghat/explain.py`)
`decide()` = rule v2: ambulance first; else the downhill vehicle yields (so a heavy uphill vehicle keeps going);
the yielder uses the pull-out behind if feasible, else ahead; if the downhill vehicle has no feasible option the
uphill one yields. `decide_v1()` (shorter time-to-clear yields) is kept for comparison. Evaluate with
`python scripts/eval_rule.py`. Simulator labels on assumed parameters, not real traffic; rules unverified vs IRC:SP:48.
- The rule choices were picked looking at all three roads, so the reported regret is slightly optimistic.
- The ambulance rule is a safety policy; the cost metric cannot validate it.
- The `trust_check` message format (`pos_m`, `speed_kmh`, `t`, `offset_m`) is assumed.

### App: "4. Explain a decision"
`streamlit run app.py`, section 4 (expander, below the results): pick a road and a labelled meeting from
`data/datasets/meetings.csv` to see rule v2's action, the numbered explanation, the validator tag, and the simulator's
best action and cost beside it (the cost-based best ignores ambulance urgency). A small form tests `trust_check`
(assumed message format). Simulator meetings on assumed parameters, not real traffic.

### Dataset for any road
`python scripts/make_dataset.py --road <folder in outputs/> [--seeds 3] [--workers 4]` appends each finished seed to
`data/datasets/<road>_meetings.csv` (a stop loses nothing; a re-run skips seeds already there; `OPENBLAS_NUM_THREADS=1`).
The app has a "Build dataset for this road (slow)" button under "Add a new road" that runs it in the background and
shows the meeting count. Simulator labels on assumed parameters, not real traffic.
