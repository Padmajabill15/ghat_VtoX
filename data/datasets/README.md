# meetings.csv — who should yield, labelled by counterfactual replay

**Simulator labels on assumed parameters, not real traffic.** Every vehicle parameter, the traffic mix,
pull-out positions and RSU placement are assumptions (see `ghat/sim.py`). Built by `scripts/make_dataset.py`
(default: 3 roads x seeds 1-10 x 1 h, 20 veh/h each way, mode `v2v_rsu`, RSUs at hairpin midpoints).

## How a row is made

A **meeting** is the moment two opposing vehicles are about to make the yield decision (both warned,
reaction time passed, gap <= 300 m). Two-wheeler meetings are not included: two-wheelers squeeze past
and no one yields. The whole simulator state is copied and each candidate action is replayed:

| action | meaning |
|---|---|
| `A_ahead` / `A_behind` | A (the **uphill** vehicle) yields, driving forward to / reversing into its nearest feasible pull-out |
| `B_ahead` / `B_behind` | B (the **downhill** vehicle) does the same |

"Feasible" = pull-out free and long enough (trucks/buses: >= 20 m), the other vehicle can stop before it
(forward), or the reversing path is clear (backward; road ends count as bays). Impossible actions are dropped.
Each replay runs until A and B have passed each other (max 900 s), then all replays run on to the same
end time so their costs cover the same window. All replays see identical random arrivals.

`cost = 1000 x collisions + 100 x near-misses + waiting seconds`, where waiting = for every vehicle on or
waiting for the road, elapsed time minus free-flow time for the net distance it covered (reversing counts
against you). `label` = cheapest action (ties: first in the order above). **priority.yaml is not used
for labels.**

Rows with `n_actions = 1` have a forced label (only one thing was possible); filter `n_actions >= 2`
for learning.

## Columns

| column | meaning |
|---|---|
| `road`, `seed`, `t_s` | road id, simulation seed, simulation time of the snapshot (s) |
| `a_vid`, `b_vid` | vehicle ids inside that run |
| `a_type`, `b_type` | car / truck / bus / ambulance |
| `a_heavy`, `b_heavy` | 1 = truck or bus |
| `a_speed`, `b_speed` | speed at snapshot (m/s) |
| `a_pos`, `b_pos`, `road_len` | front position along the road and road length (m) |
| `gap_m` | front-to-front distance between A and B (m) |
| `a_vis`, `b_vis` | visible distance ahead of each vehicle (m) |
| `a_grad`, `b_grad` | gradient at the vehicle in its travel direction (%; + = climbing) |
| `curv_mid`, `curv_max` | curvature at the midpoint / max between the two (1/m) |
| `blind_mid`, `blind_between`, `a_blind`, `b_blind` | 1 = blind segment at the midpoint / anywhere between / at the vehicle |
| `{a,b}_po_ahead_m`, `{a,b}_po_behind_m` | distance to nearest pull-out the vehicle could use (free, long enough), ahead / behind (m; behind includes road-end bays; blank = none) |
| `{a,b}_po_ahead_len`, `{a,b}_po_behind_len` | length of that pull-out (m; road-end bays = 50) |
| `{a,b}_rsu` | 1 = vehicle within range of an RSU |
| `rsu_link` | 1 = both vehicles within range of the same RSU |
| `{a,b}_queue` | same-direction vehicles behind it on the road + waiting to enter on its side |
| `{a,b}_convoy` | non-two-wheelers queued within 40 m chain behind it |
| `sim_default_action` | what the simulator's default rule ("clear fastest") would pick — reference only |
| `prio_action` | what priority.yaml rules would pick — **baseline only, not the label** |
| `feasible_<action>` | 1 = action possible |
| `cost_<action>` | counterfactual cost (blank if infeasible) |
| `wait_<action>`, `collisions_<action>`, `near_misses_<action>` | the cost's parts |
| `pullout_<action>` | pull-out id used (-1 / -2 = start / end of road) |
| `resolve_s_<action>` | seconds until A and B had passed each other (or 900 cap) |
| `label`, `label_cost` | cheapest action and its cost |
| `best_actions` | every action whose cost equals `label_cost` ("\|"-separated; >1 entry = tie) |
| `n_actions` | number of feasible actions |
| `window_s` | common cost window for this meeting (s) |

Regret of a predicted action = `cost_<predicted> - label_cost`.
