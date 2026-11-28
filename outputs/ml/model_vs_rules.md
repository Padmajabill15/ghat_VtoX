# Learned models vs simple rules (simulated meetings, assumed parameters)

1659 meetings that had a real choice, from 272 simulated hours on 3 roads. Regret = cost of the chosen action minus the best action (lower is better). 95% intervals resample whole simulated hours.


## A. Leave-one-road-out

| method | mean regret | 95% interval | accuracy | vs rule v2: regret difference (95% interval) |
|---|---|---|---|---|
| oracle | 0 | 0 to 0 | 1.00 | -289 (-314 to -266) |
| rule_v2 | 289 | 265 to 314 | 0.46 | +0 (+0 to +0) |
| rule_v1 | 344 | 312 to 376 | 0.45 | +55 (+32 to +81) (rule better) |
| xgboost | 290 | 266 to 316 | 0.51 | +1 (-32 to +34) (no clear difference) |
| logreg | 271 | 249 to 293 | 0.50 | -18 (-47 to +10) (no clear difference) |
| uphill_first | 310 | 286 to 334 | 0.48 | +22 (-1 to +44) (no clear difference) |
| priority_yaml | 309 | 282 to 334 | 0.51 | +20 (-3 to +43) (no clear difference) |
| majority | 289 | 267 to 312 | 0.47 | +0 (-13 to +13) (no clear difference) |
| always_behind | 349 | 317 to 382 | 0.47 | +61 (+29 to +93) (rule better) |
| random | 309 | 292 to 326 | 0.47 | +21 (-2 to +43) (no clear difference) |

## B. Grouped 5-fold over hours, 5 repeats

| method | mean regret | 95% interval | accuracy | vs rule v2: regret difference (95% interval) |
|---|---|---|---|---|
| oracle | 0 | 0 to 0 | 1.00 | -289 (-313 to -264) |
| rule_v2 | 289 | 265 to 314 | 0.46 | +0 (+0 to +0) |
| rule_v1 | 344 | 312 to 375 | 0.45 | +55 (+30 to +81) (rule better) |
| xgboost | 282 | 258 to 306 | 0.51 | -7 (-40 to +26) (no clear difference) |
| logreg | 259 | 240 to 280 | 0.51 | -30 (-58 to +0) (no clear difference) |
| uphill_first | 310 | 287 to 335 | 0.48 | +22 (-0 to +44) (no clear difference) |
| priority_yaml | 309 | 282 to 335 | 0.51 | +20 (-3 to +44) (no clear difference) |
| majority | 292 | 271 to 314 | 0.47 | +3 (-10 to +17) (no clear difference) |
| always_behind | 349 | 316 to 381 | 0.47 | +60 (+29 to +92) (rule better) |
| random | 309 | 292 to 327 | 0.47 | +21 (-2 to +43) (no clear difference) |

## Where the models lose to rule v2 (split B, regret difference, positive = model worse)

| vehicle pair | meetings | rule v2 regret | xgboost minus rule | logreg minus rule |
|---|---|---|---|---|
| ambulance + car | 68 | 358 | +36 | +3 |
| bus + bus | 53 | 217 | +22 | +22 |
| bus + car | 412 | 285 | +6 | -14 |
| bus + truck | 103 | 280 | -9 | -29 |
| car + car | 583 | 304 | -21 | -57 |
| car + truck | 347 | 280 | -11 | -16 |
| truck + truck | 51 | 206 | -15 | -27 |

Caveats: rule v2 was designed after looking at all three roads (see ghat/explain.py), so its numbers are slightly optimistic; the learned models never saw the held-out data. Labels come from the simulator on assumed parameters, so this compares methods inside the simulator only. Accuracy is low for every method because many actions have near-equal cost. Meetings from the same simulated hour are correlated, which is why intervals resample hours and splits never separate meetings from one hour.
