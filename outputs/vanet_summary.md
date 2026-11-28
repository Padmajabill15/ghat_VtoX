# VANET experiments (simulated, assumed parameters)

Agumbe road, random traffic 20 vehicles/h per direction, 1 h per run. 107 runs.


## E1 RSU layouts

| setup | runs | meetings | collisions | near-misses | deadlocks | warned % | mean warning distance (m) |
|---|---|---|---|---|---|---|---|
| no warning | 6 | 184.5 | 4.2 | 25.5 | 58.2 | 0 | - |
| cautious drivers | 6 | 182.5 | 2.7 | 16.3 | 51.8 | 0 | - |
| V2V only | 6 | 183.8 | 5.0 | 25.2 | 57.7 | 100 | 46 |
| V2V + RSU (hairpins) | 6 | 199.8 | 1.3 | 5.8 | 58.8 | 100 | 258 |
| V2V + RSU (every_500m) | 6 | 207.0 | 0.0 | 0.0 | 57.3 | 100 | 310 |
| V2V + RSU (every_250m) | 6 | 205.0 | 0.0 | 0.0 | 55.7 | 100 | 405 |

## E1b RSU layouts, radio tolerates 100 m of blind road

| setup | runs | meetings | collisions | near-misses | deadlocks | warned % | mean warning distance (m) |
|---|---|---|---|---|---|---|---|
| V2V only | 6 | 191.0 | 0.0 | 0.0 | 53.3 | 100 | 96 |
| V2V + RSU (hairpins) | 6 | 200.3 | 0.0 | 0.0 | 59.8 | 100 | 287 |
| V2V + RSU (every_250m) | 6 | 205.0 | 0.0 | 0.0 | 55.7 | 100 | 405 |

## E2 radio range (blind tolerance 0 m)

| setup | runs | meetings | collisions | near-misses | deadlocks | warned % | mean warning distance (m) |
|---|---|---|---|---|---|---|---|
| range 100 m | 4 | 157.8 | 4.2 | 20.2 | 54.8 | 100 | 45 |
| range 300 m | 4 | 157.8 | 4.2 | 20.2 | 54.8 | 100 | 45 |
| range 500 m | 4 | 157.8 | 4.2 | 20.2 | 54.8 | 100 | 45 |
| range 1000 m | 4 | 157.8 | 4.2 | 20.2 | 54.8 | 100 | 45 |

## E2 radio range (blind tolerance 100 m)

| setup | runs | meetings | collisions | near-misses | deadlocks | warned % | mean warning distance (m) |
|---|---|---|---|---|---|---|---|
| range 100 m | 4 | 157.5 | 0.0 | 0.0 | 49.5 | 100 | 88 |
| range 300 m | 4 | 158.2 | 0.0 | 0.0 | 49.5 | 100 | 94 |
| range 500 m | 4 | 158.2 | 0.0 | 0.0 | 49.5 | 100 | 94 |
| range 1000 m | 4 | 158.2 | 0.0 | 0.0 | 49.5 | 100 | 94 |

## E3 link loss and delay (200 m target, queue relay, RSUs at hairpins)

| setup | runs | meetings | collisions | near-misses | deadlocks | warned % | mean warning distance (m) |
|---|---|---|---|---|---|---|---|
| loss 0%, delay 0 s, +0 s/hop | 3 | 170.0 | 0.0 | 0.0 | 43.7 | 100 | 380 |
| loss 30%, delay 0 s, +0 s/hop | 3 | 169.7 | 0.0 | 0.0 | 45.3 | 100 | 384 |
| loss 60%, delay 0 s, +0 s/hop | 3 | 168.7 | 0.0 | 0.0 | 47.0 | 100 | 384 |
| loss 0%, delay 2 s, +0 s/hop | 3 | 165.0 | 0.0 | 0.0 | 48.3 | 100 | 374 |
| loss 0%, delay 2 s, +1 s/hop | 3 | 153.7 | 0.0 | 0.0 | 44.7 | 100 | 357 |
| loss 30%, delay 2 s, +1 s/hop | 3 | 172.0 | 0.0 | 0.0 | 46.3 | 100 | 374 |
| loss 60%, delay 2 s, +1 s/hop | 3 | 159.7 | 0.0 | 0.0 | 43.7 | 100 | 353 |
