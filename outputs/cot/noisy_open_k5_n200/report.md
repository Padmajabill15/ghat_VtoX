# Chain-of-thought experiment: noisy_open_k5_n200

Backend **noisy** -- a STAND-IN, not an AI model: this tests the pipeline, it is not a result
, prompt style **open**, k = 5 chains per meeting, temperature 0.7, unsure if agreement < 0.6.
200 simulated meetings with a real choice (data/datasets/meetings.csv). Simulated, assumed parameters.

| Policy | decided by AI | accuracy (= simulator's best) | mean regret (s) | 95% interval | vs rule v2 (s) |
|---|---|---|---|---|---|
| rule v2 | - | 49.5% | 287 | 214 to 361 | +0 |
| AI, single chain | 56% | 47.8% | 317 | 226 to 421 | +0 |
| AI, self-consistency (majority) | 100% | 49.7% | 286 | 214 to 363 | +0 |
| system: AI if sure, else rule | 64% | 49.5% | 287 | 214 to 361 | +0 |

**How good is the reasoning itself?**

- First chain passed the check: 56.5%
- Right answer but reasoning rejected (invented numbers, wrong conclusion...): 19.0% of meetings
- Mean agreement between the 5 chains: 58%
- Where the system fell back to rule v2: ai: 127, rule: models disagree: 72, rule: no valid chain: 1

Most common reasons a chain was rejected:

- number # not in row (37)
- sentence has B_behind waiting, decision is A_behind (36)
- decision A_behind is not a usable way out (8)
- sentence has B_ahead waiting, decision is A_behind (3)
- sentence has A_behind waiting, decision is B_behind (2)
- decision B_behind is not a usable way out (1)

AI 'accuracy' counts only meetings where that policy produced a checked answer; regret is in simulated seconds.
