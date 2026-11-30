# Mutation test: does the verifier catch planted bugs?

| Planted bug | Checks that failed |
|---|---|
| Diversion rule uses a tenth of the jam limit | 6 Diversion: every diverted vehicle was beyond the limit (82 diversions checked) || 6 Diversion: every diversion has a checked reason (chain of thought) (21/82 reasoning chains use only the record's numbers and a true comparison) |
| Single-message check accepts stale messages | 12 Message trust: fake / broken radio messages rejected, good ones accepted (accuracy 93.0% on 300 messages; bad messages let through: 21) |
| Step-by-step check ignores position jumps | 12 Message trust: step-by-step check catches every planted attack (ghost_offroad 100%, replay 100%, speed_lie 62%, stale 100%, teleport 0%) |
| Chain checker accepts any reasoning text | 13 Chain of thought: a reasoning chain with a wrong conclusion is never acted on (36/150 fell back to rule v2, 114 wrong chains acted on) || 13 Chain of thought: a chain with an invented number is rejected () |
