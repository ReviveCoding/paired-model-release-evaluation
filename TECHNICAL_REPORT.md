# Certifying a model change before every score is known

Technical report · paired-model-release-evaluation

Switching GPT-5.2 from native to prompt-based function calling increased BFCL multi-turn passes from 67 to 94 out of 200. The update nevertheless failed the registered retention requirement. Counting paired reversals explains the decision.

## Retention on critical tasks

Among the 100 missing-function and missing-parameter tasks, the incumbent passed 30 and the candidate passed 42. Seven previous successes regressed. The complete paired table follows from these margins.

| Incumbent | Candidate pass | Candidate fail |
| --- | ---: | ---: |
| Pass | 23 | 7 |
| Fail | 19 | 51 |

An 80% retention floor requires 24 retained successes. The candidate kept 23, or 76.67%. Nineteen new successes raise the total without repairing that deficit. Each registered group must also clear a 20% pass floor and stay within the allowed five-point decline.

## Stopping and cost

A partial evaluation can stop when the remaining scores cannot change the contract decision. Audit the decision immediately before each requested batch and compare the terminal decision with an independently computed census. Count submitted slots separately from newly acquired scores because a batch can include cached items.

Across 33 changes from 18 lineages, 15 of 20 aggregate improvements failed the contract. All 1,254 archived runs agreed with their census and 1,242 ended early. These are repeated runs on 33 changes.

## Reproduction and limits

Run `python reproduce.py example` and `python reproduce.py audit`. On one 32-prompt GPU development panel, the combined policy took 384.51 seconds versus 663.41 for random order. In a separate crossover, floor-first and learned ordering took 170.28 and 169.48 seconds. The later policy needed 4,212 slots versus 3,916 for matched 16-rollout planning on 32 eligible changes. Decision agreement alone does not establish a resource advantage.

## Source record

- [Project documentation at 3d43a5451](https://github.com/ReviveCoding/paired-model-release-evaluation/blob/3d43a5451c04363f4a04a9c05f98939b86001e86/README.md)
- [gate.py](https://github.com/ReviveCoding/paired-model-release-evaluation/blob/3d43a5451c04363f4a04a9c05f98939b86001e86/gate.py)
- [data/standardized_bf16_totals.csv](https://github.com/ReviveCoding/paired-model-release-evaluation/blob/3d43a5451c04363f4a04a9c05f98939b86001e86/data/standardized_bf16_totals.csv)
- [reproduce.py](https://github.com/ReviveCoding/paired-model-release-evaluation/blob/3d43a5451c04363f4a04a9c05f98939b86001e86/reproduce.py)
