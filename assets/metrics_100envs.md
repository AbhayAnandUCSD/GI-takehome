# Certification Metrics (100 envs)

**100/100 shipped** (ship rate 100.0%) · solvable rate 100.0% · repair lift 5.0% (first-try 95.0% → final 100.0%)

## Funnel

| stage | reached | passed | pass% |
| --- | ---: | ---: | ---: |
| static | 100 | 100 | 100.0% |
| instantiate | 100 | 100 | 100.0% |
| degeneracy_pre | 100 | 100 | 100.0% |
| oracle | 100 | 100 | 100.0% |
| witness_replay | 100 | 100 | 100.0% |
| degeneracy_post | 100 | 100 | 100.0% |
| **shipped** | | **100** | 100.0% |

## Agent

| attempted | solved | success rate |
| ---: | ---: | ---: |
| 100 | 83 | 83.0% |

## Diversity

### Mechanic usage

| mechanic | usage |
| --- | ---: |
| walls | 97.0% |
| hazards | 75.0% |
| doors_keys | 22.0% |
| carry | 20.0% |
| enemies | 20.0% |
| pickups | 15.0% |
| boxes | 15.0% |
| buttons | 14.0% |
| teleporters | 5.0% |
| multi_room | 0.0% |

### Objective distribution

`reach_goal` 65.0% · `collect_all` 15.0% · `pick_and_place` 20.0%

### Template distribution

`open` 13.0% · `maze` 20.0% · `rooms` 55.0% · `corridors` 12.0%

### Spread

- **Mechanic evenness:** 0.792 (normalized Shannon entropy, 0–1)
- **Distinct mechanic combos:** 20
- **Spec distance:** mean pairwise 1.656, min pairwise 0.000 (n=100)
