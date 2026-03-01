# Chunk + Graph Performance Audit (Second Pass)

## Goal
Re-assess generation and runtime bottlenecks after recent zoning/connectivity changes, then produce a ranked optimization roadmap with measurable targets.

## Scope
- Generation core: `chunk/chunk_gen.py`, `generation/edge_creation.py`, `generation/recursive.py`, `graph/planar_graph.py`, `graph/face.py`
- Zoning: `zoning/assign.py`, `zoning/adjacency.py`, `zoning/zone_types.py`
- Runtime/render: `chunk/workers.py`, `app.py`, `visualization/viewer.py`

## Baseline Metrics
Sample set: 9 chunks (`x,y in [-1,1]`) per config.

### Latency + output size
| Config | Avg ms | p50 | p95 | p99 | Max | Avg Nodes | Avg Edges | Avg Zoned Faces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal (`city_prob=0.5`, `inner=0.85`) | 1199.37 | 793.03 | 2430.74 | 2430.74 | 2709.10 | 959.6 | 1210.3 | 165.4 |
| high (`city_prob=0.85`, `inner=0.95`) | 5903.48 | 5411.35 | 7880.72 | 7880.72 | 8370.89 | 2957.7 | 3759.0 | 512.0 |
| max (`city_prob=1.0`, `inner=1.0`) | 5836.13 | 5392.80 | 6910.97 | 6910.97 | 7956.32 | 2988.7 | 3824.4 | 539.6 |

Determinism re-check: repeated runs on representative chunks returned stable hashes for all tested configs.

## Stage Timing Attribution (`build_chunk`)

### Normal (avg total 1116.05ms)
- `seed_collect`: 3.52ms
- `l0_connect`: 13.42ms
- `coverage_repair`: 0.00ms
- `levels_face_detect`: 3.24ms
- `levels_split`: 1.69ms
- `levels_place`: 423.65ms
- `levels_connect`: 592.38ms
- `component_bridge`: 40.05ms
- `final_face_detect`: 7.72ms
- `zoning_assign`: 20.43ms
- `extract`: 9.95ms

### High (avg total 5193.36ms)
- `seed_collect`: 11.60ms
- `l0_connect`: 48.53ms
- `coverage_repair`: 7.08ms
- `levels_face_detect`: 12.66ms
- `levels_split`: 7.32ms
- `levels_place`: 2620.08ms
- `levels_connect`: 2195.29ms
- `component_bridge`: 146.34ms
- `final_face_detect`: 27.11ms
- `zoning_assign`: 84.94ms
- `extract`: 32.41ms

Primary generation bottleneck remains per-level placement + connection.

## Worker/Queue Latency Audit

### Lifecycle
| Scenario | Compute Avg ms | Submit->Poll Avg ms | Queue/Transfer Overhead Avg ms | Submit->Poll p95 ms |
|---|---:|---:|---:|---:|
| normal | 1263.19 | 1544.42 | 281.23 | 3156.42 |
| high | 6049.39 | 9740.85 | 3691.46 | 13423.68 |

### Stale-work behavior (`world_version` churn simulation)
| Scenario | Baseline Submit->Poll Avg ms | Baseline p95 ms | First visible chunk after clear/re-submit |
|---|---:|---:|---:|
| normal | 1539.51 | 2736.79 | 2634.64ms |
| high | 9216.72 | 11996.70 | 18237.37ms |

High-density stale work is a major perceived-latency issue.

## Zoning Overhead Audit
| Config | Faces Total | Assigned | Assign ms | Adjacency Build ms | `_pick_zone` ms | `_pick_zone` Calls | Eligible Render Faces | Fallback Count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 172.00 | 169.22 | 19.76 | 6.95 | 2.80 | 169.22 | 165.44 | 0.56 |
| high | 549.33 | 541.11 | 85.21 | 47.27 | 8.47 | 541.11 | 512.00 | 1.89 |

Zoning cost is measurable but not the top chunk-generation bottleneck. Most zoning time is in adjacency construction, not in `_pick_zone`.

## Render Cost Audit (zones enabled)
Offscreen benchmark, high-density, 9 visible chunks.

| Render Path | Avg ms/frame | p50 ms/frame | Max ms/frame |
|---|---:|---:|---:|
| edges only (`draw_chunks`) | 31.88 | 30.54 | - |
| zones only (`draw_zones`) | 82.73 | 82.02 | - |
| zones + edges | 114.29 | 111.34 | 149.34 |

Zone overlay is the dominant frame-time cost.

## Ranked Recommendations

1. **Reduce per-level connect candidate cost in dense chunks**
   - Impact: high on p95/p99 chunk time.
   - Risk: medium (can affect connectivity quality).
2. **Add adaptive face-placement budgeting**
   - Impact: high in dense city interiors.
   - Risk: medium (possible under-detail if thresholds too strict).
3. **Improve stale-job handling in worker pipeline**
   - Impact: high on perceived latency after slider changes.
   - Risk: medium-high (cancellation correctness).
4. **Make submit/consume budgets adaptive to queue depth**
   - Impact: medium on visible fill delay and stutter.
   - Risk: low-medium.
5. **Cache zone polygon transforms for stable camera states**
   - Impact: high for rendering with zones enabled.
   - Risk: medium (cache invalidation logic).
6. **Add zoom-aware render LOD**
   - Impact: medium-high for wide views.
   - Risk: low-medium (visual popping).
7. **Micro-optimize zoning adjacency build**
   - Impact: low-medium absolute (small stage share).
   - Risk: low.

## Implementation Roadmap

### Quick wins
- Adaptive runtime budgets (`submit_budget` / `consume_budget`)
- Render LOD for zoomed-out scenes
- Zoning adjacency loop micro-optimizations

### Medium refactors
- Connect candidate pruning + early exits
- Adaptive placement budgeting by local grain/area
- Zone transform caching

### Deep change
- Cooperative stale-job cancellation/version-aware early bailouts in worker compute path

## Next-pass Acceptance Targets

### Generation (high density)
- chunk p95: from ~7.9s to `<5.5s`
- chunk p99: from ~7.9s to `<6.0s`
- submit->poll p95: from ~13.4s to `<9.0s`
- stale first-visible: from ~18.2s to `<10.0s`

### Rendering (equivalent dense camera)
- zones+edges avg frame time: from ~114ms to `<55ms`
- zones-only avg frame time: from ~83ms to `<40ms`

### Correctness guardrails
- deterministic outputs remain stable for same seed/config/chunk
- no increase in disconnected mini-city components
- fallback zoning remains non-dominant
