# Chunk + Graph Generation Performance Audit

Date: 2026-03-01  
Scope: End-to-end audit of runtime hot paths in chunk generation and graph generation.

## Executive Summary

The current generator has a **heavy long-tail latency problem**: many chunks are fast, but dense-city chunks are very slow.

- Measured on a 5x5 chunk sample around origin (seed 42):
  - Avg: **~1807 ms/chunk**
  - p50: **~20 ms/chunk**
  - p95: **~4747 ms/chunk**
  - max: **~8009 ms/chunk**
- Primary bottleneck: repeated **global edge intersection checks** during candidate edge selection.
- Secondary bottleneck: repeated **O(N) clearance checks** during face-node placement.
- Additional overhead comes from redundant seed/density recomputation and full-list sorting patterns in tight loops.

## How This Audit Was Performed

1. Static review of generation modules:
   - `chunk/chunk_gen.py`
   - `generation/edge_creation.py`
   - `generation/recursive.py`
   - `graph/planar_graph.py`
   - `graph/face.py`
2. Runtime profiling with `cProfile` over 25 chunks.
3. Latency and output-size sampling across same chunk set.

## Profile Highlights

Top cumulative runtime (25 chunk builds):

- `chunk/chunk_gen.py::build_chunk` -> **53.39s**
- `generation/edge_creation.py::connect_edges` -> **35.73s**
- `generation/edge_creation.py::_pick_best_node` -> **35.59s**
- `graph/planar_graph.py::edge_crosses_any` -> **33.80s**
- `geometry/utils.py::segments_intersect` -> **30.50s**
- `generation/recursive.py::place_face_nodes` -> **17.23s**
- `generation/recursive.py::_too_close` -> **14.88s**

Observed output scale in sampled chunks:

- Avg nodes/chunk: **345**
- Avg edges/chunk: **425**
- Max nodes/chunk: **1144**
- Max edges/chunk: **1405**

This explains why naive O(E) and O(N) checks become expensive in dense chunks.

## Findings (Prioritized)

### 1) Critical: O(E) crossing checks inside edge candidate loop

Where:

- `generation/edge_creation.py` (`_pick_best_node`)
- `graph/planar_graph.py` (`edge_crosses_any`)
- `geometry/utils.py` (`segments_intersect`)

What happens:

- For each candidate edge, `edge_crosses_any` scans **all graph edges**.
- This sits inside `_pick_best_node`, which is called repeatedly while growing streets.
- Effective complexity approaches O(candidate_checks * total_edges), causing worst-case spikes.

Recommendation:

- Add an **edge spatial index** (uniform grid or R-tree style buckets).
- Query only nearby edges whose bounding boxes overlap the candidate segment’s bbox.
- Keep exact `segments_intersect` check only on narrowed candidates.

Expected impact:

- Largest single win; should cut dense-chunk time dramatically (often multi-x reduction).

Effort:

- Medium/high (new data structure + updates on add/remove edge).

---

### 2) High: O(N) clearance checks in seed spreading / face filling

Where:

- `generation/recursive.py` (`_too_close`, `spread_seed_points`, `place_face_nodes`)

What happens:

- `_too_close` linearly scans all prior positions for every new candidate.
- In `place_face_nodes`, this is amplified by many spawn attempts per frontier node.

Recommendation:

- Replace global list scan with a **spatial hash grid** keyed by `floor(x/cell), floor(y/cell)`.
- Use `cell_size ~= clearance`, and check only local neighbor cells (3x3 or 5x5).
- Keep exact squared-distance check for correctness.

Expected impact:

- Large reduction in `place_face_nodes` CPU time and smoother scaling in dense faces.

Effort:

- Medium.

---

### 3) High: Full sort used when only best candidate is needed

Where:

- `generation/edge_creation.py` (`_pick_best_node`)

What happens:

- Scores are appended, then full `sort(reverse=True)` is performed.
- Only top 1 candidate is used.

Recommendation:

- Replace sort with running max:
  - Track `(best_score, best_node)` during loop.
  - Return best directly.

Expected impact:

- Small/medium but very cheap to implement; reduces per-call overhead.

Effort:

- Low.

---

### 4) High: Expensive graph-constraint checks repeatedly recompute local topology

Where:

- `graph/node.py` (`is_connected_to`, `neighbors`)
- `generation/edge_creation.py` (`_would_create_triangle`)

What happens:

- Triangle and connectedness checks rebuild neighbor structures repeatedly.
- Uses list walks and transient sets in inner loops.

Recommendation:

- Maintain per-node `neighbor_ids: set[int]` (updated in `add_edge` / `remove_edge`).
- Implement O(1) connectedness check.
- Triangle check via set intersection on ids.

Expected impact:

- Medium; reduces overhead in hottest selection loop.

Effort:

- Medium (data model updates and invariants).

---

### 5) Medium: Repeated chunk density/seed recomputation

Where:

- `chunk/chunk_gen.py` (`build_chunk`, `generate_chunk_seeds`, `_rural_highway_sides`)

What happens:

- `build_chunk` pulls 3x3 neighbor seeds every build.
- Rural-highway side search repeatedly calls `_chunk_is_city` for nearby chunks.
- Nearby chunks are regenerated many times across viewport movement and adjacent builds.

Recommendation:

- Add deterministic memoization:
  - `@lru_cache` for density per `(global_seed, cx, cy, noise_scale, threshold)`.
  - Cache generated seeds per `(global_seed, cx, cy, config_signature)`.
- Ensure cache invalidation when config sliders change (world version bump already exists; include config signature in key).

Expected impact:

- Medium, mostly for throughput under camera movement and adjacent chunk requests.

Effort:

- Low/medium.

---

### 6) Medium: Face detection is global per level

Where:

- `chunk/chunk_gen.py` (`detect_faces(graph)` each level)
- `graph/face.py`

What happens:

- Face detection traverses full graph at each refinement level.
- Dense chunks make this non-trivial even though profile shows it is below crossing-check cost currently.

Recommendation:

- Keep as-is short term, but consider incremental/region-limited face updates if still needed after fixing #1 and #2.
- At minimum, avoid unnecessary `face.polygon()` allocations when quick bounding rejection is possible.

Expected impact:

- Medium/low today; may become next bottleneck once major hotspots are fixed.

Effort:

- Medium/high (if incremental), low (micro-optimizations).

---

### 7) Medium: Worker payload + scheduling inefficiencies

Where:

- `chunk/workers.py`, `app.py`

What happens:

- Full `CityConfig` object is serialized into every process-pool job.
- Work submission is nearest-first but unaware of estimated chunk cost (city chunks can starve queue).

Recommendation:

- Send a compact immutable config snapshot (tuple/primitives) rather than full dataclass object.
- Optional: classify likely expensive chunks (high density) and interleave heavy/light tasks to reduce frame jitter.

Expected impact:

- Small/medium for responsiveness and reduced IPC overhead.

Effort:

- Medium.

## Recommended Implementation Plan

### Phase 1 (Fast wins, low risk)

1. Replace full sort in `_pick_best_node` with running max.
2. Add density/seed memoization with version-safe keys.
3. Add quick bbox precheck before segment intersection calls.

Target: reduce CPU overhead quickly with minimal refactor risk.

### Phase 2 (Major speedup)

1. Implement edge spatial index used by `edge_crosses_any`.
2. Implement spatial hash for `_too_close` in seed/face placement.
3. Add neighbor-id sets for cheap connectedness/triangle checks.

Target: remove dominant asymptotic costs.

### Phase 3 (Stability + long-tail control)

1. Re-profile and confirm new top hotspots.
2. Optimize face detection only if still significant.
3. Tune worker scheduling for smoother interactivity.

Target: push down p95/p99 latency and improve perceived smoothness.

## Suggested Success Metrics

- Chunk generation latency (idle camera):
  - p50, p95, p99 across 500+ chunks
- Throughput:
  - chunks/sec per worker and global
- Graph complexity:
  - nodes/chunk, edges/chunk distribution
- Interaction quality:
  - in-flight backlog size
  - visible-missing chunk count over time

## Risks / Notes

- Spatial indexing adds maintenance complexity; ensure edge add/remove paths keep indices consistent.
- Memoization keys must include all config values that affect generation to avoid stale outputs.
- Determinism must be verified after each optimization (same seed+config => identical chunk output).

## Conclusion

The largest opportunity is to eliminate global edge scans during intersection checks and global list scans during clearance checks. These two changes should materially reduce dense-chunk stalls and flatten the long-tail latency curve. The remaining recommendations improve throughput, reduce overhead variance, and prepare the system for larger worlds or denser configs.
