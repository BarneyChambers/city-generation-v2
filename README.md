# City Street Network Generator

An infinite, chunk-based procedural city street generator.

Based on the algorithm described at
[zero.re/worldsmith/roadnet](https://zero.re/worldsmith/roadnet/#nodes),
adapted for on-demand chunk generation.

## How it works

The world is divided into chunks (1200x1200 world units). As you pan and
zoom, chunks are generated on demand by a background thread pool. Each
chunk is deterministically generated from the global seed and its
coordinates — regenerating the same chunk always produces identical results.

**Cross-chunk continuity** is achieved via shared boundary anchors: each
chunk edge has deterministic anchor points seeded by the shared edge
coordinate, so adjacent chunks always produce matching boundary nodes.

Within each chunk, three levels of streets are generated:

1. **Level 0** — major roads (sparse, thick lines)
2. **Level 1** — medium roads (after edge splitting)
3. **Level 2** — local streets (dense, thin lines)

Each level places nodes, connects edges (respecting planarity, minimum angles,
max degree 4), then splits edges to create anchor points for the next level.

## Quick start

```bash
pip install -r requirements.txt
python app.py
python app.py --seed 123    # different world
```

## Controls

- **Drag** to pan
- **Scroll wheel** to zoom (toward cursor)
- **Escape** to quit

## Project structure

```
app.py                      Main Pygame application loop
config.py                   All parameters and constants
chunk/
  seeding.py                Deterministic hash (stable_mix)
  chunk_types.py            ChunkData type, coordinate helpers
  boundary.py               Cross-chunk boundary anchors
  chunk_gen.py              Per-chunk street generation
  workers.py                Thread pool for background generation
  runtime.py                Viewport chunk management
graph/
  node.py, edge.py          Node/Edge data structures
  planar_graph.py           PlanarGraph with KDTree spatial index
generation/
  edge_creation.py          Edge connection with constraints
geometry/
  utils.py                  Segment intersection, angles, etc.
visualization/
  viewer.py                 Chunk rendering functions
```

## Algorithm reference

Based on: [An Algorithm for city map generation](https://zero.re/worldsmith/roadnet/)
by the Worldsmith Project.
