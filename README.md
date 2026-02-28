# City Street Network Generator

A Python implementation of the city map generation algorithm described at
[zero.re/worldsmith/roadnet](https://zero.re/worldsmith/roadnet/#nodes).

Generates organic, non-grid street networks using recursive planar graph
subdivision.

## How it works

1. **Generate nodes** around seed points or inside a boundary polygon
2. **Connect edges** respecting planarity constraints (no crossings, no small
   angles, no triangles, max degree 4)
3. **Remove isolated nodes**
4. **Split edges** into shorter segments, creating new intersection points
5. **Find faces** of the planar graph using a wall-following algorithm
6. **Fill each face** with denser nodes and repeat from step 2

Each recursion level produces finer streets.

## Quick start

```bash
pip install -r requirements.txt

# Default: 5 seed points, 3 recursion levels
python main.py

# Elliptical ring road starting shape
python main.py --ring

# Custom seed, save without opening a window
python main.py --seed 123 --no-show --output my_city.png
```

## Configuration

Edit `config.py` to tweak parameters per recursion level:

| Parameter | Description |
|-----------|-------------|
| `clearance` | Minimum distance between nodes |
| `extension_range` | (min, max) distance for new candidate nodes |
| `connection_radius` | Maximum edge length |
| `split_distance` | Segment length when subdividing edges |
| `num_candidates` | Candidates generated per node expansion (10-16) |
| `min_angle` | Minimum angle between edges at an intersection (55-65 recommended) |
| `max_degree` | Maximum number of edges per node (default 4) |

## Project structure

```
main.py                    Entry point
config.py                  All tunable parameters
graph/
  node.py                  Node class
  edge.py                  Edge class
  planar_graph.py          Central graph + spatial index
  face.py                  Face detection (wall-following)
generation/
  node_generation.py       Node placement (seeds & boundary fill)
  edge_creation.py         Edge connection with constraints
  edge_splitting.py        Edge subdivision
  recursive.py             Orchestrator (divide & conquer)
geometry/
  utils.py                 Segment intersection, angles, point-in-polygon
visualization/
  renderer.py              Matplotlib rendering
```

## Algorithm reference

Based on: [An Algorithm for city map generation](https://zero.re/worldsmith/roadnet/)
by the Worldsmith Project.
# city-generation-v2
