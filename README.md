# Topological Particle Filter

Standalone pure-Python particle filter for topological maps represented as connected graphs.

This subproject is intentionally stripped of ROS and keeps only the pieces needed to run the filter as a normal Python package.

## What was kept

- topological graph loading from Python dicts or JSON
- graph-constrained particles
- prediction, observation update, resampling, and node-distribution estimation
- a lightweight compatibility layer with `Outdoor_SLPF`

## SLPF compatibility choice

The best low-risk compatibility point is the helper/API level, not the vineyard-specific measurement model.

This package therefore matches `Outdoor_SLPF` in these ways:

- particles are `numpy.ndarray`
- the first three particle columns are pose-like: `[x, y, theta, ...]`
- helper names are familiar: `initialize_particles`, `initialize_particles_around_pose`, `motion_update`, `adaptive_resample`, `estimate_pose_from_particles`
- the filter also exposes `predict_from_odometry(delta_distance, delta_theta, ...)`, which fits the SLPF odometry loop style

The particle layout is:

```text
[x, y, theta, node_idx, vel_x, vel_y, life]
```

`x` and `y` always coincide with the current graph node coordinates, while `node_idx` enforces the topological constraint.

## Quick start

```python
from topological_particle_filter import TopologicalMap, TopologicalParticleFilter

graph = TopologicalMap.from_dict(
    {
        "nodes": [
            {"name": "A", "x": 0.0, "y": 0.0, "neighbors": ["B"]},
            {"name": "B", "x": 1.0, "y": 0.0, "neighbors": ["A", "C"]},
            {"name": "C", "x": 2.0, "y": 0.0, "neighbors": ["B"]},
        ]
    }
)

pf = TopologicalParticleFilter(graph, num_particles=300)

result = pf.update_pose_observation(
    obs_x=1.0,
    obs_y=0.0,
    cov_x=0.2,
    cov_y=0.2,
    identifying=True,
    delta_secs=0.0,
)

print(result.estimated_node_name)
print(result.node_distribution)
```

## SLPF-style helpers

```python
from topological_particle_filter.slpf_compat import (
    initialize_particles,
    initialize_particles_around_pose,
    motion_update,
)

particles = initialize_particles(100, graph)
particles = motion_update(particles, graph, delta_distance=0.8, delta_theta=0.1)
```

## Running tests

```bash
python -m unittest discover -s tests -v
```
