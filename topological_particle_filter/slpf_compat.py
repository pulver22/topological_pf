from __future__ import annotations

import numpy as np

from .filter import (
    adaptive_resample,
    estimate_pose_from_particles,
    initialize_particles_from_pose,
    initialize_particles_uniform,
    odometry_motion_update,
    wrap_to_pi,
)
from .map import TopologicalMap


def initialize_particles(
    count: int,
    topological_map: TopologicalMap,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    return initialize_particles_uniform(topological_map, count=count, rng=rng)


def initialize_particles_around_pose(
    center_pose: tuple[float, float, float],
    topological_map: TopologicalMap,
    std_dev: tuple[float, float, float] = (2.0, 2.0, np.deg2rad(10.0)),
    count: int = 100,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    particles = initialize_particles_from_pose(
        topological_map,
        obs_x=center_pose[0],
        obs_y=center_pose[1],
        cov_x=std_dev[0] ** 2,
        cov_y=std_dev[1] ** 2,
        count=count,
        rng=rng,
    )
    particles[:, 2] = wrap_to_pi(center_pose[2] + rng.normal(0.0, std_dev[2], size=count))
    return particles


def motion_update(
    particles: np.ndarray,
    topological_map: TopologicalMap,
    delta_distance: float,
    delta_theta: float,
    noise_std: tuple[float, float, float] = (0.1, 0.1, np.deg2rad(10.0)),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    return odometry_motion_update(
        particles,
        topological_map=topological_map,
        delta_distance=delta_distance,
        delta_theta=delta_theta,
        noise_std=noise_std,
        rng=rng,
    )


__all__ = [
    "adaptive_resample",
    "estimate_pose_from_particles",
    "initialize_particles",
    "initialize_particles_around_pose",
    "motion_update",
]
