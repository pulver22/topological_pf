from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .map import TopologicalMap

PARTICLE_X = 0
PARTICLE_Y = 1
PARTICLE_THETA = 2
PARTICLE_NODE = 3
PARTICLE_VX = 4
PARTICLE_VY = 5
PARTICLE_LIFE = 6
PARTICLE_DIM = 7


@dataclass
class FilterStepResult:
    estimated_node_index: int
    estimated_node_name: str
    estimated_pose: np.ndarray
    node_distribution: np.ndarray
    particles: np.ndarray
    weights: np.ndarray
    diagnostics: dict


def wrap_to_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def angle_diff(target: np.ndarray | float, source: np.ndarray | float) -> np.ndarray | float:
    return wrap_to_pi(target - source)


def normalize_weights(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    total = float(np.sum(arr))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(arr.shape, 1.0 / max(1, arr.size), dtype=np.float64)
    return arr / total


def _normal_pdf_for_nodes(
    topological_map: TopologicalMap,
    obs_x: float,
    obs_y: float,
    cov_x: float,
    cov_y: float,
) -> np.ndarray:
    cov_x = max(float(cov_x), 0.2)
    cov_y = max(float(cov_y), 0.2)

    mean = np.array([obs_x, obs_y], dtype=np.float64)
    covariance = np.array([[cov_x, 0.0], [0.0, cov_y]], dtype=np.float64)
    covariance_inv = np.linalg.inv(covariance)
    diffs = topological_map.node_coords - mean
    exponent = -0.5 * np.einsum("ni,ij,nj->n", diffs, covariance_inv, diffs)
    scale = np.sqrt((2.0 * np.pi) ** 2 * np.linalg.det(covariance))
    return normalize_weights(np.exp(exponent) / scale)


def _node_indices(particles: np.ndarray) -> np.ndarray:
    return particles[:, PARTICLE_NODE].astype(np.int64, copy=False)


def node_distribution(
    topological_map: TopologicalMap,
    particles: np.ndarray,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    node_indices = _node_indices(particles)
    if weights is None:
        masses = np.bincount(node_indices, minlength=topological_map.num_nodes).astype(np.float64)
    else:
        masses = np.bincount(
            node_indices,
            weights=np.asarray(weights, dtype=np.float64),
            minlength=topological_map.num_nodes,
        ).astype(np.float64)
    return normalize_weights(masses)


def compute_entropy(distribution: Sequence[float]) -> float:
    probs = np.asarray(distribution, dtype=np.float64) + 1e-5
    return float(-np.sum(probs * np.log2(probs)))


def compute_jensen_shannon_distance(p: Sequence[float], q: Sequence[float]) -> float:
    p_arr = normalize_weights(p) + 1e-5
    q_arr = normalize_weights(q) + 1e-5
    midpoint = (p_arr + q_arr) / 2.0
    divergence = np.sum(p_arr * np.log2(p_arr / midpoint))
    divergence += np.sum(q_arr * np.log2(q_arr / midpoint))
    divergence *= 0.5
    return float(np.sqrt(max(0.0, divergence)))


def estimate_pose_from_particles(
    particles: np.ndarray,
    weights: Sequence[float],
    fallback_map_if_multimodal: bool = True,
) -> np.ndarray:
    normalized = normalize_weights(weights)
    xs = particles[:, PARTICLE_X]
    ys = particles[:, PARTICLE_Y]
    headings = particles[:, PARTICLE_THETA]

    x_mean = float(np.sum(normalized * xs))
    y_mean = float(np.sum(normalized * ys))

    sin_sum = float(np.sum(normalized * np.sin(headings)))
    cos_sum = float(np.sum(normalized * np.cos(headings)))
    theta_mean = float(np.arctan2(sin_sum, cos_sum))

    concentration = float(np.hypot(sin_sum, cos_sum))
    circular_variance = 1.0 - concentration
    if fallback_map_if_multimodal and circular_variance > 0.4:
        index = int(np.argmax(normalized))
        return particles[index, [PARTICLE_X, PARTICLE_Y, PARTICLE_THETA]].astype(np.float64)

    return np.array([x_mean, y_mean, theta_mean], dtype=np.float64)


def initialize_particles_uniform(
    topological_map: TopologicalMap,
    count: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    node_indices = rng.integers(0, topological_map.num_nodes, size=count, dtype=np.int64)
    return _build_particles_from_nodes(topological_map, node_indices, rng)


def initialize_particles_from_pose(
    topological_map: TopologicalMap,
    obs_x: float,
    obs_y: float,
    cov_x: float,
    cov_y: float,
    count: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    node_probabilities = _normal_pdf_for_nodes(topological_map, obs_x, obs_y, cov_x, cov_y)
    node_indices = rng.choice(topological_map.num_nodes, size=count, p=node_probabilities)
    return _build_particles_from_nodes(topological_map, node_indices.astype(np.int64), rng)


def initialize_particles_from_likelihood(
    topological_map: TopologicalMap,
    node_indices: Iterable[int],
    likelihood: Sequence[float],
    count: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    nodes_arr = np.asarray(list(node_indices), dtype=np.int64)
    if nodes_arr.size == 0:
        raise ValueError("Likelihood initialization requires at least one node.")
    if nodes_arr.size != len(likelihood):
        raise ValueError("Likelihood values must match the number of provided nodes.")
    probabilities = normalize_weights(likelihood)
    chosen = rng.choice(nodes_arr, size=count, p=probabilities)
    return _build_particles_from_nodes(topological_map, chosen.astype(np.int64), rng)


def _build_particles_from_nodes(
    topological_map: TopologicalMap,
    node_indices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    particles = np.zeros((int(node_indices.size), PARTICLE_DIM), dtype=np.float64)
    particles[:, PARTICLE_NODE] = node_indices.astype(np.float64)
    particles[:, [PARTICLE_X, PARTICLE_Y]] = topological_map.node_coords[node_indices]
    particles[:, PARTICLE_THETA] = rng.uniform(-np.pi, np.pi, size=node_indices.size)
    particles[:, PARTICLE_VX:PARTICLE_VY + 1] = rng.normal(0.0, 0.05, size=(node_indices.size, 2))
    particles[:, PARTICLE_LIFE] = rng.exponential(scale=1.0, size=node_indices.size)
    return particles


def ctmc_motion_update(
    particles: np.ndarray,
    topological_map: TopologicalMap,
    delta_secs: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    delta_secs = max(0.01, float(delta_secs))
    updated = particles.copy()

    for particle in updated:
        node_index = int(particle[PARTICLE_NODE])
        neighbors = topological_map.connected_nodes[node_index]
        old_xy = particle[[PARTICLE_X, PARTICLE_Y]].copy()
        old_velocity = particle[PARTICLE_VX:PARTICLE_VY + 1].copy()
        new_life = float(particle[PARTICLE_LIFE] + delta_secs)

        if neighbors.size == 0:
            step_velocity = np.zeros(2, dtype=np.float64)
            new_velocity = old_velocity + (step_velocity - old_velocity) / 40.0
            _set_particle_pose(particle, topological_map, node_index, new_velocity, new_life)
            continue

        connected_diffs = topological_map.node_diffs2d[node_index, neighbors]
        same_direction = np.any(old_velocity * connected_diffs >= 0.0, axis=1)
        positive_neighbors = neighbors[same_direction]
        if positive_neighbors.size == 0:
            positive_neighbors = neighbors

        positive_diffs = topological_map.node_diffs2d[node_index, positive_neighbors]
        diffs_norm = np.maximum(np.sum(positive_diffs * positive_diffs, axis=1), 1e-6)
        projected = ((positive_diffs @ old_velocity) / diffs_norm)[:, None] * positive_diffs
        speed_projection = np.sqrt(np.sum(projected * projected, axis=1))

        distances = np.maximum(topological_map.node_distances[node_index, positive_neighbors], 1e-6)
        lambda_values = np.log(0.5) * speed_projection / distances
        jump_weights = np.abs(lambda_values)
        jump_weight_sum = float(np.sum(jump_weights))

        if jump_weight_sum <= 1e-8:
            new_node_index = node_index
            jump_probability = 1.0
        else:
            bernoulli = float(
                np.sum(speed_projection * (1.0 - np.exp(new_life * lambda_values)))
                / max(0.01, np.sum(speed_projection))
            )
            bernoulli = float(np.clip(bernoulli, 0.0, 1.0))
            if float(rng.random()) < bernoulli:
                node_probabilities = jump_weights / jump_weight_sum
                chosen_index = int(rng.choice(len(positive_neighbors), p=node_probabilities))
                new_node_index = int(positive_neighbors[chosen_index])
                jump_probability = float(node_probabilities[chosen_index])
            else:
                new_node_index = node_index
                jump_probability = 1.0 - bernoulli

        step_velocity = (
            jump_probability
            * (topological_map.node_coords[new_node_index] - old_xy)
            / max(0.1, delta_secs)
        )
        new_velocity = old_velocity + (step_velocity - old_velocity) / 40.0
        life = 0.0 if new_node_index != node_index else new_life
        _set_particle_pose(particle, topological_map, new_node_index, new_velocity, life)

    return updated


def odometry_motion_update(
    particles: np.ndarray,
    topological_map: TopologicalMap,
    delta_distance: float,
    delta_theta: float,
    noise_std: tuple[float, float, float] = (0.1, 0.1, np.deg2rad(10.0)),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    updated = particles.copy()
    if updated.size == 0:
        return updated

    delta_distance = float(delta_distance)
    delta_theta = float(delta_theta)
    noise_xy = rng.normal(0.0, [noise_std[0], noise_std[1]], size=(len(updated), 2))
    noise_heading = rng.normal(0.0, noise_std[2], size=len(updated))

    for index, particle in enumerate(updated):
        node_index = int(particle[PARTICLE_NODE])
        current_xy = topological_map.node_coords[node_index]
        new_theta = float(wrap_to_pi(particle[PARTICLE_THETA] + delta_theta + noise_heading[index]))
        particle[PARTICLE_THETA] = new_theta

        neighbors = topological_map.connected_nodes[node_index]
        if neighbors.size == 0:
            particle[PARTICLE_VX:PARTICLE_VY + 1] = noise_xy[index]
            particle[PARTICLE_LIFE] = float(max(0.0, particle[PARTICLE_LIFE] + abs(delta_distance)))
            continue

        edge_vectors = topological_map.node_coords[neighbors] - current_xy
        edge_headings = np.arctan2(edge_vectors[:, 1], edge_vectors[:, 0])
        heading_error = np.abs(angle_diff(edge_headings, new_theta))
        best_neighbor_idx = int(np.argmin(heading_error))
        best_neighbor = int(neighbors[best_neighbor_idx])

        distance_to_neighbor = max(
            1e-6,
            float(topological_map.node_distances[node_index, best_neighbor]),
        )
        alignment = max(0.0, float(np.cos(heading_error[best_neighbor_idx])))
        transition_probability = np.clip((delta_distance / distance_to_neighbor) * alignment, 0.0, 1.0)

        if float(rng.random()) < transition_probability:
            new_node_index = best_neighbor
            new_xy = topological_map.node_coords[new_node_index]
            velocity = (new_xy - current_xy) + noise_xy[index]
            life = 0.0
        else:
            new_node_index = node_index
            velocity = noise_xy[index]
            life = float(max(0.0, particle[PARTICLE_LIFE] + abs(delta_distance)))

        particle[PARTICLE_NODE] = float(new_node_index)
        particle[PARTICLE_X:PARTICLE_Y + 1] = topological_map.node_coords[new_node_index]
        particle[PARTICLE_VX:PARTICLE_VY + 1] = velocity
        particle[PARTICLE_LIFE] = life
        _refresh_heading(particle)

    return updated


def adaptive_resample(
    particles: np.ndarray,
    weights: Sequence[float] | None,
    topological_map: TopologicalMap,
    only_connected: bool = False,
    node_jitter_probability: float = 0.001,
    velocity_jitter_std: float = 0.0005,
    life_jitter: float = 0.1,
    unconnected_jump_distance: float = 3.0,
    count: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    if particles.size == 0:
        return particles.copy()

    target_count = int(count if count is not None else len(particles))
    if weights is None:
        sampled = particles.copy()
        if len(sampled) != target_count:
            indices = rng.integers(0, len(sampled), size=target_count, dtype=np.int64)
            sampled = sampled[indices]
    else:
        probabilities = normalize_weights(weights)
        indices = rng.choice(len(particles), size=target_count, p=probabilities)
        sampled = particles[indices].copy()

    for particle in sampled:
        node_index = int(particle[PARTICLE_NODE])
        if float(rng.random()) < node_jitter_probability:
            if only_connected:
                candidate_nodes = topological_map.connected_nodes[node_index]
            else:
                candidate_nodes = np.where(
                    topological_map.node_distances[node_index] <= float(unconnected_jump_distance)
                )[0]

            if candidate_nodes.size > 0:
                new_node_index = int(rng.choice(candidate_nodes))
                velocity = particle[PARTICLE_VX:PARTICLE_VY + 1].copy()
                if new_node_index != node_index:
                    velocity = topological_map.node_coords[new_node_index] - topological_map.node_coords[node_index]
                particle[PARTICLE_NODE] = float(new_node_index)
                particle[PARTICLE_X:PARTICLE_Y + 1] = topological_map.node_coords[new_node_index]
                particle[PARTICLE_VX:PARTICLE_VY + 1] = velocity

        particle[PARTICLE_VX:PARTICLE_VY + 1] += rng.normal(0.0, velocity_jitter_std, size=2)
        particle[PARTICLE_LIFE] = max(
            0.0,
            float(particle[PARTICLE_LIFE] + rng.uniform(-life_jitter, life_jitter)),
        )
        _refresh_heading(particle)

    return sampled


def pose_measurement_likelihood(
    topological_map: TopologicalMap,
    particles: np.ndarray,
    obs_x: float,
    obs_y: float,
    cov_x: float,
    cov_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    observation_distribution = _normal_pdf_for_nodes(topological_map, obs_x, obs_y, cov_x, cov_y)
    weights = observation_distribution[_node_indices(particles)]
    return weights.astype(np.float64), observation_distribution


def node_measurement_likelihood(
    topological_map: TopologicalMap,
    particles: np.ndarray,
    node_indices_input: Iterable[int],
    likelihood: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    observation_distribution = np.zeros(topological_map.num_nodes, dtype=np.float64)
    node_indices_array = np.asarray(list(node_indices_input), dtype=np.int64)
    if node_indices_array.size == 0:
        raise ValueError("Likelihood update requires at least one node.")
    if node_indices_array.size != len(likelihood):
        raise ValueError("Likelihood values must match the number of provided nodes.")

    observation_distribution[node_indices_array] = normalize_weights(likelihood)
    weights = observation_distribution[_node_indices(particles)]
    return weights.astype(np.float64), observation_distribution


class TopologicalParticleFilter:
    def __init__(
        self,
        topological_map: TopologicalMap,
        num_particles: int = 300,
        reinit_jsd_threshold: float = 0.975,
        unconnected_jump_threshold: float = 0.6,
        unconnected_jump_distance: float = 3.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.topological_map = topological_map
        self.num_particles = int(num_particles)
        self.reinit_jsd_threshold = float(reinit_jsd_threshold)
        self.unconnected_jump_threshold = float(unconnected_jump_threshold)
        self.unconnected_jump_distance = float(unconnected_jump_distance)
        self.rng = rng or np.random.default_rng()

        self.particles: np.ndarray | None = None
        self.weights = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)
        self.only_connected = False
        self.last_timestamp_secs: float | None = None

    def predict(
        self,
        timestamp_secs: float | None = None,
        delta_secs: float | None = None,
    ) -> FilterStepResult | None:
        if self.particles is None:
            return None

        resolved_delta = self._resolve_delta(timestamp_secs=timestamp_secs, delta_secs=delta_secs)
        predicted = ctmc_motion_update(
            self.particles,
            self.topological_map,
            delta_secs=resolved_delta,
            rng=self.rng,
        )
        return self._finalize_prediction(
            predicted,
            diagnostics={"step_type": "predict_ctmc", "delta_secs": resolved_delta},
        )

    def predict_from_odometry(
        self,
        delta_distance: float,
        delta_theta: float,
        noise_std: tuple[float, float, float] = (0.1, 0.1, np.deg2rad(10.0)),
    ) -> FilterStepResult | None:
        if self.particles is None:
            return None

        predicted = odometry_motion_update(
            self.particles,
            self.topological_map,
            delta_distance=delta_distance,
            delta_theta=delta_theta,
            noise_std=noise_std,
            rng=self.rng,
        )
        return self._finalize_prediction(
            predicted,
            diagnostics={
                "step_type": "predict_odometry",
                "delta_distance": float(delta_distance),
                "delta_theta": float(delta_theta),
            },
        )

    def update_pose_observation(
        self,
        obs_x: float,
        obs_y: float,
        cov_x: float,
        cov_y: float,
        identifying: bool = False,
        timestamp_secs: float | None = None,
        delta_secs: float | None = None,
    ) -> FilterStepResult:
        if self.particles is None:
            self.particles = self._initialize_from_pose_or_uniform(
                obs_x=obs_x,
                obs_y=obs_y,
                cov_x=cov_x,
                cov_y=cov_y,
                identifying=identifying,
            )
            self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
            if timestamp_secs is not None:
                self.last_timestamp_secs = float(timestamp_secs)
            self._update_connectivity_mode()
            return self._build_result(
                int(np.argmax(node_distribution(self.topological_map, self.particles))),
                diagnostics={
                    "step_type": "pose_update",
                    "initialized": True,
                    "identifying": bool(identifying),
                    "js_distance": 0.0,
                    "reinitialized": False,
                },
            )

        resolved_delta = self._resolve_delta(timestamp_secs=timestamp_secs, delta_secs=delta_secs)
        predicted = ctmc_motion_update(
            self.particles,
            self.topological_map,
            delta_secs=resolved_delta,
            rng=self.rng,
        )
        prior_distribution = node_distribution(self.topological_map, predicted)
        weights, observation_distribution = pose_measurement_likelihood(
            self.topological_map,
            predicted,
            obs_x,
            obs_y,
            cov_x,
            cov_y,
        )
        js_distance = compute_jensen_shannon_distance(prior_distribution, observation_distribution)
        reinitialized = bool(identifying and js_distance > self.reinit_jsd_threshold)

        if reinitialized:
            predicted = initialize_particles_from_pose(
                self.topological_map,
                obs_x,
                obs_y,
                cov_x,
                cov_y,
                self.num_particles,
                rng=self.rng,
            )
            weights = np.full(len(predicted), 1.0 / len(predicted), dtype=np.float64)
            self.only_connected = False

        estimated_node_index = int(
            np.argmax(node_distribution(self.topological_map, predicted, weights=weights))
        )
        self.particles = adaptive_resample(
            predicted,
            weights=weights,
            topological_map=self.topological_map,
            only_connected=self.only_connected,
            unconnected_jump_distance=self.unconnected_jump_distance,
            rng=self.rng,
        )
        self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        self._update_connectivity_mode()
        return self._build_result(
            estimated_node_index,
            diagnostics={
                "step_type": "pose_update",
                "initialized": False,
                "identifying": bool(identifying),
                "delta_secs": resolved_delta,
                "js_distance": js_distance,
                "reinitialized": reinitialized,
            },
        )

    def update_likelihood_observation(
        self,
        nodes: Sequence[str | int],
        likelihood: Sequence[float],
        identifying: bool = False,
        timestamp_secs: float | None = None,
        delta_secs: float | None = None,
    ) -> FilterStepResult:
        node_indices_input = [self.topological_map.node_index(node) for node in nodes]
        if self.particles is None:
            self.particles = self._initialize_from_likelihood_or_uniform(
                node_indices_input=node_indices_input,
                likelihood=likelihood,
                identifying=identifying,
            )
            self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
            if timestamp_secs is not None:
                self.last_timestamp_secs = float(timestamp_secs)
            self._update_connectivity_mode()
            return self._build_result(
                int(np.argmax(node_distribution(self.topological_map, self.particles))),
                diagnostics={
                    "step_type": "likelihood_update",
                    "initialized": True,
                    "identifying": bool(identifying),
                    "js_distance": 0.0,
                    "reinitialized": False,
                },
            )

        resolved_delta = self._resolve_delta(timestamp_secs=timestamp_secs, delta_secs=delta_secs)
        predicted = ctmc_motion_update(
            self.particles,
            self.topological_map,
            delta_secs=resolved_delta,
            rng=self.rng,
        )
        prior_distribution = node_distribution(self.topological_map, predicted)
        weights, observation_distribution = node_measurement_likelihood(
            self.topological_map,
            predicted,
            node_indices_input,
            likelihood,
        )
        js_distance = compute_jensen_shannon_distance(prior_distribution, observation_distribution)
        reinitialized = bool(identifying and js_distance > self.reinit_jsd_threshold)

        if reinitialized:
            predicted = initialize_particles_from_likelihood(
                self.topological_map,
                node_indices_input,
                likelihood,
                self.num_particles,
                rng=self.rng,
            )
            weights = np.full(len(predicted), 1.0 / len(predicted), dtype=np.float64)
            self.only_connected = False

        estimated_node_index = int(
            np.argmax(node_distribution(self.topological_map, predicted, weights=weights))
        )
        self.particles = adaptive_resample(
            predicted,
            weights=weights,
            topological_map=self.topological_map,
            only_connected=self.only_connected,
            unconnected_jump_distance=self.unconnected_jump_distance,
            rng=self.rng,
        )
        self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        self._update_connectivity_mode()
        return self._build_result(
            estimated_node_index,
            diagnostics={
                "step_type": "likelihood_update",
                "initialized": False,
                "identifying": bool(identifying),
                "delta_secs": resolved_delta,
                "js_distance": js_distance,
                "reinitialized": reinitialized,
            },
        )

    def update_from_prior_and_likelihood(
        self,
        prior_nodes: Sequence[str | int],
        prior_values: Sequence[float],
        likelihood_nodes: Sequence[str | int],
        likelihood_values: Sequence[float],
    ) -> FilterStepResult:
        prior_indices = [self.topological_map.node_index(node) for node in prior_nodes]
        self.particles = initialize_particles_from_likelihood(
            self.topological_map,
            prior_indices,
            prior_values,
            self.num_particles,
            rng=self.rng,
        )
        self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        return self.update_likelihood_observation(
            likelihood_nodes,
            likelihood_values,
            identifying=False,
            delta_secs=0.0,
        )

    def apply_particle_weights(
        self,
        weights: Sequence[float],
        diagnostics: dict | None = None,
        resample: bool = True,
    ) -> FilterStepResult:
        """Apply externally computed particle weights and keep graph constraints.

        This is the integration point for measurement models that live outside
        this package, such as Outdoor_SLPF's semantic-wall/GNSS likelihood.
        """
        if self.particles is None:
            raise RuntimeError("Filter must be initialized before applying weights.")

        normalized_weights = normalize_weights(weights)
        if normalized_weights.shape[0] != self.particles.shape[0]:
            raise ValueError(
                "External weights must have one value per particle "
                f"({normalized_weights.shape[0]} != {self.particles.shape[0]})."
            )

        weighted_distribution = node_distribution(
            self.topological_map,
            self.particles,
            weights=normalized_weights,
        )
        estimated_node_index = int(np.argmax(weighted_distribution))
        estimated_pose = estimate_pose_from_particles(self.particles, normalized_weights)

        if resample:
            self.particles = adaptive_resample(
                self.particles,
                weights=normalized_weights,
                topological_map=self.topological_map,
                only_connected=self.only_connected,
                unconnected_jump_distance=self.unconnected_jump_distance,
                rng=self.rng,
            )
            self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        else:
            self.weights = normalized_weights

        self._update_connectivity_mode()

        result_distribution = node_distribution(self.topological_map, self.particles)
        result_weights = (
            np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
            if resample
            else normalized_weights.copy()
        )
        result_diagnostics = dict(diagnostics or {})
        result_diagnostics["step_type"] = result_diagnostics.get("step_type", "external_weight_update")
        result_diagnostics["only_connected"] = bool(self.only_connected)
        result_diagnostics["entropy"] = compute_entropy(result_distribution)
        result_diagnostics["weighted_entropy"] = compute_entropy(weighted_distribution)

        return FilterStepResult(
            estimated_node_index=estimated_node_index,
            estimated_node_name=self.topological_map.node_name(estimated_node_index),
            estimated_pose=estimated_pose,
            node_distribution=result_distribution,
            particles=self.particles.copy(),
            weights=result_weights,
            diagnostics=result_diagnostics,
        )

    def current_distribution(self) -> np.ndarray | None:
        if self.particles is None:
            return None
        return node_distribution(self.topological_map, self.particles)

    def _initialize_from_pose_or_uniform(
        self,
        obs_x: float,
        obs_y: float,
        cov_x: float,
        cov_y: float,
        identifying: bool,
    ) -> np.ndarray:
        if identifying:
            return initialize_particles_from_pose(
                self.topological_map,
                obs_x,
                obs_y,
                cov_x,
                cov_y,
                self.num_particles,
                rng=self.rng,
            )
        return initialize_particles_uniform(self.topological_map, self.num_particles, rng=self.rng)

    def _initialize_from_likelihood_or_uniform(
        self,
        node_indices_input: Sequence[int],
        likelihood: Sequence[float],
        identifying: bool,
    ) -> np.ndarray:
        if identifying:
            return initialize_particles_from_likelihood(
                self.topological_map,
                node_indices_input,
                likelihood,
                self.num_particles,
                rng=self.rng,
            )
        return initialize_particles_uniform(self.topological_map, self.num_particles, rng=self.rng)

    def _resolve_delta(
        self,
        timestamp_secs: float | None,
        delta_secs: float | None,
    ) -> float:
        if delta_secs is not None:
            resolved = max(0.0, float(delta_secs))
        elif timestamp_secs is not None and self.last_timestamp_secs is not None:
            resolved = max(0.0, float(timestamp_secs) - float(self.last_timestamp_secs))
        else:
            resolved = 1.0

        if timestamp_secs is not None:
            self.last_timestamp_secs = float(timestamp_secs)
        elif self.last_timestamp_secs is None:
            self.last_timestamp_secs = 0.0

        return resolved

    def _finalize_prediction(self, predicted: np.ndarray, diagnostics: dict) -> FilterStepResult:
        estimated_node_index = int(np.argmax(node_distribution(self.topological_map, predicted)))
        self.particles = adaptive_resample(
            predicted,
            weights=None,
            topological_map=self.topological_map,
            only_connected=self.only_connected,
            unconnected_jump_distance=self.unconnected_jump_distance,
            rng=self.rng,
        )
        self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        self._update_connectivity_mode()
        return self._build_result(estimated_node_index, diagnostics=diagnostics)

    def _update_connectivity_mode(self) -> None:
        if self.particles is None or self.only_connected:
            return

        entropy = compute_entropy(node_distribution(self.topological_map, self.particles))
        if entropy < self.unconnected_jump_threshold:
            self.only_connected = True

    def _build_result(self, estimated_node_index: int, diagnostics: dict) -> FilterStepResult:
        if self.particles is None:
            raise RuntimeError("Filter has no particles.")

        distribution = node_distribution(self.topological_map, self.particles)
        weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        estimated_pose = estimate_pose_from_particles(self.particles, weights)

        diagnostics = dict(diagnostics)
        diagnostics["only_connected"] = bool(self.only_connected)
        diagnostics["entropy"] = compute_entropy(distribution)

        return FilterStepResult(
            estimated_node_index=int(estimated_node_index),
            estimated_node_name=self.topological_map.node_name(estimated_node_index),
            estimated_pose=estimated_pose,
            node_distribution=distribution,
            particles=self.particles.copy(),
            weights=weights,
            diagnostics=diagnostics,
        )


def _set_particle_pose(
    particle: np.ndarray,
    topological_map: TopologicalMap,
    node_index: int,
    velocity: np.ndarray,
    life: float,
) -> None:
    particle[PARTICLE_NODE] = float(node_index)
    particle[PARTICLE_X:PARTICLE_Y + 1] = topological_map.node_coords[node_index]
    particle[PARTICLE_VX:PARTICLE_VY + 1] = velocity
    particle[PARTICLE_LIFE] = float(life)
    _refresh_heading(particle)


def _refresh_heading(particle: np.ndarray) -> None:
    velocity = particle[PARTICLE_VX:PARTICLE_VY + 1]
    speed = float(np.linalg.norm(velocity))
    if speed > 1e-8:
        particle[PARTICLE_THETA] = float(wrap_to_pi(np.arctan2(velocity[1], velocity[0])))
