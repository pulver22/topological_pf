import unittest

import numpy as np

from topological_particle_filter import (
    PARTICLE_NODE,
    TopologicalMap,
    TopologicalParticleFilter,
    initialize_particles_around_pose,
    motion_update,
)


class TopologicalParticleFilterTests(unittest.TestCase):
    def setUp(self):
        self.graph = TopologicalMap.from_dict(
            {
                "nodes": [
                    {"name": "A", "x": 0.0, "y": 0.0, "neighbors": ["B"]},
                    {"name": "B", "x": 1.0, "y": 0.0, "neighbors": ["A", "C"]},
                    {"name": "C", "x": 2.0, "y": 0.0, "neighbors": ["B"]},
                ]
            }
        )

    def test_map_lookup(self):
        self.assertEqual(self.graph.node_index("B"), 1)
        self.assertEqual(self.graph.node_name(2), "C")
        self.assertEqual(self.graph.num_nodes, 3)

    def test_initialize_particles_around_pose_biases_nearest_node(self):
        particles = initialize_particles_around_pose(
            center_pose=(1.0, 0.0, 0.0),
            topological_map=self.graph,
            std_dev=(0.2, 0.2, 0.1),
            count=300,
            rng=np.random.default_rng(4),
        )
        counts = np.bincount(particles[:, PARTICLE_NODE].astype(int), minlength=3)
        self.assertGreater(counts[1], counts[0])
        self.assertGreater(counts[1], counts[2])

    def test_slpf_style_motion_update_respects_graph_adjacency(self):
        particles = initialize_particles_around_pose(
            center_pose=(0.0, 0.0, 0.0),
            topological_map=self.graph,
            count=120,
            rng=np.random.default_rng(12),
        )
        particles[:, PARTICLE_NODE] = 0.0
        particles[:, 0] = 0.0
        particles[:, 1] = 0.0
        updated = motion_update(
            particles,
            self.graph,
            delta_distance=1.2,
            delta_theta=0.0,
            rng=np.random.default_rng(2),
        )
        nodes_after = set(updated[:, PARTICLE_NODE].astype(int).tolist())
        self.assertTrue(nodes_after.issubset({0, 1}))
        self.assertNotIn(2, nodes_after)

    def test_filter_reinitializes_when_identifying_likelihood_is_disjoint(self):
        pf = TopologicalParticleFilter(self.graph, num_particles=250, rng=np.random.default_rng(5))
        first = pf.update_likelihood_observation(["A"], [1.0], identifying=True, delta_secs=0.0)
        self.assertEqual(first.estimated_node_name, "A")

        second = pf.update_likelihood_observation(["C"], [1.0], identifying=True, delta_secs=0.0)
        self.assertEqual(second.estimated_node_name, "C")
        self.assertTrue(second.diagnostics["reinitialized"])
        self.assertAlmostEqual(float(np.sum(second.node_distribution)), 1.0, places=8)

    def test_predict_from_odometry_returns_result(self):
        pf = TopologicalParticleFilter(self.graph, num_particles=150, rng=np.random.default_rng(9))
        _ = pf.update_pose_observation(0.0, 0.0, 0.1, 0.1, identifying=True, delta_secs=0.0)
        result = pf.predict_from_odometry(delta_distance=0.8, delta_theta=0.0)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(float(np.sum(result.node_distribution)), 1.0, places=8)

    def test_apply_particle_weights_biases_external_measurement(self):
        pf = TopologicalParticleFilter(self.graph, num_particles=300, rng=np.random.default_rng(14))
        _ = pf.update_pose_observation(0.0, 0.0, 10.0, 10.0, identifying=False, delta_secs=0.0)

        weights = np.full(len(pf.particles), 0.01, dtype=np.float64)
        weights[pf.particles[:, PARTICLE_NODE].astype(int) == 2] = 1.0
        result = pf.apply_particle_weights(weights)

        self.assertEqual(result.estimated_node_name, "C")
        self.assertGreater(result.node_distribution[2], result.node_distribution[0])
        self.assertGreater(result.node_distribution[2], result.node_distribution[1])
        self.assertAlmostEqual(float(np.sum(result.node_distribution)), 1.0, places=8)

    def test_apply_particle_weights_keeps_particles_on_valid_nodes(self):
        pf = TopologicalParticleFilter(self.graph, num_particles=200, rng=np.random.default_rng(18))
        _ = pf.update_pose_observation(1.0, 0.0, 1.0, 1.0, identifying=True, delta_secs=0.0)

        result = pf.apply_particle_weights(np.ones(len(pf.particles), dtype=np.float64))
        nodes_after = result.particles[:, PARTICLE_NODE].astype(int)

        self.assertTrue(np.all(nodes_after >= 0))
        self.assertTrue(np.all(nodes_after < self.graph.num_nodes))
        self.assertTrue(np.allclose(result.particles[:, 0:2], self.graph.node_coords[nodes_after]))

    def test_apply_particle_weights_requires_matching_shape(self):
        pf = TopologicalParticleFilter(self.graph, num_particles=50, rng=np.random.default_rng(20))
        _ = pf.update_pose_observation(0.0, 0.0, 1.0, 1.0, identifying=True, delta_secs=0.0)

        with self.assertRaises(ValueError):
            pf.apply_particle_weights(np.ones(len(pf.particles) - 1, dtype=np.float64))


if __name__ == "__main__":
    unittest.main()
