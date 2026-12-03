"""Validation tests for the separate sparse moving-stimulus engine."""

import unittest

import numpy as np

from model import connectivity, run_lif_kernel
from moving_model import (MovingConfig, local_coupling, prepare_moving_config,
                          run_sparse_reference_input, simulate_moving)
from moving_experiment import base_config, main_design, run_id
from moving_heatmaps import FREQUENCIES, SPEEDS_Q, heatmap_design
from moving_heatmaps_full import (FREQUENCIES as FULL_MAP_FREQUENCIES,
                                  SPEEDS_Q as FULL_MAP_SPEEDS, cell_specs)
from plot_moving_heatmaps_paper import (double_exponential_estimate,
                                        smooth_frequency)


def reference_predetermined(current, radius, spread, seed=3):
    steps, N = current.shape
    rng = np.random.RandomState(seed)
    voltage = (np.ones(N, np.float32) * -65
               + 2 * (rng.random(N).astype(np.float32) - 0.5) * 10)
    rest = voltage.copy()
    threshold = voltage + (0.5 + rng.random(N).astype(np.float32)) * 25
    reset = voltage - 10
    agent = np.zeros(N, np.float32)
    previous = np.zeros(N, np.float32)
    voltage_history = np.zeros((steps, N), np.float32)
    agent_history = np.zeros((steps, N), np.float32)
    spikes = np.zeros((steps, N), np.bool_)
    run_lif_kernel(steps, N, 0.05, 220.0, 0.22, 20.0, rest, threshold,
                   reset, connectivity(N, radius, spread), current, voltage,
                   agent, previous, voltage_history, agent_history, spikes, 2.0)
    return voltage_history, agent_history, spikes


class SparseEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(9)
        cls.current = np.where(rng.random((500, 35)) < 0.08, 300.0, 0.0)

    def test_equal_coupling_matches_reference(self):
        for radius in (0, 1, 3.5, 7, 13):
            with self.subTest(radius=radius):
                reference = reference_predetermined(self.current, radius, 'equal')
                sparse = run_sparse_reference_input(
                    self.current, neighbor_radius=radius, spread='equal', seed=3)
                for before, after in zip(reference, sparse):
                    np.testing.assert_array_equal(before, after)

    def test_gaussian_coupling_matches_reference(self):
        for radius in (0, 3.5, 7):
            with self.subTest(radius=radius):
                reference = reference_predetermined(self.current, radius, 'gaussian')
                sparse = run_sparse_reference_input(
                    self.current, neighbor_radius=radius, spread='gaussian', seed=3)
                for before, after in zip(reference, sparse):
                    np.testing.assert_array_equal(before, after)

    def test_local_weights(self):
        offsets, weights = local_coupling(3.5, 'equal')
        np.testing.assert_array_equal(offsets, np.arange(-3, 4))
        np.testing.assert_array_equal(weights, np.ones(7, np.float32))
        offsets, weights = local_coupling(0, 'gaussian')
        self.assertEqual(len(offsets), 0)
        self.assertEqual(len(weights), 0)


class MovingTests(unittest.TestCase):
    def config(self, **updates):
        values = dict(N=120, dt=0.1, stimulus_width=30, margin=20,
                      speed_q=2, direction=1, pre_ms=20, post_ms=40,
                      static_active_ms=100, frequency=50, pulse_width_ms=2.5,
                      neighbor_radius=3, population_seed=4, stimulus_seed=8)
        values.update(updates)
        return MovingConfig(**values)

    def test_mirrored_trajectories_and_complete_cycles(self):
        right = prepare_moving_config(self.config(direction=1))
        left = prepare_moving_config(self.config(direction=-1))
        self.assertEqual(right['motion_steps'] % right['period_steps'], 0)
        np.testing.assert_array_equal(
            left['truth_start'], self.config().N - right['truth_end'])
        np.testing.assert_array_equal(
            left['truth_end'], self.config().N - right['truth_start'])
        np.testing.assert_allclose(
            left['stimulus_center'], self.config().N - 1 - right['stimulus_center'])

    def test_determinism_pairing_and_ranges(self):
        config = self.config()
        first = simulate_moving(config)
        second = simulate_moving(config)
        for key in ('cycle_metrics', 'bin_spikes', 'bin_agent_total',
                    'bin_agent_centroid'):
            np.testing.assert_array_equal(first[key], second[key])
        off = simulate_moving(self.config(g_ce=0, neighbor_radius=0))
        self.assertEqual(first['metadata']['background_events'],
                         off['metadata']['background_events'])
        self.assertEqual(first['metadata']['recruited_events'],
                         off['metadata']['recruited_events'])
        iou = first['cycle_metrics'][:, 0]
        self.assertTrue(np.all((0 <= iou) & (iou <= 1)))
        self.assertTrue(np.all(first['truth_end'] - first['truth_start'] >= 30))
        self.assertEqual(len(iou), first['metadata']['cycles'])

    def test_static_configuration(self):
        result = simulate_moving(self.config(speed_q=0, direction=0))
        self.assertEqual(result['metadata']['velocity'], 0)
        self.assertTrue(np.isnan(result['cycle_metrics'][:, 3]).all())
        np.testing.assert_array_equal(result['truth_start'], result['truth_start'][0])

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            prepare_moving_config(self.config(speed_q=0, direction=1))
        with self.assertRaises(ValueError):
            prepare_moving_config(self.config(speed_q=1, direction=0))

    def test_main_design_and_hashed_run_ids(self):
        design = main_design()
        self.assertEqual(len(design), 210)
        self.assertTrue(all(spec['config']['stimulus_width'] == 260 for spec in design))
        self.assertTrue(all(spec['config']['margin'] == 500 for spec in design))
        identifiers = [run_id(spec) for spec in design]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        changed = dict(design[0])
        changed['config'] = dict(design[0]['config'], margin=499)
        self.assertNotEqual(run_id(design[0]), run_id(changed))

    def test_heatmap_design(self):
        design = heatmap_design(seeds=range(1))
        self.assertEqual(len(design), 2 * len(FREQUENCIES) * 17 * 3)
        self.assertTrue(all(spec['config']['N'] == 4000 for spec in design))
        self.assertTrue(all(spec['config']['margin'] == 500 for spec in design))
        self.assertEqual(len({run_id(spec) for spec in design}), len(design))
        self.assertEqual(SPEEDS_Q[0], 0)
        self.assertEqual(SPEEDS_Q[-1], 2)

    def test_full_heatmap_design(self):
        self.assertEqual(len(FULL_MAP_FREQUENCIES), 81)
        self.assertEqual(len(FULL_MAP_SPEEDS), 120)
        self.assertEqual(len(cell_specs()), 2 * 81 * 120)
        self.assertEqual(FULL_MAP_SPEEDS[0], 0.25)
        self.assertEqual(FULL_MAP_SPEEDS[-1], 2.0)

    def test_paper_heatmap_smoothing_orientation(self):
        matrix = np.arange(20, dtype=float).reshape(4, 5)
        expected = double_exponential_estimate(matrix.T, 0.5).T
        np.testing.assert_array_equal(smooth_frequency(matrix, 0.5), expected)
        np.testing.assert_array_equal(smooth_frequency(matrix, 1.0), matrix)


if __name__ == '__main__':
    unittest.main()
