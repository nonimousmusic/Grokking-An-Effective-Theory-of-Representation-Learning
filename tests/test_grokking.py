"""
Automated unit tests for Grokking & Effective Theory Analytics.
"""

import unittest
import numpy as np
import torch

from analytics.effective_theory import (
    generate_addition_dataset,
    build_parallelogram_matrix,
    analyze_representation_geometry,
    calculate_rqi,
    compute_effective_gradient_flow,
)
from analytics.toy_experiments import run_addition_experiment
from analytics.phase_diagram_engine import classify_phase


class TestEffectiveTheory(unittest.TestCase):
    def test_addition_dataset_generation(self):
        p = 10
        all_num, d0_id, inputs_id, out_id = generate_addition_dataset(p=p)
        self.assertEqual(all_num, 55)
        self.assertEqual(len(d0_id), 55)
        self.assertEqual(len(inputs_id), 55)
        self.assertEqual(len(out_id), 55)

    def test_parallelogram_matrix(self):
        p = 10
        p0, p0_id, a_matrix, d0_id = build_parallelogram_matrix(p=p)
        self.assertGreater(len(p0), 0)
        self.assertEqual(a_matrix.shape[1], p)
        # Check that row sums for a + b - c - d are 0
        self.assertTrue(np.all(np.sum(a_matrix, axis=1) == 0))

    def test_geometry_and_nullity(self):
        p = 10
        all_num, d0_id, inputs_id, out_id = generate_addition_dataset(p=p)
        p0, p0_id, a_matrix, _ = build_parallelogram_matrix(p=p)

        # Full or high coverage training set
        train_id = np.arange(55)
        geom = analyze_representation_geometry(train_id, p0, p0_id, a_matrix, d0_id, all_num)
        self.assertEqual(geom["dof"], 0)
        self.assertAlmostEqual(geom["acc_ideal"], 1.0)
        self.assertGreater(geom["lambda_3"], 0.0)

    def test_rqi_calculation(self):
        p = 10
        # Perfect linear representation: E_k = a + k * b
        linear_repr = np.array([float(k) for k in range(p)]).reshape(-1, 1)
        rqi_linear = calculate_rqi(linear_repr, p=p)
        self.assertAlmostEqual(rqi_linear, 1.0, places=3)

        # Random representation
        np.random.seed(42)
        random_repr = np.random.randn(p, 1)
        rqi_random = calculate_rqi(random_repr, p=p)
        self.assertLess(rqi_random, 0.2)

    def test_toy_experiment_run(self):
        res = run_addition_experiment(
            p=8,
            train_fraction=0.85,
            reprs_dim=1,
            seed=42,
            steps=150,
            eff_steps=50,
            log_freq=50,
        )
        self.assertIn("acc_train", res)
        self.assertIn("acc_test", res)
        self.assertIn("rqi", res)
        self.assertIn("phase", res)

    def test_phase_classification(self):
        self.assertEqual(classify_phase(5000, 5000, max_steps=5000)[0], "Confusion")
        self.assertEqual(classify_phase(200, 5000, max_steps=5000)[0], "Memorization")
        self.assertEqual(classify_phase(200, 2000, max_steps=5000, delay_threshold=500)[0], "Grokking")
        self.assertEqual(classify_phase(200, 400, max_steps=5000, delay_threshold=500)[0], "Comprehension")


if __name__ == "__main__":
    unittest.main()
