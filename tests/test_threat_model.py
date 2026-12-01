import unittest

import numpy as np

from threat_model import (
    CLASSES,
    FEATURES,
    generate_synthetic_telemetry,
    predict_threat,
    train_model,
)


class ThreatModelTests(unittest.TestCase):
    def test_generator_is_reproducible_and_balanced(self):
        first = generate_synthetic_telemetry(samples_per_class=12, random_state=7)
        second = generate_synthetic_telemetry(samples_per_class=12, random_state=7)
        self.assertTrue(first.equals(second))
        self.assertEqual(list(first.columns), FEATURES + ["threat_type"])
        self.assertEqual(first["threat_type"].value_counts().to_dict(), {
            label: 12 for label in CLASSES
        })

    def test_model_predicts_with_normalized_class_probabilities(self):
        model, accuracy, _ = train_model(samples_per_class=30, random_state=3)
        telemetry = generate_synthetic_telemetry(
            samples_per_class=1, random_state=11
        ).iloc[0][FEATURES].to_dict()
        prediction, probabilities = predict_threat(model, telemetry)

        self.assertIn(prediction, CLASSES)
        self.assertEqual(set(probabilities), set(CLASSES))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        self.assertTrue(0.0 <= accuracy <= 1.0)

    def test_prediction_rejects_missing_features(self):
        model, _, _ = train_model(samples_per_class=10, random_state=2)
        with self.assertRaisesRegex(ValueError, "Missing telemetry features"):
            predict_threat(model, {"messages_per_sec": 500})

    def test_generator_rejects_empty_class_size(self):
        with self.assertRaises(ValueError):
            generate_synthetic_telemetry(samples_per_class=0)


if __name__ == "__main__":
    unittest.main()
