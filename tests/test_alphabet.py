"""Offline tests for the A-Z application. No camera or personal data required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from alphabet import Alphabet, Detector, LETTERS, ROOT, square


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.profile = Path(directory.name) / "profile.npz"
        self.matcher = Alphabet(self.profile)

    def test_camera_crop(self):
        box, roi = square(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(box, (300, 90, 300))
        self.assertEqual(roi.shape, (64, 64, 3))

    def test_no_landmarks_rejects_confident_c(self):
        result = self.matcher.combine(np.eye(29)[2], np.eye(26)[2], np.zeros(273))
        self.assertFalse(result.any())

    def test_stability_and_reset(self):
        for k, letter in enumerate(LETTERS):
            self.matcher.clear()
            for t in range(4):
                label, _ = self.matcher.update(np.eye(29)[k], np.eye(26)[k],
                                               self.matcher.refs[k, 0])
                self.assertEqual(label, "Analyse..." if t < 3 else letter)

    def test_local_profile_roundtrip(self):
        for i, letter in enumerate(LETTERS):
            self.matcher.last.extend([self.matcher.refs[i, 0]] * 6)
            self.matcher.learn(letter)
        self.assertEqual(set(Alphabet(self.profile).user), set(LETTERS))

    def test_bundled_models(self):
        from tensorflow import keras
        self.assertEqual(list(np.load(ROOT / "models/classes.npy")[:26]), list(LETTERS))
        for name, size, channels, n in [("perso", 40, 2, 26), ("asl_personnel_rgb", 64, 3, 29)]:
            net = keras.models.load_model(ROOT / "models" / (name + ".keras"), compile=False)
            values = net(np.zeros((1, size, size, channels), dtype="float32"), training=False).numpy()
            self.assertEqual(values.shape, (1, n))
            self.assertAlmostEqual(float(values.sum()), 1., places=5)

    def test_blank_frame(self):
        gate = Detector()
        self.addCleanup(gate.close)
        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        self.assertEqual(gate.check(frame, square(frame)[0]), "No hand")


if __name__ == "__main__":
    unittest.main()
