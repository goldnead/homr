# Modified by goldnead, 2026-11-26: opt-in per-note decoder confidence (--output-confidence), see NOTICE.
# ruff: noqa: S101
import unittest

import numpy as np

from homr.transformer.configs import Config
from homr.transformer.decoder_inference import _head_confidence


class TestOutputConfidence(unittest.TestCase):
    def test_off_by_default(self) -> None:
        self.assertFalse(Config().output_confidence)

    def test_probability_and_margin(self) -> None:
        probability, margin = _head_confidence(np.log(np.array([[0.6, 0.3, 0.1]])))
        self.assertAlmostEqual(probability, 0.6)
        self.assertAlmostEqual(margin, 0.3)

    def test_single_token(self) -> None:
        self.assertEqual(_head_confidence(np.array([[5.0]])), (1.0, 1.0))
