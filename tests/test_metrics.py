import io
import json
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from src.dpo import loss_and_grad
from src.summarize import summarize


class ExperimentTests(unittest.TestCase):
    def test_equal_policies(self):
        self.assertAlmostEqual(loss_and_grad(-4, -5, -4, -5)[0], math.log(2))

    def test_derivatives(self):
        args = [-6, -3, -5, -4]
        loss, *grads = loss_and_grad(*args)
        for i, expected in enumerate(grads):
            shifted = args.copy()
            shifted[i] += 1e-6
            self.assertAlmostEqual((loss_and_grad(*shifted)[0] - loss) / 1e-6, expected)

    def test_counts(self):
        path = Path(__file__).resolve().parents[1] / 'results' / 'summary.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        with redirect_stdout(io.StringIO()):
            self.assertAlmostEqual(summarize(data), 16 / 52)
            data['reading']['free_generation'][1]['lost'] += 1
            with self.assertRaises(ValueError):
                summarize(data)
