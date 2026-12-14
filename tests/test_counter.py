from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from arena.duelist import Specialist, load_policy, run, OPTIONS
from arena.model import Policy, Shape
from refine_duelist import PROBES, constrain
from test_duelist import Synthetic


class CounterPolicyTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = Specialist(Policy(Shape(64, 2)))
        self.model.ready = True
        win = dict(winner=1, life=[1., .8])
        loss = dict(winner=2, life=[0., 1.])
        self.reports = [dict(lane=i, winner=1, rounds=[win, win]) for i in range(len(PROBES))]
        self.reports[2]["rounds"] = [win, loss, win]
        self.reports[7]["rounds"] = [win, dict(winner=0, life=[1.,1.])]
        self.reports[4]["rounds"] = [dict(winner=1, life=[1.,.6]), win]

    def test_learning_from_series_and_recovery(self):
        stats = constrain(self.model, self.reports)
        self.assertEqual(stats["eligible"], [0, 1, 6, 5])
        self.assertGreater(self.model.head.bias[6].item(), self.model.head.bias[0].item())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            self.model.save(path, {})
            policy = load_policy(path, "cpu")
            game = Synthetic(0, 97)
            result = run([game], policy, "model", [42])
            self.assertEqual(result["keys"].shape, (1, 97))
            for i in (0, 48):
                masks = tuple(result["keys"][0, i:i+8])
                self.assertIn(masks, [OPTIONS[j] * (8 // len(OPTIONS[j])) for j in policy.support])
                self.assertEqual(int(result["keys"][0,i+8:i+48].max()), 0)
            self.assertEqual(len(game.inputs), 97)
            with self.assertRaises(ValueError):
                run([Synthetic(0,16)], policy, "model", [42],train=True)

    def test_incomplete_or_ambiguous_evidence(self):
        cases = [self.reports[:-1], self.reports[::-1]]
        incomplete = deepcopy(self.reports)
        for r in incomplete[1:]:
            r["winner"] = 0
        cases.append(incomplete)
        for case in cases:
            with self.assertRaises(ValueError):
                constrain(self.model,case)
