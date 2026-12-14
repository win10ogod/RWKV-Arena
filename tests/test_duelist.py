import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from arena.duelist import Specialist, OPTIONS, feedback, examples, fit, run, load_policy
from arena.game import Match, Observation
from arena.model import Policy, Shape, key_mask


class Synthetic:
    def __init__(self, seat, length):
        self.match = Match(opponent="cpu" if seat == 0 else "cpu-p1", repeat=6)
        self.inputs = []
        self.length = length

    def receive(self):
        t = len(self.inputs)
        if t == self.length:
            return Observation(6*t, (1., .5), 1)
        return Observation(6*t, (1., 1.), None, np.full((90, 160, 3), t, np.uint8), np.zeros(1600, np.int16))

    def send(self, a, b):
        self.inputs.append((a, b))


class Commands(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(28)
        self.model = Specialist(Policy(Shape(64, 2)))

    def test_masks(self):
        for pattern in OPTIONS:
            self.assertEqual(8 % len(pattern), 0)
            for mask in pattern:
                self.assertEqual(mask, key_mask(feedback(mask)))
                self.assertFalse(mask & 1024)

    def test_options_and_training(self):
        games = [Synthetic(0, 19), Synthetic(1, 10)]
        b = run(games, self.model, "model", [55, 56], train=True)
        self.assertEqual(b["keys"].shape, (2, 19))
        self.assertEqual([len(row) for row in b["trace"]], [3,2])
        for i, game in enumerate(games):
            for t, pair in enumerate(game.inputs):
                opt = OPTIONS[b["trace"][i][t//8][1]]
                self.assertEqual(pair[i], opt[t%len(opt)])
                self.assertEqual(pair[1-i], 0)
        sample = examples(b,[0,1])
        self.assertAlmostEqual(sample[2][0].item(),50.08,places=4)
        self.assertAlmostEqual(sample[2][3].item(),-50.08,places=4)
        self.assertGreater(sample[2][0], sample[2][1])
        old = self.model.core.readout[1].weight.clone()
        fit(self.model, torch.optim.AdamW(self.model.head.parameters(), lr=.004), [sample], epochs=2)
        self.assertGreater(self.model.head.weight.abs().sum().item(), 0.)
        torch.testing.assert_close(old, self.model.core.readout[1].weight)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duel.pt"
            self.model.save(path, {})
            loaded = load_policy(path, "cpu")
            a = run([Synthetic(0, 21)], loaded, "model", [27])
            c = run([Synthetic(0, 21)], self.model, "model", [27])
            np.testing.assert_array_equal(a["keys"], c["keys"])

    def test_idle_timeout_and_untrained(self):
        with self.assertRaises(ValueError):
            run([Synthetic(0,2)], self.model, "model", [77])
        with self.assertRaises(TimeoutError):
            run([Synthetic(0,4)], self.model, "idle", [77], max_steps=2)
        self.assertEqual(run([Synthetic(0,4)], self.model, "idle", [77])["keys"].sum(),0)
