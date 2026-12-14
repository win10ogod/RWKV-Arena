from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from arena import checkpoint
from arena.credit import Credit, adapt_prior, relative, targets
from arena.game import Match, Observation
from arena.learning import collect, replay, update
from arena.model import Policy, Shape


class MatchTrace:
    match = Match()

    def __init__(self, hp, winner):
        self.hp, self.winner, self.index = hp, winner, 0

    def receive(self):
        i = self.index
        if i + 1 == len(self.hp):
            return Observation(i * 4, self.hp[i], self.winner)
        return Observation(i * 4, self.hp[i], None, np.full((90, 160, 3), 50 + 5*i, np.uint8),
                           np.full(1600, i*50, np.int16))

    def send(self, *_):
        self.index += 1


class TemporalTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(112)
        self.policy = Policy(Shape(64, 2))
        self.cfg = Credit(method="temporal", half_life=4/60)
        self.games = [
            MatchTrace([(1, 1), (1, 1), (1, .75), (1, .75), (1, .75)], 1),
            MatchTrace([(1, 1)] * 5, 0),
            MatchTrace([(1, 1), (.8, .9), (.9, .9), (0., .9)], 2),
        ]

    def test_last_hit_recovery_trade_and_pad(self):
        b = collect(self.games, self.policy)
        self.assertEqual(b.life[2, 4].tolist(), b.life[2, 3].tolist())
        torch.testing.assert_close(b.rewards(), torch.tensor([[1.25, -1.25], [0., 0.], [-1.9, 1.9]]))
        adv, event, _ = targets(b, self.cfg)
        torch.testing.assert_close(adv[0::2], -adv[1::2])
        self.assertEqual(event[4, 0].tolist(), [1., 1.])
        self.assertEqual(event[4, 2].tolist(), [0., 1.])
        self.assertEqual(event[5, 2].tolist(), [1., 0.])
        self.assertEqual(adv[4, 3].item(), 0.)
        self.assertEqual(event[4, 3].sum().item(), 0.)
        self.assertLess(adv[4, 2].item(), 0)
        b.life[0, 4, 0] = .5
        with self.assertRaises(AssertionError):
            targets(b, self.cfg)

    def test_short_credit_ends_after_hit(self):
        b = collect(self.games[:2], self.policy)
        adv, _, _ = targets(b, replace(self.cfg, local_mix=1))
        self.assertGreater(adv[0, 1].item(), 0)
        self.assertAlmostEqual(adv[0, 1].item(), 2 * adv[0, 0].item(), places=6)
        self.assertEqual(adv[:, 2:].abs().max().item(), 0.)

    def test_leave_one_out_per_seat_and_single_survivor(self):
        values = torch.tensor([[1., 0.], [0., 3.], [1., 1.], [-1., 0.]])
        mask = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 0]], dtype=torch.bool)
        adv = relative(values, mask, torch.tensor([0, 0, 1, 1]), 10.)
        torch.testing.assert_close(adv, torch.tensor([[.1, 0.], [-.1, .3], [.2, 0.], [-.2, 0.]]))

    def test_exploration_replay_and_gradient_equivalence(self):
        b = collect(self.games, self.policy, noise=self.cfg.noise)
        prev = F.pad(b.actions[:, :-1], (0, 0, 1, 0))
        for rows, ix, logits, _ in replay(self.policy, b, prev, 3, 2):
            torch.testing.assert_close(logits, b.behavior[rows, ix], atol=3e-6, rtol=1e-5)
        models = [deepcopy(self.policy) for _ in range(2)]
        heads = [torch.nn.Linear(64, 2)]
        heads.append(deepcopy(heads[0]))
        for i, m in enumerate(models):
            opt = torch.optim.SGD([*m.parameters(), *heads[i].parameters()], lr=.01)
            result = update(m, opt, b, 1, 3, .2, .02, .001,
                            replace(self.cfg, replay_games=i+2), heads[i])
            self.assertGreater(result[-1]["post_kl"], 0.)
            self.assertGreater(heads[i].weight.grad.abs().sum().item(), 0.)
        for p, q in zip(models[0].parameters(), models[1].parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)
        self.assertGreater(models[0].prior.abs().max().item(), 0.)

    def test_gaussian_offset_uses_variance(self):
        b = collect(self.games[:2], self.policy)
        b.noise = torch.zeros(4, 18)
        b.noise[0, 11] = 2.
        b.noise[2, 11] = -2.
        adapt_prior(self.policy, b, replace(self.cfg, noise=2., search_lr=.4))
        self.assertAlmostEqual(self.policy.prior[0, 11].item(), .2, places=6)
        self.assertTrue(torch.equal(self.policy.prior[1], torch.zeros(18)))

    def test_noisy_and_clean_legacy_and_restart(self):
        weights = {k: v for k, v in self.policy.state_dict().items() if k != "prior"}
        state = dict(format=checkpoint.LEGACY, shape=vars(self.policy.shape), policy=weights)
        legacy = checkpoint.restore(state, "cpu")
        torch.testing.assert_close(legacy.prior, self.policy.prior)
        b = collect(self.games, legacy, noise=self.cfg.noise)
        adapt_prior(legacy, b, self.cfg)
        head = torch.nn.Linear(64, 2)
        opt = torch.optim.AdamW([*legacy.parameters(), *head.parameters()])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            checkpoint.save(path, legacy, opt, 1, {"match": {}}, head, True)
            deploy = checkpoint.load(path / "group-000001.pt")
            self.assertNotIn("auxiliary", deploy)
            restored = checkpoint.restore(deploy, "cpu")
            torch.testing.assert_close(legacy.prior, restored.prior)
            head2 = torch.nn.Linear(64, 2)
            checkpoint.restart(checkpoint.load(path / "latest.pt"), restored, opt, head2)
            torch.testing.assert_close(head.weight, head2.weight)

    def test_shared_encoding_matches_the_two_independent_views(self):
        x = torch.randint(256, (3, 2, 3, 90, 160), dtype=torch.uint8)
        pcm = torch.randn(3, 2, 1600) * 1500
        prev = torch.zeros(6, 2, 10, dtype=torch.long)
        sides = torch.tensor([0, 1] * 3)
        y1, _ = self.policy(x, pcm, prev, sides, copies=2)
        y2, _ = self.policy(x.repeat_interleave(2, 0), pcm.repeat_interleave(2, 0), prev, sides)
        torch.testing.assert_close(y1, y2, atol=2e-6, rtol=1e-5)
        for branch in [self.policy.vision[0], self.policy.sound[0]]:
            a = torch.autograd.grad(y1.square().mean(), branch.weight, retain_graph=True)[0]
            b = torch.autograd.grad(y2.square().mean(), branch.weight, retain_graph=True)[0]
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_role_specific_offsets_do_not_move_the_other_seat(self):
        b = collect(self.games[:2], self.policy)
        full = torch.ones(4, 1, 10, dtype=torch.long)
        args = (b.frames[:, :1], b.audio[:, :1], full, b.sides)
        clean, _ = self.policy(*args, copies=2)
        self.policy.prior[1, 9] = 2
        adjusted, _ = self.policy(*args, copies=2)
        diff = torch.zeros_like(clean)
        diff[1::2, :, 9] = 2.
        torch.testing.assert_close(adjusted - clean, diff)
