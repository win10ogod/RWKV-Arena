import io
from pathlib import Path
from queue import Queue
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from arena import checkpoint
from arena.game import HEADER, Game, Match, MatchCancelled, Observation, read_frame
from arena.learning import advantages, collect, objective, score, update
from arena.model import Policy, Shape, key_mask, scan, statistics

torch.set_num_threads(1)


class WindowExit(unittest.TestCase):
    @staticmethod
    def worker(data, hidden=False, code=0):
        game = Game.__new__(Game)
        game.hidden = hidden
        game.match = Match()
        game.log, game.timeout = Path("test.log"), 1
        game.inbox = [Queue()]
        game.proc = Mock(stdout=io.BytesIO(data))
        game.proc.poll.return_value = game.proc.wait.return_value = code
        game._read()
        return game

    def test_escape_and_window_close_are_cancellations(self):
        for reason, message in ((1, "Esc"), (2, "window closed")):
            packet = HEADER.pack(b"IKQ1", reason, 0, 0, 0, 0, 0, 0)
            with self.assertRaisesRegex(MatchCancelled, message):
                self.worker(packet).receive()
            with self.assertRaisesRegex(RuntimeError, "invalid quit"):
                self.worker(packet, hidden=True).receive()

    def test_eof_and_malformed_quit_are_not_cancellations(self):
        for data in (b"", b"IKQ1", HEADER.pack(b"IKQ1", 3, 0, 0, 0, 0, 0, 0),
                     HEADER.pack(b"IKQ1", 1, 0, 0, 0, 0, 0, 1),
                     HEADER.pack(b"IKA1", 0, 4, 320, 180, 1000000, 1000000, 0)):
            with self.subTest(data=data), self.assertRaisesRegex(RuntimeError, "test.log"):
                self.worker(data).receive()

    def test_worker_failure_after_quit_is_reported(self):
        packet = HEADER.pack(b"IKQ1", 1, 0, 0, 0, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "exit 7"):
            self.worker(packet, code=7).receive()
        game = self.worker(packet)
        game.proc.wait.side_effect = subprocess.TimeoutExpired("test", 2)
        with self.assertRaisesRegex(RuntimeError, "did not exit"):
            game.receive()

    def test_complete_match_before_eof_keeps_its_result(self):
        for winner in (0, 1, 2):
            data = HEADER.pack(b"IKA1", 1, 123, 320, 180, 700000, 700000, winner)
            self.assertEqual(self.worker(data).receive().winner, winner)


class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)

    def test_delta_rule_matches_dense_transition(self):
        r, w, k, v, u, a = torch.randn(6, 2, 7, 2, 4, dtype=torch.double)
        s = torch.randn(2, 2, 4, 4, dtype=torch.double)
        out, last = scan(s, r, w, k, v, u, a)
        for i in range(7):
            # Explicit matrix is an independent oracle for the rank-one scan.
            transition = torch.diag_embed(w[:, i]) - torch.einsum(
                "bhi,bhj->bhij", u[:, i], u[:, i] * a[:, i])
            s = s @ transition + torch.einsum("bhi,bhj->bhij", v[:, i], k[:, i])
            torch.testing.assert_close(out[:, i], torch.einsum("bhij,bhj->bhi", s, r[:, i]))
        torch.testing.assert_close(last, s)

    def test_replay_and_both_modalities(self):
        model = Policy(Shape(64, 2))
        image = torch.randint(256, (2, 5, 3, 90, 160), dtype=torch.uint8)
        audio = torch.randint(-20000, 20000, (2, 5, 1600))
        action = torch.zeros(2, 5, 10, dtype=torch.long)
        side = torch.arange(2)
        out, _ = model(image, audio, action, side)
        memory = None
        for i in range(5):
            seq = slice(i, i+1)
            y, memory = model(image[:, seq], audio[:, seq], action[:, seq], side, memory)
            torch.testing.assert_close(out[:, seq], y, atol=1e-5, rtol=1e-5)
        for img, pcm in [(image * 0, audio), (image, audio * 0)]:
            other, _ = model(img, pcm, action, side)
            self.assertGreater((out - other).abs().max().item(), 1e-4)
        out.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)

    def test_inputs_and_packet(self):
        for d, bits in enumerate([0, 1, 2, 4, 8, 5, 9, 6, 10]):
            self.assertEqual(key_mask([d] + [0] * 9), bits)
        for j, bit in enumerate([16, 32, 64, 128, 256, 512, 2048, 4096, 8192]):
            self.assertEqual(key_mask([7] + [int(i == j) for i in range(9)]), 6 | bit)
        hdr = HEADER.pack(b"IKA1", 0, 4, 16, 9, 250000, 700000, 0)
        raw = bytes([1, 2, 3, 4] * 16 + [0] * (16 * 8 * 4)) + bytes(3200)
        obs = read_frame(io.BytesIO(hdr + raw), 16)
        self.assertEqual(obs.rgb[-1, 0].tolist(), [1, 2, 3])
        self.assertEqual(obs.life, (.25, .7))
        for broken in (hdr + raw[:-1], b"xxxx" + hdr[4:], hdr[:14]):
            with self.assertRaises((EOFError, ValueError)):
                read_frame(io.BytesIO(broken), 16)

    def test_group_reward(self):
        self.assertAlmostEqual(score((1., 1.), (.8, 0.), 1), 1.8)
        self.assertAlmostEqual(score((1., 1.), (0., .8), 2), -1.8)
        self.assertEqual(score((.8, .7), (.8, .7), 0), 0)
        with self.assertRaises(ValueError):
            score((1., 1.), (.8, .7), -1)
        x = torch.tensor([[3., -3., 1.], [1., -1., 1.]])
        torch.testing.assert_close(advantages(x), torch.tensor([[1., -1., 0.], [-1., 1., 0.]]))
        with self.assertRaises(ValueError):
            advantages(x[:1])

    def test_probability_kl_clipping(self):
        old = torch.zeros(2, 18)
        action = torch.zeros(2, 10, dtype=torch.long)
        p, h, kl = statistics(old, action, old)
        self.assertAlmostEqual(p[0].exp().item(), 1 / (9 * 512))
        torch.testing.assert_close(p, -h)
        torch.testing.assert_close(kl, torch.zeros_like(kl))
        new = old.clone()
        new[0, 0], new[1, 0] = 8, -8
        loss, kl, _ = objective(new, old, action, torch.tensor([1., -1.]), .2, 0., 0.)
        torch.testing.assert_close(loss, torch.tensor([-1.2, .8]))
        self.assertTrue((kl > 0).all())

    def test_short_round_mask_checkpoint_restart(self):
        class Fixture:
            match = Match()

            def __init__(self, n, winner):
                self.n, self.winner, self.count = n, winner, 0

            def receive(self):
                if self.count == self.n:
                    return Observation(self.count * 4, (.5, .5), self.winner)
                return Observation(self.count * 4, (1., 1.), None,
                                   np.full((90, 160, 3), self.count, np.uint8),
                                   np.zeros(1600, np.int16))

            def send(self, p1, p2):
                self.count += 1

        model = Policy(Shape(64, 2))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        data = collect([Fixture(2, 1), Fixture(5, 2)], model)
        self.assertEqual(data.lengths.tolist(), [2, 5])
        self.assertEqual(data.rewards().tolist(), [[1., -1.], [-1., 1.]])
        before = model.vision[0].weight.detach().clone()
        metrics = update(model, opt, data, 2, 3, .2, .02, .001)
        self.assertLess(abs(metrics[0]["kl"]), 1e-5)
        self.assertGreater(metrics[1]["kl"], 0.)
        self.assertFalse(torch.equal(before, model.vision[0].weight))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint.save(folder, model, opt, 1, {"match": {}})
            expected = torch.rand(10)
            state = checkpoint.load(folder / "latest.pt")
            recovered = checkpoint.restore(state, "cpu")
            opt2 = torch.optim.AdamW(recovered.parameters())
            checkpoint.restart(state, recovered, opt2)
            torch.testing.assert_close(torch.rand(10), expected)
            data.frames[0, 2:] = 255
            update(recovered, opt2, data, 1, 3, .2, .02, .001)
            data.frames[0, 2:] = 0
            update(model, opt, data, 1, 3, .2, .02, .001)
            for p, q in zip(model.parameters(), recovered.parameters(), strict=True):
                torch.testing.assert_close(p, q)
            checkpoint.save(folder, recovered, opt2, 2, {"match": {}})
            self.assertEqual(checkpoint.load(folder / "previous.pt")["iteration"], 1)
            self.assertEqual(checkpoint.load(folder / "weights.pt")["iteration"], 2)


if __name__ == "__main__":
    unittest.main()
