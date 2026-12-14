import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate
from arena.game import Match, Observation
from arena.model import Policy, Shape


class EvaluationTest(unittest.TestCase):
    def test_seed_streams_independent_of_batch_order_and_global_rng(self):
        alone = evaluate.SeededActions([341])
        both = evaluate.SeededActions([77, 341])
        different = evaluate.SeededActions([77])
        scores = torch.linspace(-1., 1., 18)[None, :]
        draws = []
        for t in range(30):
            expected = alone(scores)
            torch.rand(t)
            other = scores if t < 7 else torch.zeros_like(scores)
            actual = both(torch.cat((other, scores)))[1:]
            torch.testing.assert_close(actual, expected)
            draws.append(torch.equal(different(scores), expected))
        self.assertFalse(all(draws))
        with self.assertRaises(ValueError):
            alone(scores * float("nan"))

    def test_sides_and_traces(self):
        batch = SimpleNamespace(results=[dict(winner=2, start=(1., .8), end=(.2, .6),
                                              frames=6, decisions=2, score=999.)],
                                lengths=torch.tensor([2]), frames=torch.ones((1, 3, 2), dtype=torch.uint8),
                                actions=torch.zeros(1, 3, 10), behavior=torch.zeros(1, 3, 18))
        with TemporaryDirectory() as tmp:
            a = evaluate.result(batch, 0, 1, Path(tmp), 1)
            b = evaluate.result(batch, 0, 2, Path(tmp), 2)
            self.assertEqual((a["outcome"], b["outcome"]), (-1, 1))
            self.assertAlmostEqual(a["hp_delta"], -.6)
            self.assertAlmostEqual(b["score"], 1.6)
            self.assertEqual(b["winner"], 2)
            with np.load(Path(tmp) / b["trace"]) as saved:
                self.assertEqual(saved["actions"].shape, (2, 10))
                self.assertEqual(saved["logits"].shape, (2, 18))
            batch.results[0]["winner"] = -1
            with self.assertRaises(ValueError):
                evaluate.result(batch, 0, 3, Path(tmp), 1)

    def test_summary_and_paired_endpoints(self):
        def row(seed, outcome):
            return dict(seed=seed, outcome=outcome, hp_delta=outcome/2,
                        score=1.5*outcome, first_rgb=str(seed))
        base = [row(i, -1) for i in range(6)] + [row(6, 1), row(7, 0)]
        trial = [row(i, 1) for i in range(7)] + [row(7, 0)]
        delta = evaluate.paired(base, trial[::-1])
        self.assertEqual(delta["win_rate_delta"], .75)
        self.assertEqual(delta["exact_mcnemar_p"], 2/64)
        self.assertEqual(delta["mean_hp_delta_change"], .75)
        self.assertEqual(delta["mean_score_change"], 2.25)
        self.assertEqual(delta["initial_view_mismatches"], [])
        self.assertEqual(evaluate.summary(base)["match_points"], 1.5/8)
        self.assertEqual(evaluate.paired(base, base)["exact_mcnemar_p"], 1.)
        with self.assertRaises(ValueError):
            evaluate.paired(base, trial[:-1])
        with self.assertRaises(ValueError):
            evaluate.paired(base, trial + [trial[0]])
        trial[0] = dict(seed=0, error="timeout")
        self.assertFalse(evaluate.paired(base, trial)["valid"])
        self.assertEqual(evaluate.summary(trial)["failures"], 1)
        self.assertEqual(evaluate.summary(trial)["win_rate"], 6/8)
        self.assertIsNone(evaluate.summary(trial)["mean_hp_delta"])

    def test_cli_separate_reports_and_no_overwrite(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            for asset in (Match.p1, Match.p2, Match.stage, "save/config.json", "external/script/main.lua"):
                path = root / asset
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"test")
            weights = root / "test.pt"
            weights.write_bytes(b"test")
            output = root / "comparison.json"
            argv = ["--game", str(root), "--weights", str(weights), str(root/"missing.pt"),
                    "--seeds", "33", "--seat", "2", "--lanes", "1", "--output", str(output)]
            row = dict(seed=33, outcome=1, winner=2, score=1.5, hp_delta=.5)
            with (patch.object(evaluate, "ENGINE", weights),
                  patch.object(evaluate.checkpoint, "load", return_value={"iteration": 9}),
                  patch.object(evaluate.checkpoint, "restore"),
                  patch.object(evaluate, "evaluate", return_value=[row])):
                with self.assertRaises(SystemExit):
                    evaluate.main(argv)
                with self.assertRaises(FileExistsError):
                    evaluate.main(argv)
            report = json.loads(output.read_text())
            self.assertEqual(report["match"]["opponent"], "cpu-p1")
            self.assertFalse(report["complete"])
            self.assertFalse(report["paired"][0]["valid"])
            self.assertEqual(report["models"][0]["summary"]["wins"], 1)
            self.assertEqual(report["models"][1]["summary"]["failures"], 1)
            for i in range(2):
                sidecar = root / "comparison.json.files" / f"model-{i}" / "report.json"
                self.assertEqual(json.loads(sidecar.read_text()), report["models"][i])

    def test_batch_reset_and_failure_accounting(self):
        # Exercise collect against in-memory image/audio events only.
        class StubGame:
            opened = []
            def __init__(self, root, match, seed, hidden, timeout, log):
                self.match = match
                self.reset(seed)
                self.opened.append(self)

            def reset(self, seed):
                self.seed = seed
                self.t = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def receive(self):
                if self.seed == 99:
                    raise TimeoutError("test")
                if self.t >= 1 + self.seed % 3:
                    return Observation(self.t * 4, (1., .8), 1)
                return Observation(self.t * 4, (1., 1.), None,
                                   np.ones((90, 160, 3), dtype=np.uint8), np.zeros(1600, np.int16))

            def send(self, p1, p2):
                if p2:
                    raise AssertionError("P2 must be a CPU")
                self.t += 1

        torch.set_num_threads(1)
        model = Policy(Shape(64, 2)).eval()
        args = SimpleNamespace(seeds=[1, 2, 3, 4, 5], game=None, timeout=1, parallel=2,
                               greedy=False, seat=1)
        with patch.object(evaluate, "Game", StubGame), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            rows = evaluate.evaluate(model, Match(opponent="cpu"), args, root)
            self.assertEqual([r["decisions"] for r in rows], [2, 3, 1, 2, 3])
            self.assertEqual([g.seed for g in StubGame.opened], [5, 4])
            args.seeds = [1, 2, 99, 3, 4]
            rows = evaluate.evaluate(model, Match(opponent="cpu"), args, root)
            self.assertEqual(evaluate.summary(rows)["failures"], 3)
            self.assertIn("TimeoutError", rows[2]["error"])
            self.assertEqual(len(json.loads((root / "games.json").read_text())), 5)


if __name__ == "__main__":
    unittest.main()
