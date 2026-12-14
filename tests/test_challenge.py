"""Exercise the challenge CLI using only temporary synthetic games and diagnostics."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import challenge


def audit_line(event, lane, winner, finish):
    players = []
    for i, pal in enumerate((12, 10)):
        v = [0] * 60
        if i == 0:
            v[59] = -1
        else:
            v[5], v[35], v[44], v[21] = 1053954, 4096, 102, 10
            v[11], v[42], v[56], v[59] = 10, 8, 9, 1
        life = 1000 if not winner or winner == i+1 else (0 if finish == 1 else 500)
        players.append(dict(vars=v, life=life, max=1000, pal=pal, ai=8*i))
    row = dict(event=event, lane=lane, winner=winner, finish=finish, players=players,
               frames=12 if finish else 0, wins=[0, 0], round=1, time=0 if finish else 599)
    return "ARENA_AUDIT " + json.dumps(row)


class FakeGame:
    def __init__(self, root, match, seed, hidden, timeout, log, lanes, *, seeds, audit):
        assert seed == 7101 and lanes == 3 and seeds == [7101, 7102, 7103] and hidden and audit
        self.lanes = ["one", "two", "three"]
        self.proc = Mock(pid=123)
        self.setup = dict(profile=match.rival, color=match.color2)
        rows = [audit_line("start", lane, 0, 0) for lane in range(lanes)]
        for lane, winner, finish in [(1, 2, 3), (0, 1, 1), (2, 0, 4)]:
            rows.extend(audit_line(event, lane, winner, finish) for event in ("finish", "end"))
        log.write_text("\n".join(rows), encoding="utf8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class ChallengeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "results"
        self.weights = self.root / "test.pt"
        self.weights.write_bytes(b"dummy")
        for f in (challenge.FIGHTERS["dantes"], challenge.Match.stage, "save/config.json",
                  "external/script/main.lua"):
            path = self.root / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        self.argv = ["--weights", str(self.weights), "--seeds", "7101", "7102", "7103",
                     "--game", str(self.root), "--out", str(self.out), "--rounds", "1"]
        self.batch = dict(keys=np.array([[128, 0], [16, 0], [16, 16]], dtype=np.uint16),
                          results=[dict(winner=w, frames=12, decisions=2, first_rgb="d"*64, end=hp)
                                   for w, hp in [(1, [1., 0.]), (2, [.5, 1.]), (0, [1., 1.])]])
        self.stub = Mock()
        self.stub.run.return_value = self.batch

    def invoke(self, *extra):
        with (patch.object(challenge, "ENGINE", self.weights), patch.object(challenge, "Game", FakeGame),
              patch.object(challenge, "import_module", return_value=self.stub), redirect_stdout(StringIO())):
            challenge.main(self.argv + list(extra))

    def report(self):
        return json.loads((self.out / "report.json").read_text(encoding="utf8"))

    def test_report_counts_and_raw_keys(self):
        self.invoke()
        report = self.report()
        self.assertTrue(report["complete"])
        self.assertEqual(report["seeds"], [7101, 7102, 7103])
        self.assertEqual([r["outcome"] for r in report["results"]], [1, -1, 0])
        self.assertEqual(report["summary"], dict(requested=3, failures=0, wins=1, losses=1, draws=1,
                         win_rate=1/3, match_points=.5, rounds=3, ko_wins=1, ko_losses=0,
                         time_wins=0, time_losses=1, double_ko=0, time_draws=1))
        np.testing.assert_array_equal(np.load(self.out / "keys.npy"), self.batch["keys"])
        self.assertEqual(report["hashes"]["weights"], challenge.digest(self.weights))
        self.stub.load_policy.assert_called_once_with(self.weights.resolve(), "cpu")
        self.stub.run.assert_called_once_with(["one", "two", "three"], self.stub.load_policy.return_value,
                                              "model", report["seeds"], max_steps=None, train=False)
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_validation_error_retains_all_seeds_and_never_promotes_unverified_win(self):
        self.batch["results"][1]["winner"] = 1
        self.batch["results"][0]["end"] = [0., 1.]
        with self.assertRaises(ValueError):
            self.invoke("--mode", "base")
        report = self.report()
        self.assertFalse(report["complete"])
        self.assertEqual(report["summary"]["failures"], 2)
        self.assertEqual(report["summary"]["wins"], 0)
        self.assertEqual(report["summary"]["draws"], 1)
        self.assertEqual([r["seed"] for r in report["results"]], report["seeds"])
        self.assertTrue((self.out / "policy.json").is_file())

    def test_failed_batch_and_idle_controls(self):
        self.stub.run.side_effect = TimeoutError("test only")
        with self.assertRaises(TimeoutError):
            self.invoke("--mode", "idle", "--max-steps", "1")
        self.assertEqual(self.report()["summary"]["failures"], 3)
        self.assertIn("TimeoutError", self.report()["error"])
        val = challenge.arguments(self.argv + ["--mode", "idle"])
        with self.assertRaisesRegex(ValueError, "controller"):
            challenge.verify(self.batch["results"][0], dict(winner=1, frames=12, lane=0, life=[1., 0.]),
                             self.batch["keys"][0], val, 0)

    def test_swapping_seat_and_enemy_preserves_profiles(self):
        for name in challenge.FIGHTERS:
            args = challenge.arguments(self.argv + ["--seat", "2", "--enemy", name, "--actor-color", "11"])
            m = challenge.matchup(args)
            self.assertEqual(m.p1, challenge.FIGHTERS[name])
            self.assertEqual((m.p2, m.color2, m.sides), (challenge.FIGHTERS["dantes"], 11, (1,)))
            self.assertEqual((m.rival, m.color1), ("dantes-top", 10) if name == "dantes" else ("nanaya", 12))
        challenge12 = challenge.matchup(challenge.arguments(self.argv + ["--enemy-color", "12"]))
        self.assertEqual(challenge12.rival, "dantes-challenge")
        for invalid in (["--seeds", "5", "5"], ["--enemy-color", "1"], ["--max-steps", "0"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                challenge.arguments(self.argv + invalid)


if __name__ == "__main__":
    unittest.main()
