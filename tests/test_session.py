import sys
import unittest
from unittest.mock import patch
from dataclasses import asdict

from arena.game import Match
from arena.credit import Credit

from arena.__main__ import options, settings


class SessionSettings(unittest.TestCase):
    def parse(self, *args, saved=None):
        with patch.object(sys, "argv", ["arena", "train", *args]):
            args = options()
        config, match = settings(args, saved)
        return args, config, match

    def test_hundred_concurrent_matches(self):
        args, cfg, match = self.parse("--workers", "100", "--preview", "--record",
                                      "--width", "192", "--seconds", "20", "--lanes", "20", "--chunk", "2")
        self.assertEqual(cfg["workers"], 100)
        self.assertEqual(match.sides, (0, 1))
        self.assertTrue(args.preview and args.record)
        self.assertEqual(args.lanes, 20)
        self.assertEqual(cfg["chunk"], 2)
        restored, next_cfg, _ = self.parse("--resume", saved={"config": cfg})
        self.assertEqual(next_cfg, cfg)
        self.assertEqual(restored.lanes, 20)
        with self.assertRaises(ValueError):
            self.parse("--resume", "--workers", "4", saved={"config": cfg})

    def test_explicit_values_survive(self):
        args, cfg, match = self.parse("--workers", "101", "--chunk", "257", "--epochs", "4",
                                      "--updates", "302", "--lanes", "9", "--repeat", "7", "--level", "8")
        self.assertEqual((cfg["workers"], cfg["chunk"], cfg["epochs"]), (101, 257, 4))
        self.assertEqual((args.updates, args.lanes, match.repeat, match.level), (302, 9, 7, 8))

    def test_legacy_session_and_new_controls(self):
        _, base, _ = self.parse("--workers", "100", "--chunk", "2")
        del base["credit"]
        _, recovered, _ = self.parse("--resume", saved={"config": base})
        self.assertEqual(recovered["credit"], asdict(Credit()))
        self.assertEqual(recovered["chunk"], 2)
        args, cfg, _ = self.parse("--method", "temporal", "--workers", "100", "--lanes", "20",
                                  "--chunk", "16", "--replay-games", "8", "--noise", "0")
        self.assertEqual((args.lanes, cfg["workers"], cfg["chunk"]), (20, 100, 16))
        self.assertEqual((cfg["credit"]["replay_games"], cfg["credit"]["noise"]), (8, 0.))
        self.assertEqual(Match(opponent="human-p2").sides, (0,))
        self.assertEqual(Match(opponent="human").sides, (1,))
        with self.assertRaises(ValueError):
            self.parse("--method", "temporal", "--workers", "3", "--opponent", "both")
        with self.assertRaises(ValueError):
            self.parse("--method", "outcome", "--noise", "1.2")

    def test_invalid_session(self):
        for key in ("--lanes", "--workers", "--epochs", "--chunk", "--updates"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.parse(key, "0")


if __name__ == "__main__":
    unittest.main()
