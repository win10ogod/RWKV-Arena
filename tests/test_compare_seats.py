"""Synthetic reports only. No engine or checkpoint is opened."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import compare_seats
import evaluate


def fixture(seat, outcomes):
    seeds = list(range(81, 81 + len(outcomes[0])))
    models = []
    for index, results in enumerate(outcomes):
        rows = []
        for i, (seed, result) in enumerate(zip(seeds, results, strict=True)):
            winner = 0 if result == 0 else seat if result == 1 else 3 - seat
            end = [.75, .75] if winner == 0 else [1., .5] if winner == 1 else [.5, 1.]
            rows.append(dict(seed=seed, seat=seat, winner=winner, end=end, start=[1., 1.],
                             hp_delta=.5 * result, score=1.5 * result, outcome=result,
                             first_rgb=f"{seed * 10 + seat:064x}", worker=i % 2,
                             frames=31, decisions=8))
        models.append(dict(sha256=str(index) * 64, iteration=index, games=rows,
                           summary=evaluate.summary(rows)))
    stats = evaluate.paired(*(m["games"] for m in models))
    return dict(complete=True, models=models, paired=[dict(candidate=1, **stats)],
                match=dict(p1="A.def", p2="B.def", stage="C.def", width=192, seconds=6,
                           level=4, repeat=4, opponent="cpu" if seat == 1 else "cpu-p1"),
                sampler="cpu-generator-per-seed", hashes={"engine": "e"*64},
                device="cpu", timeout=120., parallel=2, seat=seat, seeds=seeds,
                platform="fixture", torch="fixture")


class SeatComparison(unittest.TestCase):
    def test_swapped_effects_cancel_within_seed(self):
        a = fixture(1, [[-1, 0, 1], [1, 1, 0]])
        b = fixture(2, [[1, 1, 0], [-1, 0, 1]])
        result = compare_seats.compare(a, b)
        # Treating the six games as independent would give a nonzero interval.
        self.assertEqual(result["bootstrap"]["pairs"], 3)
        for metric in result["paired"].values():
            self.assertEqual(metric, {"estimate": 0., "ci95": [0., 0.]})
        for model in ("baseline", "candidate"):
            stats = result[model]["overall"]
            self.assertEqual((stats["wins"], stats["draws"], stats["losses"]), (3, 2, 1))

    def test_draw_half_point_and_two_seed_interval(self):
        a = fixture(1, [[-1, 0], [1, 0]])
        b = fixture(2, [[-1, 1], [0, -1]])
        result = compare_seats.compare(a, b)
        self.assertEqual(result, compare_seats.compare(a, b))
        self.assertEqual(result["candidate"]["overall"]["match_points"], .5)
        self.assertEqual(result["paired"]["match_points_delta"],
                         {"estimate": .125, "ci95": [-.5, .75]})
        self.assertEqual(result["paired"]["hp_delta_change"],
                         {"estimate": .125, "ci95": [-.5, .75]})

    def test_rejects_different_conditions_or_bad_records(self):
        a = fixture(1, [[-1, 0], [1, 0]])
        b = fixture(2, [[-1, 1], [0, -1]])
        row = ("models", 1, "games", 0)
        for path, bad in [
            (("complete",), False), (("seat",), 1), (("seeds",), [82, 81]),
            (("seeds",), [81, 81]), (("match", "opponent"), "cpu"),
            (("match", "p2"), "Z.def"), (("match", "seconds"), 10),
            (("hashes", "engine"), "f"*64), (("sampler",), "greedy"),
            (("models", 0, "sha256"), "b"*64), (("models", 1, "iteration"), 7),
            (("models", 0, "games"), []), (("models", 0, "summary", "failures"), 1),
            (row + ("first_rgb",), "c"*64), (row + ("winner",), 1),
            (row + ("decisions",), 0), (row + ("seat",), 1), (row + ("score",), -1.),
            (row + ("end",), [0., float("nan")]), (row + ("hp_delta",), float("inf")),
            (row + ("error",), "timeout"), (row + ("seed",), 82),
        ]:
            with self.subTest(path=path, value=bad):
                changed = deepcopy(b)
                target = changed
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = bad
                with self.assertRaises(ValueError):
                    compare_seats.compare(a, changed)

    def test_cli_invalid_pair_creates_no_file(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            a, b, out = (Path(tmp) / name for name in ("p1.json", "p2.json", "combined.json"))
            a.write_text(json.dumps(fixture(1, [[0, 0], [1, -1]])))
            b.write_text(a.read_text())
            args = ["--p1", str(a), "--p2", str(b), "--output", str(out)]
            with self.assertRaises(SystemExit):
                compare_seats.main(args)
            self.assertFalse(out.exists())
            b.write_text(json.dumps(fixture(2, [[1, -1], [0, 0]])))
            compare_seats.main(args)
            self.assertEqual(json.loads(out.read_text())["baseline"]["overall"]["requested"], 4)
            with self.assertRaises(SystemExit):
                compare_seats.main(args)


if __name__ == "__main__":
    unittest.main()
