"""Synthetic logs exercise the worker protocol without any game files."""
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from arena.audit import read_audit
from arena.game import Match

DANTES = "chars/Rival/dantes_eden-mix.def"
TOP = Match(DANTES, DANTES, opponent="cpu", level=8, color1=12, color2=11, rival="dantes-top")


def player(pal, cpu, round_no):
    v = [0] * 60
    v[59] = 1 if cpu else -1
    if pal == 12:
        v[5], v[35], v[44], v[21] = 1069570, 9472, 323, -1
        v[45] = v[46] = 9999
    else:
        v[5], v[35], v[44], v[21] = 1053954, 4096 if round_no == 1 else 4352, 102, 10
        v[11] = 10
    v[42], v[56] = 8, 9
    return dict(ai=8 if cpu else 0, pal=pal, life=1200, max=1200, vars=v)


def fixture(winners=(1,), lane=0, rival_pal=11):
    rows, wins = [], [0, 0]
    drawn = False
    for n, winner in enumerate(winners, 1):
        start = dict(lane=lane, event="start", round=n, frames=(n-1)*800, time=599,
                     winner=0, finish=0, wins=wins.copy(),
                     players=[player(12, False, n), player(rival_pal, True, n)])
        finish = deepcopy(start)
        finish.update(event="finish", time=0, frames=n*800, winner=winner, finish=3 if winner else 4)
        if winner:
            wins[winner-1] += 1
            finish["players"][2-winner]["life"] = 900
        elif drawn:
            wins = [x+1 for x in wins]
        else:
            drawn = True
        rows.extend([start, finish])
    end = deepcopy(finish)
    end["event"] = "end"
    if len(winners) > 1:
        end["wins"] = wins
    return rows + [end]


def parse(rows, match=TOP, lanes=1):
    data = b"\xff engine chatter\n" + b"".join(
        b"ARENA_AUDIT " + json.dumps(r).encode() + b"\r\n" for r in rows)
    log = Mock(spec=Path)
    log.open.return_value = io.BytesIO(data)
    return read_audit(log, match, lanes)


class AuditTest(unittest.TestCase):
    def test_interleaved_zero_counter_single_round_and_timeout_tie(self):
        a, b = fixture((2,), 0), fixture((0,), 1)
        result = parse([b[0], *a[:2], *b[1:], a[-1]], lanes=2)
        self.assertEqual([m["winner"] for m in result], [2, 0])
        self.assertEqual(result[0]["wins"], [0, 0])
        self.assertEqual(result[0]["rounds"][0]["life"], [.75, 1.])
        self.assertEqual(result[1]["rounds"][0]["finish"], 4)

    def test_multi_round_awake_and_late_end_life(self):
        rows = fixture((1, 2, 1), rival_pal=10)
        rows[1]["players"][1]["vars"][35] |= 256
        rows[-1]["players"][1]["life"] = 1200  # Post-fight recovery.
        match = replace(TOP, rounds=2, color2=10)
        result, = parse(rows, match)
        self.assertEqual(result["wins"], [2, 1])
        self.assertEqual(result["winner"], 1)
        self.assertEqual([r["awake"] for r in result["rounds"]], [False, True, True])
        self.assertEqual(result["rounds"][-1]["life"], [1., .75])
        rows[2]["players"][1]["vars"][35] &= ~256
        with self.assertRaisesRegex(ValueError, "awakening"):
            parse(rows, match)

    def test_after_free_draw_both_sides_can_score(self):
        rows = fixture((1, 0, 0))
        result, = parse(rows, replace(TOP, rounds=2))
        self.assertEqual(result["wins"], [2, 1])
        self.assertEqual(result["winner"], 1)
        self.assertEqual(result["rounds"][-1]["winner"], 0)

    def test_challenge_swapped_seats_and_ko(self):
        rows = fixture((1,), rival_pal=12)
        for row in rows:
            row["players"].reverse()
            if row["event"] != "start":
                row.update(finish=1, time=100)
                row["players"][0]["life"] = 1200
                row["players"][1]["life"] = 0
        match = replace(TOP, opponent="cpu-p1", color2=12, rival="dantes-challenge")
        result, = parse(rows, match)
        self.assertTrue(result["rounds"][0]["awake"])
        self.assertEqual(result["winner"], 1)
        for idx in (5, 21, 35, 44, 45, 46, 56, 59):
            broken = deepcopy(rows)
            broken[0]["players"][0]["vars"][idx] = 0
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                parse(broken, match)

    def test_nanaya_character_switch_required(self):
        rows = fixture((2,))
        for row in rows:
            v = [0]*60
            v[59] = 1
            row["players"][1]["vars"] = v
        for filename in ("SU-Shiki 1.1.def", "Thunder-Akatsuki 1.1.def"):
            match = replace(TOP, p2="chars/"+filename, rival="nanaya")
            self.assertEqual(parse(rows, match)[0]["winner"], 2)
            bad = deepcopy(rows)
            bad[0]["players"][1]["vars"][59] = 0
            with self.assertRaisesRegex(ValueError, "Nanaya"):
                parse(bad, match)

    def test_reject_bad_profiles_events_and_results(self):
        rows = fixture((1, 2, 2))
        match = replace(TOP, rounds=2)
        for path, value in [
            ((0, "players", 0, "ai"), 8), ((0, "players", 0, "vars", 59), 1),
            ((1, "players", 1, "ai"), 0), ((1, "players", 1, "vars", 59), -1),
            ((0, "players", 1, "pal"), 10), ((0, "players", 1, "vars", 56), 8),
            ((0, "players", 1, "vars", 5), 0), ((0, "players", 1, "vars", 11), 0),
            ((0, "players", 1, "vars", 42), 0), ((0, "players", 1, "vars", 44), 0),
            ((0, "players", 1, "vars", 21), 0), ((0, "players", 1, "vars", 45), 1),
            ((0, "players", 0, "life"), -1), ((0, "players", 1, "max"), 0),
            ((0, "players", 1, "vars"), [1]), ((0, "frames"), 4), ((1, "lane"), 1),
            ((1, "time"), 5), ((1, "winner"), 2), ((2, "round"), 3), ((2, "wins"), [0, 0]),
            ((3, "event"), "start"), ((-1, "winner"), 1), ((-1, "wins"), [2, 1]),
            ((-1, "finish"), 4), ((-1, "frames"), 9), ((-1, "event"), "finish"),
        ]:
            damaged = deepcopy(rows)
            current = damaged
            for k in path[:-1]:
                current = current[k]
            current[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                parse(damaged, match)
        for bad in (rows[:-1], rows + rows, rows[1:], [], [{}]):
            with self.assertRaises(ValueError):
                parse(bad, match)
        with self.assertRaises(ValueError):
            parse(rows, match, lanes=2)


if __name__ == "__main__":
    unittest.main()
