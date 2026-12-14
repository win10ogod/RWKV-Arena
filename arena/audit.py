"""Validate a single Quick VS match per lane using the engine's stderr evidence."""
import json
from pathlib import Path

from .game import Match

# Ikemen's FinishType. A zero life bar alone does not establish KO.
KO, DKO, TIME, TIME_DRAW = 1, 2, 3, 4
_DANTES = "dantes_eden-mix.def"
_NANAYA = {"su-shiki 1.1.def", "thunder-akatsuki 1.1.def"}
_PROFILE_MASK = 256 | 512 | 1024 | 4096 | 1048576
_ENHANCEMENTS = 512 | 1024 | 2048 | 4096 | 8192


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value):
    return type(value) is int


def _check_rival(row, profile, name, player):
    """Check the actual CNS state separately from the requested CLI AI level."""
    v = player["vars"]
    if profile == "nanaya":
        _require(name in _NANAYA and v[59] == 1, "Nanaya author AI is off or mismatched")
        _require(v[18] == v[19] == 0, "unexpected Nanaya AI switches")
        return False
    if profile == "stock":
        return False
    _require(name == _DANTES and player["ai"] == 8 and v[59] == 1 and v[56] == 9,
             "Dantes requires engine AI 8, active author AI and internal level 9")
    _require(v[42] == 8, "incorrect Dantes shield frequency")
    awake = bool(v[35] & 256)
    if profile == "dantes-top":
        _require(player["pal"] in (10, 11) and v[11] == v[21] == 10 and v[44] == 102
                 and v[45] == v[46] == 0, "Dantes top profile mismatch")
        _require(v[5] & _PROFILE_MASK == (256 | 1024 | 4096 | 1048576)
                 and v[35] & _ENHANCEMENTS == 4096, "Dantes top flags mismatch")
        # Awakening may already have been set at the first round's finish.
        if row["event"] == "start":
            _require(awake == (row["round"] >= 2), "incorrect Dantes awakening at round start")
    else:
        # v1.3b 12P applies its own switches, including clearing the IKEMEN bit.
        _require(profile == "dantes-challenge" and player["pal"] == 12 and v[21] == -1
                 and v[44] == 323 and v[45] == 9999, "Dantes challenge profile mismatch")
        _require(awake and v[5] & _PROFILE_MASK == (512 | 4096 | 1048576)
                 and v[35] & _ENHANCEMENTS == (1024 | 8192), "Dantes challenge flags mismatch")
        if row["event"] == "start":
            _require(v[46] == 9999, "Dantes challenge armor did not initialize")
    return awake


def _check_event(row, match):
    _require(row["event"] in ("start", "finish", "end"), "unknown audit event")
    for key in ("round", "frames", "finish", "winner", "time"):
        _require(_integer(row[key]) and row[key] >= 0, f"invalid {key}")
    _require(row["winner"] in (0, 1, 2), "invalid winning seat")
    _require(isinstance(row["wins"], list) and len(row["wins"]) == 2
             and all(_integer(n) and 0 <= n <= match.rounds for n in row["wins"]), "invalid wins")
    _require(isinstance(row["players"], list) and len(row["players"]) == 2, "expected two players")
    cpu = {"cpu": 1, "cpu-p1": 0}.get(match.opponent)
    _require(cpu is not None or match.rival == "stock", "rival requires a CPU seat")
    awake = False
    for i, player in enumerate(row["players"]):
        name = (match.p1, match.p2)[i].replace("\\", "/").split("/")[-1].casefold()
        color = (match.color1, match.color2)[i]
        _require(_integer(player["pal"]) and player["pal"] == color and 1 <= color <= 12,
                 f"P{i+1} palette mismatch")
        expected = match.level if i == cpu else 0
        _require(_integer(player["ai"]) and player["ai"] == expected, f"P{i+1} AI mismatch")
        _require(_integer(player["max"]) and _integer(player["life"]) and player["max"] > 0
                 and 0 <= player["life"] <= player["max"], f"P{i+1} invalid life")
        v = player["vars"]
        _require(isinstance(v, list) and len(v) == 60 and all(map(_integer, v)), "invalid CNS variables")
        if i == cpu:
            awake = _check_rival(row, match.rival, name, player)
        elif name == _DANTES:
            _require(v[59] == -1, "Dantes model seat must be in manual mode")
        elif name in _NANAYA or name == "noel aizome.def":
            _require(v[59] == 0, f"P{i+1} unexpected scripted AI")
    return awake


def _health(event):
    return [p["life"] / p["max"] for p in event["players"]]


def _match(events, match, lane):
    _require(len(events) >= 3 and len(events) % 2 == 1 and events[-1]["event"] == "end",
             "incomplete match or missing end")
    rounds, wins, draws, frames = [], [0, 0], 0, 0
    end = events[-1]
    for i in range(0, len(events)-1, 2):
        start, finish = events[i:i+2]
        number = len(rounds) + 1
        _require(max(wins) < match.rounds, "extra round after match victory")
        _require(start["event"] == "start" and finish["event"] == "finish"
                 and start["round"] == finish["round"] == number, "invalid round order")
        _require(start["wins"] == wins and start["winner"] == start["finish"] == 0,
                 "invalid round start or carry-over score")
        _require(start["frames"] == frames and finish["frames"] >= frames
                 and start["time"] >= finish["time"], "invalid frame or clock sequence")
        winner, kind = finish["winner"], finish["finish"]
        _require(kind in (KO, DKO, TIME, TIME_DRAW) and (winner == 0) == (kind in (DKO, TIME_DRAW)),
                 "invalid finish and winner combination")
        life = _health(finish)
        if kind in (TIME, TIME_DRAW):
            expected = 1 if life[0] > life[1] else 2 if life[1] > life[0] else 0
            _require(finish["time"] == 0 and winner == expected, "inconsistent timeout")
        before = wins.copy()
        if winner:
            wins[winner-1] += 1
        elif draws:
            # -draws 1: after the free draw the engine credits both sides.
            wins = [w + 1 for w in wins]
        else:
            draws += 1
        _require(finish["wins"] in (before, wins), "inconsistent score at finish")
        frames = finish["frames"]
        rounds.append(dict(round=number, winner=winner, finish=kind, time=finish["time"],
                           awake=start["awake"], life=life, start_life=_health(start),
                           frames=frames-start["frames"], start_frame=start["frames"]))
    _require(all(end[key] == finish[key] for key in ("round", "frames", "finish", "winner")),
             "end disagrees with the last round")
    if match.rounds == 1:
        # Hidden single-round workers emit end before Ikemen advances its win counters.
        _require(len(rounds) == 1 and end["wins"] in ([0, 0], wins), "incorrect single-round result")
        winner = end["winner"]
    else:
        _require(max(wins) == match.rounds and end["wins"] == wins, "incorrect final match score")
        winner = 1 if wins[0] > wins[1] else 2 if wins[1] > wins[0] else 0
    return dict(lane=lane, rounds=rounds, winner=winner, wins=end["wins"], frames=frames,
                finish=end["finish"], time=end["time"], life=_health(end))


def read_audit(log: Path, match: Match, lanes: int) -> list[dict]:
    """Return one result per lane in lane order, rejecting partial or conflicting evidence."""
    _require(_integer(lanes) and lanes > 0 and match.rounds > 0, "invalid lane or round count")
    events = [[] for _ in range(lanes)]
    with log.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.startswith(b"ARENA_AUDIT "):
                continue
            try:
                row = json.loads(raw[len(b"ARENA_AUDIT "):])
                lane = row["lane"]
                _require(_integer(lane) and 0 <= lane < lanes, "unknown lane")
                row["awake"] = _check_event(row, match)
                events[lane].append(row)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{log}:{number}: {exc}") from exc
    results = []
    for lane, rows in enumerate(events):
        try:
            results.append(_match(rows, match, lane))
        except ValueError as exc:
            raise ValueError(f"{log}: lane {lane}: {exc}") from exc
    return results
