"""Running a match: one call, one protocol, one result.

    from yamawake import RulebotAgent, TsumogiriAgent, run_match

    result = run_match([TsumogiriAgent(), RulebotAgent(), RulebotAgent(),
                        RulebotAgent()], walls=1000)
    print(result.table())

The protocol is fixed rather than passed piecemeal: `walls` wall matrices, each
played through four seat rotations (a 2v2 through two), with split draw queues, so a slot sees
every seat on identical walls and a seat's draws do not move when the seating
does. Everything needed to replay the match -- the wall base, the protocol and
each agent's identity -- comes back in the result.
"""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from yamawake.agents import LANE_SUZUME, describe_of
from yamawake.driver import HANCHAN, SINGLE_KYOKU, play_games
from yamawake.playstats import play_counts, ratio
from yamawake.rules import DEFAULT_RULE, rule_label
from yamawake.walls import (FRESH, blob_for_wall, fresh_wall_ids, matrix_blob, seeded_matrix,
                             standard_walls)

ROTATIONS = 4          # seat shifts per wall; a 2v2 needs only two (`_rotations`)
START_SCORE = 25_000   # every seat's score at the start of a game
# `MatchResult.play`, every seat (A1 only until 2026-10-30): riichi / call legal and taken, over decisions, then over kyoku.
A1_OPTION_KEYS = ("riichi_legal", "riichi_taken", "call_legal", "call_taken",
                  "riichi_legal_kyoku", "riichi_taken_kyoku", "call_legal_kyoku", "call_taken_kyoku")
# The standard evaluation walls (`walls.standard_walls()`): ids from wall_base 0,
# generated as needed (the first 5,000 are fingerprinted). A run takes the FIRST
# `walls`, so a 1,000-wall run is a prefix of a 5,000-wall one and
# the two compare directly; everything routine is measured there, so two results
# differ by their players and nothing else. `wall_base=FRESH` draws a set that
# has never been used, for a check that must not reuse these.


@dataclass
class SlotResult:
    """One seat-slot's standing over the match."""

    slot: int
    name: str
    avg_rank: float
    se: float
    avg_pt: float
    se_pt: float


@dataclass
class MatchResult:
    """Everything the match produced, and everything needed to repeat it."""

    slots: list[SlotResult]
    games: int
    protocol: dict
    agents: list[dict]
    scores: np.ndarray = field(repr=False)          # (games, 4) final points
    seat_of_slot: np.ndarray = field(repr=False)    # (games, 4) slot -> seat
    seconds: float = 0.0
    rule: Any = field(default=DEFAULT_RULE, repr=False)   # settles `sides`/`paired`
    # Single-kyoku matches only: {"win", "deal_in"}, (games, 4) bool by SEAT.
    kyoku: dict | None = field(default=None, repr=False)
    # With `play_stats`: `playstats.play_counts` and `A1_OPTION_KEYS`, (games, 4) by SEAT.
    play: dict | None = field(default=None, repr=False)
    # Per agent (`protocol["slot_agent"]` index), then the arena: [decisions, seconds].
    timing: list | None = None
    cpu_seconds: float = 0.0        # the whole process's CPU time over the match

    def _side_slots(self) -> list[list[int]]:
        """The slots of each side (agent), in first-slot order."""
        sa = self.protocol["slot_agent"]
        return [[j for j, k in enumerate(sa) if k == a] for a in dict.fromkeys(sa)]

    def _groups(self) -> list[list[int]]:
        """The slots of each table row: one per slot with four rotations,
        else the slots of each side."""
        if int(self.protocol["rotations"]) == ROTATIONS:
            return [[j] for j in range(4)]
        return self._side_slots()

    def play_stats(self) -> list[dict]:
        """Per slot (or side) play statistics, pooled per kyoku.

        `win`, `deal_in`, `call` and `riichi` are shares of kyoku;
        `avg_win` the mean kyoku delta of a won kyoku (honba and riichi
        sticks in, the seat's own stick paid) and `avg_deal` the mean ron
        payment of a kyoku dealt in (honba in, all a double ron paid, the
        seat's own stick not counted), as in `handstats`;
        `adj_eff` is `win * avg_win - deal_in * avg_deal`, points per kyoku.
        For every agent, `riichi_take` / `call_take` are the shares of its
        decisions with riichi / a call legal in which it took one, and
        `riichi_take_kyoku` / `call_take_kyoku` the shares of its kyoku with
        the option legal at least once in which it took it at least once.
        Each comes with its standard error over walls (`*_se`).

        Raises:
            ValueError: The match was not played with `play_stats`.
        """
        if self.play is None:
            raise ValueError("play_stats needs a match run with play_stats=True")
        rot = int(self.protocol["rotations"])
        walls = len(self.scores) // rot
        rows = np.arange(len(self.scores))

        def per_wall(key: str, js: list[int]) -> np.ndarray:
            v = sum(self.play[key][rows, self.seat_of_slot[:, j]] for j in js)
            return v.reshape(walls, rot).sum(1).astype(float)

        out = []
        for js in self._groups():
            c = {k: per_wall(k, js) for k in self.play}
            row = {"slot": js[0], "name": self.slots[js[0]].name}
            for key, (y, x) in {"win": ("win", "kyoku"), "deal_in": ("deal_in", "kyoku"),
                                "call": ("call", "kyoku"), "riichi": ("riichi", "kyoku"),
                                "avg_win": ("win_pts", "win"),
                                "avg_deal": ("deal_pts", "deal_in")}.items():
                row[key], row[f"{key}_se"] = ratio(c[y], c[x])
            row["adj_eff"], row["adj_eff_se"] = ratio(c["win_pts"] - c["deal_pts"], c["kyoku"])
            for key, (y, x) in {"riichi_take": ("riichi_taken", "riichi_legal"),
                                "call_take": ("call_taken", "call_legal"),
                                "riichi_take_kyoku": ("riichi_taken_kyoku", "riichi_legal_kyoku"),
                                "call_take_kyoku": ("call_taken_kyoku", "call_legal_kyoku")}.items():
                if c[x].sum() > 0:
                    row[key], row[f"{key}_se"] = ratio(c[y], c[x])
            out.append(row)
        return out

    def time_stats(self) -> list[dict]:
        """Each agent's decisions and time, then the arena's own.

        Agents: one row per distinct agent (`slot` its lowest slot). In-loop
        bots are timed in Rust and summed over threads (CPU time);
        observation-lane agents over their `act_batch` calls (wall-clock).
        The last row, `name` "arena" (`slot` None), is the arena's own
        time: the engine and the loop in Rust, summed over threads, and the
        Python side's turning rows into decisions.
        """
        if self.timing is None:
            return []
        sa = self.protocol["slot_agent"]
        out = []
        for a, (n, sec) in enumerate(self.timing[:-1]):
            j = sa.index(a)
            out.append({"slot": j, "name": self.slots[j].name, "decisions": int(n),
                        "seconds": float(sec), "ms_per_decision": 1e3 * sec / n if n else 0.0})
        out.append({"slot": None, "name": "arena", "decisions": 0,
                    "seconds": float(self.timing[-1][1]), "ms_per_decision": 0.0})
        return out

    def kyoku_stats(self) -> list[dict]:
        """Per slot (or side) outcome of a single-kyoku match.

        One kyoku's rank says little, so the kyoku is the unit here: `delta`
        is the mean final score minus 25,000 (riichi deposits included; a
        deposit still on the table when the kyoku ends in a draw is lost),
        `win` the share of kyoku the slot won (a `hora` by it) and `deal_in`
        the share it dealt into (the target of another seat's ron). Each
        comes with its standard error over walls (`*_se`). Rows follow
        `table`: one per slot with four rotations, else one per side.

        Raises:
            ValueError: The match was not played with `single_kyoku`.
        """
        if self.kyoku is None:
            raise ValueError("kyoku_stats needs a single_kyoku match")
        rot = int(self.protocol["rotations"])
        walls = len(self.scores) // rot
        rows = np.arange(len(self.scores))
        metrics = {"delta": self.scores - START_SCORE,
                   "win": self.kyoku["win"], "deal_in": self.kyoku["deal_in"]}
        out = []
        for js in self._groups():
            row = {"slot": js[0], "name": self.slots[js[0]].name}
            for key, metric in metrics.items():
                m = np.mean([metric[rows, self.seat_of_slot[:, j]] for j in js],
                            axis=0).reshape(walls, rot).mean(1)
                row[key] = float(m.mean())
                row[f"{key}_se"] = (float(m.std(ddof=1) / np.sqrt(walls))
                                    if walls > 1 else 0.0)
            out.append(row)
        return out

    def sides(self) -> list[SlotResult]:
        """One row per agent, pooling the slots it fills.

        A 2v2 runs two rotations, so a SIDE sees all four seats but neither of
        its two slots does: slot 0 sits at seats 0 and 1, slot 2 at 2 and 3.
        Their separate averages differ by seat luck alone and mean nothing on
        their own, so the side is the unit. `slot` is the agent's lowest slot.
        """
        rot = int(self.protocol["rotations"])
        walls = len(self.scores) // rot
        rows = np.arange(len(self.scores))
        order = _ranks(self.scores)
        pts = _pt_of(self.scores, self.rule)

        out = []
        for js in self._side_slots():
            per = []
            for metric in (order, pts):
                m = np.mean([metric[rows, self.seat_of_slot[:, j]] for j in js], axis=0)
                m = m.reshape(walls, rot).mean(1)
                per.append((float(m.mean()),
                            float(m.std(ddof=1) / np.sqrt(walls)) if walls > 1 else 0.0))
            out.append(SlotResult(js[0], self.slots[js[0]].name,
                                  per[0][0], per[0][1], per[1][0], per[1][1]))
        return out

    def rank_share(self, groups: list[list[int]] | None = None
                   ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """How often each side placed 1st, 2nd, 3rd and 4th.

        Pooled over the slots a side fills and the rotations, so the four
        shares of one side sum to 1. The standard error comes from the spread
        over walls, the unit the seating is balanced in.

        Args:
            groups: The slots of each row (default: each side's).

        Returns:
            `(names, share, se)` with `share` and `se` shaped (rows, 4).
        """
        rot = int(self.protocol["rotations"])
        walls = len(self.scores) // rot
        rows = np.arange(len(self.scores))
        order = _ranks(self.scores)
        names, share, se = [], [], []
        for js in groups or self._side_slots():
            got = np.stack([order[rows, self.seat_of_slot[:, j]] for j in js], axis=1)
            names.append(self.slots[js[0]].name)
            per_wall = np.stack(
                [(got == r).reshape(walls, rot * len(js)).mean(1) for r in (1, 2, 3, 4)],
                axis=1)                                  # (walls, 4)
            share.append(per_wall.mean(0))
            se.append(per_wall.std(0, ddof=1) / np.sqrt(walls) if walls > 1
                      else np.zeros(4))
        return names, np.stack(share), np.stack(se)

    def table(self) -> str:
        """The standings as a printable table, one row per slot (or side):
        the first table of `report.report`."""
        from yamawake.report import standings
        return standings(self)

    def paired(self, a: tuple[int, ...] = (0, 2),
               b: tuple[int, ...] = (1, 3)) -> dict:
        """Slots `a` minus slots `b`, paired inside each wall (D21).

        A 2v2 seats one side at slots 0 and 2 and the other at 1 and 3, and
        every wall is played through all its rotations, so within a wall the
        deal is the same for both sides and the luck cancels. The difference
        is therefore taken per wall, not per game, and the spread over walls
        is what the standard error is built from -- far tighter than comparing
        two separate matches' aggregates.

        Args:
            a: Slot indices of the challenger side.
            b: Slot indices of the other side.

        Returns:
            `{"rank", "rank_se", "pt", "pt_se", "walls"}`, plus `"delta"`,
            `"delta_se"` (kyoku point delta) for a single-kyoku match. A
            negative `rank` favours `a`, since rank 1 is first place.
        """
        rot = int(self.protocol["rotations"])
        rows = np.arange(len(self.scores))
        order = _ranks(self.scores)
        pts = _pt_of(self.scores, self.rule)
        walls = len(self.scores) // rot

        def side(metric, slots):
            per = [metric[rows, self.seat_of_slot[:, j]] for j in slots]
            return np.mean(per, axis=0).reshape(walls, rot).mean(1)

        out = {"walls": walls}
        metrics = [("rank", order), ("pt", pts)]
        if self.kyoku is not None:
            metrics.append(("delta", self.scores - START_SCORE))
        for key, metric in metrics:
            d = side(metric, a) - side(metric, b)
            out[key] = float(d.mean())
            out[f"{key}_se"] = float(d.std(ddof=1) / np.sqrt(walls)) if walls > 1 else 0.0
        return out

    def to_json(self) -> dict:
        """The result without the raw arrays, for a jsonl row.

        A single-kyoku match adds `kyoku_stats` (`kyoku_stats()`).
        """
        row = {"slots": [asdict(s) for s in self.slots], "games": self.games,
               "protocol": self.protocol, "agents": self.agents,
               "seconds": round(self.seconds, 1)}
        if self.kyoku is not None:
            row["kyoku_stats"] = self.kyoku_stats()
        if self.play is not None:
            row["play_stats"] = self.play_stats()
        if self.timing is not None:
            row["time_stats"] = self.time_stats()
        return row


def _slot_agents(players: list) -> tuple[list, list[int]]:
    """The distinct agents and each slot's index among them (one agent
    object may fill several slots)."""
    agents, slot_agent = [], []
    for s in players:
        if s not in agents:
            agents.append(s)
        slot_agent.append(agents.index(s))
    return agents, slot_agent


def _rotations(slot_agent: list[int]) -> int:
    """Seat shifts that produce a distinct game, for this seating.

    A 2v2 is `[A, B, A, B]`, which repeats after a shift of two: the same
    agent is back at every seat, and with split walls and deterministic agents
    the core replays the game bit for bit. Two rotations already give each
    SIDE all four seats, so the other two are pure cost -- a 2v2 over N walls
    is 2N hanchan, not 4N.

    Everything else takes all four. Self-play included: there every game is
    identical, and it is the four rotations that put each slot in every seat,
    which is what makes its `avg_rank` exactly 2.5.
    """
    if len(set(slot_agent)) == 1:
        return ROTATIONS
    if all(slot_agent[j] == slot_agent[(j + 2) % 4] for j in range(4)):
        return 2
    return ROTATIONS


@dataclass
class GamePlan:
    """One game of a match plan (`match_plan`).

    Attributes:
        wall: The wall's index in the match (0 .. walls - 1).
        rotation: The seat rotation: slot j sits at seat (j + rotation) % 4.
        seed: The core's game seed.
        seat_agent: The agent (an index into `MatchPlan.agents`) at each seat.
        seat_of_slot: Each slot's seat.
        wall_blob: The wall matrix the game is dealt from (`walls.blob_for_wall`).
    """

    wall: int
    rotation: int
    seed: int
    seat_agent: tuple[int, ...]
    seat_of_slot: list[int]
    wall_blob: bytes = field(repr=False)


@dataclass
class MatchPlan:
    """The games `run_match` plays, in its order (wall-major), to run them in parts of one's own: each game
    through `driver.play_games(seeds, seat_maps, agents, wall_blobs=...)` gives the scores `run_match` gets for it.

    Attributes:
        agents: The distinct agents (one agent object may fill several slots).
        slot_agent: Each slot's index in `agents`.
        seat_cycle: Rotations that give distinct games for this seating: 2 for a 2v2 (`[A, B, A, B]`), else 4.
        rotations: Games per wall: `seat_cycle`, or 1 with `rotate=False` (wall w at rotation w % seat_cycle).
        games: One `GamePlan` per game.
        protocol: The protocol keys `run_match` records for the walls and seating (`walls`, `rotations`,
            `slot_agent`, and `wall_base` or `wall_seed` / `wall_start`).
        wall_tag: The wall part of `run_match`'s log names (the wall base, or `s<seed>-<start>`).
    """

    agents: list
    slot_agent: list[int]
    seat_cycle: int
    rotations: int
    games: list[GamePlan]
    protocol: dict
    wall_tag: str

    def play_args(self, games: list[GamePlan] | None = None) -> dict:
        """`driver.play_games`' `seeds`, `seat_maps`, `agents` and `wall_blobs` for `games` (all by default)."""
        gs = self.games if games is None else games
        return {"seeds": [g.seed for g in gs], "seat_maps": [g.seat_agent for g in gs], "agents": self.agents,
                "wall_blobs": [g.wall_blob for g in gs]}


def match_plan(players: list, walls: int | None = None, wall_base: int | str | None = None,
               wall_seed: int | None = None, wall_start: int = 0, rotate: bool = True) -> MatchPlan:
    """The games of `run_match` with these players and walls, without playing them.

    Args:
        players: Four agents; slot j is `players[j]`.
        walls, wall_base, wall_seed, wall_start, rotate: As `run_match` (the standard set by default; `FRESH`
            draws a new base).

    Returns:
        A `MatchPlan`: the agents, the seating, and per game its wall, rotation, seed, seat map and wall blob.

    Raises:
        ValueError: Not four players, or a bad combination of the wall arguments.
    """
    if len(players) != 4:
        raise ValueError("a match takes exactly four players")
    agents, slot_agent = _slot_agents(players)
    std = standard_walls()
    walls = walls or std["default_walls"]
    if wall_seed is not None:
        if wall_base is not None:
            raise ValueError("pass wall_base or wall_seed, not both")
        idx = range(wall_start, wall_start + walls)
        blobs = [matrix_blob(seeded_matrix(wall_seed, i)) for i in idx]
        game_seed = [(wall_seed << 32) | i for i in idx]        # the core's u64 game seed
        walls_at, tag = {"wall_seed": wall_seed, "wall_start": wall_start}, f"s{wall_seed}-{wall_start}"
    elif wall_start:
        raise ValueError("wall_start needs wall_seed")
    else:
        if wall_base is None:
            base = std["wall_base"]
        elif wall_base == FRESH:
            base, _ = fresh_wall_ids(1)
        else:
            base = int(wall_base)
        blobs = [blob_for_wall(base + w) for w in range(walls)]
        game_seed = [base + w for w in range(walls)]
        walls_at, tag = {"wall_base": base}, base
    cycle = _rotations(slot_agent)
    games = [GamePlan(w, r, game_seed[w], tuple(slot_agent[(s - r) % 4] for s in range(4)),
                      [(j + r) % 4 for j in range(4)], blobs[w])
             for w in range(walls) for r in (range(cycle) if rotate else [w % cycle])]
    rotations = cycle if rotate else 1
    return MatchPlan(agents, slot_agent, cycle, rotations, games,
                     {"walls": walls, "rotations": rotations, "slot_agent": list(slot_agent), **walls_at}, tag)


def lineup(challenger, opponent, mode: str = "1v3") -> list:
    """The two standard seatings, as a `players` list.

    "1v3" is one challenger against three opponents; "2v2" seats them
    alternately, which halves the variance when both sides are models.
    """
    if mode == "1v3":
        return [challenger, opponent, opponent, opponent]
    if mode == "2v2":
        return [challenger, opponent, challenger, opponent]
    raise ValueError(f"mode must be 1v3 or 2v2, got {mode!r}")


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Each seat's final rank (1-4) per game; a tie goes to the lower seat."""
    return np.argsort(np.argsort(-scores + np.arange(4) * 1e-6, axis=1), axis=1) + 1


def _pt_of(scores: np.ndarray, rule) -> np.ndarray:
    """Settled points per seat (uma and oka applied)."""
    return np.array([rule.final_pt([int(x) for x in row]) for row in scores],
                    dtype=np.float64)


def run_match(players: list, walls: int | None = None,
              wall_base: int | str | None = None,
              wall_seed: int | None = None, wall_start: int = 0,
              split_wall: bool = True, rotate: bool = True, game_mode: int = HANCHAN,
              rule=None, flight: int = 256,
              record_logs: str | Path | None = None,
              out: str | Path | None = None,
              save_scores: str | Path | None = None, progress=None,
              single_kyoku: bool = False, play_stats: bool = False,
              game_rule: str = "tenhou", record_format: str = "records",
              karaten_in_hand: bool = False, record_compress: bool = True) -> MatchResult:
    """Play `walls` x 4 hanchan (x 2 for a 2v2) and return every slot's standing.

    Args:
        players: Four agents (`agents`); slot j is `players[j]`.
        walls: Wall matrices, each played through the four rotations (two
            for a 2v2); the
            standard set's count by default.
        wall_base: Which walls. The standard set by default
            (`walls.standard_walls()`), a recorded base to replay one, or
            `FRESH` to draw a new set.
        wall_seed: Play seeded walls instead (`walls.seeded_matrix`): walls
            `wall_start` .. `wall_start + walls - 1` of this seed. A later run
            with `wall_start` = the walls played so far adds new walls of the
            same seed. Excludes `wall_base`; the protocol then records
            `wall_seed` and `wall_start` in place of `wall_base`.
        wall_start: First wall index of `wall_seed` (0 by default).
        split_wall: Per-seat fixed draw queues.
        rotate: Play every wall through all its rotations (the duplicate
            protocol). False plays each wall once, at rotation `w % n` for
            wall `w` (n = the rotations it would get), so the games are
            independent and the seating still cycles evenly over the walls;
            the protocol then records `rotations` 1, `rotate` False and that
            `seat_cycle` n, and standard errors are over games.
        game_mode: 2 hanchan, 1 east-only, 0 a single kyoku (`single_kyoku`).
        rule: Uma/oka rule (`rules.UmaRule`; anything with `final_pt`),
            `rules.DEFAULT_RULE` by default.
        flight: Games in flight in the core.
        record_logs: Write every game to this directory, as `record_format`
            says, with the agents' names in `start_game`.
        record_format: `"records"` (the default since 0.21.0): the games as
            one records directory (`yamawake.records`, `docs/records.md`) at
            `record_logs`, which must be new or empty; its meta holds the
            protocol and the agents, and suzume's decisions go to
            `suzume_traces.json` (per game, as for mjai). `"mjai"`: every game
            as `<dir>/<id>.json.gz` in the corpus format; games with a
            suzume player also get `<id>.suzume.json`: `[mjai log index,
            seat, deciding rule]` per suzume decision.
        record_compress: The records' arrays in one deflated `arrays.npz`
            (the default); False writes one `.npy` each, to memory-map.
            Records only.
        out: Append the result (without the raw arrays) to this jsonl.
        save_scores: Write the raw `scores` and `seat_of_slot` to this `.npz`.
            The jsonl keeps aggregates only, so without this any later question
            about the games -- a rank distribution, a different split -- costs
            the whole match again. A single-kyoku match adds `win` and
            `deal_in` (by seat, like `scores`).
        single_kyoku: Every game is one kyoku and nothing else: East 1,
            honba 0, no deposits, 25,000 each, seat 0 dealing, and the game
            ends with that kyoku whatever the result (riichienv's game mode
            0; `game_mode=0` means the same). The kyoku is played on the
            wall East 1 of a hanchan gets, with the same rotations, so it is
            exactly a hanchan's first kyoku free of placement effects later
            on. `scores` holds the kyoku's final scores (delta = score -
            25,000), the result adds who won and who dealt in
            (`MatchResult.kyoku`, also saved by `save_scores`), and `table`,
            the jsonl row and `paired` report the kyoku delta and win /
            deal-in rates (`MatchResult.kyoku_stats`).
        play_stats: Also gather the play statistics (win, deal-in, call and
            riichi rates, hand points; `MatchResult.play_stats`). They are
            read from the games' logs, which costs some speed.
        progress: Optional `progress(games_done, games_total, decisions)`,
            called as the games advance (`driver.play_games`); nothing is
            printed without it.
        game_rule: The table rule the games are played by, `"tenhou"`
            (default) or `"mjsoul"` (`rules.GAME_RULES`); recorded as the
            protocol's `game_rule`. The settlement is `rule` either way.
        karaten_in_hand: Count a wait on the fifth copy of a tile type held
            four times in the hand as tenpai (riichi and the exhaustive-draw
            tenpai). Off by default, as in Mahjong Soul; every other
            karaten is tenpai either way. Recorded in the protocol when on.

    Returns:
        A `MatchResult`.
    """
    if len(players) != 4:
        raise ValueError("a match takes exactly four players")
    if single_kyoku and game_mode not in (HANCHAN, SINGLE_KYOKU):
        raise ValueError(f"single_kyoku plays game mode {SINGLE_KYOKU}; "
                         f"got game_mode={game_mode}")
    single_kyoku = single_kyoku or game_mode == SINGLE_KYOKU
    if single_kyoku:
        game_mode = SINGLE_KYOKU
    rule = rule or DEFAULT_RULE
    if record_format not in ("mjai", "records"):
        raise ValueError(f"record_format is mjai or records, got {record_format!r}")
    if not record_compress and record_format != "records":
        raise ValueError("record_compress=False is for record_format='records' (mjai logs are gzipped)")
    if record_format == "records" and record_logs is not None and Path(record_logs).exists() \
            and any(Path(record_logs).iterdir()):
        raise FileExistsError(f"{record_logs} is not empty")       # before playing, not after

    plan = match_plan(players, walls, wall_base, wall_seed, wall_start, rotate)
    agents, walls, rotations, cycle = plan.agents, plan.protocol["walls"], plan.rotations, plan.seat_cycle
    seeds = [g.seed for g in plan.games]
    maps = [g.seat_agent for g in plan.games]
    game_blobs = [g.wall_blob for g in plan.games]
    seat_of_slot = [g.seat_of_slot for g in plan.games]

    t0, c0 = time.time(), time.process_time()
    timing = [[0, 0.0] for _ in range(len(agents) + 1)]     # agents, then the arena
    has_suzume = any(getattr(a, "lane", None) == LANE_SUZUME for a in agents)
    traces: list | None = [] if record_logs is not None and has_suzume else None
    counts: list[dict] = []         # play_counts per flight, so no log is held for them
    options: list | None = [] if play_stats else None   # riichi / call options per game and seat
    scores, logs = play_games(seeds, maps, agents, wall_blobs=game_blobs,
                              split_wall=split_wall, game_mode=game_mode,
                              flight=flight,
                              want_logs=record_logs is not None or single_kyoku,
                              progress=progress, traces=traces, timing=timing,
                              on_logs=(lambda ls: counts.append(play_counts(ls))) if play_stats else None,
                              a1_options=options, game_rule=game_rule, karaten_in_hand=karaten_in_hand)
    seconds, cpu_seconds = time.time() - t0, time.process_time() - c0

    scores = np.array(scores, dtype=np.int64)                 # (games, 4) by SEAT
    seat_of_slot = np.array(seat_of_slot, dtype=np.int64)     # (games, 4) slot -> seat
    pts = _pt_of(scores, rule)
    order = _ranks(scores)
    slots = []
    for j in range(4):
        seat = seat_of_slot[:, j]
        rows = np.arange(len(scores))
        rank = order[rows, seat].reshape(walls, rotations).mean(1)
        pt = pts[rows, seat].reshape(walls, rotations).mean(1)
        se = float(rank.std(ddof=1) / np.sqrt(walls)) if walls > 1 else 0.0
        se_pt = float(pt.std(ddof=1) / np.sqrt(walls)) if walls > 1 else 0.0
        slots.append(SlotResult(j, describe_of(players[j]).get("name", f"slot{j}"),
                                float(rank.mean()), se, float(pt.mean()), se_pt))

    protocol = {**plan.protocol, "split_wall": split_wall, "game_mode": game_mode, "rule": rule_label(rule),
                "game_rule": game_rule}
    if karaten_in_hand:
        protocol["karaten_in_hand"] = True
    if not rotate:
        protocol.update(rotate=False, seat_cycle=cycle)
    kyoku = None
    if single_kyoku:
        protocol["single_kyoku"] = True
        kyoku = _kyoku_outcomes(logs)
    result = MatchResult(slots, len(scores), protocol,
                         [describe_of(s) for s in players], scores, seat_of_slot,
                         seconds, rule, kyoku,
                         {**{k: np.concatenate([c[k] for c in counts]) for k in counts[0]},
                          **dict(zip(A1_OPTION_KEYS, np.array(options, dtype=np.int64).transpose(2, 0, 1)))}
                         if play_stats else None, timing, cpu_seconds)
    if record_logs is not None and record_format == "records":
        _write_records(Path(record_logs), logs, scores, seat_of_slot, players, result, traces, record_compress)
    elif record_logs is not None:
        _write_logs(Path(record_logs), logs, seat_of_slot, players, plan.wall_tag, traces)
    if save_scores is not None:
        Path(save_scores).parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_scores, scores=scores, seat_of_slot=seat_of_slot,
                 protocol=json.dumps(protocol),
                 agents=json.dumps(result.agents), **(kyoku or {}))
    if out is not None:
        with open(out, "a") as f:
            f.write(json.dumps(result.to_json()) + "\n")
    return result


def _kyoku_outcomes(logs: list[list[str]]) -> dict[str, np.ndarray]:
    """Who won and who dealt in, per game and seat, from single-kyoku logs.

    Also checks every game was exactly the one kyoku the mode promises.

    Returns:
        `{"win", "deal_in"}`, each (games, 4) bool by seat. A double ron
        marks both winners; a tsumo marks no one as dealing in.

    Raises:
        RuntimeError: A game is not one kyoku of East 1, honba 0, no
            deposits, 25,000 each, seat 0 dealing.
    """
    win = np.zeros((len(logs), 4), dtype=bool)
    deal_in = np.zeros((len(logs), 4), dtype=bool)
    want = {"bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
            "scores": [START_SCORE] * 4}
    for g, log in enumerate(logs):
        starts = 0
        for line in log:
            if '"start_kyoku"' in line:
                e = json.loads(line)
                if any(e.get(k) != v for k, v in want.items()):
                    raise RuntimeError(f"game {g} is not a single East 1 kyoku: {line[:200]}")
                starts += 1
            elif '"hora"' in line:
                e = json.loads(line)
                win[g, e["actor"]] = True
                if e["target"] != e["actor"]:
                    deal_in[g, e["target"]] = True
        if starts != 1:
            raise RuntimeError(f"game {g} has {starts} kyoku, not one")
    return {"win": win, "deal_in": deal_in}


def _seat_names(players: list, seat_of_slot: np.ndarray) -> list[list[str]]:
    """Per game, the players' names by seat."""
    names = [describe_of(s).get("name", f"slot{j}") for j, s in enumerate(players)]
    out = []
    for row in seat_of_slot:
        by_seat = [""] * 4
        for j in range(4):
            by_seat[int(row[j])] = names[j]
        out.append(by_seat)
    return out


def _write_records(out_dir: Path, logs: list[list[str]], scores: np.ndarray, seat_of_slot: np.ndarray,
                   players: list, result: MatchResult, traces: list | None = None, compress: bool = True) -> None:
    """Write the games as one records directory (`yamawake.records`), its arrays compressed or not."""
    from yamawake.records import RecordWriter      # not at import: `python -m yamawake.records` runs it
    w = RecordWriter()
    for log, final, names in zip(logs, scores, _seat_names(players, seat_of_slot)):
        w.add_game([json.loads(line) for line in log], scores=[int(s) for s in final], names=names)
    w.save(out_dir, {"source": {"run_match": result.protocol, "agents": result.agents}}, compress)
    if traces is not None:
        (out_dir / "suzume_traces.json").write_text(json.dumps([[list(t) for t in tr] for tr in traces]))


def _write_logs(out_dir: Path, logs: list[list[str]], seat_of_slot: np.ndarray,
                players: list, wall_base: int | str, traces: list | None = None) -> None:
    """Write the games as gzipped mjai, with the players' names in `start_game`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for g, (log, by_seat) in enumerate(zip(logs, _seat_names(players, seat_of_slot))):
        log = list(log)
        log[0] = json.dumps({"type": "start_game", "names": by_seat})
        log_id = f"arena-{wall_base}-{g:06d}"
        with gzip.open(out_dir / f"{log_id}.json.gz", "wt") as f:
            f.write("\n".join(log) + "\n")
        if traces is not None and traces[g]:
            (out_dir / f"{log_id}.suzume.json").write_text(
                json.dumps([list(t) for t in traces[g]]))
