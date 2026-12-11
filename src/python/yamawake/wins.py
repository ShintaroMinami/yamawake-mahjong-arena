"""A seat's own hand from what it sees: its wins scored as the engine scores them, and its waits.

    from yamawake import hand_waits, is_tenpai, score_wins

    score_wins(obs, events, ["3m", "6m"])          # its rons on 3m and 6m: a dict each, or None
    score_wins(obs, events, ["5mr"], tsumo=True)   # its tsumo on the drawn tile
    hand_waits(obs), is_tenpai(obs)                # its 13 tiles' waits ("4m", ...)

Only the seat's observation and its view of the kyoku's events are read (no other hand, no wall), so an agent can use
them in a game. The Rust entries are `yamawake::external::{score_wins, hand_waits, is_tenpai}`.
"""

from __future__ import annotations

import json
from typing import Any

from yamawake._core import wins_score, wins_waits

__all__ = ["hand_waits", "is_tenpai", "score_wins"]


def _b64(obs: Any) -> str:
    """An observation as base64 (riichienv's `Observation` or its `serialize_to_base64()`)."""
    return obs if isinstance(obs, str) else obs.serialize_to_base64()


def _events(events: list) -> list[dict]:
    return [json.loads(e) if isinstance(e, str) else e for e in events]


def score_wins(obs: Any, events: list, tiles: list, tsumo: bool | list[bool] = False,
               threads: int | None = None, live: int | list[int | None] | None = None) -> list:
    """Score the seat's own wins as the engine scores them (Tenhou's rule), without ura dora.

    Args:
        obs: The seat's observation (riichienv's `Observation` or its base64), or a list of them (then `events`,
            `tiles` and `tsumo` are per observation, `tsumo` may be one bool for all).
        events: The seat's view of the kyoku from its `start_kyoku` up to the observation (dicts or JSON lines;
            full-information events serve as well): double riichi, ippatsu, rinshan, chankan and the first turn are
            read from them, the live wall left too.
        tiles: With `tsumo`, the drawn tile (mjai kind); else the tiles to ron on (`"5mr"` for a red five).
        tsumo: A tsumo on the drawn tile (the hand holding it, 14 tiles with melds as 3) or rons (13 tiles).
        threads: Threads for a list of observations (`None`: every core).
        live: The live wall left to score with instead of the events' count (one value, or one per observation):
            0 makes a tsumo haitei (but on a rinshan draw) and a ron houtei (but a chankan), for a position supposed
            (this discard the last one, the next draw the last tile).

    Returns:
        Per tile a dict, or None when it does not complete the hand with a yaku: `han`, `fu`, `yaku` (riichienv's
        ids, dora and red fives included, ura dora never), `yakuman`, `ron` (a ron's payment, honba included),
        `tsumo_oya` / `tsumo_ko` (a tsumo's payments by the dealer, 0 when the seat deals, and by each other seat;
        the riichi sticks go to the winner on top) and `ura_indicators` (the ura indicators the win turns over when
        the seat is in riichi, else 0). The honba go to the seat; furiten is not checked, pao not applied. A list of
        those per observation for a list.

    Raises:
        ValueError: A hand of the wrong size, a tile that is not one, a tsumo tile that is not the drawn tile.
    """
    many = isinstance(obs, list)
    obs_l, ev_l, ti_l = (obs, events, tiles) if many else ([obs], [events], [tiles])
    ts_l = tsumo if isinstance(tsumo, list) else [tsumo] * len(obs_l)
    lv_l = live if isinstance(live, list) else [live] * len(obs_l)
    items = [{"obs": _b64(o), "events": _events(e), "tiles": list(t), "tsumo": bool(z), "live": v}
             for o, e, t, z, v in zip(obs_l, ev_l, ti_l, ts_l, lv_l, strict=True)]
    out = json.loads(wins_score(json.dumps(items), threads))
    for i, r in enumerate(out):
        if isinstance(r, dict):
            raise ValueError(f"observation {i}: {r['error']}" if many else r["error"])
    return out if many else out[0]


def hand_waits(obs: Any, karaten_in_hand: bool = False) -> list:
    """The tile types the seat's 13 tiles wait on (mjai, `"5m"` covering the red five), as the engine counts them for
    riichi and the exhaustive-draw tenpai. Every karaten is tenpai (a wait on tiles all visible, or on a type whose
    four copies the seat holds partly in its melds, as an ankan), except a wait on the fifth copy of a type held four
    times in the hand, which counts only with `karaten_in_hand` (the engine's option of the same name; off by
    default). A list of those per observation for a list.

    Raises:
        ValueError: A hand that is not 13 tiles (melds counted as 3).
    """
    many = isinstance(obs, list)
    out = json.loads(wins_waits([_b64(o) for o in (obs if many else [obs])], bool(karaten_in_hand)))
    for i, r in enumerate(out):
        if isinstance(r, dict):
            raise ValueError(f"observation {i}: {r['error']}" if many else r["error"])
    return out if many else out[0]


def is_tenpai(obs: Any, karaten_in_hand: bool = False) -> bool | list[bool]:
    """Whether the seat's 13 tiles are tenpai (`hand_waits` is not empty, with the same `karaten_in_hand`); a list
    per observation for a list."""
    w = hand_waits(obs, karaten_in_hand)
    return [bool(x) for x in w] if isinstance(obs, list) else bool(w)
