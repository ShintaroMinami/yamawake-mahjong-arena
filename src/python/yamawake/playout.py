"""A kyoku played out from a position in its middle by in-loop bots (`docs/play_out_spec.md`).

    from yamawake import legal_actions, play_out, seat_options

    position = {"events": events, "seat": 2,           # the kyoku's mjai events from start_kyoku
                "actions": legal_actions({"events": events, "seat": 2}),
                "samples": [{"seed": 0}, {"seed": 1}]}  # hidden tiles: given, or shuffled from the seed
    results = play_out([position])                      # results[0][a][s]: the kyoku's end for action a, sample s

The position is rebuilt on the engine itself (its wall laid out for the logged deal and draws, the logged moves
replayed through `step`), then the bots play to the kyoku's end inside Rust, the (position, sample) pairs in
parallel with the GIL released (`src/rust/playout.rs`).
"""

from __future__ import annotations

import json
from typing import Any

from yamawake._core import observation_legal, playout_legal, playout_play_out, playout_replay, playout_seat_options
from yamawake.agents import IN_LOOP_LANES, build_agent

__all__ = ["legal_actions", "obs_legal_actions", "play_out", "replay_decisions", "seat_options"]


def _bot(spec: str) -> tuple[str, dict]:
    """An in-loop bot's (kind, config) from a player spec (`agents.build_agent`)."""
    agent = build_agent(spec)
    if agent.lane not in IN_LOOP_LANES:
        raise ValueError(f"{spec!r} is not an in-loop bot (suzume, rulebot, tsumogiri)")
    return agent.lane, dict(agent.config)


def _position(p: dict) -> dict:
    """A position with its events as dicts (JSON lines are parsed)."""
    if not isinstance(p, dict) or "events" not in p:
        raise ValueError("a position is a dict with events")
    events = [json.loads(e) if isinstance(e, str) else e for e in p["events"]]
    return {**p, "events": events}


def legal_actions(position: dict) -> list[dict]:
    """The seat's legal actions at the position, in mjai form.

    Args:
        position: `{"events", "seat"}`, and `"hand"` (the seat's hand) when the events mask its tiles.

    Returns:
        Every legal action: `dahai` per (tile, tsumogiri), `reach` per declaring discard, `chi` per pair used,
        `pon`, kans, `hora`, `none`, `ryukyoku` (kyushu kyuhai).

    Raises:
        ValueError: The position does not rebuild, or the seat does not decide there.
    """
    return json.loads(playout_legal(json.dumps(_position(position))))


def obs_legal_actions(obs: Any) -> list:
    """The legal actions of a seat's observation in mjai form, as `legal_actions` gives them for a position.

    Args:
        obs: A riichienv `Observation` or its `serialize_to_base64()`, or a list of them.

    Returns:
        Every legal action (`legal_actions`'s forms: a `reach` per declaring discard, those discards the ones after
        which the hand is tenpai); a list of such lists for a list. Empty when the seat does not decide.

    Raises:
        ValueError: A string that is not an observation.
    """
    many = isinstance(obs, list)
    b64 = [o if isinstance(o, str) else o.serialize_to_base64() for o in (obs if many else [obs])]
    out = json.loads(observation_legal(b64))
    return out if many else out[0]


def seat_options(positions: list[dict], player: str = "suzume", threads: int | None = None) -> list[dict]:
    """Per position, the seat's legal actions, the bot's choice and, for suzume, a score per action.

    Args:
        positions: As for `legal_actions`.
        player: The in-loop bot playing the seat (a player spec, e.g. `suzume:aggression=0.5`).
        threads: Threads to use (`None`: every core).

    Returns:
        Per position (`docs/play_out_spec.md` section 5): `legal` (`legal_actions(...)`), `choice` (the bot's action;
        a riichi is the `reach` with its discard), `choice_index` (its place in `legal`), `basis` (`"model"` when the
        choice is the best of `scores`, else the rule or bot that chose it), `scores` (per legal action, the
        log-probability of its option in suzume's decision, the play-style options applied; `None` for an action no
        model scored, and the whole list `None` for a rule's decision or another bot) and, for a set with P / M / F
        experts, `pmf`.

    Raises:
        ValueError: A position fails (its index and why).
    """
    kind, config = _bot(player)
    out = json.loads(playout_seat_options(json.dumps([_position(p) for p in positions]), kind, config, threads))
    for i, r in enumerate(out):
        if "error" in r:
            raise ValueError(f"position {i}: {r['error']}")
    return out


def play_out(positions: list[dict], players: str | list[str] = "suzume", split_wall: bool = False,
             threads: int | None = None, record_events: bool = False, record_samples: bool = False,
             on_error: str = "raise", stop_at: str | None = None) -> list:
    """Play each position's kyoku out, for every forced action list and every sample.

    Args:
        positions: `{"events", "seat", "actions", "samples"}` (`docs/play_out_spec.md` section 3): `actions` a list
            whose entries are an mjai action or a list of them (the seat's next decisions; `[]` forces none;
            omitted: one entry `[]`), `samples` a list of hidden-tile dicts (omitted: one `{}`).
        players: One in-loop bot spec for all four seats, or four.
        split_wall: Draw from per-seat queues (`wall_queues`) as the arena's split walls do.
        threads: Threads to use (`None`: every core).
        record_events: Also return each play-out's mjai events (a rinshan draw marked `"rinshan": true`).
        record_samples: Also return the sample as it came out at the position (`sample`, in the input form with
            every part given: fed back without a seed it rebuilds the same position) and the four hands there
            (`hands`).
        on_error: `"raise"` (ValueError naming the position, action and sample) or `"record"` (`{"error": why}`
            in that result's place).
        stop_at: `None` (play to the kyoku's end), `"next_draw"` (stop right after the seat's next draw once its
            forced actions are played; a rinshan draw counts) or `"next_decision"` (stop at the seat's next decision
            once its forced actions are played: the one at the position when nothing is forced, the discard after a
            call, or after a riichi declaration forced as `{"type": "reach"}` without its tile). The positions need
            `seat`.

    Returns:
        `results[i][a][s]`: `end`, `delta`, `scores`, `kyotaku`, `honba`, `renchan`, `hora`, `ryukyoku`, `forced`,
        `n_decisions` (and `events`, `sample`, `hands`). Stopped at the seat (`stop_at`), `end` is the stop's name
        and the result holds `delta`, `scores` and `kyotaku` there, `obs` (the seat's riichienv `Observation` as
        `serialize_to_base64()`, its events the seat's view of the kyoku from `start_kyoku` on), those events as
        dicts (`seat_events`, the other seats' deal and draws `"?"`), `legal` (the seat's legal actions in
        `legal_actions`'s forms), `live` (the live wall left) and, for `"next_draw"`, `rinshan` (the draw was a
        rinshan draw), with `forced` and `n_decisions` (and `events`, `sample`, `hands`). A kyoku that ends first
        gives its usual result.
    """
    if on_error not in ("raise", "record"):
        raise ValueError(f"on_error is 'raise' or 'record', got {on_error!r}")
    if stop_at not in (None, "next_draw", "next_decision"):
        raise ValueError(f"stop_at is None, 'next_draw' or 'next_decision', got {stop_at!r}")
    specs = [players] * 4 if isinstance(players, str) else list(players)
    if len(specs) != 4:
        raise ValueError("players is one spec or four")
    bots = [_bot(s) for s in specs]
    out: list[Any] = json.loads(playout_play_out(json.dumps([_position(p) for p in positions]), bots,
                                                 split_wall, threads, record_events, record_samples, stop_at))
    if on_error == "raise":
        for i, per_action in enumerate(out):
            for a, per_sample in enumerate(per_action):
                for s, r in enumerate(per_sample):
                    if "error" in r:
                        raise ValueError(f"position {i}, action {a}, sample {s}: {r['error']}")
    return out


def replay_decisions(kyokus: list[list], kinds: list[str] | None = None, min_live: int | None = None,
                     max_live: int | None = None, threads: int | None = None, on_error: str = "raise") -> list:
    """Replay logged kyokus on the engine and return each decision as its seat saw it.

    Args:
        kyokus: Per kyoku its full-information mjai events (dicts or JSON lines) from `start_kyoku` to its end, as
            `Records.kyoku_events(k)` gives them (`end_kyoku` and anything after it are ignored).
        kinds: The decisions to keep by kind (`None`: all): `"draw"` (the seat's own turn after a draw, a rinshan
            draw included), `"call"` (the discard after its chi / pon), `"react"` (a response to another seat's
            discard or kan, every seat asked).
        min_live: Keep the decisions with at least this many live tiles left (`live`).
        max_live: Keep the decisions with at most this many live tiles left.
        threads: Threads to use (`None`: every core).
        on_error: `"raise"` (ValueError naming the kyoku), `"record"` (`{"error": why}` in its place) or
            `"partial"` (its result with the decisions before the failure, and `error`).

    Returns:
        Per kyoku `{"wall", "decisions"}`: `wall` the kyoku's 136 tile ids in the order the engine deals them (the
        tiles the log never shows from a seeded shuffle; the observations' tile ids are these), `decisions` in order,
        each with `seat`, `kind`, `event` (the index in the kyoku's events of the logged move of the seat's own turn,
        or of the discard or kan a response answers), `step` (the engine steps of the kyoku before the decision, as
        riichienv's `env.step` counts them: one per move, two for a riichi with its discard, one for all the responses
        to a discard or kan), `obs` (the seat's riichienv `Observation` as `serialize_to_base64()`, its events the seat's view of
        the kyoku from `start_kyoku`), `seat_events` (those events as dicts), `legal` (`legal_actions`'s forms),
        `move` (the logged move, as its entry of `legal`; a riichi with its discard, a pass `none`), `move_index`
        and `live`. The discard after a riichi declaration is part of the reach move, not a decision.
    """
    if on_error not in ("raise", "record", "partial"):
        raise ValueError(f"on_error is 'raise', 'record' or 'partial', got {on_error!r}")
    ks = [[json.loads(e) if isinstance(e, str) else e for e in k] for k in kyokus]
    out: list[Any] = json.loads(playout_replay(json.dumps(ks), kinds, min_live, max_live, threads))
    for i, k in enumerate(out):
        if "error" in k and on_error == "raise":
            raise ValueError(f"kyoku {i}: {k['error']}")
        if "error" in k and on_error == "record":
            out[i] = {"error": k["error"]}
            continue
        views = k.pop("views", [None] * 4)
        for d in k.get("decisions", []):
            d["seat_events"] = views[d["seat"]][:d.pop("n_events")]
    return out

