"""play_out / legal_actions / seat_options (`docs/play_out_spec.md`): a cut arena game plays on exactly as it did."""
from __future__ import annotations

import gzip
import json
import random
from collections import Counter

import pytest

from yamawake import (build_agent, hand_waits, is_tenpai, legal_actions, lineup, moves_after_draw, obs_legal_actions,
                      observations_after_draw, play_out, reaction_masks, replay_decisions, run_match, score_wins,
                      seat_options)


def _kyokus(out):
    """Every recorded kyoku's events, start_kyoku to its last event before end_kyoku."""
    ks = []
    for f in sorted(out.glob("arena-*.json.gz")):
        cur = None
        for line in gzip.open(f, "rt"):
            e = json.loads(line)
            if e["type"] == "start_kyoku":
                cur = [e]
            elif cur is not None:
                if e["type"] == "end_kyoku":
                    ks.append(cur)
                    cur = None
                else:
                    cur.append(e)
    return ks


def _rinshan(ev, i):
    j = i - 1
    while ev[j]["type"] == "dora":
        j -= 1
    return ev[j]["type"] in ("ankan", "kakan", "daiminkan") and ev[j].get("actor") == ev[i]["actor"]


def _logged(ev, j):
    """The logged action at j in the spec's form, with its seat (None if j is no decision's action)."""
    e, t = ev[j], ev[j]["type"]
    prev = ev[j - 1]
    own = prev["type"] == "tsumo" and prev.get("actor") == e.get("actor")
    react = prev["type"] in ("dahai", "kakan") and t in ("chi", "pon", "daiminkan", "hora")
    if not (own or react):
        return None
    if t == "dahai":
        return e["actor"], {"type": "dahai", "pai": e["pai"], "tsumogiri": e["tsumogiri"]}
    if t == "reach":
        return e["actor"], {"type": "reach", "pai": ev[j + 1]["pai"], "tsumogiri": ev[j + 1]["tsumogiri"]}
    if t in ("chi", "pon", "daiminkan", "kakan"):
        return e["actor"], {"type": t, "pai": e["pai"], "consumed": e["consumed"]}
    if t == "ankan":
        return e["actor"], {"type": "ankan", "consumed": e["consumed"]}
    if t == "hora":
        return e["actor"], {"type": "hora"}
    return None


def _future(ev, j, split):
    """The true hidden future after j, as far as the log shows it."""
    live, queues, rinshan, dora, ura = [], [[], [], [], []], [], [], []
    for i in range(j, len(ev)):
        e = ev[i]
        if e["type"] == "tsumo":
            (rinshan if _rinshan(ev, i) else live).append(e["pai"])
            if not _rinshan(ev, i):
                queues[e["actor"]].append(e["pai"])
        elif e["type"] == "dora":
            dora.append(e["dora_marker"])
        elif e["type"] == "hora" and e.get("ura_markers") and not ura:
            ura = e["ura_markers"]
    s = {"rinshan": rinshan, "dora": dora, "ura": ura, "seed": 0}
    s["wall_queues" if split else "wall"] = queues if split else live
    return s


def _hands(ev):
    h = [list(t) for t in ev[0]["tehais"]]
    for e in ev[1:]:
        t, a = e["type"], e.get("actor")
        if t == "tsumo":
            h[a].append(e["pai"])
        elif t in ("dahai", "kakan"):
            h[a].remove(e["pai"])
        elif t in ("chi", "pon", "daiminkan", "ankan"):
            for c in e["consumed"]:
                h[a].remove(c)
    return h


def _masked(ev, seat):
    """The events with the other seats' deal and draws as "?", and their true hands."""
    out = [dict(ev[0], tehais=[t if s == seat else ["?"] * 13 for s, t in enumerate(ev[0]["tehais"])])]
    out += [dict(e, pai="?") if e["type"] == "tsumo" and e["actor"] != seat else e for e in ev[1:]]
    h = _hands(ev)
    return out, {str(s): h[s] for s in range(4) if s != seat}


def _cuts(ks, n, seed=0):
    rng = random.Random(seed)
    cuts = [(ev, j) for ev in ks for j in range(1, len(ev)) if _logged(ev, j)]
    return rng.sample(cuts, min(n, len(cuts)))


@pytest.fixture(scope="module", params=[("rulebot", False), ("rulebot", True), ("suzume", False), ("suzume", True)],
                ids=["rulebot-shared", "rulebot-split", "suzume-shared", "suzume-split"])
def games(request, tmp_path_factory):
    bot, split = request.param
    out = tmp_path_factory.mktemp(f"{bot}{int(split)}")
    a = build_agent(bot)
    run_match([a, a, a, a], walls=2, split_wall=split, record_logs=out, record_format="mjai")
    return bot, split, _kyokus(out)


def test_a_cut_game_plays_on_as_it_did(games):
    """The true hidden tiles and the logged action: the rest of the kyoku comes out event for event, with the
    other seats' tiles masked in half the cases."""
    bot, split, ks = games
    cases = _cuts(ks, 60)
    positions = []
    for k, (ev, j) in enumerate(cases):
        seat, act = _logged(ev, j)
        p = {"events": ev[:j], "seat": seat, "actions": [act], "samples": [_future(ev, j, split)]}
        if k % 2:
            p["events"], p["samples"][0]["hands"] = _masked(ev[:j], seat)
        positions.append(p)
    res = play_out(positions, bot, split_wall=split, record_events=True)
    for (ev, j), r in zip(cases, res):
        r = r[0][0]
        # The play-out marks rinshan draws; the arena's log does not.
        got = [{k: v for k, v in e.items() if k != "rinshan"} for e in r["events"]]
        assert got == ev[j:]
        assert [i for i, e in enumerate(r["events"]) if e.get("rinshan")] == \
               [i - j for i in range(j, len(ev)) if ev[i]["type"] == "tsumo" and _rinshan(ev, i)]
        assert r["forced"] == 1 and r["end"] == ("hora" if any(e["type"] == "hora" for e in ev[j:]) else "ryukyoku")
    # record_events="full": the kyoku from its start_kyoku, full information (the hidden tiles as the sample laid them
    # out: what the seat sees is the log's), ready for observations_after_draw.
    full = play_out(positions, bot, split_wall=split, record_events="full")
    redone = 0
    for k, ((ev, j), r) in enumerate(zip(cases, full)):
        got = [{x: v for x, v in e.items() if x != "rinshan"} for e in r[0][0]["events"]]
        seat = positions[k]["seat"]
        assert got[j:] == ev[j:] and (got == ev if k % 2 == 0 else _masked(got, seat)[0] == _masked(ev, seat)[0])
        i = next((i for i in range(j, len(got)) if got[i]["type"] == "tsumo"), None)
        if i is not None and redone < 3:
            assert moves_after_draw(r[0][0]["events"], i, [got[i]["pai"]])[0]["pai"] == got[i]["pai"]
            redone += 1
    with pytest.raises(ValueError, match="record_events"):
        play_out(positions[:1], bot, record_events="all")


def test_the_logged_move_is_legal_and_suzume_chooses_it(games):
    bot, split, ks = games
    if split:
        pytest.skip("legal actions do not depend on the wall")
    positions = []
    for ev, j in _cuts(ks, 40, seed=1):
        seat, act = _logged(ev, j)
        p = {"events": ev[:j], "seat": seat}
        legal = legal_actions(p)
        norm = lambda m: {**m, "consumed": sorted(m["consumed"])} if "consumed" in m else m  # noqa: E731
        assert norm(act) in [norm(m) for m in legal]
        positions.append((p, act))
    opts = seat_options([p for p, _ in positions], bot)
    for (p, act), o in zip(positions, opts):
        assert o["choice"] in o["legal"] and o["legal"][o["choice_index"]] == o["choice"]
        if bot == "suzume":
            # The game was suzume's own: its choice at the cut is the move it made (red / tsumogiri included).
            c, a = o["choice"], act
            assert (c["type"], c.get("pai"), sorted(c.get("consumed", []))) == \
                   (a["type"], a.get("pai"), sorted(a.get("consumed", [])))
        else:
            assert o["basis"] == "rulebot" and o["scores"] is None


def test_suzume_scores_every_legal_action_and_its_best_is_the_choice(games):
    """seat_options' scores (docs/play_out_spec.md section 5): aligned with `legal`, log-probabilities, the best the
    choice when the model decided, with and without a play-style mix."""
    bot, split, ks = games
    if split or bot != "suzume":
        pytest.skip("one suzume game set is enough")
    positions = [{"events": ev[:j], "seat": _logged(ev, j)[0]} for ev, j in _cuts(ks, 60, seed=2)]
    for spec in ("suzume", "suzume:aggression=0.6:call_shift=0.3"):
        bases = set()
        for o in seat_options(positions, spec):
            bases.add(o["basis"])
            sc = o["scores"]
            if o["basis"] in ("win", "kyushu_kyuhai"):
                assert sc is None
                continue
            if sc is None:
                continue
            assert len(sc) == len(o["legal"]) and all(v is not None and v <= 1e-9 for v in sc)
            if o["basis"] == "model":
                assert sc[o["choice_index"]] == max(sc)
        assert "model" in bases


@pytest.fixture(scope="module")
def kyoku(tmp_path_factory):
    out = tmp_path_factory.mktemp("one")
    run_match(lineup(build_agent("suzume"), build_agent("rulebot"), "2v2"), walls=1, record_logs=out,
              record_format="mjai")
    return max(_kyokus(out), key=len)


def test_samples_by_seed_and_by_prefix(kyoku):
    ev = kyoku
    j = next(i for i in range(10, len(ev)) if _logged(ev, i) and ev[i]["type"] == "dahai")
    seat, act = _logged(ev, j)
    base = {"events": ev[:j], "seat": seat, "actions": [act, []]}
    r = play_out([{**base, "samples": [{"seed": 5}, {"seed": 5}, {"seed": 6}]}], record_events=True)[0]
    assert r[0][0] == r[0][1] and r[1][0] == r[1][1]
    assert r[0][0]["events"] != r[0][2]["events"]
    # A given wall prefix comes first: the next draw is its first tile.
    first = "C" if ev[j]["pai"] != "C" else "E"
    unseen = play_out([{**base, "samples": [{"wall": [first], "seed": 1}]}], record_events=True, on_error="record")
    got = unseen[0][0][0]
    if "error" not in got:  # the tile may be all visible already
        assert next(e for e in got["events"] if e["type"] == "tsumo")["pai"] == first
    assert play_out([{**base, "samples": [{"seed": 2}]}], threads=1) == play_out([{**base, "samples": [{"seed": 2}]}])


def test_bad_positions_are_errors_with_their_place(kyoku):
    ev = kyoku
    j = next(i for i in range(10, len(ev)) if _logged(ev, i) and ev[i]["type"] == "dahai")
    seat, _ = _logged(ev, j)
    base = {"events": ev[:j], "seat": seat}
    with pytest.raises(ValueError, match="position 0, action 0, sample 0: forced action 1:.*not legal"):
        play_out([{**base, "actions": [{"type": "pon", "pai": "1m", "consumed": ["1m", "1m"]}], "samples": [{"seed": 0}]}])
    with pytest.raises(ValueError, match=r"hands\[\d\] holds 1 tiles, not 1[34]"):
        play_out([{**base, "samples": [{"hands": {str((seat + 1) % 4): [ev[0]["tehais"][(seat + 1) % 4][0]]}, "seed": 0}]}])
    with pytest.raises(ValueError, match="more than"):
        play_out([{**base, "samples": [{"wall": ["1m"] * 80, "seed": 0}]}])
    with pytest.raises(ValueError, match="needs split_wall"):
        play_out([{**base, "samples": [{"wall_queues": [[], [], [], []], "seed": 0}]}])
    with pytest.raises(ValueError, match="no seed"):
        play_out([{**base, "samples": [{}]}])
    with pytest.raises(ValueError, match="past the kyoku's end"):
        legal_actions({"events": ev + [{"type": "end_kyoku"}], "seat": seat})
    rec = play_out([{**base, "samples": [{}]}], on_error="record")
    assert "no seed" in rec[0][0][0]["error"]
    other = next(s for s in range(4) if s != seat and s not in [e.get("actor") for e in ev[j - 1:j]])
    with pytest.raises(ValueError, match="does not decide"):
        legal_actions({**base, "seat": other})


def _full_set():
    from collections import Counter
    c = Counter()
    for suit in "mps":
        for n in range(1, 10):
            c[f"{n}{suit}"] = 3 if n == 5 else 4
        c[f"5{suit}r"] = 1
    for h in "ESWNPFC":
        c[h] = 4
    return c


def _visible(ev):
    """The public tiles of the events: discards, the hand tiles of melds, the dora indicators shown."""
    from collections import Counter
    c = Counter([ev[0]["dora_marker"]])
    for e in ev[1:]:
        t = e["type"]
        if t == "dahai" or t == "kakan":
            c[e["pai"]] += 1
        elif t in ("chi", "pon", "daiminkan", "ankan"):
            c.update(e["consumed"])
        elif t == "dora":
            c[e["dora_marker"]] += 1
    return c


@pytest.mark.parametrize("split", [False, True], ids=["shared", "split"])
def test_a_recorded_sample_rebuilds_the_same_play_out(kyoku, split):
    """`record_samples` returns the sample as it came out: with the public tiles it makes up the full set, and fed
    back without a seed it plays the same kyoku; rinshan draws are marked."""
    from collections import Counter
    ev = kyoku
    positions = []
    for j in (5, len(ev) // 3, len(ev) // 2):
        while not _logged(ev, j):
            j += 1
        seat, act = _logged(ev, j)
        masked, _ = _masked(ev[:j], seat)
        for events in (ev[:j], masked):
            positions.append({"events": events, "seat": seat, "actions": [act, []],
                              "samples": [{"seed": 11}, {"seed": 12}]})
    res = play_out(positions, split_wall=split, record_events=True, record_samples=True)
    again = []
    for p, r in zip(positions, res):
        samples = [r[0][s]["sample"] for s in range(2)]
        assert all(r[a][s]["sample"] == samples[s] for a in range(2) for s in range(2))
        again.append({**p, "samples": samples})
        tiles = _visible(p["events"]) + Counter(sum(r[0][0]["hands"], []))
        smp = samples[0]
        for k in ("rinshan", "dora", "ura", "undrawn"):
            tiles.update(smp[k])
        tiles.update(sum(smp["wall_queues"], []) if split else smp["wall"])
        assert tiles == _full_set()
    assert play_out(again, split_wall=split, record_events=True, record_samples=True) == res
    for r in res:
        for x in (y for a in r for y in a):
            evs = x["events"]
            for i, e in enumerate(evs):
                if e.get("rinshan"):
                    prev = next(y for y in reversed(evs[:i]) if y["type"] != "dora")
                    assert prev["type"] in ("ankan", "kakan", "daiminkan") and prev["actor"] == e["actor"]


def _arena_seat(seed, split):
    """One suzume game with seat 0 on the observation lane (the same suzume through `SuzumePlayer`): the kyokus of
    its full log (each with its events' indices in the log), every decision of seat 0 by the log's length when it was
    asked (the observation the arena gave it and its view of the kyoku then), and the game's final scores."""
    import riichienv as rv

    from yamawake import SelfPlayLoop, mjai_action_spec
    from yamawake.external import SuzumePlayer
    a = build_agent("suzume")
    loop = SelfPlayLoop([seed], 2, [[(s, a.lane, dict(a.config)) for s in (1, 2, 3)]], split_wall=split)
    player, lines, dec = SuzumePlayer("suzume"), [], {}
    while (batch := loop.collect()) is not None:
        acts = []
        for b64 in batch["obs"]:
            obs = rv.Observation.deserialize_from_base64(b64)
            for e in map(json.loads, obs.new_events()):
                lines = [] if e["type"] == "start_kyoku" else lines
                lines += [e] if e["type"] != "start_game" else []
            dec[len(loop.mjai_log(0))] = (b64, list(lines))
            acts.append(mjai_action_spec(player.act(obs, lines)))
        loop.apply(acts)
    ks, cur = [], None
    for i, e in enumerate(json.loads(x) for x in loop.mjai_log(0)):
        if e["type"] == "start_kyoku":
            cur = ([e], [i])
        elif cur and e["type"] == "end_kyoku":
            ks.append(cur)
            cur = None
        elif cur:
            cur[0].append(e)
            cur[1].append(i)
    return ks, dec, loop.scores()[0]


@pytest.fixture(scope="module", params=[False, True], ids=["shared", "split"])
def arena_seat(request):
    return request.param, *_arena_seat(3, request.param)


def _by_kind(b64):
    """An observation's JSON without its events, every tile id as its kind (play_out numbers the copies its own way)."""
    import base64
    keys = {"hands", "discards", "dora_indicators", "drawn_tile", "last_discard", "last_tedashis", "melds",
            "_legal_actions", "riichi_sutehais"}

    def norm(x, tile):
        if isinstance(x, dict):
            return {k: norm(v, tile or k in keys) for k, v in x.items()}
        if isinstance(x, list):
            return [norm(v, tile) for v in x]
        return {16: "5mr", 52: "5pr", 88: "5sr"}.get(x, x // 4) if tile and type(x) is int else x
    d = json.loads(base64.b64decode(b64))
    del d["events"]
    return norm(d, False)


def _same_view(r, arena):
    """A stop or a replayed decision shows the seat what the arena showed it: the observation (tiles by kind), its
    events (also the observation's), its legal actions (also those of the arena's observation) and the live wall."""
    import base64

    import riichienv as rv
    b64, lines = arena
    assert _by_kind(r["obs"]) == _by_kind(b64)
    assert r["seat_events"] == lines
    assert [json.loads(x) for x in rv.Observation.deserialize_from_base64(r["obs"]).new_events()] == lines
    assert r["legal"] == obs_legal_actions(b64)
    assert r["live"] == json.loads(base64.b64decode(b64))["drawable_count"]


def _after(ev, i):
    """The log index (in the kyoku) at which a seat is asked after event i: past the dora shown with it."""
    i += 1
    while i < len(ev) and ev[i]["type"] == "dora":
        i += 1
    return i


def test_stopped_at_the_seat_it_sees_what_the_arena_showed(arena_seat):
    """stop_at (docs/play_out_spec.md section 5), cut at the seat's moves with the true hidden tiles, the other seats
    masked in half the cases: `"next_draw"` with the logged move stops right after the seat's next draw;
    `"next_decision"` stops at the decision at the position (nothing forced), after a forced chi / pon, or after a
    riichi declaration forced alone. Each shows what the arena showed the seat there; a kyoku that ends first gives
    its end."""
    split, ks, dec, _ = arena_seat
    jobs = []
    for ev, at in ks:
        for j in range(1, len(ev)):
            if (lg := _logged(ev, j)) is None or lg[0] != 0:
                continue
            act = lg[1]
            nxt = next((i for i in range(j, len(ev)) if ev[i]["type"] == "tsumo" and ev[i]["actor"] == 0), None)
            cases = [("next_draw", [act], nxt is not None and at[0] + _after(ev, nxt)), ("next_decision", [], at[j])]
            if act["type"] in ("chi", "pon"):
                cases.append(("next_decision", [act], at[j] + 1))
            if act["type"] == "reach":
                cases.append(("next_decision", [{"type": "reach"}], at[j] + 1))
            for stop, acts, key in cases:
                for masked in (False, True):
                    p = {"events": ev[:j], "seat": 0, "actions": [acts], "samples": [_future(ev, j, split)]}
                    if masked:
                        p["events"], p["samples"][0]["hands"] = _masked(ev[:j], 0)
                    jobs.append((p, stop, key, ev, j, nxt))
    kinds = Counter()
    for stop in ("next_draw", "next_decision"):
        sel = [x for x in jobs if x[1] == stop]
        res = play_out([x[0] for x in sel], split_wall=split, record_events=True, stop_at=stop)
        for (p, _, key, ev, j, nxt), r in zip(sel, res):
            r = r[0][0]
            if key is False:
                assert r["end"] in ("hora", "ryukyoku") and "obs" not in r
                continue
            assert r["end"] == stop
            _same_view(r, dec[key])
            if stop == "next_draw":
                assert [{k: v for k, v in e.items() if k != "rinshan"} for e in r["events"]] == ev[j:_after(ev, nxt)]
                assert r["rinshan"] == _rinshan(ev, nxt)
            kinds[stop, (p["actions"][0] or [{"type": "-"}])[0]["type"]] += 1
    assert kinds["next_draw", "dahai"] > 50 and kinds["next_decision", "-"] > 50
    assert kinds["next_decision", "pon"] + kinds["next_decision", "chi"] + kinds["next_decision", "reach"] > 0


def test_a_replayed_kyoku_shows_each_decision_as_the_arena_did(arena_seat, tmp_path):
    """replay_decisions: seat 0's decisions are the arena's (but the discard after a riichi declaration, part of the
    reach), each showing what the arena showed; every decision's move is its logged one; the records format gives
    the same."""
    from yamawake.records import RecordWriter, Records
    _, ks, dec, _ = arena_seat
    res = replay_decisions([ev for ev, _ in ks])
    for (ev, at), r in zip(ks, res):
        assert sorted(r["wall"]) == list(range(136))
        got = {}
        for d in r["decisions"]:
            assert d["legal"][d["move_index"]] == d["move"]
            if d["seat"] == 0:
                got[at[0] + (_after(ev, d["event"]) if d["kind"] == "react" else d["event"])] = d
        want = {k for k in dec if at[0] < k <= at[-1] + 1 and ev[k - at[0] - 1] != {"type": "reach", "actor": 0}}
        assert set(got) == want
        for k, d in got.items():
            _same_view(d, dec[k])
    assert {d["kind"] for r in res for d in r["decisions"]} == {"draw", "call", "react"}
    few = replay_decisions([ev for ev, _ in ks], kinds=["draw"], min_live=4, max_live=7)
    assert [[d for d in r["decisions"] if d["kind"] == "draw" and 4 <= d["live"] <= 7] for r in res] == \
        [r["decisions"] for r in few]
    w = RecordWriter()
    w.add_game([{"type": "start_game", "names": list("abcd")}] + sum([ev + [{"type": "end_kyoku"}] for ev, _ in ks], [])
               + [{"type": "end_game"}])
    w.save(tmp_path)
    rec = Records(tmp_path)
    assert replay_decisions([rec.kyoku_events(k) for k in rec.kyokus(0)]) == res
    with pytest.raises(ValueError, match="full-information"):
        replay_decisions([_masked(ks[0][0], 0)[0]])
    # A kyoku cut before its end: the decisions before the cut, none made up for the one pending there.
    ev = ks[0][0]
    for cut in (len(ev) // 3, len(ev) // 2):
        part = replay_decisions([ev[:cut]])[0]["decisions"]
        assert part == res[0]["decisions"][:len(part)] and len(part) < len(res[0]["decisions"])


def test_a_replayed_decision_s_step_is_the_engine_s(tmp_path):
    """`step`: with every seat on the observation lane each collect / apply of the arena is one engine step, so the
    ticks since a kyoku's start number its decisions; the replay's (kyoku, step, seat) are those of the arena's
    decisions (but the discard after a riichi declaration), each showing what the arena showed."""
    import riichienv as rv

    from yamawake import SelfPlayLoop, mjai_action_spec
    from yamawake.external import SuzumePlayer
    loop = SelfPlayLoop([5], 2, None)
    players, lines, asked = [SuzumePlayer("suzume") for _ in range(4)], [[] for _ in range(4)], {}
    k_no = tick = 0
    while (batch := loop.collect()) is not None:
        log = [json.loads(x) for x in loop.mjai_log(0)]
        if (k := sum(e["type"] == "start_kyoku" for e in log)) != k_no:
            k_no, tick = k, 0
        last = next(e for e in reversed(log) if e["type"] != "dora")
        acts = []
        for s, b64 in zip(batch["seats"], batch["obs"]):
            obs = rv.Observation.deserialize_from_base64(b64)
            for e in map(json.loads, obs.new_events()):
                lines[s] = [] if e["type"] == "start_kyoku" else lines[s]
                lines[s] += [e] if e["type"] != "start_game" else []
            if last != {"type": "reach", "actor": s}:
                asked[k_no - 1, tick, s] = (b64, list(lines[s]))
            acts.append(mjai_action_spec(players[s].act(obs, lines[s])))
        loop.apply(acts)
        tick += 1
    ks, cur = [], None
    for e in (json.loads(x) for x in loop.mjai_log(0)):
        cur = [e] if e["type"] == "start_kyoku" else cur
        if cur and e["type"] == "end_kyoku":
            ks.append(cur)
            cur = None
        elif cur and e["type"] != "start_kyoku":
            cur.append(e)
    got = {(k, d["step"], d["seat"]): d for k, r in enumerate(replay_decisions(ks)) for d in r["decisions"]}
    assert set(got) == set(asked)
    for key, d in got.items():
        assert _by_kind(d["obs"]) == _by_kind(asked[key][0]) and d["seat_events"] == asked[key][1]


def test_a_kyoku_that_fails_to_replay_gives_its_decisions_before_the_failure(arena_seat):
    """on_error: a discard of a tile the hand does not hold fails the replay; `"partial"` gives the decisions before
    it (those of the intact kyoku) and the error, `"record"` the error alone, `"raise"` a ValueError."""
    _, ks, _, _ = arena_seat
    ev = max((ev for ev, _ in ks), key=len)
    full = replay_decisions([ev])[0]["decisions"]
    bad = next(i for i in range(len(ev) // 2, len(ev)) if ev[i]["type"] == "dahai" and ev[i - 1]["type"] != "reach")
    held = _hands(ev[:bad])[ev[bad]["actor"]]
    broken = [dict(e) for e in ev]
    broken[bad]["pai"] = next(t for t in ("E", "S", "W", "N", "P", "F", "C", "1m", "9m", "1p", "9p", "1s", "9s")
                              if t not in held)
    part = replay_decisions([broken], on_error="partial")[0]
    assert "not in the hand" in part["error"] and part["decisions"]
    norm = lambda d: {k: _by_kind(v) if k == "obs" else v for k, v in d.items()}  # noqa: E731
    assert [norm(d) for d in part["decisions"]] == [norm(d) for d in full if d["event"] < bad]
    assert replay_decisions([broken], on_error="record") == [{"error": part["error"]}]
    with pytest.raises(ValueError, match="kyoku 0: .*not in the hand"):
        replay_decisions([broken])


def test_the_last_kyoku_ends_the_game_with_its_final_scores(arena_seat):
    """game_end / final_scores (the engine's step to the next kyoku): only the game's last kyoku ends it, with the
    game's final scores."""
    split, ks, _, final = arena_seat
    positions = []
    for ev, _ in ks:
        j = next(i for i in range(1, len(ev)) if _logged(ev, i))
        positions.append({"events": ev[:j], "seat": _logged(ev, j)[0], "actions": [_logged(ev, j)[1]],
                          "samples": [_future(ev, j, split)]})
    res = [r[0][0] for r in play_out(positions, split_wall=split)]
    assert [r["game_end"] for r in res] == [False] * (len(ks) - 1) + [True]
    assert res[-1]["final_scores"] == list(final) and all(r["final_scores"] is None for r in res[:-1])


def test_stop_at_without_forced_moves_and_its_errors(kyoku):
    """With nothing forced, next_draw is the seat's first draw after the position; stop_at needs the seat."""
    ev = kyoku
    j = next(i for i in range(10, len(ev)) if _logged(ev, i) and ev[i]["type"] == "dahai")
    seat, _ = _logged(ev, j)
    p = {"events": ev[:j], "seat": seat, "actions": [[]], "samples": [{"seed": s} for s in range(8)]}
    rs = play_out([p], stop_at="next_draw", record_events=True)[0][0]
    for r in (r for r in rs if r["end"] == "next_draw"):
        tsumos = [e for e in r["events"] if e["type"] == "tsumo" and e["actor"] == seat]
        assert r["forced"] == 0 and len(tsumos) == 1 and r["events"][-1] == tsumos[0] == r["seat_events"][-1]
    assert any(r["end"] == "next_draw" for r in rs)
    with pytest.raises(ValueError, match="needs the seat"):
        play_out([{"events": ev[:j], "samples": [{"seed": 4}]}], stop_at="next_draw")
    with pytest.raises(ValueError, match="stop_at"):
        play_out([p], stop_at="kyoku_end")


def test_reaction_masks_are_the_react_decisions(games):
    """Per discard and kakan, each seat's ron / pon / daiminkan / chi bits: those of its legal actions in the react
    decisions `replay_decisions` gives (0 for a seat not asked); a kyoku that does not replay raises."""
    _, _, ks = games
    bits = {"hora": 1, "pon": 2, "daiminkan": 4, "chi": 8}
    n = 0
    for ev, masks, r in zip(ks, reaction_masks(ks), replay_decisions(ks, kinds=["react"])):
        want = {i: [0] * 4 for i, e in enumerate(ev) if e["type"] in ("dahai", "kakan")}
        for d in r["decisions"]:
            for m in d["legal"]:
                want[d["event"]][d["seat"]] |= bits.get(m["type"], 0)
        assert [e for e, _ in masks] == sorted(want) and dict(masks) == want
        n += sum(any(m) for _, m in masks)
    assert n > 50
    ev = ks[0]
    bad = next(i for i, e in enumerate(ev) if e["type"] == "dahai" and not e["tsumogiri"] and ev[i - 1]["type"] != "reach")
    broken = [dict(e) for e in ev]
    broken[bad]["pai"] = next(t for t in ("E", "S", "W", "N", "P", "F", "C", "1m", "9m")
                              if t not in _hands(ev[:bad])[ev[bad]["actor"]])
    with pytest.raises(ValueError, match="kyoku 1: "):
        reaction_masks([ev, broken])


def _draws(ks):
    """Each draw of the kyokus as `(kyoku, predraw, the seat's decision after it)`."""
    out = []
    for k, r in enumerate(replay_decisions(ks, kinds=["predraw", "draw"])):
        after = {(d["seat"], d["step"]): d for d in r["decisions"] if d["kind"] == "draw"}
        out += [(k, q, after[q["seat"], q["step"]]) for q in r["decisions"] if q["kind"] == "predraw"]
    return out


def test_predraw_is_the_draw_taken_back(games):
    """A predraw entry per draw: the seat's decision after it (same step) less the drawn tile, the live wall one more,
    its view without the tsumo; the 13 tiles' waits are those of the seat's response just before."""
    _, _, ks = games
    draws = _draws(ks)
    assert len(draws) == sum(e["type"] == "tsumo" for ev in ks for e in ev)
    reacts = {(k, d["seat"], d["step"]): d for k, r in enumerate(replay_decisions(ks, kinds=["react"]))
              for d in r["decisions"]}
    n_before = 0
    for k, q, d in draws:
        tsumo = ks[k][q["event"]]
        assert (tsumo["type"], tsumo["actor"], tsumo["pai"]) == ("tsumo", q["seat"], q["pai"])
        assert d["seat_events"][:-1] == q["seat_events"] and d["seat_events"][-1] == tsumo
        a, b = _by_kind(q["obs"]), _by_kind(d["obs"])
        ha, hb = a.pop("hands")[q["seat"]], b.pop("hands")[q["seat"]]
        assert sorted(map(str, ha + [b["drawn_tile"]])) == sorted(map(str, hb)) and len(ha) + 3 * len(a["melds"][q["seat"]]) == 13
        assert a.pop("drawable_count") == b.pop("drawable_count") + 1 == q["live"]
        assert (a.pop("drawn_tile"), a.pop("_legal_actions")) == (None, [])
        for x in ("drawn_tile", "_legal_actions", "waits", "is_tenpai"):
            b.pop(x)
        a.pop("waits"), a.pop("is_tenpai")
        assert a == b
        before = reacts.get((k, q["seat"], q["step"] - 1))
        if before:
            p, r = _by_kind(q["obs"]), _by_kind(before["obs"])
            assert [p[x] for x in ("hands", "melds", "waits", "is_tenpai")] == [r[x] for x in ("hands", "melds", "waits", "is_tenpai")]
            n_before += 1
    assert n_before > 20 and any(q["rinshan"] for _, q, _ in draws) or not any(e["type"] == "ankan" for ev in ks for e in ev)


def test_a_draw_redone_with_other_tiles(games):
    """observations_after_draw: the logged tile gives the seat's decision after the draw; every tile the seat does not
    see comes as the drawn tile (from another hand when the wall holds none), a tile it sees every copy of is refused;
    a tsumo win is the logged one less its ura dora. moves_after_draw gives the same moves and wins."""
    _, _, ks = games
    names = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC")
    name = lambda x: x if isinstance(x, str) else names[x]  # noqa: E731
    draws = _draws(ks)
    wins = [x for x in draws if x[2]["move"]["type"] == "hora"]
    full = _full_set()
    for k, q, d in random.Random(0).sample(draws, 8) + wins[:4]:
        seen = _visible(q["seat_events"]) + Counter(name(t) for t in _by_kind(q["obs"])["hands"][q["seat"]])
        tiles = [t for t in full if seen[t] < full[t]]
        out = observations_after_draw(ks[k], q["event"], [q["pai"]] + tiles)
        assert _by_kind(out[0]["obs"]) == _by_kind(d["obs"]) and out[0]["legal"] == d["legal"]
        assert moves_after_draw(ks[k], q["event"], [q["pai"]] + tiles) == [{x: o[x] for x in ("pai", "legal", "tsumo")}
                                                                            for o in out]
        for t, o in zip(tiles, out[1:]):
            assert name(_by_kind(o["obs"])["drawn_tile"]) == t == o["pai"]
            assert (o["tsumo"] is not None) == any(m["type"] == "hora" for m in o["legal"])
            assert o["tsumo"] is None or 33 not in o["tsumo"]["yaku"]
        for t in (t for t in full if seen[t] >= full[t]):
            with pytest.raises(ValueError, match="sees every"):
                observations_after_draw(ks[k], q["event"], [t])
    for k, q, d in wins:
        hora = next(e for e in ks[k] if e["type"] == "hora")
        w = observations_after_draw(ks[k], q["event"], [q["pai"]])[0]["tsumo"]
        ura = 33 in hora["yaku"]
        assert (w["fu"], w["yaku"]) == (hora["fu"], [y for y in hora["yaku"] if y != 33])
        assert w["han"] < hora["han"] if ura else (w["han"], w["deltas"]) == (hora["han"], hora["deltas"])
        assert w["ura_indicators"] == len(hora.get("ura_markers") or [])
    assert wins
    with pytest.raises(ValueError, match="is not a tsumo"):
        observations_after_draw(ks[0], next(i for i, e in enumerate(ks[0]) if e["type"] == "dahai"), ["1m"])
    with pytest.raises(ValueError, match="bad mjai tile"):
        observations_after_draw(ks[0], draws[0][1]["event"], ["0m"])
    with pytest.raises(ValueError, match="bad mjai tile"):
        moves_after_draw(ks[0], draws[0][1]["event"], ["0m"])


def test_score_wins_are_the_engine_s(games):
    """score_wins from the seat's observation and view alone: the logged rons (less their ura dora), the tsumo the
    engine scores at a redone draw (observations_after_draw), None where the engine offers no tsumo; its errors."""
    import base64
    _, _, ks = games
    rs = replay_decisions(ks, kinds=["react", "predraw"])
    n_ron = 0
    for k, r in enumerate(rs):
        for d in r["decisions"]:
            hora = next((e for e in ks[k] if e["type"] == "hora" and e["actor"] == d["seat"]), None)
            if d["kind"] != "react" or d["move"]["type"] != "hora" or hora is None:
                continue
            w = score_wins(d["obs"], d["seat_events"], [ks[k][d["event"]]["pai"]])[0]
            assert (w["fu"], w["yaku"]) == (hora["fu"], [y for y in hora["yaku"] if y != 33])
            if 33 not in hora["yaku"]:
                assert (w["han"], -w["ron"]) == (hora["han"], hora["deltas"][hora["target"]])
            # live=0: the same ron as houtei (6), but on a kakan (chankan, 3).
            h = score_wins(d["obs"], d["seat_events"], [ks[k][d["event"]]["pai"]], live=0)[0]
            if not w["yakuman"] and 3 not in w["yaku"]:
                assert sorted(set(w["yaku"]) | {6}) == h["yaku"] and h["han"] == w["han"] + (6 not in w["yaku"])
            n_ron += 1
    names = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC")
    draws = [(k, q) for k, r in enumerate(rs) for q in r["decisions"] if q["kind"] == "predraw"]
    n_tsumo = 0
    for k, q in random.Random(2).sample(draws, 12):
        hand = [x if isinstance(x, str) else names[x] for x in _by_kind(q["obs"])["hands"][q["seat"]]]
        seen = _visible(q["seat_events"]) + Counter(hand)
        tiles = [t for t in _full_set() if seen[t] < _full_set()[t]]
        outs = observations_after_draw(ks[k], q["event"], tiles)
        views = [json.loads(base64.b64decode(o["obs"]))["events"] for o in outs]
        for o, w in zip(outs, score_wins([o["obs"] for o in outs], views, [[t] for t in tiles], True)):
            e = o["tsumo"]
            assert (w[0] is None) == (e is None)
            if e:
                assert {x: w[0][x] for x in ("han", "fu", "yaku", "yakuman", "ura_indicators")} == \
                    {x: e[x] for x in ("han", "fu", "yaku", "yakuman", "ura_indicators")}
                oya = json.loads(base64.b64decode(o["obs"]))["oya"] == q["seat"]
                assert (w[0]["tsumo_oya"] == 0) == oya and w[0]["ron"] == 0   # a dealer's tsumo: no dealer's share
                h = score_wins(o["obs"], json.loads(base64.b64decode(o["obs"]))["events"], [o["pai"]], True, live=0)[0]
                if not w[0]["yakuman"]:   # live=0: haitei (5), but on a rinshan draw (4)
                    assert (5 in h["yaku"]) == (4 not in h["yaku"])
                n_tsumo += 1
    assert n_ron and n_tsumo
    k, q = draws[0]
    with pytest.raises(ValueError, match="holds 13 tiles"):
        score_wins(q["obs"], q["seat_events"], ["1m"], tsumo=True)
    after = observations_after_draw(ks[k], q["event"], [q["pai"]])[0]["obs"]
    other = next(t for t in ("E", "C", "1m", "9s") if t != q["pai"])
    with pytest.raises(ValueError, match="drawn tile"):
        score_wins(after, q["seat_events"] + [ks[k][q["event"]]], [other], tsumo=True)
    with pytest.raises(ValueError, match="bad mjai tile"):
        score_wins(q["obs"], q["seat_events"], ["0m"])
    with pytest.raises(ValueError, match="live must be"):
        score_wins(q["obs"], q["seat_events"], ["1m"], live=71)


def test_hand_waits_are_the_engines(games):
    """hand_waits / is_tenpai: the engine's waits of the 13 tiles (each predraw view: the observation's `waits`). A
    wait on a type the seat holds all four of counts when some are in its melds (karaten is tenpai, as the engine's
    riichi and exhaustive-draw tenpai); when all four are in its hand, only with `karaten_in_hand`."""
    import base64
    _, _, ks = games
    pre = [q for r in replay_decisions(ks[:6], kinds=["predraw"]) for q in r["decisions"]]
    names = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC")
    for q, w, t in zip(pre, hand_waits([q["obs"] for q in pre]), is_tenpai([q["obs"] for q in pre])):
        o = json.loads(base64.b64decode(q["obs"]))
        assert w == [names[x] for x in o["waits"]] and t == bool(w) == o["is_tenpai"]
    o = json.loads(base64.b64decode(next(q["obs"] for q in pre if not _by_kind(q["obs"])["melds"][q["seat"]])))
    seat = o["player_id"]
    for hand, waits, waits5 in (([0, 1, 2, 3], [], ["1m"]), ([0, 1, 2, 32], ["9m"], ["9m"])):
        o["hands"][seat] = hand + [40, 44, 48, 53, 56, 60, 96, 100, 104]  # 1111m (or 111m 9m) 234p 567p 789s
        b64 = base64.b64encode(json.dumps(o).encode()).decode()
        assert (hand_waits(b64), is_tenpai(b64)) == (waits, bool(waits))  # a wait on a fifth 1m is none
        assert (hand_waits(b64, karaten_in_hand=True), is_tenpai(b64, karaten_in_hand=True)) == (waits5, True)
    # 678m 345p 89p 33s with a 7p ankan: the 7p penchan is a wait (karaten), as the engine offers its riichi.
    o["hands"][seat] = [20, 24, 28, 40, 44, 48, 64, 68, 96, 97]
    o["melds"][seat] = [{"meld_type": "Ankan", "tiles": [60, 61, 62, 63], "opened": False, "from_who": -1,
                         "called_tile": None}]
    b64 = base64.b64encode(json.dumps(o).encode()).decode()
    assert (hand_waits(b64), is_tenpai(b64)) == (["7p"], True)
    with pytest.raises(ValueError, match="13"):
        hand_waits(observations_after_draw(ks[0], pre[0]["event"], [pre[0]["pai"]])[0]["obs"])


def test_score_wins_on_the_first_turn():
    """Tenhou and chiihou (a win on the first draw, no call before it) as the engine scores them at a redone draw;
    a call before the draw ends the first turn."""
    import base64
    hands = [["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],      # dealer: waits 4p
             ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "E", "S", "S"],          # waits E / S
             ["1m", "2m", "3m", "5p", "6p", "7p", "W", "W", "W", "N", "N", "P", "P"],
             ["9m", "9m", "9p", "9p", "1s", "1s", "F", "F", "C", "C", "6m", "7m", "8m"]]
    start = {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
             "scores": [25000] * 4, "dora_marker": "2s", "tehais": hands}
    cases = [([start, {"type": "tsumo", "actor": 0, "pai": "4p"}], 1, "4p", 35),
             ([start, {"type": "tsumo", "actor": 0, "pai": "C"}, {"type": "dahai", "actor": 0, "pai": "C",
                                                                   "tsumogiri": True},
               {"type": "tsumo", "actor": 1, "pai": "E"}], 3, "E", 36),
             ([start, {"type": "tsumo", "actor": 0, "pai": "P"}, {"type": "dahai", "actor": 0, "pai": "P",
                                                                   "tsumogiri": True},
               {"type": "pon", "actor": 2, "target": 0, "pai": "P", "consumed": ["P", "P"]},
               {"type": "dahai", "actor": 2, "pai": "1m", "tsumogiri": False},
               {"type": "tsumo", "actor": 3, "pai": "S"}, {"type": "dahai", "actor": 3, "pai": "S", "tsumogiri": True},
               {"type": "tsumo", "actor": 0, "pai": "4p"}], 7, "4p", None)]
    for events, i, pai, yakuman in cases:
        o = observations_after_draw(events, i, [pai])[0]
        w = score_wins(o["obs"], json.loads(base64.b64decode(o["obs"]))["events"], [pai], tsumo=True)[0]
        assert {x: w[x] for x in ("han", "fu", "yaku", "yakuman")} == \
            {x: o["tsumo"][x] for x in ("han", "fu", "yaku", "yakuman")}
        assert (yakuman in w["yaku"]) if yakuman else not ({35, 36} & set(w["yaku"]))


def _start(tehais):
    return {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
            "scores": [25000] * 4, "dora_marker": "9s", "tehais": [h.split() for h in tehais]}


def _ankans(seat, tiles, draws):
    """Ankans of `tiles` by the seat, each followed by its rinshan draw."""
    return [e for t, d in zip(tiles, draws) for e in ({"type": "ankan", "actor": seat, "consumed": [t] * 4},
                                                       {"type": "tsumo", "actor": seat, "pai": d})]


def _cut(seat, pai, reach=False):
    """The seat's draw of `pai` and its tsumogiri, declaring riichi with it if `reach`."""
    return ([{"type": "tsumo", "actor": seat, "pai": pai}] + [{"type": "reach", "actor": seat}] * reach
            + [{"type": "dahai", "actor": seat, "pai": pai, "tsumogiri": True}])


def _types(events, seat):
    return sorted(a["type"] for a in legal_actions({"events": events, "seat": seat}))


def _ends(events, seat, actions):
    """The kyoku's end after each action of the seat ("hora" or the ryukyoku's reason) and the draws before it."""
    out = play_out([{"events": events, "seat": seat, "actions": actions, "samples": [{"seed": 0}]}],
                   players="tsumogiri", record_events=True)[0]
    return [(r["end"] if r["end"] == "hora" else r["ryukyoku"]["reason"],
             sum(e["type"] == "tsumo" for e in r["events"])) for r, in out]


def test_kans_and_the_abortive_draws_on_a_passed_discard():
    """As on Tenhou: no 5th kan; the discard after a 4th kan by two or more seats can only be won on, and passed it ends
    the kyoku; four kans by one seat play on; a passed win on the 4th riichi's declaration tile ends the kyoku."""
    # Seat 0 makes three kans and seat 1 the 4th, then discards 8p; seat 2 holds 8p8p and wins on it (ittsu).
    ev = [_start(["E E E E S S S S W W W W P", "N N N N 1m 2m 3m 4m 6m 7m 8m 1p 2p",
                  "1m 2m 3m 4m 5m 6m 7m 8m 9m 8p 8p 1s 1s", "1m 2m 3m 4m 6m 7m 8m 1p 2p 3p 1s 2s 3s"]),
          {"type": "tsumo", "actor": 0, "pai": "P"}, *_ankans(0, "ESW", "FFC"),
          {"type": "dahai", "actor": 0, "pai": "C", "tsumogiri": True},
          {"type": "tsumo", "actor": 1, "pai": "9s"}, *_ankans(1, "N", ["8p"]),
          {"type": "dahai", "actor": 1, "pai": "8p", "tsumogiri": True}]
    assert _types(ev, 2) == ["hora", "none"]
    assert _ends(ev, 2, [{"type": "none"}, {"type": "hora"}]) == [("suukansansen", 0), ("hora", 0)]
    # Seat 0 makes all four kans and discards 8p: seat 1 holding 8p8p8p 6p7p may chi or pon, not kan.
    ev = [_start(["E E E E S S S S W W W W N", "8p 8p 8p 6p 7p 1m 2m 3m 4m 1s 2s 3s 9s",
                  "1m 2m 3m 5m 6m 7m 1p 2p 3p 1s 2s 3s F", "1m 2m 3m 5m 6m 7m 1p 2p 3p 1s 2s 3s C"]),
          {"type": "tsumo", "actor": 0, "pai": "N"}, *_ankans(0, "ESWN", ["N", "N", "P", "8p"]),
          {"type": "dahai", "actor": 0, "pai": "8p", "tsumogiri": True}]
    assert _types(ev, 1) == ["chi", "none", "pon"]
    # Seats 1-3 declare riichi, then seat 0 with a W that seat 2 (tanki W) can win on.
    ev = [_start(["1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 1p 2p 3p", "1m 2m 3m 4m 5m 6m 7m 8m 9m 9p 9p 7s 8s",
                  "1m 2m 3m 4m 5m 6m 7m 8m 9m 1s 2s 3s W", "2p 3p 4p 5p 6p 7p 2s 3s 4s 6s 7s E E"]),
          *_cut(0, "N"), *_cut(1, "S", True), *_cut(2, "F", True), *_cut(3, "C", True), *_cut(0, "W", True)]
    assert _types(ev, 2) == ["hora", "none"]
    assert _ends(ev, 2, [{"type": "none"}, {"type": "hora"}]) == [("suucha_riichi", 0), ("hora", 0)]
