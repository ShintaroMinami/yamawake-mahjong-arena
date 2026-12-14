//! The Rust entry (`yamawake::external`), used as another crate uses it: it gives the Python player's recorded
//! answers (`tests/external/choose_cases.json`, from `choose_cases.py`), its riichi tile is the discard a seat plays
//! after the declaration, `legal_moves` lists a decision's moves, and one bot serves many threads. A logged kyoku
//! replays as it was played (`reaction_masks`, `replay_predraw`, `observations_after_draw`, `moves_after_draw`), and
//! `score_wins` scores a seat's wins as the engine does. `sp` gives the values of Python's `run_sp`.

use std::collections::HashMap;

use yamawake::external::{
    CHI, Choice, DAIMINKAN, PON, RON, Suzume, SuzumeSeat, legal_moves, moves_after_draw, moves_after_draw_mjai,
    observation_from_base64, observations_after_draw, observations_after_draw_mjai, reaction_masks, reaction_masks_mjai,
    replay_predraw, replay_predraw_mjai, score_wins, sp,
};
use yamawake::riichienv_core::action::{Action, ActionType, Phase};
use yamawake::riichienv_core::replay::MjaiEvent;
use yamawake::riichienv_core::rule::GameRule;
use yamawake::riichienv_core::state::GameState;
use yamawake::serde_json::{self, Value, json};

fn cases() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/external/choose_cases.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("choose_cases.json")).expect("cases JSON")
}

/// `[action_type, tile, sorted consume_tiles]`, as the Python recorder writes an action.
fn act_of(a: &Action) -> Value {
    let mut c = a.consume_tiles.clone();
    c.sort_unstable();
    json!([a.action_type as u8, a.tile, c])
}

/// Equal JSON, the scores to 1e-9 (the models' sums may round differently on another platform).
fn same_choice(got: &Value, want: &Value, i: usize) {
    let strip = |v: &Value| {
        let mut v = v.clone();
        v.as_object_mut().unwrap().remove("scores");
        v
    };
    assert_eq!(strip(got), strip(want), "case {i}");
    match (got["scores"].as_array(), want["scores"].as_array()) {
        (None, None) => {}
        (Some(g), Some(w)) => {
            assert_eq!(g.len(), w.len(), "case {i}: scores");
            for (x, y) in g.iter().zip(w) {
                match (x.as_f64(), y.as_f64()) {
                    (None, None) => {}
                    (Some(x), Some(y)) => assert!((x - y).abs() < 1e-9, "case {i}: score {x} vs {y}"),
                    _ => panic!("case {i}: scores {g:?} vs {w:?}"),
                }
            }
        }
        _ => panic!("case {i}: scores {} vs {}", got["scores"], want["scores"]),
    }
}

/// The typed fields agree with each other and with the JSON.
fn consistent(c: &Choice, i: usize) {
    let k = c.choice_index.unwrap_or_else(|| panic!("case {i}: no choice index"));
    let m = &c.legal[k];
    assert_eq!(m.mjai, c.choice, "case {i}");
    assert_eq!(m.riichi, c.riichi_tile.is_some(), "case {i}");
    match c.riichi_tile {
        Some(t) => {
            assert_eq!(c.action.action_type, ActionType::Riichi, "case {i}");
            assert_eq!((m.action.action_type, m.action.tile), (ActionType::Discard, Some(t)), "case {i}");
        }
        None => assert_eq!(m.action, c.action, "case {i}"),
    }
    if c.basis == "model" {
        let s = c.scores.as_ref().unwrap_or_else(|| panic!("case {i}: a model's choice without scores"));
        let top = s.iter().flatten().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(s[k], Some(top), "case {i}: the choice is not the best score");
    }
}

/// Each case: (spec, observation base64, its events, the recorded case).
fn each_case(data: &Value) -> Vec<(&str, &str, &[Value], &Value)> {
    let kyokus = data["kyokus"].as_array().unwrap();
    data["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let events = kyokus[c["kyoku"].as_u64().unwrap() as usize].as_array().unwrap();
            (c["spec"].as_str().unwrap(), c["obs"].as_str().unwrap(), &events[..c["n_events"].as_u64().unwrap() as usize], c)
        })
        .collect()
}

#[test]
fn the_rust_entry_gives_the_python_players_answers() {
    let data = cases();
    let cases = each_case(&data);
    assert!(cases.len() >= 40);
    for (i, &(spec, obs, events, case)) in cases.iter().enumerate() {
        let bot = Suzume::from_spec(spec).unwrap();
        let obs = observation_from_base64(obs, events).unwrap();
        let c = bot.choose(&obs, events).unwrap();
        same_choice(&c.to_json(), &case["choose"], i);
        consistent(&c, i);
        assert_eq!(act_of(&c.action), case["act"], "case {i}: the choice's action");
        assert_eq!(act_of(&bot.decide(&obs, events).unwrap()), case["act"], "case {i}: decide");
        assert_eq!(json!(c.riichi_tile), case["riichi_tile"], "case {i}: the riichi tile");
        assert_eq!(SuzumeSeat::new(bot).choose(&obs, events).unwrap(), c, "case {i}: a new seat");
        assert_eq!(legal_moves(&obs), c.legal, "case {i}: the legal moves without a decision");
    }
}

#[test]
fn one_bot_serves_many_threads() {
    fn shared<T: Send + Sync + Copy>() {}
    fn sent<T: Send>() {}
    shared::<Suzume>();
    sent::<SuzumeSeat>();
    sent::<Choice>();
    let data = cases();
    let cases = each_case(&data);
    let bot = Suzume::from_spec("suzume").unwrap();
    let mine: Vec<_> = cases.iter().filter(|c| c.0 == "suzume").collect();
    let alone: Vec<Choice> =
        mine.iter().map(|&&(_, obs, ev, _)| bot.choose(&observation_from_base64(obs, ev).unwrap(), ev).unwrap()).collect();
    let together: Vec<Choice> = std::thread::scope(|s| {
        let handles: Vec<_> = mine
            .iter()
            .map(|&&(_, obs, ev, _)| s.spawn(move || bot.choose(&observation_from_base64(obs, ev).unwrap(), ev).unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(alone, together);
}

/// The kyoku's events from the engine's log (from its last `start_kyoku`).
fn kyoku_events(st: &GameState) -> Vec<Value> {
    let start = st.mjai_log.iter().rposition(|l| l.contains("\"start_kyoku\"")).unwrap_or(0);
    st.mjai_log[start..].iter().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// East-only games played by fresh choices (a riichi: the declaration, then `riichi_tile`), each seat also kept as a
/// `SuzumeSeat`: the seat decides as the fresh choice does, and after its riichi discards `riichi_tile`.
#[test]
fn a_riichi_tile_is_the_discard_after_the_declaration() {
    let bot = Suzume::from_spec("suzume").unwrap();
    let (mut riichi, mut decisions) = (0, 0);
    for seed in 0..3 {
        let mut st = GameState::new(1, false, Some(seed), 0, GameRule::default_tenhou());
        let mut seats: Vec<SuzumeSeat> = (0..4).map(|_| SuzumeSeat::new(bot)).collect();
        let mut declared: [Option<u8>; 4] = [None; 4];
        while !st.is_done {
            let actors = match st.phase {
                Phase::WaitAct => vec![st.current_player],
                Phase::WaitResponse => st.active_players.clone(),
            };
            let events = kyoku_events(&st);
            let mut acts = HashMap::new();
            for p in actors {
                let obs = st.get_observation(p);
                let seat = &mut seats[usize::from(p)];
                let a = match declared[usize::from(p)].take() {
                    Some(t) => {
                        let a = seat.decide(&obs, &events).unwrap();
                        assert_eq!((a.action_type, a.tile), (ActionType::Discard, Some(t)), "seed {seed}");
                        a
                    }
                    None => {
                        let c = bot.choose(&obs, &events).unwrap();
                        assert_eq!(seat.choose(&obs, &events).unwrap(), c, "seed {seed}");
                        if c.riichi_tile.is_some() {
                            riichi += 1;
                        }
                        declared[usize::from(p)] = c.riichi_tile;
                        c.action
                    }
                };
                decisions += 1;
                acts.insert(p, a);
            }
            st.step(&acts);
            assert!(st.last_error.is_none(), "seed {seed}: {:?}", st.last_error);
        }
    }
    assert!(riichi >= 3, "{riichi} riichi in {decisions} decisions");
}

/// `mlp=f32`: the scores stay within f32 rounding of f64's, and every choice that f64's scores make by a clear margin
/// is the same.
#[test]
fn f32_networks_play_as_f64_but_near_ties() {
    let data = cases();
    let (mut checked, mut scored) = (0, 0);
    for &(spec, obs, events, _) in &each_case(&data) {
        let (a, b) = (Suzume::from_spec(spec).unwrap(), Suzume::from_spec(&format!("{spec}:mlp=f32")).unwrap());
        let obs = observation_from_base64(obs, events).unwrap();
        let (ca, cb) = (a.choose(&obs, events).unwrap(), b.choose(&obs, events).unwrap());
        assert_eq!(ca.legal, cb.legal);
        let (Some(sa), Some(sb)) = (&ca.scores, &cb.scores) else {
            assert_eq!(ca, cb, "{spec}: a rule's decision");
            continue;
        };
        scored += 1;
        for (x, y) in sa.iter().zip(sb) {
            match (x, y) {
                (Some(x), Some(y)) => assert!((x - y).abs() < 1e-4, "{spec}: score {x} vs {y}"),
                (None, None) => {}
                _ => panic!("{spec}: scores {sa:?} vs {sb:?}"),
            }
        }
        let mut top: Vec<f64> = sa.iter().flatten().copied().collect();
        top.sort_by(|x, y| y.total_cmp(x));
        if top.len() < 2 || top[0] - top[1] > 1e-3 {
            assert_eq!((ca.choice_index, &ca.action), (cb.choice_index, &cb.action), "{spec}");
            checked += 1;
        }
    }
    assert!(scored >= 30 && checked >= scored - 2, "{checked} of {scored}");
}

#[test]
fn specs_take_the_python_players_options() {
    assert_eq!(Suzume::builtin_sets().collect::<Vec<_>>(), ["suzume", "suzume-rla225"]);
    assert!(Suzume::from_spec("suzume:aggression=0.5:call_shift=0.3:riichi_shift=-0.2:win=0:call=1").is_ok());
    assert!(Suzume::from_spec("suzume-rla225:mlp=f32").is_ok() && Suzume::from_spec("suzume:mlp=F64").is_ok());
    assert!(Suzume::new("suzume", [("aggression", "-1"), ("call", "false")]).is_ok());
    for (spec, err) in [
        ("suzume:aggression=2", "not in [-1, 1]"),
        ("suzume:aggression=x", "not a number"),
        ("suzume:call=2", "not 0 or 1"),
        ("suzume:kan=0", "takes only"),
        ("suzume:aggression", "not KEY=VALUE"),
        ("suzume:mlp=f16", "not f64 or f32"),
        ("suzume-rla225:aggression=0.5", "without push / fold"),
    ] {
        let e = Suzume::from_spec(spec).unwrap_err();
        assert!(e.contains(err), "{spec}: {e}");
    }
}

/// What the engine offered at one draw while the game was played.
struct Drew {
    event: usize,
    seat: u8,
    /// The engine steps of the kyoku before the seat's decision.
    step: usize,
    /// The seat's hand (tile kinds), its view of the kyoku and its legal moves then, the live wall left.
    hand: Vec<u32>,
    view: Vec<String>,
    legal: Vec<Value>,
    live: u8,
    /// The `hora` line when the seat won there.
    won: Option<Value>,
}

/// A tile id's kind (the red fives apart).
fn kind(t: u32) -> u32 {
    if matches!(t, 16 | 52 | 88) { 34 + t / 36 } else { t / 4 }
}

/// East-only games played by suzume, the engine's offers recorded as they came: each response window's legal
/// actions, each draw's step, the seat's view and legal moves there, its tsumo wins. The logged kyokus, replayed,
/// give them back, from mjai values and from riichienv's parsed events alike.
#[test]
fn logged_kyokus_replay_as_they_were_played() {
    let bot = Suzume::from_spec("suzume").unwrap();
    let (mut n_windows, mut n_draws, mut n_wins) = (0, 0, 0);
    for seed in 0..2 {
        let mut st = GameState::new(1, false, Some(seed), 0, GameRule::default_tenhou());
        let mut windows: Vec<HashMap<usize, [u8; 4]>> = Vec::new();
        let mut draws: Vec<Vec<Drew>> = Vec::new();
        let mut step = 0;
        while !st.is_done {
            let events = kyoku_events(&st);
            let k = st.mjai_log.iter().filter(|l| l.contains("\"start_kyoku\"")).count() - 1;
            if k == windows.len() {
                windows.push(HashMap::new());
                draws.push(Vec::new());
                step = 0;
            }
            let mut acts = HashMap::new();
            if st.phase == Phase::WaitResponse {
                let j = events.iter().rposition(|e| matches!(e["type"].as_str(), Some("dahai" | "kakan" | "ankan"))).unwrap();
                let m = windows[k].entry(j).or_insert([0; 4]);
                for p in st.active_players.clone() {
                    let obs = st.get_observation(p);
                    for a in obs.legal_actions_method() {
                        m[usize::from(p)] |= match a.action_type {
                            ActionType::Ron => RON,
                            ActionType::Pon => PON,
                            ActionType::Daiminkan => DAIMINKAN,
                            ActionType::Chi => CHI,
                            _ => 0,
                        };
                    }
                    acts.insert(p, bot.choose(&obs, &events).unwrap().action);
                }
            } else {
                let p = st.current_player;
                let s = usize::from(p);
                let last = events.last().unwrap();
                let drew = last["type"] == "tsumo" && last["actor"] == json!(p);
                st.player_event_counts[s] = st.kyoku_start_event_counts[s];
                let obs = st.get_observation(p);
                let a = bot.choose(&obs, &events).unwrap().action;
                if drew {
                    draws[k].push(Drew {
                        event: events.len() - 1,
                        seat: p,
                        step,
                        hand: obs.hands[s].iter().map(|&t| kind(t)).collect(),
                        view: obs.new_events(),
                        legal: legal_moves(&obs).into_iter().map(|m| m.mjai).collect(),
                        live: obs.drawable_count,
                        won: None,
                    });
                }
                acts.insert(p, a);
            }
            let tsumo = acts.values().any(|a| a.action_type == ActionType::Tsumo);
            st.step(&acts);
            assert!(st.last_error.is_none(), "seed {seed}: {:?}", st.last_error);
            step += 1;
            if tsumo {
                let hora = st.mjai_log.iter().rev().find(|l| l.contains("\"hora\"")).unwrap();
                draws[k].last_mut().unwrap().won = Some(serde_json::from_str(hora).unwrap());
            }
        }
        let all: Vec<Value> = st.mjai_log.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
        let starts: Vec<usize> = (0..all.len()).filter(|&i| all[i]["type"] == "start_kyoku").collect();
        assert_eq!(starts.len(), windows.len());
        for (k, &s0) in starts.iter().enumerate() {
            let end = all[s0..].iter().position(|e| e["type"] == "end_kyoku").map_or(all.len(), |x| s0 + x);
            let evs = &all[s0..end];
            // riichienv's `MjaiEvent` reads a hora's yaku as (name, han) pairs; the engine logs ids.
            let parsed: Vec<MjaiEvent> = evs
                .iter()
                .map(|e| {
                    let mut e = e.clone();
                    e.as_object_mut().unwrap().remove("yaku");
                    serde_json::from_value(e).unwrap()
                })
                .collect();
            let masks = reaction_masks(evs).unwrap();
            assert_eq!(reaction_masks_mjai(&parsed).unwrap(), masks, "seed {seed} kyoku {k}");
            let discards: Vec<usize> =
                (0..evs.len()).filter(|&i| matches!(evs[i]["type"].as_str(), Some("dahai" | "kakan"))).collect();
            assert_eq!(masks.iter().map(|(j, _)| *j).collect::<Vec<_>>(), discards, "seed {seed} kyoku {k}");
            for (j, m) in &masks {
                assert_eq!(*m, windows[k].get(j).copied().unwrap_or([0; 4]), "seed {seed} kyoku {k} events[{j}]");
            }
            n_windows += windows[k].len();
            let pre = replay_predraw(evs).unwrap();
            let pre_m = replay_predraw_mjai(&parsed).unwrap();
            assert_eq!(pre.len(), draws[k].len(), "seed {seed} kyoku {k}");
            for ((a, b), d) in pre.iter().zip(&pre_m).zip(&draws[k]) {
                let at = format!("seed {seed} kyoku {k} events[{}]", d.event);
                assert_eq!((a.seat, a.event, a.step, a.live_before, a.rinshan, &a.pai),
                           (b.seat, b.event, b.step, b.live_before, b.rinshan, &b.pai), "{at}");
                assert_eq!(a.obs.serialize_to_base64().unwrap(), b.obs.serialize_to_base64().unwrap(), "{at}");
                assert_eq!((a.seat, a.event, a.step, a.live_before), (d.seat, d.event, d.step, u32::from(d.live) + 1), "{at}");
                assert_eq!(a.obs.new_events(), d.view[..d.view.len() - 1], "{at}");
                let after = observations_after_draw(evs, a.event, &[a.pai.as_str()]).unwrap();
                let after_m = observations_after_draw_mjai(&parsed, a.event, &[a.pai.as_str()]).unwrap();
                let (x, y) = (&after[0], &after_m[0]);
                assert_eq!(x.obs.serialize_to_base64().unwrap(), y.obs.serialize_to_base64().unwrap(), "{at}");
                assert_eq!((&x.tsumo, x.legal.len()), (&y.tsumo, y.legal.len()), "{at}");
                let mut h: Vec<u32> = a.obs.hands[usize::from(a.seat)].iter().map(|&t| kind(t)).collect();
                h.push(kind(u32::from(x.obs.drawn_tile.unwrap())));
                let mut want = d.hand.clone();
                (h.sort_unstable(), want.sort_unstable());
                assert_eq!(h, want, "{at}");
                assert_eq!(x.obs.new_events(), d.view, "{at}");
                assert_eq!(x.legal.iter().map(|m| m.mjai.clone()).collect::<Vec<_>>(), d.legal, "{at}");
                assert_eq!(x.tsumo.is_some(), d.legal.iter().any(|m| m["type"] == "hora"), "{at}");
                for m in [moves_after_draw(evs, a.event, &[a.pai.as_str()]).unwrap(),
                          moves_after_draw_mjai(&parsed, a.event, &[a.pai.as_str()]).unwrap()] {
                    assert_eq!((&m[0].pai, &m[0].legal, &m[0].tsumo), (&x.pai, &x.legal, &x.tsumo), "{at}");
                }
                if let Some(hora) = &d.won {
                    let w = x.tsumo.as_ref().unwrap();
                    let yaku: Vec<u32> = serde_json::from_value(hora["yaku"].clone()).unwrap();
                    let ura = yaku.contains(&33);
                    assert_eq!(w.fu, hora["fu"].as_u64().unwrap() as u32, "{at}");
                    assert_eq!(w.yaku, yaku.into_iter().filter(|&y| y != 33).collect::<Vec<_>>(), "{at}");
                    if ura {
                        assert!(i64::from(w.han) < hora["han"].as_i64().unwrap(), "{at}");
                    } else {
                        assert_eq!((json!(w.han), json!(w.deltas)), (hora["han"].clone(), hora["deltas"].clone()), "{at}");
                    }
                    assert_eq!(w.ura_indicators, hora["ura_markers"].as_array().map_or(0, Vec::len), "{at}");
                    n_wins += 1;
                }
                n_draws += 1;
            }
        }
    }
    assert!(n_windows >= 100 && n_draws >= 500 && n_wins >= 2, "{n_windows} windows, {n_draws} draws, {n_wins} wins");
}

/// A tile id's mjai name.
fn mjai(t: u8) -> String {
    match t {
        16 => "5mr".into(),
        52 => "5pr".into(),
        88 => "5sr".into(),
        _ if t >= 108 => ["E", "S", "W", "N", "P", "F", "C"][usize::from(t / 4 - 27)].into(),
        _ => format!("{}{}", t / 4 % 9 + 1, ["m", "p", "s"][usize::from(t / 36)]),
    }
}

/// Every ron and tsumo the engine offered while suzume played, won on a copy of the game: `score_wins`, from the
/// seat's observation and view alone, gives the engine's win (its ura dora aside), and at every draw a win exactly
/// when the engine offers the tsumo.
#[test]
fn score_wins_is_the_engines_win() {
    let bot = Suzume::from_spec("suzume").unwrap();
    let (mut rons, mut tsumos, mut draws) = (0, 0, 0);
    for seed in 0..3 {
        let mut st = GameState::new(1, false, Some(seed), 0, GameRule::default_tenhou());
        while !st.is_done {
            let events = kyoku_events(&st);
            let actors = match st.phase {
                Phase::WaitAct => vec![st.current_player],
                Phase::WaitResponse => st.active_players.clone(),
            };
            let mut acts = HashMap::new();
            for &p in &actors {
                let s = usize::from(p);
                st.player_event_counts[s] = st.kyoku_start_event_counts[s];
                let obs = st.get_observation(p);
                let view: Vec<Value> = obs.new_events().iter().map(|l| serde_json::from_str(l).unwrap()).collect();
                let legal = obs.legal_actions_method();
                let offered = legal.iter().find(|a| matches!(a.action_type, ActionType::Ron | ActionType::Tsumo));
                if st.phase == Phase::WaitAct && let Some(d) = st.drawn_tile {
                    let w = score_wins(&obs, &view, &[mjai(d).as_str()], true).unwrap();
                    assert_eq!(w[0].is_some(), offered.is_some(), "seed {seed}: tsumo of {} offered {offered:?}", mjai(d));
                    draws += 1;
                }
                if let Some(a) = offered {
                    let tsumo = a.action_type == ActionType::Tsumo;
                    let mut c = st.clone();
                    c.defer_next_round = true; // the win stays in place, the next kyoku not dealt
                    let mut win = HashMap::from([(p, a.clone())]);
                    for &q in actors.iter().filter(|&&q| q != p) {
                        win.insert(q, Action::new(ActionType::Pass, None, vec![], Some(q)));
                    }
                    c.step(&win);
                    let e = &c.win_results[&p];
                    let mut eyaku = e.yaku.clone();
                    eyaku.sort_unstable();
                    let w = score_wins(&obs, &view, &[mjai(a.tile.unwrap()).as_str()], tsumo).unwrap()[0].clone().unwrap();
                    let at = format!("seed {seed}: {} of seat {p} on {}", if tsumo { "tsumo" } else { "ron" }, mjai(a.tile.unwrap()));
                    assert_eq!((w.fu, &w.yaku), (e.fu, &eyaku.iter().copied().filter(|&y| y != 33).collect()), "{at}");
                    if eyaku.contains(&33) {
                        assert!(w.han < e.han, "{at}");
                    } else {
                        let delta: Vec<i32> = (0..4).map(|i| c.players[i].score - st.players[i].score).collect();
                        let pay: Vec<i32> = (0..4u8)
                            .map(|i| match (tsumo, i == p) {
                                (_, true) => delta[usize::from(i)],
                                (false, false) => if Some(i) == st.last_discard.map(|x| x.0) { -(w.ron as i32) } else { 0 },
                                (true, false) => -((if i == st.oya { w.tsumo_oya } else { w.tsumo_ko }) as i32),
                            })
                            .collect();
                        assert_eq!((w.han, &pay), (e.han, &delta), "{at}");
                    }
                    assert_eq!(w.ura_indicators, if st.players[s].riichi_declared { st.wall.dora_indicators.len() } else { 0 });
                    assert!(w.tsumo_oya == 0 || (tsumo && p != st.oya), "{at}: a dealer's tsumo has no dealer's share");
                    if tsumo { tsumos += 1 } else { rons += 1 }
                }
                acts.insert(p, bot.choose(&obs, &events).unwrap().action);
            }
            st.step(&acts);
            assert!(st.last_error.is_none(), "seed {seed}: {:?}", st.last_error);
        }
    }
    assert!(rons >= 3 && tsumos >= 3 && draws >= 500, "{rons} rons, {tsumos} tsumos, {draws} draws");
}

/// `sp` gives `run_sp`'s values (the first of tests/eval/sp_cases.py's payloads), with and without a cache.
#[test]
fn sp_is_run_sp() {
    let mut hand = [0u8; 34];
    for t in [0, 4, 4, 6, 8, 8, 12, 14, 18, 22, 24, 24, 29, 33] {
        hand[t] += 1;
    }
    let mut seen = hand;
    seen[14] += 1;
    let input = sp::Input {
        hand,
        akas_in_hand: [false; 3],
        seen_counts: seen,
        akas_seen: [false; 3],
        draws_left: 12,
        own_turn: true,
        last_draw_is_haitei: false,
        double_riichi_possible: false,
        riichi_when_tenpai: true,
        is_menzen: true,
        player_wind: 30,
        round_wind: 27,
        dora_indicators: vec![14],
        meld_dora_han: 0,
        melds: Vec::new(),
        collect_tiles: Vec::new(),
        ron: None,
    };
    let full = sp::Solver::new(&input).run();
    // (tile, tenpai, win, points) of Python's first and last candidates
    let want = [
        (14, 0.16782778046499738, 0.012137864579711175, 106.56539325417589),
        (22, 0.16276159992043762, 0.01171456065717413, 94.67008969804775),
    ];
    assert_eq!(full.len(), 8);
    for (c, (tile, tenpai, win, ev)) in [&full[0], &full[7]].into_iter().zip(want) {
        assert_eq!((c.tile_type, c.win.len()), (tile, 12));
        for (x, y) in [(c.tenpai[0], tenpai), (c.win[0], win), (c.ev[0], ev)] {
            assert!((x - y).abs() < 1e-9 * y, "tile {tile}: {x} vs {y}");
        }
    }
    let first = |v: &[sp::Candidate]| v.iter().map(|c| (c.tile_type, c.tenpai[0], c.win[0], c.ev[0])).collect::<Vec<_>>();
    let mut cache = sp::EvalCache::default();
    for _ in 0..2 {
        assert_eq!(first(&sp::Solver::run_cached(&input, &mut cache)), first(&full));
    }
}
