//! Forks of the lockstep loop (`LockstepLoop::fork`): a fork that plays the parent's own move replays the parent's
//! kyoku, sibling forks share every seat's draws under `split_wall`, simultaneous deciders are asked again, and
//! released indices are reused.

use riichienv_core::action::{Action, ActionType};
use riichienv_core::observation::Observation;
use riichienv_core::rule::GameRule;
use serde_json::Value;

use super::{ActionSpec, Batch, Bot, LockstepLoop, tsumogiri};
use crate::rulebot::config::RulebotConfig;

/// The exact spec of an action.
fn spec(a: &Action) -> ActionSpec {
    let mut c = a.consume_tiles.clone();
    c.sort_unstable();
    (a.action_type as u8, a.tile, c)
}

/// A move that depends on the observation alone: win when possible, else the tsumogiri bot's move (no calls).
fn policy(b64: &str) -> Action {
    let obs = Observation::deserialize_from_base64(b64).unwrap();
    let legal = obs.legal_actions_method();
    legal
        .iter()
        .find(|a| matches!(a.action_type, ActionType::Tsumo | ActionType::Ron))
        .cloned()
        .unwrap_or_else(|| tsumogiri(&obs).unwrap())
}

fn legal_of(b64: &str) -> Vec<Action> {
    Observation::deserialize_from_base64(b64).unwrap().legal_actions_method()
}

fn new_loop(seeds: &[u64], split: bool, bots: Vec<(u8, Bot)>) -> LockstepLoop {
    let bot_seats = seeds.iter().map(|_| bots.clone()).collect();
    LockstepLoop::new(seeds, 2, bot_seats, Vec::new(), split, GameRule::default_tenhou()).unwrap()
}

/// Apply `policy` to every row of `batch`.
fn apply_policy(lp: &mut LockstepLoop, batch: &Batch) {
    let specs: Vec<ActionSpec> = batch.obs.iter().map(|o| spec(&policy(o))).collect();
    lp.apply(&specs).unwrap();
}

/// Play until every fork in `forks` has a result; returns them (events recorded).
fn finish(lp: &mut LockstepLoop, forks: &[usize]) -> Vec<Value> {
    loop {
        if let Some(r) = forks.iter().map(|&f| lp.fork_result(f, true).unwrap()).collect::<Option<Vec<_>>>() {
            return r;
        }
        let batch = lp.collect().unwrap().expect("the forks still play");
        apply_policy(lp, &batch);
    }
}

/// The game's mjai events from line `from` to the end of that kyoku (the hora / ryukyoku events included; the
/// end_kyoku and what follows left out).
fn kyoku_tail(lp: &LockstepLoop, game: usize, from: usize) -> Vec<Value> {
    lp.slots[game].state.mjai_log[from..]
        .iter()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .take_while(|e| !matches!(e["type"].as_str(), Some("end_kyoku" | "start_kyoku" | "end_game")))
        .collect()
}

/// A fork's events without the `rinshan` marks and the end_kyoku event (the parent's raw log has neither).
fn plain(events: &Value) -> Vec<Value> {
    events
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] != "end_kyoku")
        .map(|e| {
            let mut e = e.clone();
            e.as_object_mut().unwrap().remove("rinshan");
            e
        })
        .collect()
}

/// Collect until a row satisfies `want` (row index, batch); applies the policy to the batches before it.
fn collect_until(lp: &mut LockstepLoop, mut want: impl FnMut(usize, &Batch, &LockstepLoop) -> bool) -> (Batch, usize) {
    loop {
        let batch = lp.collect().unwrap().expect("a matching decision before the games end");
        if let Some(r) = (0..batch.games.len()).find(|&r| want(r, &batch, lp)) {
            return (batch, r);
        }
        apply_policy(lp, &batch);
    }
}

#[test]
fn a_fork_of_the_parents_own_move_replays_its_kyoku() {
    // Seat 1 is a rulebot and seat 3 suzume (their decisions of the fork's tick carry over); 0 and 2 play outside.
    let a1 = crate::suzume::a1::A1Config::builtin("suzume").unwrap();
    let with_bots = vec![(1, Bot::Rulebot(RulebotConfig::default())), (3, Bot::A1(a1))];
    for (split, bots) in [(false, with_bots.clone()), (true, with_bots), (true, Vec::new())] {
        let mut lp = new_loop(&[5, 6], split, bots.clone());
        // A discard of game 1 some way into its first kyoku, after its first call or riichi if any.
        let mut n = 0;
        let (batch, r) = collect_until(&mut lp, |r, b, _| {
            n += 1;
            b.games[r] == 1 && n > 40
        });
        let (g, seat) = (batch.games[r], batch.seats[r]);
        let own = spec(&policy(&batch.obs[r]));
        let from = lp.slots[g].state.mjai_log.len();
        let forks = lp.fork(g, seat, &[own.clone(), own], &[None]).unwrap();
        assert_eq!(forks, [2, 3]);
        // A fork holds no log before its fork point.
        assert!(lp.slots[forks[0]].state.mjai_log.is_empty());
        apply_policy(&mut lp, &batch);
        let res = finish(&mut lp, &forks);
        assert_eq!(res[0], res[1], "split {split}: the same move twice");
        assert_eq!(plain(&res[0]["events"]), kyoku_tail(&lp, g, from), "split {split}: the parent's kyoku");
        // The parent's next kyoku starts from the fork's final scores.
        let next = lp.slots[g].state.mjai_log[from..]
            .iter()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .find(|e| e["type"] == "start_kyoku" || e["type"] == "end_game")
            .expect("the parent's kyoku ends");
        if next["type"] == "start_kyoku" {
            assert_eq!(next["scores"], res[0]["scores"], "split {split}");
        }
        assert_eq!((res[0]["parent"].clone(), res[0]["seat"].clone()), (Value::from(g), Value::from(seat)));
    }
}

/// Each seat's draws after the fork point (rinshan draws left out).
fn draws(res: &Value) -> [Vec<String>; 4] {
    let mut out: [Vec<String>; 4] = Default::default();
    for e in res["events"].as_array().unwrap() {
        if e["type"] == "tsumo" && e.get("rinshan").is_none() {
            out[e["actor"].as_u64().unwrap() as usize].push(e["pai"].as_str().unwrap().to_string());
        }
    }
    out
}

fn prefix_of_each_other(a: &[String], b: &[String]) -> bool {
    let n = a.len().min(b.len());
    a[..n] == b[..n]
}

#[test]
fn sibling_forks_share_each_seats_draws_under_split_walls() {
    // The first pon offered to a seat that plays outside: fork it as pon and as pass.
    let mut shifted = false;
    for split in [true, false] {
        let mut lp = new_loop(&[21, 22, 23], split, Vec::new());
        let (batch, r) =
            collect_until(&mut lp, |r, b, _| legal_of(&b.obs[r]).iter().any(|a| a.action_type == ActionType::Pon));
        let legal = legal_of(&batch.obs[r]);
        let pon = legal.iter().find(|a| a.action_type == ActionType::Pon).unwrap();
        let pass = legal.iter().find(|a| a.action_type == ActionType::Pass).unwrap();
        let forks = lp.fork(batch.games[r], batch.seats[r], &[spec(pon), spec(pass)], &[None]).unwrap();
        apply_policy(&mut lp, &batch);
        let res = finish(&mut lp, &forks);
        let (a, b) = (draws(&res[0]), draws(&res[1]));
        let same = (0..4).all(|s| prefix_of_each_other(&a[s], &b[s]));
        if split {
            assert!(same, "split walls: {a:?} vs {b:?}");
        } else {
            shifted = !same;
        }
    }
    assert!(shifted, "without split walls the pon should shift the draws (else this test shows nothing)");
}

#[test]
fn the_other_deciders_of_the_tick_are_asked_again() {
    let mut lp = new_loop(&[31, 32, 33, 34], false, Vec::new());
    // A tick where two seats of one game decide on the same discard.
    let (batch, r) = collect_until(&mut lp, |r, b, _| b.games.iter().filter(|&&g| g == b.games[r]).count() >= 2);
    let g = batch.games[r];
    let rows: Vec<usize> = (0..batch.games.len()).filter(|&i| batch.games[i] == g).collect();
    let (seat, other) = (batch.seats[rows[0]], batch.seats[rows[1]]);
    let fork = lp.fork(g, seat, &[spec(&policy(&batch.obs[rows[0]]))], &[None]).unwrap()[0];
    apply_policy(&mut lp, &batch);
    let next = lp.collect().unwrap().unwrap();
    let mine: Vec<usize> = (0..next.games.len()).filter(|&i| next.games[i] == fork).collect();
    assert_eq!(mine.iter().map(|&i| next.seats[i]).collect::<Vec<_>>(), [other], "only the other decider");
    assert_eq!(legal_of(&next.obs[mine[0]]), legal_of(&batch.obs[rows[1]]));
    apply_policy(&mut lp, &next);
}

#[test]
fn a_fork_of_a_fork_replays_it() {
    for bots in [Vec::new(), vec![(2, Bot::Rulebot(RulebotConfig::default()))]] {
        let mut lp = new_loop(&[51], true, bots);
        let mut n = 0;
        let (batch, r) = collect_until(&mut lp, |_, _, _| {
            n += 1;
            n > 20
        });
        let first = lp.fork(batch.games[r], batch.seats[r], &[spec(&policy(&batch.obs[r]))], &[None]).unwrap()[0];
        apply_policy(&mut lp, &batch);
        // Some ticks into the fork, fork it with its own move.
        let mut n = 0;
        let (batch, r) = collect_until(&mut lp, |r, b, _| {
            n += usize::from(b.games[r] == first);
            b.games[r] == first && n > 8
        });
        let second = lp.fork(first, batch.seats[r], &[spec(&policy(&batch.obs[r]))], &[None]).unwrap()[0];
        apply_policy(&mut lp, &batch);
        let res = finish(&mut lp, &[first, second]);
        assert_eq!(res[0]["scores"], res[1]["scores"]);
        assert_eq!(res[0]["end"], res[1]["end"]);
        let (a, b) = (res[0]["events"].as_array().unwrap(), res[1]["events"].as_array().unwrap());
        assert_eq!(a[a.len() - b.len()..], b[..], "the second fork's events end the first's");
        assert_eq!(res[1]["parent"], first);
    }
}

#[test]
fn released_forks_free_their_index_and_take_no_decisions() {
    let mut lp = new_loop(&[41], false, Vec::new());
    let batch = lp.collect().unwrap().unwrap();
    let (g, seat) = (batch.games[0], batch.seats[0]);
    let own = spec(&policy(&batch.obs[0]));
    assert!(lp.fork(g, seat + 1, std::slice::from_ref(&own), &[None]).is_err(), "no decision of that seat");
    let forks = lp.fork(g, seat, &[own.clone(), own.clone()], &[None]).unwrap();
    assert_eq!(forks, [1, 2]);
    assert!(lp.release(&[0]).is_err(), "a main game");
    assert!(lp.fork_result(0, false).is_err(), "not a fork");
    apply_policy(&mut lp, &batch);
    assert_eq!(lp.fork_result(1, false).unwrap(), None, "still playing");
    lp.release(&[1]).unwrap();
    assert!(lp.release(&[1]).is_err() && lp.fork_result(1, false).is_err());
    let batch = lp.collect().unwrap().unwrap();
    assert!(!batch.games.contains(&1), "a released fork takes no decisions");
    assert!(batch.games.contains(&2));
    let (r, g) = (0, batch.games[0]);
    assert!(lp.release(&[2]).is_err(), "a fork with a decision pending");
    let again = lp.fork(g, batch.seats[r], &[spec(&policy(&batch.obs[r]))], &[None]).unwrap();
    assert_eq!(again, [1], "the freed index serves the next fork");
    apply_policy(&mut lp, &batch);
    let res = finish(&mut lp, &[1, 2]);
    assert!(res.iter().all(|x| x["end"] == "hora" || x["end"] == "ryukyoku"));
}

/// What a reshuffle must keep: the four hands, the shown indicators, the draws left and the lengths of the live wall
/// and the queues; and the undrawn tiles as a sorted set.
fn kept(lp: &LockstepLoop, game: usize) -> (Vec<Vec<u8>>, Vec<u8>, u8, usize, Vec<usize>, Vec<u8>) {
    let st = &lp.slots[game].state;
    let w = &st.wall;
    let queues = w.split_queues.clone().unwrap_or_default();
    let mut undrawn: Vec<u8> = w.tiles.iter().chain(queues.iter().flatten()).copied().collect();
    undrawn.sort_unstable();
    (
        st.players.iter().map(|p| p.hand.clone()).collect(),
        w.dora_indicators.clone(),
        w.drawable_count,
        w.tiles.len(),
        queues.iter().map(Vec::len).collect(),
        undrawn,
    )
}

/// The undrawn tiles in place: the dead and live wall, then the queues.
fn layout(lp: &LockstepLoop, game: usize) -> (Vec<u8>, Option<[Vec<u8>; 4]>) {
    let w = &lp.slots[game].state.wall;
    (w.tiles.clone(), w.split_queues.clone())
}

#[test]
fn a_wall_seed_reshuffles_the_undrawn_tiles_alone() {
    let with_bots = vec![(1, Bot::Rulebot(RulebotConfig::default()))];
    for (split, bots) in [(false, Vec::new()), (true, Vec::new()), (true, with_bots)] {
        let mut lp = new_loop(&[61], split, bots);
        let mut n = 0;
        let (batch, r) = collect_until(&mut lp, |r, b, _| {
            n += 1;
            n > 25 && legal_of(&b.obs[r]).iter().filter(|a| a.action_type == ActionType::Discard).count() > 1
        });
        let (g, seat) = (batch.games[r], batch.seats[r]);
        let cuts: Vec<ActionSpec> =
            legal_of(&batch.obs[r]).iter().filter(|a| a.action_type == ActionType::Discard).take(2).map(spec).collect();
        let before = (kept(&lp, g), layout(&lp, g));
        // Two actions on (the parent's wall, seed 1, seed 2, seed 1 again).
        let f = lp.fork(g, seat, &cuts, &[None, Some(1), Some(2), Some(1)]).unwrap();
        assert_eq!(f, (1..9).collect::<Vec<_>>());
        for &x in &f {
            assert_eq!(kept(&lp, x), before.0, "split {split}");
        }
        assert_eq!((kept(&lp, g), layout(&lp, g)), before, "the parent");
        assert_eq!(layout(&lp, f[0]), before.1, "no seed");
        for i in 0..4 {
            assert_eq!(layout(&lp, f[i]), layout(&lp, f[4 + i]), "the same wall for both actions");
        }
        assert_eq!(layout(&lp, f[1]), layout(&lp, f[3]));
        let walls: std::collections::HashSet<_> = f[..3].iter().map(|&x| layout(&lp, x)).collect();
        assert_eq!(walls.len(), 3, "the parent's wall and the seeds' differ");
        // The shown indicators lie where they were; everything else may move.
        let shown = super::shown_places(&lp.slots[f[1]].state.wall);
        assert!(shown.iter().all(|&i| layout(&lp, f[1]).0[i] == before.1.0[i]));
        // Without seeds `fork` is as before.
        let plain_forks = lp.fork(g, seat, &cuts, &[None]).unwrap();
        assert_eq!(layout(&lp, plain_forks[0]), before.1);
        apply_policy(&mut lp, &batch);
        let all: Vec<usize> = f.iter().chain(&plain_forks).copied().collect();
        let res = finish(&mut lp, &all);
        assert_eq!(res[1], res[3], "the same seed and action");
        assert_eq!(res[5], res[7]);
        assert_ne!(draws(&res[1]), draws(&res[2]), "another seed");
        assert_ne!(draws(&res[1]), draws(&res[0]));
        assert_eq!((&res[0], &res[4]), (&res[8], &res[9]), "no seed: the plain fork");
        assert!(res[0]["wall_seed"].is_null() && res[0].get("wall").is_none());
        assert_eq!(res[2]["wall_seed"], 2);
        // The reported wall is the one played: the first draws are its first tiles.
        let w = &res[1]["wall"];
        let d = draws(&res[1]);
        if split {
            for s in 0..4 {
                let q: Vec<String> = w["wall_queues"][s].as_array().unwrap().iter().map(|x| x.as_str().unwrap().into()).collect();
                assert!(prefix_of_each_other(&d[s], &q), "seat {s}: {:?} vs {q:?}", d[s]);
            }
        } else {
            let first = res[1]["events"].as_array().unwrap().iter().find(|e| e["type"] == "tsumo").unwrap();
            assert_eq!(first["pai"], w["wall"][0]);
            assert_eq!(w["wall"].as_array().unwrap().len(), usize::from(before.0.2));
        }
    }
}

#[test]
fn a_reshuffle_after_kans_keeps_the_shown_indicators_and_draws_the_reported_wall() {
    // Every kan offered is made, so that a kyoku soon holds one.
    for split in [false, true] {
        let seeds: Vec<u64> = (100..140).collect();
        let mut lp = new_loop(&seeds, split, Vec::new());
        let kan = |o: &str| {
            legal_of(o).into_iter().find(|a| {
                matches!(a.action_type, ActionType::Ankan | ActionType::Daiminkan | ActionType::Kakan)
            })
        };
        let (batch, r) = loop {
            let batch = lp.collect().unwrap().expect("a kan before the games end");
            // A draw decision of a kyoku with a kan made, where another kan can be made.
            let hit = (0..batch.games.len()).find(|&r| {
                lp.slots[batch.games[r]].state.wall.rinshan_draw_count > 0 && kan(&batch.obs[r]).is_some()
            });
            if let Some(r) = hit {
                break (batch, r);
            }
            let specs: Vec<ActionSpec> =
                batch.obs.iter().map(|o| spec(&kan(o).unwrap_or_else(|| policy(o)))).collect();
            lp.apply(&specs).unwrap();
        };
        let (g, seat) = (batch.games[r], batch.seats[r]);
        let before = (kept(&lp, g), layout(&lp, g));
        let k = spec(&kan(&batch.obs[r]).unwrap());
        let f = lp.fork(g, seat, std::slice::from_ref(&k), &[Some(9), Some(10)]).unwrap();
        for &x in &f {
            assert_eq!(kept(&lp, x), before.0, "split {split}");
            let w = &lp.slots[x].state.wall;
            let places = super::shown_places(w);
            assert_eq!(places.iter().map(|&i| w.tiles[i]).collect::<Vec<_>>(), w.dora_indicators);
        }
        apply_policy(&mut lp, &batch);
        for res in finish(&mut lp, &f) {
            let events = res["events"].as_array().unwrap();
            let w = &res["wall"];
            // The kan's rinshan draw and the dora shown after the fork come from the reported dead wall.
            let rinshan: Vec<&Value> =
                events.iter().filter(|e| e["type"] == "tsumo" && e.get("rinshan").is_some()).map(|e| &e["pai"]).collect();
            let dora: Vec<&Value> = events.iter().filter(|e| e["type"] == "dora").map(|e| &e["dora_marker"]).collect();
            assert!(!rinshan.is_empty() && rinshan.iter().enumerate().all(|(i, t)| **t == w["rinshan"][i]), "split {split}");
            assert!(dora.iter().enumerate().all(|(i, t)| **t == w["dora"][i]), "split {split}");
            assert_eq!(w["ura"].as_array().unwrap().len(), 5);
            if !split {
                let n = usize::from(before.0.2);
                let cut = w["undrawn"].as_array().unwrap().len();
                assert_eq!((w["wall"].as_array().unwrap().len(), cut), (n, 4 - w["rinshan"].as_array().unwrap().len()));
            }
        }
    }
}

#[test]
fn a_reshuffled_wall_does_not_depend_on_the_order_it_had() {
    // Sorted before the shuffle: from any order of the same unseen tiles, one seed gives one wall.
    let lp = new_loop(&[71], true, Vec::new());
    let mut a = lp.slots[0].state.wall.clone();
    let mut b = a.clone();
    super::reshuffle(&mut b, 5);
    super::reshuffle(&mut b, 6);
    super::reshuffle(&mut a, 6);
    assert_eq!((a.tiles, a.split_queues), (b.tiles, b.split_queues));
}
