//! Play a kyoku out from a position in its middle (`docs/play_out_spec.md`).
//!
//! A position is the kyoku's mjai events from its `start_kyoku`; a sample fixes the tiles they leave hidden (the
//! hands, the live wall or a split wall's per-seat queues, the dead wall), the rest drawn from a seeded shuffle of
//! the unseen tiles. The position is rebuilt on the live engine, not on its event replay: the kyoku's whole wall is
//! laid out so that the deal and the draws give the logged tiles, and the logged moves go through `step`, so every
//! flag the engine keeps (furiten, ippatsu, first turn, pao, kuikae, the dead wall's counters) comes out as in a
//! game played to that point. A hidden seat's earlier draws are rebuilt backwards from its hand (`reconstruct`);
//! no choice made there reaches the position (its hand there is the given one). From the position, in-loop bots
//! play the kyoku out (`arena::GameSlot`), the specified seat's first decisions forced, and the engine stops at the
//! kyoku's end (`GameState::defer_next_round`), or at the seat's next draw or decision (`Stop`), where the seat's
//! observation, its view of the kyoku's events and its legal actions come back (`stopped`).

use std::collections::{HashMap, VecDeque};

use riichienv_core::action::{Action, ActionType, Phase};
use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::observation::Observation;
use riichienv_core::replay::MjaiEvent;
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::types::Meld;
use serde_json::{Map, Value, json};

use crate::arena::{Bot, GameSlot};
use crate::suzume::SeatMemo;
use crate::suzume::a1::Explained;

/// A tile kind: 0..34 the tile types (red fives excluded), 34 / 35 / 36 the red 5m / 5p / 5s.
type Kind = u8;
const N_KIND: usize = 37;
const RED_TYPES: [u8; 3] = [4, 13, 22];
const HONORS: [&str; 7] = ["E", "S", "W", "N", "P", "F", "C"];
/// Live draws of a kyoku: 136 tiles less the deal (52) and the dead wall (14).
const LIVE: usize = 70;

/// The kind of an mjai tile ("?" is `None`).
pub(crate) fn parse_kind(s: &str) -> Result<Option<Kind>, String> {
    let bad = || format!("bad mjai tile {s:?}");
    if s == "?" {
        return Ok(None);
    }
    if let Some(i) = HONORS.iter().position(|&h| h == s) {
        return Ok(Some(27 + i as u8));
    }
    let b = s.as_bytes();
    if !(b.len() == 2 || (b.len() == 3 && b[2] == b'r')) {
        return Err(bad());
    }
    let n = b[0].wrapping_sub(b'1');
    let suit = match b[1] {
        b'm' => 0,
        b'p' => 1,
        b's' => 2,
        _ => return Err(bad()),
    };
    if n > 8 || (b.len() == 3 && n != 4) {
        return Err(bad());
    }
    Ok(Some(if b.len() == 3 { 34 + suit } else { suit * 9 + n }))
}

/// The mjai name of a kind.
pub(crate) fn kind_name(k: Kind) -> String {
    match k {
        34..=36 => format!("5{}r", ["m", "p", "s"][usize::from(k - 34)]),
        27..=33 => HONORS[usize::from(k - 27)].to_string(),
        _ => format!("{}{}", k % 9 + 1, ["m", "p", "s"][usize::from(k / 9)]),
    }
}

pub(crate) fn kind_of_tid(t: u8) -> Kind {
    match t {
        16 => 34,
        52 => 35,
        88 => 36,
        _ => t / 4,
    }
}

/// The tile type (0..34) of a kind.
fn type_of(k: Kind) -> u8 {
    if k >= 34 { RED_TYPES[usize::from(k - 34)] } else { k }
}

/// The copies of each kind in a full set.
fn full_counts() -> [i32; N_KIND] {
    let mut c = [4; N_KIND];
    for (i, &t) in RED_TYPES.iter().enumerate() {
        c[usize::from(t)] = 3;
        c[34 + i] = 1;
    }
    c
}

/// The physical ids of a kind.
pub(crate) fn tids_of(k: Kind) -> Vec<u8> {
    if k >= 34 {
        vec![RED_TYPES[usize::from(k - 34)] * 4]
    } else if RED_TYPES.contains(&k) {
        (1..4).map(|i| k * 4 + i).collect()
    } else {
        (0..4).map(|i| k * 4 + i).collect()
    }
}

/// A splitmix64 stream: the seeded shuffle of a sample's unspecified tiles (and of a fork's unseen wall,
/// `arena::LockstepLoop::fork`).
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

// --- the position's events --------------------------------------------------------------------------------------

/// One logged event after `start_kyoku`, in the kinds the rebuild needs.
#[derive(Clone, Debug)]
enum Ev {
    Tsumo { actor: usize, tile: Option<Kind>, rinshan: bool },
    Dahai { actor: usize, tile: Kind, tsumogiri: bool },
    Reach { actor: usize },
    /// Chi, pon or daiminkan: the called tile and the hand tiles it consumed.
    Call { actor: usize, at: ActionType, tile: Kind, consumed: Vec<Kind> },
    Ankan { actor: usize, consumed: Vec<Kind> },
    Kakan { actor: usize, tile: Kind },
    Dora { tile: Kind },
}

impl Ev {
    fn actor(&self) -> Option<usize> {
        match self {
            Ev::Tsumo { actor, .. }
            | Ev::Dahai { actor, .. }
            | Ev::Reach { actor }
            | Ev::Call { actor, .. }
            | Ev::Ankan { actor, .. }
            | Ev::Kakan { actor, .. } => Some(*actor),
            Ev::Dora { .. } => None,
        }
    }
}

/// The kyoku's start (`start_kyoku`).
struct Start {
    round_wind: u8,
    oya: u8,
    honba: u8,
    kyotaku: u32,
    scores: [i32; 4],
    dora: Kind,
    tehais: [Vec<Option<Kind>>; 4],
}

fn field<'a>(e: &'a Value, k: &str) -> Result<&'a Value, String> {
    e.get(k).ok_or_else(|| format!("{} without {k:?}", e.get("type").and_then(Value::as_str).unwrap_or("event")))
}

fn uint(e: &Value, k: &str) -> Result<u64, String> {
    field(e, k)?.as_u64().ok_or_else(|| format!("{k:?} is not a non-negative integer"))
}

fn seat_of(e: &Value, k: &str) -> Result<usize, String> {
    let s = uint(e, k)?;
    if s > 3 {
        return Err(format!("{k:?} {s} is not a seat"));
    }
    Ok(s as usize)
}

fn tile(e: &Value, k: &str) -> Result<Kind, String> {
    let s = field(e, k)?.as_str().ok_or_else(|| format!("{k:?} is not a tile"))?;
    parse_kind(s)?.ok_or_else(|| format!("{k:?} is hidden (\"?\") on a public tile"))
}

fn tiles(e: &Value, k: &str) -> Result<Vec<Kind>, String> {
    field(e, k)?
        .as_array()
        .ok_or_else(|| format!("{k:?} is not a list"))?
        .iter()
        .map(|v| {
            let s = v.as_str().ok_or_else(|| format!("{k:?} holds a non-tile"))?;
            parse_kind(s)?.ok_or_else(|| format!("{k:?} holds a hidden tile"))
        })
        .collect()
}

fn parse_start(e: &Value) -> Result<Start, String> {
    if e.get("type").and_then(Value::as_str) != Some("start_kyoku") {
        return Err("the events must begin with start_kyoku".into());
    }
    let round_wind = match field(e, "bakaze")?.as_str() {
        Some("E") => 0,
        Some("S") => 1,
        Some("W") => 2,
        Some("N") => 3,
        _ => return Err("bad bakaze".into()),
    };
    let oya = match e.get("oya") {
        Some(_) => seat_of(e, "oya")? as u8,
        None => (uint(e, "kyoku")?.checked_sub(1).ok_or("kyoku 0")? % 4) as u8,
    };
    let kyotaku = e.get("kyotaku").or_else(|| e.get("kyoutaku")).and_then(Value::as_u64).unwrap_or(0) as u32;
    let sc = field(e, "scores")?.as_array().ok_or("scores is not a list")?;
    if sc.len() != 4 {
        return Err("scores must hold 4 numbers".into());
    }
    let mut scores = [0; 4];
    for (i, v) in sc.iter().enumerate() {
        scores[i] = v.as_i64().ok_or("scores must be integers")? as i32;
    }
    let th = field(e, "tehais")?.as_array().ok_or("tehais is not a list")?;
    if th.len() != 4 {
        return Err("tehais must hold 4 hands".into());
    }
    let mut tehais: [Vec<Option<Kind>>; 4] = Default::default();
    for (i, h) in th.iter().enumerate() {
        let h = h.as_array().ok_or("a tehai is not a list")?;
        if h.len() != 13 {
            return Err(format!("tehai {i} holds {} tiles, not 13", h.len()));
        }
        tehais[i] = h.iter().map(|v| parse_kind(v.as_str().unwrap_or("bad"))).collect::<Result<_, _>>()?;
    }
    Ok(Start {
        round_wind,
        oya,
        honba: uint(e, "honba")? as u8,
        kyotaku,
        scores,
        dora: tile(e, "dora_marker")?,
        tehais,
    })
}

/// Whether a draw of `actor` after `evs` is a rinshan draw: it follows its kan (dora events aside).
fn rinshan_next(evs: &[Ev], actor: usize) -> bool {
    matches!(evs.iter().rev().find(|x| !matches!(x, Ev::Dora { .. })),
             Some(Ev::Ankan { actor: a, .. } | Ev::Kakan { actor: a, .. }
                  | Ev::Call { actor: a, at: ActionType::Daiminkan, .. }) if *a == actor)
}

/// The start, the moves (`Ev`) and each move's index in `events` (for messages).
fn parse_events(events: &[Value]) -> Result<(Start, Vec<Ev>, Vec<usize>), String> {
    let start = parse_start(events.first().ok_or("no events")?)?;
    let mut evs: Vec<Ev> = Vec::new();
    let mut src: Vec<usize> = Vec::new();
    for (j, e) in events.iter().enumerate().skip(1) {
        let t = e.get("type").and_then(Value::as_str).ok_or("an event without type")?;
        let ev = match t {
            "tsumo" => {
                let actor = seat_of(e, "actor")?;
                let s = field(e, "pai")?.as_str().ok_or("tsumo pai is not a tile")?;
                Ev::Tsumo { actor, tile: parse_kind(s)?, rinshan: rinshan_next(&evs, actor) }
            }
            "dahai" => Ev::Dahai {
                actor: seat_of(e, "actor")?,
                tile: tile(e, "pai")?,
                tsumogiri: field(e, "tsumogiri")?.as_bool().ok_or("tsumogiri is not a bool")?,
            },
            "reach" => Ev::Reach { actor: seat_of(e, "actor")? },
            "reach_accepted" | "start_game" => continue,
            "chi" | "pon" | "daiminkan" => {
                let at = match t {
                    "chi" => ActionType::Chi,
                    "pon" => ActionType::Pon,
                    _ => ActionType::Daiminkan,
                };
                Ev::Call { actor: seat_of(e, "actor")?, at, tile: tile(e, "pai")?, consumed: tiles(e, "consumed")? }
            }
            "ankan" => Ev::Ankan { actor: seat_of(e, "actor")?, consumed: tiles(e, "consumed")? },
            "kakan" => Ev::Kakan { actor: seat_of(e, "actor")?, tile: tile(e, "pai")? },
            "dora" => Ev::Dora { tile: tile(e, "dora_marker")? },
            "hora" | "ryukyoku" | "end_kyoku" | "end_game" | "start_kyoku" => {
                return Err(format!("the events go past the kyoku's end ({t})"));
            }
            _ => return Err(format!("unknown event type {t:?}")),
        };
        evs.push(ev);
        src.push(j);
    }
    Ok((start, evs, src))
}

// --- samples and the kyoku's wall -------------------------------------------------------------------------------

/// The hidden tiles a sample fixes (any part may be left to the seeded shuffle).
#[derive(Default)]
struct Sample {
    hands: [Option<Vec<Kind>>; 4],
    wall: Option<Vec<Kind>>,
    queues: Option<[Vec<Kind>; 4]>,
    rinshan: Option<Vec<Kind>>,
    dora: Option<Vec<Kind>>,
    ura: Option<Vec<Kind>>,
    /// The live tiles a kan cut off (never drawn), as `record_samples` returns them.
    undrawn: Option<Vec<Kind>>,
    seed: Option<u64>,
}

fn kinds(v: &Value, what: &str) -> Result<Vec<Kind>, String> {
    v.as_array()
        .ok_or_else(|| format!("{what} is not a list"))?
        .iter()
        .map(|x| parse_kind(x.as_str().unwrap_or("bad"))?.ok_or_else(|| format!("{what} holds a hidden tile")))
        .collect()
}

fn parse_sample(v: &Value) -> Result<Sample, String> {
    let mut s = Sample::default();
    let Some(o) = v.as_object() else { return Err("a sample is not a dict".into()) };
    for (k, x) in o {
        match k.as_str() {
            "hands" => match x {
                Value::Array(a) => {
                    if a.len() != 4 {
                        return Err("hands as a list must hold 4 entries (null for none)".into());
                    }
                    for (i, h) in a.iter().enumerate() {
                        if !h.is_null() {
                            s.hands[i] = Some(kinds(h, "a hand")?);
                        }
                    }
                }
                Value::Object(m) => {
                    for (seat, h) in m {
                        let i: usize = seat.parse().ok().filter(|&i| i < 4).ok_or("hands keys are seats 0..3")?;
                        s.hands[i] = Some(kinds(h, "a hand")?);
                    }
                }
                _ => return Err("hands must be a list or a dict".into()),
            },
            "wall" => s.wall = Some(kinds(x, "wall")?),
            "wall_queues" => {
                let a = x.as_array().filter(|a| a.len() == 4).ok_or("wall_queues must hold 4 lists")?;
                let mut q: [Vec<Kind>; 4] = Default::default();
                for (i, y) in a.iter().enumerate() {
                    q[i] = kinds(y, "a wall queue")?;
                }
                s.queues = Some(q);
            }
            "rinshan" => s.rinshan = Some(kinds(x, "rinshan")?),
            "dora" => s.dora = Some(kinds(x, "dora")?),
            "ura" => s.ura = Some(kinds(x, "ura")?),
            "undrawn" => s.undrawn = Some(kinds(x, "undrawn")?),
            "seed" => s.seed = Some(x.as_u64().ok_or("seed must be a non-negative integer")?),
            _ => return Err(format!("unknown sample field {k:?}")),
        }
    }
    Ok(s)
}

fn count_into(c: &mut [i32; N_KIND], ks: &[Kind], sign: i32) {
    for &k in ks {
        c[usize::from(k)] += sign;
    }
}

fn remove_one(h: &mut Vec<Kind>, k: Kind, what: &str) -> Result<(), String> {
    let i = h.iter().position(|&x| x == k).ok_or_else(|| format!("{what}: {} is not in the hand", kind_name(k)))?;
    h.swap_remove(i);
    Ok(())
}

/// A hidden seat's start hand and its draws (by event index), rebuilt backwards from its hand at the position.
/// A tsumogiri discard names its draw, and so does a kan (its tile); any other draw is taken from the hand, never
/// the copy discarded right after it. Every hand on the way holds what the logged moves need (their tiles are added on the way back).
fn reconstruct(seat: usize, evs: &[Ev], now: &[Kind]) -> Result<(Vec<Kind>, HashMap<usize, Kind>), String> {
    let mut c = [0i32; N_KIND];
    count_into(&mut c, now, 1);
    let (mut named, mut avoid): (Option<Kind>, Option<Kind>) = (None, None);
    let mut draws = HashMap::new();
    for (i, ev) in evs.iter().enumerate().rev() {
        if ev.actor() != Some(seat) {
            continue;
        }
        match ev {
            Ev::Dahai { tile, tsumogiri, .. } => {
                c[usize::from(*tile)] += 1;
                (named, avoid) = if *tsumogiri { (Some(*tile), None) } else { (None, Some(*tile)) };
            }
            Ev::Tsumo { .. } => {
                let d = match named.take() {
                    Some(d) => d,
                    None => (0..N_KIND as u8)
                        .find(|&k| c[usize::from(k)] > 0 && Some(k) != avoid)
                        .or_else(|| avoid.filter(|&a| c[usize::from(a)] >= 2))
                        .ok_or_else(|| format!("seat {seat}: no tile for a draw"))?,
                };
                if c[usize::from(d)] <= 0 {
                    return Err(format!("seat {seat}: a tsumogiri of {} that the hand cannot have drawn", kind_name(d)));
                }
                c[usize::from(d)] -= 1;
                draws.insert(i, d);
                avoid = None;
            }
            Ev::Call { consumed, .. } => {
                count_into(&mut c, consumed, 1);
                (named, avoid) = (None, None);
            }
            // The draw before a kan is its tile, as a kan in riichi must be (any choice suits one out of riichi).
            Ev::Ankan { consumed, .. } => {
                count_into(&mut c, consumed, 1);
                let plain = consumed.iter().copied().find(|&k| k < 34);
                (named, avoid) = (plain.or(consumed.first().copied()), None);
            }
            Ev::Kakan { tile, .. } => {
                c[usize::from(*tile)] += 1;
                (named, avoid) = (Some(*tile), None);
            }
            Ev::Reach { .. } | Ev::Dora { .. } => {}
        }
    }
    let start: Vec<Kind> = (0..N_KIND as u8).flat_map(|k| std::iter::repeat_n(k, c[usize::from(k)].max(0) as usize)).collect();
    if start.len() != 13 || c.iter().any(|&x| x < 0) {
        return Err(format!("seat {seat}: its hand does not fit the events (a start hand of {} tiles)", start.len()));
    }
    Ok((start, draws))
}

/// A rebuilt position: its engine slot (`defer_next_round` on) at the point the events end.
pub struct Built {
    pub slot: GameSlot,
    /// The seats' scores there.
    pub scores: [i32; 4],
    /// The sample as it came out (the input form, every part given: fed back, it rebuilds the same position).
    pub sample: Value,
    /// The four hands there.
    pub hands: Value,
}

/// The tiles of the kyoku, laid out for the engine: each seat's start hand, every draw, the live wall left (or the
/// per-seat queues), the dead wall.
struct Layout {
    start: [Vec<Kind>; 4],
    /// The kind each `Ev::Tsumo` drew, by event index.
    draws: HashMap<usize, Kind>,
    wall: Vec<Kind>,
    queues: [Vec<Kind>; 4],
    rinshan: Vec<Kind>,
    dora: Vec<Kind>,
    ura: Vec<Kind>,
    /// Live tiles past the last draw a kan cut off (never drawn).
    leftover: Vec<Kind>,
    /// The seats whose hand came from the shuffle (neither the events nor the sample gave it).
    shuffled: [bool; 4],
    /// The seats' hands at the position, and which seats are hidden (their hands belong to the sample).
    now: [Vec<Kind>; 4],
    hidden: [bool; 4],
}

fn layout(start: &Start, evs: &[Ev], sample: &Sample, split: bool) -> Result<Layout, String> {
    let n_tsumo = evs.iter().filter(|e| matches!(e, Ev::Tsumo { .. })).count();
    let n_rinshan = evs.iter().filter(|e| matches!(e, Ev::Tsumo { rinshan: true, .. })).count();
    let n_dora = 1 + evs.iter().filter(|e| matches!(e, Ev::Dora { .. })).count();
    if n_tsumo > LIVE || n_rinshan > 4 || n_dora > 5 {
        return Err("more draws, rinshan draws or dora than a kyoku holds".into());
    }
    let drawable = LIVE - n_tsumo;
    // A seat is hidden when the events mask any of its tiles or the sample gives its hand.
    let mut hidden = [false; 4];
    for s in 0..4 {
        hidden[s] = sample.hands[s].is_some() || start.tehais[s].iter().any(Option::is_none);
    }
    for e in evs {
        if let Ev::Tsumo { actor, tile: None, .. } = e {
            hidden[*actor] = true;
        }
    }
    // Public tiles, and the known seats' hands played forward.
    let mut known = [0i32; N_KIND];
    known[usize::from(start.dora)] += 1;
    let mut hands: [Vec<Kind>; 4] = Default::default();
    let mut size = [13usize; 4];
    for s in 0..4 {
        if !hidden[s] {
            hands[s] = start.tehais[s].iter().map(|k| k.unwrap()).collect();
        }
    }
    let mut draws = HashMap::new();
    for (i, e) in evs.iter().enumerate() {
        match e {
            Ev::Tsumo { actor, tile, .. } => {
                size[*actor] += 1;
                if !hidden[*actor] {
                    let k = tile.unwrap();
                    hands[*actor].push(k);
                    draws.insert(i, k);
                }
            }
            Ev::Dahai { actor, tile, .. } => {
                known[usize::from(*tile)] += 1;
                size[*actor] = size[*actor].checked_sub(1).ok_or("a discard from an empty hand")?;
                if !hidden[*actor] {
                    remove_one(&mut hands[*actor], *tile, &format!("seat {actor} discards"))?;
                }
            }
            Ev::Call { actor, consumed, .. } | Ev::Ankan { actor, consumed } => {
                count_into(&mut known, consumed, 1);
                size[*actor] = size[*actor].checked_sub(consumed.len()).ok_or("a call from too small a hand")?;
                if !hidden[*actor] {
                    for &k in consumed {
                        remove_one(&mut hands[*actor], k, &format!("seat {actor} calls"))?;
                    }
                }
            }
            Ev::Kakan { actor, tile } => {
                known[usize::from(*tile)] += 1;
                size[*actor] = size[*actor].checked_sub(1).ok_or("a kakan from an empty hand")?;
                if !hidden[*actor] {
                    remove_one(&mut hands[*actor], *tile, &format!("seat {actor} kakan"))?;
                }
            }
            Ev::Dora { tile } => known[usize::from(*tile)] += 1,
            Ev::Reach { .. } => {}
        }
    }
    for s in 0..4 {
        if !hidden[s] {
            count_into(&mut known, &hands[s], 1);
        }
    }
    let mut pool = full_counts();
    for k in 0..N_KIND {
        pool[k] -= known[k];
        if pool[k] < 0 {
            return Err(format!("more than a full set of {} is in the events", kind_name(k as u8)));
        }
    }
    // Take out what the sample gives; the rest is shuffled into what it leaves out.
    let mut take = |ks: &[Kind], what: &str| -> Result<(), String> {
        for &k in ks {
            pool[usize::from(k)] -= 1;
            if pool[usize::from(k)] < 0 {
                return Err(format!("{what}: {} is not among the unseen tiles", kind_name(k)));
            }
        }
        Ok(())
    };
    let check = |got: usize, want: usize, what: &str| {
        if got == want { Ok(()) } else { Err(format!("{what} holds {got} tiles, not {want}")) }
    };
    // A wall, a queue set, the rinshan, dora and ura may be given in part: the tiles given come first.
    let most = |got: usize, max: usize, what: &str| {
        if got <= max { Ok(()) } else { Err(format!("{what} holds {got} tiles, more than {max}")) }
    };
    for s in 0..4 {
        if let Some(h) = &sample.hands[s] {
            check(h.len(), size[s], &format!("hands[{s}]"))?;
            take(h, &format!("hands[{s}]"))?;
        }
    }
    let live_given = match (split, &sample.wall, &sample.queues) {
        (false, Some(w), None) => {
            most(w.len(), drawable, "wall")?;
            take(w, "wall")?;
            w.len()
        }
        (true, None, Some(q)) => {
            most(q.iter().map(Vec::len).sum(), drawable, "wall_queues (summed)")?;
            for x in q {
                take(x, "wall_queues")?;
            }
            q.iter().map(Vec::len).sum()
        }
        (_, None, None) => 0,
        (false, _, Some(_)) => return Err("wall_queues needs split_wall".into()),
        (true, Some(_), _) => return Err("a split wall takes wall_queues, not wall".into()),
    };
    let dead = [(&sample.rinshan, 4 - n_rinshan, "rinshan"), (&sample.dora, 5 - n_dora, "dora"), (&sample.ura, 5, "ura")];
    let mut dead_open = 0;
    for (x, max, what) in dead {
        let got = x.as_ref().map_or(0, Vec::len);
        if let Some(x) = x {
            most(got, max, what)?;
            take(x, what)?;
        }
        dead_open += max - got;
    }
    let undrawn_given = sample.undrawn.as_ref().map_or(0, Vec::len);
    if let Some(u) = &sample.undrawn {
        most(u.len(), n_rinshan, "undrawn")?;
        take(u, "undrawn")?;
    }
    let mut rest: Vec<Kind> = (0..N_KIND as u8).flat_map(|k| std::iter::repeat_n(k, pool[usize::from(k)] as usize)).collect();
    let open: usize = (0..4).filter(|&s| hidden[s] && sample.hands[s].is_none()).map(|s| size[s]).sum::<usize>()
        + (drawable - live_given)
        + dead_open;
    if rest.len() != open + n_rinshan - undrawn_given {
        return Err(format!("{} unseen tiles for {} hidden places", rest.len(), open + n_rinshan - undrawn_given));
    }
    if open > 0 && sample.seed.is_none() {
        return Err("the sample leaves tiles out but has no seed".into());
    }
    Rng(sample.seed.unwrap_or(0)).shuffle(&mut rest);
    let mut it = rest.into_iter();
    let mut next = |n: usize| -> Vec<Kind> { it.by_ref().take(n).collect() };
    for s in 0..4 {
        if hidden[s] {
            hands[s] = sample.hands[s].clone().unwrap_or_else(|| next(size[s]));
        }
    }
    let mut wall = sample.wall.clone().unwrap_or_default();
    let mut queues: [Vec<Kind>; 4] = sample.queues.clone().unwrap_or_default();
    let more = next(drawable - live_given);
    if split {
        // The tiles not given go round in the call-free order from the next drawer: the seat after the last mover
        // (the dealer at the start).
        let first = evs.iter().rev().find_map(Ev::actor).map_or(usize::from(start.oya), |a| (a + 1) % 4);
        for (k, t) in more.into_iter().enumerate() {
            queues[(first + k) % 4].push(t);
        }
    } else {
        wall.extend(more);
    }
    let mut fill = |given: &Option<Vec<Kind>>, max: usize| -> Vec<Kind> {
        let mut v = given.clone().unwrap_or_default();
        let n = max - v.len();
        v.extend(next(n));
        v
    };
    let rinshan = fill(&sample.rinshan, 4 - n_rinshan);
    let dora = fill(&sample.dora, 5 - n_dora);
    let ura = fill(&sample.ura, 5);
    let mut leftover = sample.undrawn.clone().unwrap_or_default();
    let n = n_rinshan - leftover.len();
    leftover.extend(next(n));
    // The hidden seats' start hands and draws.
    let mut start_hands: [Vec<Kind>; 4] = Default::default();
    for s in 0..4 {
        if hidden[s] {
            let (h, d) = reconstruct(s, evs, &hands[s])?;
            start_hands[s] = h;
            draws.extend(d);
        } else {
            start_hands[s] = start.tehais[s].iter().map(|k| k.unwrap()).collect();
        }
    }
    let shuffled = std::array::from_fn(|s| hidden[s] && sample.hands[s].is_none());
    Ok(Layout { start: start_hands, draws, wall, queues, rinshan, dora, ura, leftover, shuffled, now: hands, hidden })
}

/// Rebuild a position on the engine: lay out the kyoku's wall, deal it and replay the logged moves through `step`.
pub fn build(events: &[Value], sample: &Value, split: bool) -> Result<Built, String> {
    let (start, evs, src) = parse_events(events)?;
    let sample = parse_sample(sample)?;
    let lay = layout(&start, &evs, &sample, split)?;
    let (mut slot, _) = deal(&start, &evs, &lay, split, true)?;
    replay(&mut slot, &evs, &src, &lay.draws, &lay.shuffled, &mut |_, _, _| Ok(()))?;
    let scores = std::array::from_fn(|i| slot.state.players[i].score);
    let names = |v: &[Kind]| v.iter().map(|&k| kind_name(k)).collect::<Vec<_>>();
    let mut out = Map::new();
    let hidden_hands: Map<String, Value> =
        (0..4).filter(|&s| lay.hidden[s]).map(|s| (s.to_string(), json!(names(&lay.now[s])))).collect();
    out.insert("hands".into(), Value::Object(hidden_hands));
    if split {
        out.insert("wall_queues".into(), json!(lay.queues.iter().map(|q| names(q)).collect::<Vec<_>>()));
    } else {
        out.insert("wall".into(), json!(names(&lay.wall)));
    }
    for (k, v) in [("rinshan", &lay.rinshan), ("dora", &lay.dora), ("ura", &lay.ura), ("undrawn", &lay.leftover)] {
        out.insert(k.into(), json!(names(v)));
    }
    let hands = json!(lay.now.iter().map(|h| names(h)).collect::<Vec<_>>());
    Ok(Built { slot, scores, sample: Value::Object(out), hands })
}

/// Deal a laid-out kyoku on the engine (`defer_next_round` on): its slot at the kyoku's start and the wall's tile ids
/// as `_initialize_round` took them. Without `log` the engine writes no mjai lines (no events, no observations).
fn deal(start: &Start, evs: &[Ev], lay: &Layout, split: bool, log: bool) -> Result<(GameSlot, Vec<u8>), String> {
    let oya = usize::from(start.oya);
    // The wall in deal order (`WallState::load_wall`): [0, 52) the deal, [52, 122) the live draws, [122, 136) the
    // dead wall from its far end (rinshan at 135..132, dora i at 131 - 2i, ura i at 130 - 2i).
    let mut w: Vec<Kind> = Vec::with_capacity(136);
    for round in 0..4 {
        for i in 0..4 {
            let p = (oya + i) % 4;
            let r = if round < 3 { &lay.start[p][round * 4..round * 4 + 4] } else { &lay.start[p][12..13] };
            w.extend_from_slice(r);
        }
    }
    let past_live: Vec<(usize, Kind)> = evs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            Ev::Tsumo { actor, rinshan: false, .. } => Some((*actor, lay.draws[&i])),
            _ => None,
        })
        .collect();
    let past_rinshan: Vec<Kind> = evs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| matches!(e, Ev::Tsumo { rinshan: true, .. }).then(|| lay.draws[&i]))
        .collect();
    // Split: per seat its own past draws then its queue; the dealer's first draw opens the live region.
    let mut seat_q: [Vec<Kind>; 4] = Default::default();
    if split {
        for &(a, k) in &past_live {
            seat_q[a].push(k);
        }
        for s in 0..4 {
            seat_q[s].extend_from_slice(&lay.queues[s]);
        }
        let first = *seat_q[oya].first().ok_or("the dealer has no first draw")?;
        w.push(first);
        for s in 0..4 {
            let skip = usize::from(s == oya);
            w.extend_from_slice(&seat_q[s][skip..]);
        }
    } else {
        w.extend(past_live.iter().map(|&(_, k)| k));
        w.extend_from_slice(&lay.wall);
    }
    w.extend_from_slice(&lay.leftover);
    if w.len() != 52 + LIVE {
        return Err(format!("the live wall came out with {} tiles", w.len() - 52));
    }
    let rinshan: Vec<Kind> = past_rinshan.into_iter().chain(lay.rinshan.iter().copied()).collect();
    let shown: Vec<Kind> = std::iter::once(start.dora)
        .chain(evs.iter().filter_map(|e| if let Ev::Dora { tile } = e { Some(*tile) } else { None }))
        .chain(lay.dora.iter().copied())
        .collect();
    let mut dead = [0 as Kind; 14];
    for i in 0..4 {
        dead[13 - i] = rinshan[i];
    }
    for i in 0..5 {
        dead[9 - 2 * i] = shown[i];
        dead[8 - 2 * i] = lay.ura[i];
    }
    w.extend_from_slice(&dead);
    // Physical ids, each kind's copies in wall order.
    let mut free: Vec<VecDeque<u8>> = (0..N_KIND as u8).map(|k| tids_of(k).into()).collect();
    let tids: Vec<u8> = w
        .iter()
        .map(|&k| free[usize::from(k)].pop_front().ok_or_else(|| format!("more than a full set of {}", kind_name(k))))
        .collect::<Result<_, _>>()?;
    let mut st = GameState::new(2, !log, Some(0), 0, GameRule::default_tenhou());
    st.split_wall = split;
    st.defer_next_round = true;
    st._initialize_round(start.oya, start.round_wind, start.honba, start.kyotaku, Some(tids.clone()), Some(start.scores.to_vec()));
    if split {
        // Replace the round-robin queues with the seats' own (each popped from its end).
        let mut at = 53;
        let mut q: [Vec<u8>; 4] = Default::default();
        for s in 0..4 {
            let n = seat_q[s].len() - usize::from(s == oya);
            q[s] = tids[at..at + n].iter().rev().copied().collect();
            at += n;
        }
        st.wall.split_queues = Some(q);
    }
    Ok((GameSlot::from_state(st)?, tids))
}

/// Pass every seat asked to respond, but `except` (its own action instead).
fn respond(slot: &mut GameSlot, except: Option<(u8, Action)>) -> Result<(), String> {
    let mut acts: HashMap<u8, Action> =
        slot.state.active_players.iter().map(|&p| (p, Action::new(ActionType::Pass, None, vec![], Some(p)))).collect();
    if let Some((p, a)) = except {
        if !acts.contains_key(&p) {
            return Err(format!("seat {p} is not asked to respond"));
        }
        acts.insert(p, a);
    }
    slot.step(&acts)
}

fn waiting(slot: &GameSlot) -> bool {
    slot.state.phase == Phase::WaitResponse && !slot.state.active_players.is_empty()
}

fn consumed_kinds(a: &Action) -> Vec<Kind> {
    let mut v: Vec<Kind> = a.consume_tiles.iter().map(|&t| kind_of_tid(t)).collect();
    v.sort_unstable();
    v
}

/// A decision of a replay, before the engine takes it (`replay`'s hook): `Turn(i)`, the own turn the logged move
/// `evs[i]` takes (a discard, a riichi with its discard, a kan); `React(i)`, the seats asked to respond, answered by
/// `evs[i]` (a call by its actor, the others passing; a draw, everyone passing). Also `Drawn(i)`: the draw `evs[i]`
/// just made, before its seat decides.
#[derive(Clone, Copy, Debug)]
enum Point {
    Turn(usize),
    React(usize),
    Drawn(usize),
}

/// Whether `evs[i]` is the discard of a riichi declared right before it (part of the reach move).
fn after_reach(evs: &[Ev], i: usize) -> bool {
    matches!((&evs[i], evs[..i].iter().rev().find(|e| !matches!(e, Ev::Dora { .. }))),
             (Ev::Dahai { actor, .. }, Some(Ev::Reach { actor: r })) if r == actor)
}

/// The logged moves after `start_kyoku`, through the engine's `step`; `hook` sees each decision before it is taken,
/// with the engine steps taken before it. Returns the steps taken.
fn replay(slot: &mut GameSlot, evs: &[Ev], src: &[usize], draws: &HashMap<usize, Kind>, shuffled: &[bool; 4],
          hook: &mut dyn FnMut(&mut GameSlot, Point, usize) -> Result<(), String>) -> Result<usize, String> {
    let mut steps = 0usize;
    for (i, ev) in evs.iter().enumerate() {
        let at = |what: &str| format!("events[{}] ({what})", src[i]);
        match ev {
            Ev::Tsumo { actor, .. } => {
                while waiting(slot) {
                    hook(slot, Point::React(i), steps)?;
                    respond(slot, None)?;
                    steps += 1;
                }
                let got = slot.state.drawn_tile.map(kind_of_tid);
                if usize::from(slot.state.current_player) != *actor || got != Some(draws[&i]) {
                    return Err(format!("{}: the engine drew {:?} for seat {}", at("tsumo"), got.map(kind_name),
                                       slot.state.current_player));
                }
                hook(slot, Point::Drawn(i), steps)?;
            }
            Ev::Dahai { actor, tile, tsumogiri } => {
                if !after_reach(evs, i) {
                    hook(slot, Point::Turn(i), steps)?;
                }
                let st = &slot.state;
                let drawn = st.drawn_tile.filter(|&t| kind_of_tid(t) == *tile);
                let pick = if *tsumogiri {
                    drawn
                } else {
                    st.players[*actor].hand.iter().copied().find(|&t| kind_of_tid(t) == *tile && Some(t) != st.drawn_tile)
                };
                let t = pick.ok_or_else(|| at(&format!("seat {actor} cannot discard {} (tsumogiri {tsumogiri})", kind_name(*tile))))?;
                slot.step(&HashMap::from([(*actor as u8, Action::new(ActionType::Discard, Some(t), vec![], Some(*actor as u8)))]))
                    .map_err(|e| format!("{}: {e}", at("dahai")))?;
                steps += 1;
            }
            Ev::Reach { actor } => {
                hook(slot, Point::Turn(i), steps)?;
                let a = Action::new(ActionType::Riichi, None, vec![], Some(*actor as u8));
                slot.step(&HashMap::from([(*actor as u8, a)])).map_err(|e| {
                    let why = if shuffled[*actor] {
                        format!("seat {actor} declared riichi, but the shuffle gave it a hand that cannot (give its \
                                 hand in the sample)")
                    } else {
                        e
                    };
                    format!("{}: {why}", at("reach"))
                })?;
                steps += 1;
            }
            Ev::Call { actor, at: kind, tile, consumed } => {
                hook(slot, Point::React(i), steps)?;
                let mut want = consumed.clone();
                want.sort_unstable();
                let legal = slot.state._get_legal_actions_internal(*actor as u8);
                let a = legal
                    .into_iter()
                    .find(|a| a.action_type == *kind && a.tile.map(kind_of_tid) == Some(*tile) && consumed_kinds(a) == want)
                    .ok_or_else(|| at(&format!("seat {actor} cannot make this {kind:?}")))?;
                respond(slot, Some((*actor as u8, a))).map_err(|e| format!("{}: {e}", at("call")))?;
                steps += 1;
            }
            Ev::Ankan { actor, consumed } => {
                hook(slot, Point::Turn(i), steps)?;
                let t = type_of(*consumed.first().ok_or_else(|| at("ankan without tiles"))?);
                let legal = slot.state._get_legal_actions_internal(*actor as u8);
                let a = legal
                    .into_iter()
                    .find(|a| a.action_type == ActionType::Ankan
                        && a.tile.or(a.consume_tiles.first().copied()).is_some_and(|c| c / 4 == t))
                    .ok_or_else(|| at(&format!("seat {actor} cannot ankan {}", kind_name(t))))?;
                slot.step(&HashMap::from([(*actor as u8, a)])).map_err(|e| format!("{}: {e}", at("ankan")))?;
                steps += 1;
            }
            Ev::Kakan { actor, tile } => {
                hook(slot, Point::Turn(i), steps)?;
                let legal = slot.state._get_legal_actions_internal(*actor as u8);
                let a = legal
                    .into_iter()
                    .find(|a| a.action_type == ActionType::Kakan && a.tile.map(kind_of_tid) == Some(*tile))
                    .ok_or_else(|| at(&format!("seat {actor} cannot kakan {}", kind_name(*tile))))?;
                slot.step(&HashMap::from([(*actor as u8, a)])).map_err(|e| format!("{}: {e}", at("kakan")))?;
                steps += 1;
            }
            Ev::Dora { .. } => {}
        }
    }
    Ok(steps)
}

// --- actions in mjai form ---------------------------------------------------------------------------------------

/// An engine action in the spec's mjai form (`drawn`: the actor's drawn tile, for `tsumogiri`).
fn to_mjai(a: &Action, drawn: Option<u8>) -> Value {
    let names = |v: &[u8]| v.iter().map(|&t| kind_name(kind_of_tid(t))).collect::<Vec<_>>();
    match a.action_type {
        ActionType::Discard => json!({"type": "dahai", "pai": kind_name(kind_of_tid(a.tile.unwrap_or(0))),
                                      "tsumogiri": a.tile == drawn}),
        ActionType::Chi | ActionType::Pon | ActionType::Daiminkan => json!({
            "type": match a.action_type { ActionType::Chi => "chi", ActionType::Pon => "pon", _ => "daiminkan" },
            "pai": kind_name(kind_of_tid(a.tile.unwrap_or(0))), "consumed": names(&a.consume_tiles)}),
        ActionType::Ankan => json!({"type": "ankan", "consumed": names(&a.consume_tiles)}),
        ActionType::Kakan => json!({"type": "kakan", "pai": kind_name(kind_of_tid(a.tile.unwrap_or(0))),
                                    "consumed": names(&a.consume_tiles)}),
        ActionType::Tsumo | ActionType::Ron => json!({"type": "hora"}),
        ActionType::Pass => json!({"type": "none"}),
        ActionType::KyushuKyuhai => json!({"type": "ryukyoku"}),
        ActionType::Riichi => json!({"type": "reach"}),
        ActionType::Kita => json!({"type": "kita"}),
    }
}

/// The seat's legal actions now, in mjai form, a riichi spelled out per declaring discard (on a fork of the slot).
fn legal_mjai(slot: &GameSlot, seat: u8) -> Result<Vec<Value>, String> {
    Ok(legal_entries(slot, seat)?.into_iter().map(|(m, _, _)| m).collect())
}

/// `legal_mjai`, each with its engine action (for a riichi, the discard after it) and whether it declares riichi.
fn legal_entries(slot: &GameSlot, seat: u8) -> Result<Vec<(Value, Action, bool)>, String> {
    let legal = slot.state._get_legal_actions_internal(seat);
    let drawn = slot.state.drawn_tile;
    let mut out: Vec<(Value, Action, bool)> = Vec::new();
    let mut push = |m: Value, a: Action, declaring: bool| {
        if !out.iter().any(|(x, _, _)| *x == m) {
            out.push((m, a, declaring));
        }
    };
    for a in &legal {
        if a.action_type == ActionType::Riichi {
            let mut f = slot.fork();
            f.step(&HashMap::from([(seat, a.clone())]))?;
            for d in f.state._get_legal_actions_internal(seat) {
                let mut m = to_mjai(&d, drawn);
                m["type"] = json!("reach");
                push(m, d, true);
            }
        } else {
            push(to_mjai(a, drawn), a.clone(), false);
        }
    }
    Ok(out)
}

/// The legal mjai action a forced action names (fields it leaves out match any; a discard without `tsumogiri` is
/// the tsumogiri one when the drawn tile can make it).
fn from_mjai(slot: &GameSlot, seat: u8, m: &Value) -> Result<Value, String> {
    let t = m.get("type").and_then(Value::as_str).ok_or("an action without type")?;
    let legal = legal_mjai(slot, seat)?;
    let hits: Vec<&Value> = legal.iter().filter(|l| names_move(l, m)).collect();
    let pick = hits.iter().find(|l| l.get("tsumogiri") == Some(&json!(true))).or(hits.first());
    match pick {
        Some(l) => Ok((*l).clone()),
        None => Err(format!("{t} {m} is not legal here (legal: {})", Value::Array(legal))),
    }
}

/// Whether legal mjai action `l` is the one `m` names (the fields `m` gives match; `consumed` in any order).
fn names_move(l: &Value, m: &Value) -> bool {
    let keys = ["type", "pai", "consumed"];
    keys.iter().all(|k| m.get(*k).is_none() || l.get(*k) == m.get(*k) || (*k == "consumed" && sorted(l.get(*k)) == sorted(m.get(*k))))
        && m.get("tsumogiri").is_none_or(|x| l.get("tsumogiri") == Some(x))
}

fn sorted(v: Option<&Value>) -> Option<Vec<String>> {
    let mut s: Vec<String> = v?.as_array()?.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
    s.sort();
    Some(s)
}

/// The engine action of a legal mjai action of `seat` (one engine step; a reach's riichi first).
fn engine_action(slot: &GameSlot, seat: u8, m: &Value, riichi_step: bool) -> Result<Action, String> {
    let legal = slot.state._get_legal_actions_internal(seat);
    let drawn = slot.state.drawn_tile;
    if riichi_step {
        return legal.into_iter().find(|a| a.action_type == ActionType::Riichi).ok_or_else(|| "riichi is not legal".into());
    }
    let mut want = m.clone();
    if want["type"] == json!("reach") {
        want["type"] = json!("dahai");
    }
    legal
        .into_iter()
        .find(|a| {
            let l = to_mjai(a, drawn);
            l["type"] == want["type"] && l.get("pai") == want.get("pai") && sorted(l.get("consumed")) == sorted(want.get("consumed"))
                && l.get("tsumogiri") == want.get("tsumogiri")
        })
        .ok_or_else(|| format!("{m} has no engine action"))
}

// --- the entries ------------------------------------------------------------------------------------------------

/// A position's fields (`docs/play_out_spec.md` section 3).
fn position_parts(p: &Value) -> Result<(Vec<Value>, Option<u8>), String> {
    let events: Vec<Value> = p
        .get("events")
        .and_then(Value::as_array)
        .ok_or("a position needs events")?
        .iter()
        .map(|e| match e {
            Value::String(s) => serde_json::from_str(s).map_err(|e| format!("bad event line: {e}")),
            _ => Ok(e.clone()),
        })
        .collect::<Result<_, _>>()?;
    let seat = match p.get("seat") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().filter(|&s| s < 4).ok_or("seat must be 0..3")? as u8),
    };
    Ok((events, seat))
}

/// The sample `legal_actions` / `seat_options` rebuild on: the position's first sample if any, the seat's `hand`
/// over it if given, every other hidden tile from its seed (0 if none). The seat's actions depend on its own hand
/// and the public tiles only.
fn probe_sample(p: &Value, seat: u8) -> Value {
    let mut s = p.get("samples").and_then(Value::as_array).and_then(|v| v.first()).and_then(Value::as_object).cloned()
        .unwrap_or_default();
    if let Some(h) = p.get("hand") {
        let mut hands = Map::new();
        if let Some(Value::Object(m)) = s.get("hands") {
            hands = m.clone();
        } else if let Some(Value::Array(a)) = s.get("hands") {
            for (i, x) in a.iter().enumerate().filter(|(_, x)| !x.is_null()) {
                hands.insert(i.to_string(), x.clone());
            }
        }
        hands.insert(seat.to_string(), h.clone());
        s.insert("hands".into(), Value::Object(hands));
    }
    s.entry("seed").or_insert(json!(0));
    Value::Object(s)
}

fn seat_to_act(slot: &GameSlot, seat: u8) -> Result<(), String> {
    if slot.actors().contains(&seat) { Ok(()) } else { Err(format!("seat {seat} does not decide at this position")) }
}

/// `legal_actions(position)`.
pub fn legal_actions(p: &Value) -> Result<Vec<Value>, String> {
    let (events, seat) = position_parts(p)?;
    let seat = seat.ok_or("legal_actions needs the seat")?;
    let b = build(&events, &probe_sample(p, seat), false)?;
    seat_to_act(&b.slot, seat)?;
    legal_mjai(&b.slot, seat)
}

/// `seat_options` for one position (`options_json`): an A1 bot's (suzume's) decision gives the scores
/// (`suzume::a1::decide_explained`), another bot's none.
pub fn seat_option(p: &Value, bot: &Bot) -> Result<Value, String> {
    let (events, seat) = position_parts(p)?;
    let seat = seat.ok_or("seat_options needs the seat")?;
    let mut b = build(&events, &probe_sample(p, seat), false)?;
    seat_to_act(&b.slot, seat)?;
    let entries = legal_entries(&b.slot, seat)?;
    let drawn = b.slot.state.drawn_tile;
    let explained = match bot {
        Bot::A1(a1) => Some(b.slot.a1_explained(seat, a1)?),
        _ => None,
    };
    let a = match &explained {
        Some(e) => e.action.clone(),
        None => b.slot.bot_action(seat, bot)?,
    };
    let (choice, riichi) = if a.action_type == ActionType::Riichi {
        b.slot.step(&HashMap::from([(seat, a.clone())]))?;
        let d = b.slot.bot_action(seat, bot)?;
        let mut m = to_mjai(&d, drawn);
        m["type"] = json!("reach");
        (m, Some(d))
    } else {
        (to_mjai(&a, drawn), None)
    };
    let kind = match bot {
        Bot::Rulebot(_) => "rulebot",
        Bot::Suzume(_) => "suzume_rules",
        Bot::Tsumogiri => "tsumogiri_bot",
        Bot::A1(_) => "a1",
    };
    Ok(decision_choice(entries, choice, a, riichi, explained.as_ref(), kind).to_json())
}

/// The fields of one decision (docs/play_out_spec.md section 5; `external::Choice`): the entries as the legal moves,
/// `choice` (mjai) and its index, `action` (the engine action played now) and the tile of `riichi` (the discard after
/// a riichi declaration), `basis` and `scores` (per legal action the log-probability of its option in the decision,
/// None for an action no model scored; None for a rule's decision) and, for a set with P / M / F experts, `pmf`.
/// Without `explained` (a bot other than A1) the basis is `bot` and there are no scores.
pub(crate) fn decision_choice(entries: Vec<(Value, Action, bool)>, choice: Value, action: Action, riichi: Option<Action>,
                              explained: Option<&Explained>, bot: &str) -> crate::external::Choice {
    let (basis, scores, pmf) = match explained {
        Some(e) => {
            let scores = (!e.scored.is_empty()).then(|| {
                entries
                    .iter()
                    .map(|(_, a, declaring)| crate::suzume::a1::option_index(&e.scored, a, *declaring).map(|i| e.scored[i].1))
                    .collect::<Vec<_>>()
            });
            (e.basis.to_string(), scores, e.pmf)
        }
        None => (bot.to_string(), None, None),
    };
    let legal: Vec<crate::external::Move> =
        entries.into_iter().map(|(mjai, action, riichi)| crate::external::Move { mjai, action, riichi }).collect();
    let choice_index = legal.iter().position(|m| m.mjai == choice);
    let riichi_tile = riichi.and_then(|d| d.tile);
    crate::external::Choice { legal, choice, choice_index, action, riichi_tile, basis, scores, pmf }
}

/// The legal actions of an observation as `legal_entries` gives them (each with its engine action and whether it
/// declares riichi), a riichi spelled out per declaring discard by the engine's rule for the discard after it: each
/// legal discard after which the hand is tenpai.
pub(crate) fn observation_entries(obs: &Observation) -> Vec<(Value, Action, bool)> {
    let seat = usize::from(obs.player_id);
    let hand: Vec<u8> = obs.hands[seat].iter().map(|&t| t as u8).collect();
    entries(&obs.legal_actions_method(), obs.drawn_tile, &hand, &obs.melds[seat])
}

/// `observation_entries` on the engine's state: the seat's legal actions, hand and melds there, as its observation
/// holds them.
fn state_entries(st: &GameState, seat: u8) -> Vec<(Value, Action, bool)> {
    let p = &st.players[usize::from(seat)];
    entries(&st._get_legal_actions_internal(seat), st.drawn_tile, &p.hand, &p.melds)
}

/// `observation_entries` from what it reads: the legal actions, the drawn tile, the seat's hand and melds.
fn entries(legal: &[Action], drawn: Option<u8>, hand: &[u8], melds: &[Meld]) -> Vec<(Value, Action, bool)> {
    let mut out: Vec<(Value, Action, bool)> = Vec::new();
    let mut push = |m: Value, a: Action, declaring: bool| {
        if !out.iter().any(|(x, _, _)| *x == m) {
            out.push((m, a, declaring));
        }
    };
    for a in legal {
        if a.action_type == ActionType::Riichi {
            for d in legal.iter().filter(|d| d.action_type == ActionType::Discard) {
                let mut rest = hand.to_vec();
                if let Some(k) = d.tile.and_then(|t| rest.iter().position(|&x| x == t)) {
                    rest.remove(k);
                }
                if HandEvaluator::new(rest, melds.to_vec()).is_tenpai() {
                    let mut m = to_mjai(d, drawn);
                    m["type"] = json!("reach");
                    push(m, d.clone(), true);
                }
            }
        } else {
            push(to_mjai(a, drawn), a.clone(), false);
        }
    }
    out
}

/// An A1 seat's choice on its observation (`decision_choice`); a riichi is the `reach` with the discard the decision
/// chose with it (kept in `memo` for the discard after the declaration, as in a game). That discard is the first legal
/// discard of the chosen tile, as the decision after the declaration picks it (`a1::riichi_discard`): the engine lists
/// the discards in hand order both before and after the declaration, and the copies of a tile keep tenpai alike.
pub(crate) fn a1_choice(obs: &Observation, events: &[Value], a1: &crate::suzume::a1::A1Config, memo: &mut crate::suzume::SeatMemo)
        -> Result<crate::external::Choice, String> {
    let e = crate::suzume::a1::decide_explained(obs, events, a1, memo)?;
    let entries = observation_entries(obs);
    let (choice, riichi) = if e.action.action_type == ActionType::Riichi {
        let tile = memo.riichi_tile.ok_or("a riichi without its tile")?;
        let d = crate::suzume::a1::riichi_discard(&obs.legal_actions_method(), tile).ok_or("the riichi tile is not a legal discard")?;
        let mut m = to_mjai(&d, obs.drawn_tile);
        m["type"] = json!("reach");
        (m, Some(d))
    } else {
        (to_mjai(&e.action, obs.drawn_tile), None)
    };
    Ok(decision_choice(entries, choice, e.action.clone(), riichi, Some(&e), "a1"))
}

/// Where a play-out stops (`stop_at`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stop {
    /// The kyoku's end.
    #[default]
    End,
    /// Right after the seat's next draw once its forced actions are played (`"next_draw"`).
    NextDraw,
    /// The seat's next decision once its forced actions are played (`"next_decision"`): the one at the position when
    /// nothing is forced, the discard after a call or a riichi declaration.
    NextDecision,
}

impl Stop {
    /// The stop of a `stop_at` name (`None`: the kyoku's end).
    pub fn parse(name: Option<&str>) -> Result<Self, String> {
        match name {
            None => Ok(Self::End),
            Some("next_draw") => Ok(Self::NextDraw),
            Some("next_decision") => Ok(Self::NextDecision),
            Some(s) => Err(format!("stop_at is None, 'next_draw' or 'next_decision', got {s:?}")),
        }
    }
}

/// What a play-out returns besides the kyoku's end, and where it stops.
#[derive(Clone, Copy, Debug, Default)]
pub struct Opts {
    /// The events from the position on (`record_events`).
    pub record: bool,
    /// With `record`, the events from the kyoku's `start_kyoku` instead (`record_events="full"`: full information,
    /// the hidden tiles as the sample laid them out).
    pub record_full: bool,
    /// The sample as it came out and the four hands at the position (`record_samples`).
    pub samples: bool,
    /// Where it stops.
    pub stop: Stop,
}

/// One play-out from a rebuilt position: `seat`'s next decisions forced by `forced` (mjai actions), the rest by
/// `bots`, until the kyoku ends (or the stop of `opts.stop`).
/// `memos`: the seats' suzume caches, carried from the play-outs before from the same position (only the exact
/// caches, so the play is the one an empty memo gives) and handed back for the next.
fn roll(b: &Built, seat: Option<u8>, forced: &[Value], bots: &[Bot; 4], opts: Opts, memos: &mut [SeatMemo; 4])
        -> Result<Value, String> {
    let mut slot = b.slot.fork();
    slot.swap_memos(memos);
    let out = roll_on(&mut slot, b, seat, forced, bots, opts);
    slot.swap_memos(memos);
    memos.iter_mut().for_each(SeatMemo::keep_caches);
    out
}

fn roll_on(slot: &mut GameSlot, b: &Built, seat: Option<u8>, forced: &[Value], bots: &[Bot; 4], opts: Opts)
           -> Result<Value, String> {
    let k0 = slot.kyoku_events().len();
    let record = opts.record.then_some(if opts.record_full { 0 } else { k0 });
    let mut queue: VecDeque<&Value> = forced.iter().collect();
    // A forced reach between its riichi and its discard.
    let mut reach_discard: Option<Value> = None;
    let (mut n_forced, mut n_decisions) = (0usize, 0usize);
    // With `NextDraw`: the events from which a draw of the seat stops the play-out (those of the step that played
    // its last forced action on, or the position's when nothing is forced).
    let mut from = k0;
    while !slot.state.needs_initialize_next_round && !slot.state.is_done {
        if let Some(s) = seat.filter(|_| opts.stop != Stop::End && queue.is_empty() && reach_discard.is_none()) {
            let evs = slot.kyoku_events();
            let here = match opts.stop {
                Stop::NextDraw => (from..evs.len())
                    .find(|&i| evs[i]["type"] == "tsumo" && evs[i]["actor"] == json!(s))
                    .map(|i| ("next_draw", Some(after_kan(evs, i)))),
                _ => slot.actors().contains(&s).then_some(("next_decision", None)),
            };
            if let Some((end, rinshan)) = here {
                let mut out = stopped(slot, s, end, &b.scores, record)?;
                if let Some(r) = rinshan {
                    out["rinshan"] = json!(r);
                }
                return Ok(finish(out, b, n_forced, n_decisions, opts));
            }
        }
        let actors = slot.actors();
        if actors.is_empty() {
            return Err("the engine stopped before the kyoku's end".into());
        }
        let mut acts = HashMap::new();
        let mut forcing = false;
        for a in actors {
            let act = if Some(a) == seat && reach_discard.is_some() {
                let m = reach_discard.take().unwrap();
                n_forced += 1;
                forcing = true;
                engine_action(&slot, a, &m, false)?
            } else if Some(a) == seat && !queue.is_empty() {
                let given = queue.pop_front().unwrap();
                let m = from_mjai(&slot, a, given).map_err(|e| format!("forced action {}: {e}", n_forced + 1))?;
                forcing = true;
                if m["type"] == json!("reach") {
                    // A reach without its tile is the declaration alone: the discard after it is the seat's next
                    // decision.
                    if given.get("pai").is_some() {
                        reach_discard = Some(m.clone());
                    } else {
                        n_forced += 1;
                    }
                    engine_action(&slot, a, &m, true)?
                } else {
                    n_forced += 1;
                    engine_action(&slot, a, &m, false)?
                }
            } else {
                n_decisions += 1;
                slot.bot_action(a, &bots[usize::from(a)])?
            };
            acts.insert(a, act);
        }
        if forcing {
            from = slot.kyoku_events().len();
        }
        slot.step(&acts)?;
    }
    let out = kyoku_result(&slot.state, slot.kyoku_events(), k0, &b.scores, record);
    Ok(finish(out, b, n_forced, n_decisions, opts))
}

/// A play-out's result with the counts and, with `opts.samples`, the sample and the hands at the position.
fn finish(mut out: Value, b: &Built, n_forced: usize, n_decisions: usize, opts: Opts) -> Value {
    out["forced"] = json!(n_forced);
    out["n_decisions"] = json!(n_decisions);
    if opts.samples {
        out["sample"] = b.sample.clone();
        out["hands"] = b.hands.clone();
    }
    out
}

/// The seat's view now (`docs/play_out_spec.md` section 5): its observation (riichienv's base64 JSON, its events
/// the seat's view of the kyoku from `start_kyoku` on, not those since its last observation), those events as
/// JSON, and its legal actions in mjai form when it decides (`observation_entries`; empty when it does not).
pub(crate) fn seat_view(st: &mut GameState, seat: u8) -> Result<(String, Vec<Value>, Vec<Value>), String> {
    let obs = kyoku_observation(st, seat);
    let b64 = obs.serialize_to_base64().map_err(|e| format!("obs serialize failed: {e:?}"))?;
    let events: Vec<Value> = obs
        .new_events()
        .iter()
        .map(|l| serde_json::from_str(l).map_err(|e| format!("bad mjai line from core: {e}")))
        .collect::<Result<_, _>>()?;
    let legal = observation_entries(&obs).into_iter().map(|(m, _, _)| m).collect();
    Ok((b64, events, legal))
}

/// The seat's observation now, its events the seat's view of the kyoku from `start_kyoku` on (not those since its
/// last observation).
fn kyoku_observation(st: &mut GameState, seat: u8) -> Observation {
    let s = usize::from(seat);
    st.player_event_counts[s] = st.kyoku_start_event_counts[s];
    st.get_observation(seat)
}

/// The result of a play-out stopped at the seat (`docs/play_out_spec.md` section 5): `end` (`"next_draw"` or
/// `"next_decision"`), `delta`, `scores` and `kyotaku` there, the seat's observation (`obs`), its events
/// (`seat_events`) and legal actions (`legal`, `seat_view`), the live wall left (`live`) and, with `record`, the
/// kyoku's events from that index on.
fn stopped(slot: &mut GameSlot, seat: u8, end: &str, scores0: &[i32; 4], record: Option<usize>)
        -> Result<Value, String> {
    let (b64, seat_events, legal) = seat_view(&mut slot.state, seat)?;
    let st = &slot.state;
    let scores: [i32; 4] = std::array::from_fn(|i| st.players[i].score);
    let mut out = json!({
        "end": end,
        "delta": (0..4).map(|i| scores[i] - scores0[i]).collect::<Vec<_>>(),
        "scores": scores,
        "kyotaku": st.riichi_sticks,
        "obs": b64,
        "seat_events": seat_events,
        "legal": legal,
        "live": st.wall.drawable_count,
    });
    if let Some(r) = record {
        out["events"] = Value::Array(marked_events(slot.kyoku_events(), r));
    }
    Ok(out)
}

/// Whether the `tsumo` at `i` of a kyoku's events is a rinshan draw: it follows its kan by the same seat (dora
/// events aside).
fn after_kan(events: &[Value], i: usize) -> bool {
    events[..i].iter().rev().find(|x| x["type"] != "dora").is_some_and(|x| {
        matches!(x["type"].as_str(), Some("ankan" | "kakan" | "daiminkan")) && x["actor"] == events[i]["actor"]
    })
}

/// A kyoku's events from `k0` on, a rinshan draw marked `"rinshan": true`.
fn marked_events(events: &[Value], k0: usize) -> Vec<Value> {
    (k0..events.len())
        .map(|i| {
            let mut e = events[i].clone();
            if e["type"] == "tsumo" && after_kan(events, i) {
                e["rinshan"] = json!(true);
            }
            e
        })
        .collect()
}

/// The game's final scores when it ends with the kyoku just ended on `st` (held by `defer_next_round`), `None` when
/// it goes on: the engine's own step to the next kyoku, on a copy (the game's end by its rule, the riichi sticks left
/// on the table to first place under Tenhou's).
pub fn game_end(st: &GameState) -> Option<[i32; 4]> {
    let mut c = st.clone();
    if !c.is_done {
        if !c.needs_initialize_next_round {
            return None;
        }
        c.skip_mjai_logging = true;
        c._initialize_next_round(c.pending_oya_won, c.pending_is_draw);
    }
    c.is_done.then(|| std::array::from_fn(|i| c.players[i].score))
}

/// The result of a kyoku played to its end on state `st` from event `k0` of the kyoku's `events` (the scores
/// `scores0` there):
/// `end`, `delta`, `scores`, `kyotaku`, `honba`, `renchan`, `hora`, `ryukyoku`, `game_end` and `final_scores`
/// (`game_end`) and, with `record`, the events from that index on (`docs/play_out_spec.md` section 5). `play_out` and
/// the loop's forks (`arena::LockstepLoop::fork`) share it.
pub fn kyoku_result(st: &GameState, events: &[Value], k0: usize, scores0: &[i32; 4], record: Option<usize>) -> Value {
    let scores: Vec<i32> = (0..4).map(|i| st.players[i].score).collect();
    let delta: Vec<i32> = (0..4).map(|i| scores[i] - scores0[i]).collect();
    let tail = &events[k0..];
    let horas: Vec<Value> = tail
        .iter()
        .filter(|e| e["type"] == "hora")
        .map(|e| {
            let mut h = Map::new();
            for k in ["actor", "target", "han", "fu", "yaku", "yakuman", "deltas", "ura_markers"] {
                if let Some(v) = e.get(k) {
                    h.insert(k.into(), v.clone());
                }
            }
            Value::Object(h)
        })
        .collect();
    let ryukyoku = tail.iter().find(|e| e["type"] == "ryukyoku").map(|e| {
        let reason = e.get("reason").cloned().unwrap_or(Value::Null);
        let tenpai: Value = if reason == "exhaustive_draw" {
            json!((0..4).map(|i| HandEvaluator::new(st.players[i].hand.clone(), st.players[i].melds.clone()).is_tenpai())
                .collect::<Vec<_>>())
        } else {
            Value::Null
        };
        json!({"reason": reason, "deltas": e.get("deltas").cloned().unwrap_or(Value::Null), "tenpai": tenpai})
    });
    let draw = st.pending_is_draw;
    let mut out = json!({
        "end": if horas.is_empty() { "ryukyoku" } else { "hora" },
        "delta": delta,
        "scores": scores,
        "kyotaku": st.riichi_sticks,
        "honba": if st.pending_oya_won || draw { u32::from(st.honba) + 1 } else { 0 },
        "renchan": st.pending_oya_won,
        "hora": horas,
        "ryukyoku": ryukyoku,
    });
    let fin = game_end(st);
    out["game_end"] = json!(fin.is_some());
    out["final_scores"] = json!(fin);
    if let Some(r) = record {
        out["events"] = Value::Array(marked_events(events, r));
    }
    out
}

/// The forced action lists of a position: each entry an mjai dict (one action) or a list of them.
fn action_lists(p: &Value) -> Result<Vec<Vec<Value>>, String> {
    let Some(acts) = p.get("actions") else { return Ok(vec![Vec::new()]) };
    acts.as_array()
        .ok_or("actions must be a list")?
        .iter()
        .map(|a| match a {
            Value::Array(v) => Ok(v.clone()),
            Value::Object(_) => Ok(vec![a.clone()]),
            _ => Err("an action must be an mjai dict or a list of them".to_string()),
        })
        .collect()
}

/// `play_out` for one (position, sample): one result per forced action list (an error string per failure).
pub fn play_out_sample(p: &Value, sample: &Value, bots: &[Bot; 4], split: bool, opts: Opts)
        -> Vec<Result<Value, String>> {
    let parts = (|| {
        let (events, seat) = position_parts(p)?;
        let lists = action_lists(p)?;
        if seat.is_none() && lists.iter().any(|l| !l.is_empty()) {
            return Err("forced actions need the seat".to_string());
        }
        if seat.is_none() && opts.stop != Stop::End {
            return Err("stop_at needs the seat".to_string());
        }
        Ok((events, seat, lists))
    })();
    let (events, seat, lists) = match parts {
        Ok(x) => x,
        Err(e) => return vec![Err(e)],
    };
    match build(&events, sample, split) {
        Ok(b) => {
            let mut memos: [SeatMemo; 4] = Default::default();
            lists.iter().map(|l| roll(&b, seat, l, bots, opts, &mut memos)).collect()
        }
        Err(e) => lists.iter().map(|_| Err(e.clone())).collect(),
    }
}

// --- a logged kyoku replayed ------------------------------------------------------------------------------------

/// Which decisions `replay_kyoku` returns.
#[derive(Clone, Debug, Default)]
pub struct ReplayFilter {
    /// The kinds kept (`"draw"`, `"call"`, `"react"`, `"predraw"`); empty keeps the decisions (all but `"predraw"`).
    pub kinds: Vec<String>,
    /// Bounds (inclusive) on the live wall left at the decision.
    pub min_live: Option<u32>,
    pub max_live: Option<u32>,
}

impl ReplayFilter {
    fn keeps(&self, kind: &str, live: u32) -> bool {
        (if self.kinds.is_empty() { kind != "predraw" } else { self.kinds.iter().any(|k| k == kind) })
            && self.min_live.is_none_or(|m| live >= m)
            && self.max_live.is_none_or(|m| live <= m)
    }
}

/// The discard or kan before `evs[i]` that the seats asked there respond to.
fn responded(evs: &[Ev], i: usize) -> Option<usize> {
    evs[..i].iter().rposition(|e| matches!(e, Ev::Dahai { .. } | Ev::Kakan { .. } | Ev::Ankan { .. }))
}

/// The logged move at `evs[i]` in mjai form (a riichi with the discard after it).
fn logged_move(evs: &[Ev], i: usize) -> Value {
    let names = |v: &[Kind]| v.iter().map(|&k| kind_name(k)).collect::<Vec<_>>();
    match &evs[i] {
        Ev::Dahai { tile, tsumogiri, .. } => json!({"type": "dahai", "pai": kind_name(*tile), "tsumogiri": tsumogiri}),
        Ev::Reach { actor } => match evs[i + 1..].iter().find(|e| e.actor() == Some(*actor)) {
            Some(Ev::Dahai { tile, tsumogiri, .. }) => json!({"type": "reach", "pai": kind_name(*tile), "tsumogiri": tsumogiri}),
            _ => json!({"type": "reach"}),
        },
        Ev::Ankan { consumed, .. } => json!({"type": "ankan", "consumed": names(consumed)}),
        Ev::Kakan { tile, .. } => json!({"type": "kakan", "pai": kind_name(*tile)}),
        Ev::Call { at, tile, consumed, .. } => json!({
            "type": match at { ActionType::Chi => "chi", ActionType::Pon => "pon", _ => "daiminkan" },
            "pai": kind_name(*tile), "consumed": names(consumed)}),
        Ev::Tsumo { .. } | Ev::Dora { .. } => json!({"type": "none"}),
    }
}

/// `replay_decisions` for one kyoku (`docs/play_out_spec.md` section 5): its full-information mjai events from
/// `start_kyoku` to its end (`hora` / `ryukyoku`, or cut before it; `end_kyoku` and anything after it ignored)
/// replayed on the engine, on a wall laid out for the logged deal, draws, dora and ura (the tiles the log never shows
/// from a seeded shuffle). Returns `wall` (the 136 tile ids as `_initialize_round` took them; `null` when the kyoku
/// was not dealt), per decision the filter keeps `seat`, `kind` (`"draw"`: its own turn after a draw; `"call"`: the
/// discard after its chi / pon; `"react"`: a response to another seat's discard or kan), `event` (the index in
/// `events` of the logged move of its own turn, or of the discard or kan a response answers), `step` (the engine
/// steps of the kyoku before it), `obs`, `n_events` (its view's length), `legal`, `move` / `move_index` (the logged
/// move, as its entry of `legal`) and `live`, and `views` (each seat's view of the kyoku, `null` for a seat without
/// a decision). A kyoku that fails to replay also gives `error`, with the decisions before the failure.
pub fn replay_kyoku(events: &[Value], filter: &ReplayFilter) -> Value {
    let mut out: Vec<Value> = Vec::new();
    let mut dealt: Option<(GameSlot, Vec<u8>)> = None;
    let res = replay_into(events, filter, &mut out, &mut dealt);
    let (wall, views) = match &dealt {
        Some((slot, wall)) => (json!(wall), seat_views(&slot.state, &out)),
        None => (Value::Null, Ok(vec![Value::Null; 4])),
    };
    let error = res.err().or_else(|| views.as_ref().err().cloned());
    let mut v = json!({"wall": wall, "decisions": out, "views": views.unwrap_or_else(|_| vec![Value::Null; 4])});
    if let Some(e) = error {
        v["error"] = json!(e);
    }
    v
}

/// Each seat's view of the kyoku on `st` from `start_kyoku` (`null` for a seat without a decision in `out`).
fn seat_views(st: &GameState, out: &[Value]) -> Result<Vec<Value>, String> {
    (0..4)
        .map(|s| {
            if !out.iter().any(|d| d["seat"] == json!(s)) {
                return Ok(Value::Null);
            }
            st.mjai_log_per_player[s][st.kyoku_start_event_counts[s]..]
                .iter()
                .map(|l| serde_json::from_str(l).map_err(|e| format!("bad mjai line from core: {e}")))
                .collect::<Result<Vec<Value>, String>>()
                .map(Value::Array)
        })
        .collect()
}

/// `replay_kyoku`'s work: the decisions into `out`, the dealt kyoku (its slot and wall) into `dealt`.
fn replay_into(events: &[Value], filter: &ReplayFilter, out: &mut Vec<Value>, dealt: &mut Option<(GameSlot, Vec<u8>)>)
               -> Result<(), String> {
    let ty = |e: &Value| e.get("type").and_then(Value::as_str).unwrap_or_default().to_string();
    let first = events.iter().position(|e| ty(e) == "start_kyoku").ok_or("no start_kyoku")?;
    let events = &events[first..];
    let end = events.iter().position(|e| matches!(ty(e).as_str(), "hora" | "ryukyoku" | "end_kyoku")).unwrap_or(events.len());
    let last = events[end..].iter().position(|e| ty(e) == "end_kyoku").map_or(events.len(), |k| end + k);
    let mut tail = &events[end..last];
    // Events that do not lay out: the longest prefix that does is replayed (a kyoku cut there), and the error kept.
    let (prepared, early) = match prepare(&events[..end], tail) {
        Ok(x) => (x, None),
        Err(e) => {
            let (mut lo, mut hi) = (0usize, end);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if prepare(&events[..mid], &[]).is_ok() { lo = mid } else { hi = mid }
            }
            tail = &[];
            (prepare(&events[..lo], &[]).map_err(|_| e.clone())?, Some(e))
        }
    };
    let (start, evs, src, lay) = prepared;
    let (slot, _) = dealt.insert(deal(&start, &evs, &lay, false, true)?);
    let decide = |out: &mut Vec<Value>, slot: &mut GameSlot, seat: u8, kind: &str, event: usize, step: usize, m: &Value|
            -> Result<(), String> {
        let live = u32::from(slot.state.wall.drawable_count);
        if !filter.keeps(kind, live) {
            return Ok(());
        }
        let obs = kyoku_observation(&mut slot.state, seat);
        let legal: Vec<Value> = observation_entries(&obs).into_iter().map(|(l, _, _)| l).collect();
        let move_index = legal
            .iter()
            .position(|l| names_move(l, m))
            .ok_or_else(|| format!("events[{}]: seat {seat}'s logged move {m} is not legal (legal: {legal:?})",
                                   event + first))?;
        out.push(json!({
            "seat": seat, "kind": kind, "event": event + first, "step": step,
            "obs": obs.serialize_to_base64().map_err(|e| format!("obs serialize failed: {e:?}"))?,
            "n_events": obs.new_events().len(), "legal": legal, "move": legal[move_index], "move_index": move_index,
            "live": live,
        }));
        Ok(())
    };
    let turn_kind = |i: usize, actor: usize| match evs[..i].iter().rev().find(|e| !matches!(e, Ev::Dora { .. })) {
        Some(Ev::Call { actor: a, at: ActionType::Chi | ActionType::Pon, .. }) if *a == actor => "call",
        _ => "draw",
    };
    let steps = replay(slot, &evs, &src, &lay.draws, &lay.shuffled, &mut |slot, point, step| match point {
        Point::Turn(i) => {
            let a = evs[i].actor().ok_or("a turn without its actor")?;
            let m = logged_move(&evs, i);
            if m["type"] == "reach" && m.get("pai").is_none() {
                return Ok(()); // the events end before the riichi's discard
            }
            decide(out, slot, a as u8, turn_kind(i, a), src[i], step, &m)
        }
        Point::React(i) => {
            let j = responded(&evs, i).ok_or("a response to nothing")?;
            for p in slot.state.active_players.clone() {
                let mine = matches!(evs[i], Ev::Call { actor, .. } if actor == usize::from(p));
                let m = if mine { logged_move(&evs, i) } else { json!({"type": "none"}) };
                decide(out, slot, p, "react", src[j], step, &m)?;
            }
            Ok(())
        }
        Point::Drawn(i) => {
            let Ev::Tsumo { actor, rinshan, .. } = evs[i] else { return Err("a draw that is not a tsumo".into()) };
            let live = u32::from(slot.state.wall.drawable_count) + 1;
            if filter.keeps("predraw", live) {
                let obs = predraw_observation(&mut slot.state, actor as u8)?;
                out.push(json!({
                    "seat": actor, "kind": "predraw", "event": src[i] + first, "step": step,
                    "obs": obs.serialize_to_base64().map_err(|e| format!("obs serialize failed: {e:?}"))?,
                    "n_events": obs.new_events().len(), "live": live, "rinshan": rinshan,
                    "pai": kind_name(lay.draws[&i]),
                }));
            }
            Ok(())
        }
    })?;
    // The kyoku's end: a win or kyushu kyuhai is the last decision; the responses to the last discard or kan.
    let hora = json!({"type": "hora"});
    let winners: Vec<u64> = tail.iter().filter(|e| ty(e) == "hora").filter_map(|e| e.get("actor")?.as_u64()).collect();
    let tsumo = tail.first().filter(|e| ty(e) == "hora").is_some_and(|e| e.get("actor") == e.get("target"));
    let reason = tail.first().filter(|e| ty(e) == "ryukyoku").and_then(|e| e.get("reason")?.as_str().map(str::to_string));
    let st = &slot.state;
    if tail.is_empty() {
        // A kyoku cut before its end: the decisions pending there have no logged move.
    } else if tsumo || reason.as_deref() == Some("kyushu_kyuhai") {
        let seat = st.current_player;
        if st.phase != Phase::WaitAct || (tsumo && u64::from(seat) != winners[0]) {
            return Err(format!("events[{}]: the engine does not wait for that seat's turn", end + first));
        }
        let m = if tsumo { hora } else { json!({"type": "ryukyoku"}) };
        let kind = turn_kind(evs.len(), usize::from(seat));
        decide(out, slot, seat, kind, end, steps, &m)?;
    } else if waiting(slot) {
        let sanchaho = reason.as_deref() == Some("sanchaho");
        let j = responded(&evs, evs.len()).ok_or("a response to nothing")?;
        for p in slot.state.active_players.clone() {
            let won = sanchaho || winners.contains(&u64::from(p));
            let m = if won { hora.clone() } else { json!({"type": "none"}) };
            decide(out, slot, p, "react", src[j], steps, &m)?;
        }
    } else if !winners.is_empty() {
        return Err(format!("events[{}]: a ron no seat was asked about", end + first));
    }
    early.map_or(Ok(()), Err)
}

/// A kyoku's moves parsed and laid out for a replay (`replay_into`): full information required, the ura indicators
/// taken from its end (`tail`), the tiles the log never shows from seed 0.
fn prepare(moves: &[Value], tail: &[Value]) -> Result<(Start, Vec<Ev>, Vec<usize>, Layout), String> {
    let (start, evs, src) = parse_events(moves)?;
    let lay = lay_out_logged(&start, &evs, ura_of(tail)?)?;
    Ok((start, evs, src, lay))
}

/// The ura indicators a kyoku's end shows (its first `hora` with any).
fn ura_of(tail: &[Value]) -> Result<Option<Vec<Kind>>, String> {
    let ura = tail.iter().filter_map(|e| e.get("ura_markers")).find(|u| u.as_array().is_some_and(|a| !a.is_empty()));
    ura.map(|u| kinds(u, "ura_markers")).transpose()
}

/// The wall of a logged kyoku (full information required): the logged deal, draws and dora, `ura`, the tiles the log
/// never shows from seed 0.
fn lay_out_logged(start: &Start, evs: &[Ev], ura: Option<Vec<Kind>>) -> Result<Layout, String> {
    if start.tehais.iter().flatten().any(Option::is_none) || evs.iter().any(|e| matches!(e, Ev::Tsumo { tile: None, .. })) {
        return Err("replay needs the full-information events (a \"?\" tile)".into());
    }
    layout(start, evs, &Sample { ura, seed: Some(0), ..Default::default() }, false)
}

// --- a logged kyoku for Rust callers: reactions, the views before draws, the draws a seat may make --------------

/// The reaction bits of `reaction_masks`.
pub const RON: u8 = 1;
pub const PON: u8 = 2;
pub const DAIMINKAN: u8 = 4;
pub const CHI: u8 = 8;

/// A full-information kyoku parsed for a replay: its start and moves (`src`: each move's index in the events given),
/// how it ended (`cut`: the events stop before its end; else the `hora` actors and whether the first is a tsumo) and
/// the ura indicators its end shows.
pub struct Logged {
    start: Start,
    evs: Vec<Ev>,
    src: Vec<usize>,
    cut: bool,
    winners: Vec<usize>,
    tsumo: bool,
    ura: Option<Vec<Kind>>,
}

impl Logged {
    /// A kyoku's mjai events (from its `start_kyoku`, anything before it skipped, to its end; `end_kyoku` and
    /// anything after it ignored), as `replay_kyoku` reads them.
    pub fn from_values(events: &[Value]) -> Result<Self, String> {
        let ty = |e: &Value| e.get("type").and_then(Value::as_str).unwrap_or_default().to_string();
        let first = events.iter().position(|e| ty(e) == "start_kyoku").ok_or("no start_kyoku")?;
        let end = events[first..]
            .iter()
            .position(|e| matches!(ty(e).as_str(), "hora" | "ryukyoku" | "end_kyoku"))
            .map_or(events.len(), |k| first + k);
        let last = events[end..].iter().position(|e| ty(e) == "end_kyoku").map_or(events.len(), |k| end + k);
        let tail = &events[end..last];
        let (start, evs, src) = parse_events(&events[first..end])?;
        let horas: Vec<&Value> = tail.iter().filter(|e| ty(e) == "hora").collect();
        Ok(Self {
            start,
            evs,
            src: src.into_iter().map(|j| j + first).collect(),
            cut: tail.is_empty(),
            winners: horas.iter().filter_map(|e| e.get("actor")?.as_u64()).map(|a| a as usize).collect(),
            tsumo: tail.first().is_some_and(|e| ty(e) == "hora" && e.get("actor") == e.get("target")),
            ura: ura_of(tail)?,
        })
    }

    /// The same from riichienv's parsed events.
    pub fn from_mjai(events: &[MjaiEvent]) -> Result<Self, String> {
        let first = events.iter().position(|e| matches!(e, MjaiEvent::StartKyoku { .. })).ok_or("no start_kyoku")?;
        let MjaiEvent::StartKyoku { bakaze, honba, kyoutaku, oya, scores, dora_marker, tehais, .. } = &events[first]
        else {
            unreachable!()
        };
        let public = |s: &str| parse_kind(s)?.ok_or_else(|| format!("{s:?} is hidden (\"?\") on a public tile"));
        let publics = |v: &[String]| v.iter().map(|s| public(s)).collect::<Result<Vec<_>, _>>();
        let seat = |a: usize| if a < 4 { Ok(a) } else { Err(format!("actor {a} is not a seat")) };
        let sc: [i32; 4] = scores.as_slice().try_into().map_err(|_| "scores must hold 4 numbers")?;
        if tehais.len() != 4 || *oya > 3 {
            return Err("tehais must hold 4 hands, oya a seat".into());
        }
        let mut hands: [Vec<Option<Kind>>; 4] = Default::default();
        for (i, h) in tehais.iter().enumerate() {
            if h.len() != 13 {
                return Err(format!("tehai {i} holds {} tiles, not 13", h.len()));
            }
            hands[i] = h.iter().map(|t| parse_kind(t)).collect::<Result<_, _>>()?;
        }
        let start = Start {
            round_wind: ["E", "S", "W", "N"].iter().position(|w| w == bakaze).ok_or("bad bakaze")? as u8,
            oya: *oya,
            honba: *honba,
            kyotaku: u32::from(*kyoutaku),
            scores: sc,
            dora: public(dora_marker)?,
            tehais: hands,
        };
        let (mut evs, mut src) = (Vec::new(), Vec::new());
        let mut end = events.len();
        for (j, e) in events.iter().enumerate().skip(first + 1) {
            let call = |at, actor: &usize, pai: &str, consumed: &[String]| -> Result<Ev, String> {
                Ok(Ev::Call { actor: seat(*actor)?, at, tile: public(pai)?, consumed: publics(consumed)? })
            };
            let ev = match e {
                MjaiEvent::Tsumo { actor, pai } => {
                    let actor = seat(*actor)?;
                    Ev::Tsumo { actor, tile: parse_kind(pai)?, rinshan: rinshan_next(&evs, actor) }
                }
                MjaiEvent::Dahai { actor, pai, tsumogiri } => {
                    Ev::Dahai { actor: seat(*actor)?, tile: public(pai)?, tsumogiri: *tsumogiri }
                }
                MjaiEvent::Reach { actor } => Ev::Reach { actor: seat(*actor)? },
                MjaiEvent::ReachAccepted { .. } | MjaiEvent::StartGame { .. } => continue,
                MjaiEvent::Chi { actor, pai, consumed, .. } => call(ActionType::Chi, actor, pai, consumed)?,
                MjaiEvent::Pon { actor, pai, consumed, .. } => call(ActionType::Pon, actor, pai, consumed)?,
                MjaiEvent::Kan { actor, pai, consumed, .. } => call(ActionType::Daiminkan, actor, pai, consumed)?,
                MjaiEvent::Ankan { actor, consumed } => Ev::Ankan { actor: seat(*actor)?, consumed: publics(consumed)? },
                MjaiEvent::Kakan { actor, pai } => Ev::Kakan { actor: seat(*actor)?, tile: public(pai)? },
                MjaiEvent::Dora { dora_marker } => Ev::Dora { tile: public(dora_marker)? },
                MjaiEvent::Hora { .. } | MjaiEvent::Ryukyoku { .. } | MjaiEvent::EndKyoku => {
                    end = j;
                    break;
                }
                MjaiEvent::StartKyoku { .. } | MjaiEvent::EndGame => {
                    return Err("the events go past the kyoku's end".into());
                }
                MjaiEvent::Kita { .. } | MjaiEvent::Other => return Err(format!("events[{j}]: an unknown event type")),
            };
            evs.push(ev);
            src.push(j);
        }
        let last = events[end..].iter().position(|e| matches!(e, MjaiEvent::EndKyoku)).map_or(events.len(), |k| end + k);
        let tail = &events[end..last];
        let ura = tail.iter().find_map(|e| match e {
            MjaiEvent::Hora { uradora_markers: Some(u), .. } if !u.is_empty() => Some(u),
            _ => None,
        });
        Ok(Self {
            start,
            evs,
            src,
            cut: tail.is_empty(),
            winners: tail.iter().filter_map(|e| if let MjaiEvent::Hora { actor, .. } = e { Some(*actor) } else { None }).collect(),
            tsumo: matches!(tail.first(), Some(MjaiEvent::Hora { actor, target, .. }) if actor == target),
            ura: ura.map(|u| publics(u)).transpose()?,
        })
    }

    /// Its wall and the kyoku dealt on it (`log`: with mjai lines).
    fn dealt(&self, log: bool) -> Result<(Layout, GameSlot), String> {
        let lay = lay_out_logged(&self.start, &self.evs, self.ura.clone())?;
        let (slot, _) = deal(&self.start, &self.evs, &lay, false, log)?;
        Ok((lay, slot))
    }
}

/// The reaction bits of the seat's legal actions now.
fn reaction_bits(st: &GameState, seat: u8) -> u8 {
    st._get_legal_actions_internal(seat).iter().fold(0, |b, a| {
        b | match a.action_type {
            ActionType::Ron => RON,
            ActionType::Pon => PON,
            ActionType::Daiminkan => DAIMINKAN,
            ActionType::Chi => CHI,
            _ => 0,
        }
    })
}

/// Per discard and kakan of a logged kyoku (and an ankan a seat may rob), what each seat could do in response:
/// `RON | PON | DAIMINKAN | CHI` bits of its legal actions there (the seats `replay_kyoku` asks, with the same legal
/// actions), 0 for a seat not asked. In event order, each with its index in the events given. No observation or mjai
/// line is made (the engine runs without its log).
pub fn reaction_masks(k: &Logged) -> Result<Vec<(usize, [u8; 4])>, String> {
    let (lay, mut slot) = k.dealt(false)?;
    let mut m: Vec<Option<[u8; 4]>> =
        k.evs.iter().map(|e| matches!(e, Ev::Dahai { .. } | Ev::Kakan { .. }).then_some([0; 4])).collect();
    let window = |st: &GameState, j: usize, m: &mut [Option<[u8; 4]>]| {
        let x = m[j].get_or_insert([0; 4]);
        for &p in &st.active_players {
            x[usize::from(p)] |= reaction_bits(st, p);
        }
    };
    replay(&mut slot, &k.evs, &k.src, &lay.draws, &lay.shuffled, &mut |slot, point, _| {
        if let Point::React(i) = point {
            window(&slot.state, responded(&k.evs, i).ok_or("a response to nothing")?, &mut m);
        }
        Ok(())
    })?;
    // The kyoku's end: the responses to the last discard or kan, checked against the logged wins as
    // `replay_kyoku` checks them.
    let st = &slot.state;
    let at = k.src.last().map_or(0, |j| j + 1);
    if k.cut {
        if waiting(&slot) {
            window(st, responded(&k.evs, k.evs.len()).ok_or("a response to nothing")?, &mut m);
        }
    } else if k.tsumo {
        let won = st._get_legal_actions_internal(st.current_player).iter().any(|a| a.action_type == ActionType::Tsumo);
        if st.phase != Phase::WaitAct || usize::from(st.current_player) != k.winners[0] || !won {
            return Err(format!("events[{at}]: seat {}'s tsumo is not legal", k.winners[0]));
        }
    } else if waiting(&slot) {
        let j = responded(&k.evs, k.evs.len()).ok_or("a response to nothing")?;
        window(st, j, &mut m);
        if let Some(w) = k.winners.iter().find(|&&w| m[j].unwrap()[w] & RON == 0) {
            return Err(format!("events[{at}]: seat {w}'s ron is not legal"));
        }
    } else if !k.winners.is_empty() {
        return Err(format!("events[{at}]: a ron no seat was asked about"));
    }
    Ok(m.into_iter().enumerate().filter_map(|(i, x)| x.map(|v| (k.src[i], v))).collect())
}

/// The seat's view right before the draw it just made (the state just after it): its kyoku observation with the
/// draw taken back (the drawn tile out of the hand, the `tsumo` out of the events, no legal actions, the live wall
/// one more, the waits of the 13 tiles).
fn predraw_observation(st: &mut GameState, seat: u8) -> Result<Observation, String> {
    let o = kyoku_observation(st, seat);
    let s = usize::from(seat);
    let t = o.drawn_tile.ok_or("no drawn tile")?;
    let mut events = o.new_events();
    let last: Value = serde_json::from_str(events.last().ok_or("no events")?).map_err(|e| format!("bad mjai line: {e}"))?;
    if last["type"] != "tsumo" || last["actor"] != json!(seat) {
        return Err(format!("seat {seat}'s view does not end with its draw"));
    }
    events.pop();
    let mut hand: Vec<u8> = o.hands[s].iter().map(|&x| x as u8).collect();
    hand.remove(hand.iter().position(|&x| x == t).ok_or("the drawn tile is not in the hand")?);
    let waits = HandEvaluator::new(hand.clone(), o.melds[s].clone()).get_waits_u8();
    let to_u8 = |v: &[u32]| v.iter().map(|&x| x as u8).collect::<Vec<u8>>();
    let mut hands: [Vec<u8>; 4] = Default::default();
    hands[s] = hand;
    let tenpai = !waits.is_empty();
    let mut p = Observation::new(
        seat, hands, o.melds.clone(), std::array::from_fn(|i| to_u8(&o.discards[i])), to_u8(&o.dora_indicators),
        o.scores, o.riichi_declared, Vec::new(), events, o.honba, o.riichi_sticks, o.round_wind, o.oya, o.kyoku_index,
        waits, tenpai, o.riichi_sutehais, o.last_tedashis, o.last_discard, None,
    );
    p.tsumogiri_flags = o.tsumogiri_flags.clone();
    p.last_discarder = o.last_discarder;
    p.drawable_count = o.drawable_count + 1;
    Ok(p)
}

/// One draw of a logged kyoku seen from before it (`replay_predraw`).
#[derive(Clone, Debug)]
pub struct PreDraw {
    pub seat: u8,
    /// The index of its `tsumo` in the events given.
    pub event: usize,
    /// The engine steps of the kyoku before the seat's decision after the draw (that decision's `step`).
    pub step: usize,
    /// The live wall before the draw (a rinshan draw takes one too).
    pub live_before: u32,
    pub rinshan: bool,
    /// The tile drawn (mjai).
    pub pai: String,
    /// The seat's observation before the draw: its 13 tiles, its view of the kyoku up to the draw (reach_accepted
    /// and dora lines before it included), no legal actions.
    pub obs: Observation,
}

/// Every draw of a logged kyoku, as its seat saw the kyoku right before it (`PreDraw`).
pub fn replay_predraw(k: &Logged) -> Result<Vec<PreDraw>, String> {
    let (lay, mut slot) = k.dealt(true)?;
    let mut out = Vec::new();
    replay(&mut slot, &k.evs, &k.src, &lay.draws, &lay.shuffled, &mut |slot, point, step| {
        if let Point::Drawn(i) = point {
            let Ev::Tsumo { actor, rinshan, .. } = k.evs[i] else { return Err("a draw that is not a tsumo".into()) };
            let obs = predraw_observation(&mut slot.state, actor as u8)?;
            out.push(PreDraw {
                seat: actor as u8,
                event: k.src[i],
                step,
                live_before: u32::from(obs.drawable_count),
                rinshan,
                pai: kind_name(lay.draws[&i]),
                obs,
            });
        }
        Ok(())
    })?;
    Ok(out)
}

/// A tsumo win as the engine scores it, without ura dora (`observations_after_draw`).
#[derive(Clone, Debug, PartialEq)]
pub struct TsumoWin {
    pub han: u32,
    pub fu: u32,
    /// The yaku ids (riichienv's, ascending; dora and red fives included, ura dora never).
    pub yaku: Vec<u32>,
    pub yakuman: bool,
    /// The score changes by seat (honba and the riichi sticks on the table included).
    pub deltas: [i32; 4],
    /// The ura indicators the win turns over (one per dora indicator) when the seat is in riichi, else 0.
    pub ura_indicators: usize,
}

/// Make the seat's draw now `w`: its drawn tile trades places with a copy of `w` the seat cannot see (in the wall,
/// the dead wall's hidden tiles included, else in another seat's hand), and the seat's `tsumo` line names it.
fn redraw(st: &mut GameState, seat: u8, w: Kind) -> Result<u8, String> {
    let s = usize::from(seat);
    let t = st.drawn_tile.ok_or("no drawn tile")?;
    if kind_of_tid(t) == w {
        return Ok(t);
    }
    let shown = st.wall.dora_indicators.clone();
    let u = if let Some(p) = st.wall.tiles.iter().position(|&u| kind_of_tid(u) == w && !shown.contains(&u)) {
        std::mem::replace(&mut st.wall.tiles[p], t)
    } else {
        let (o, p) = (0..4)
            .filter(|&o| o != s)
            .find_map(|o| st.players[o].hand.iter().position(|&u| kind_of_tid(u) == w).map(|p| (o, p)))
            .ok_or_else(|| format!("seat {seat} sees every {}", kind_name(w)))?;
        std::mem::replace(&mut st.players[o].hand[p], t)
    };
    let h = st.players[s].hand.iter().position(|&x| x == t).ok_or("the drawn tile is not in the hand")?;
    st.players[s].hand[h] = u;
    st.drawn_tile = Some(u);
    for line in [st.mjai_log_per_player[s].last_mut(), st.mjai_log.last_mut()].into_iter().flatten() {
        let mut e: Value = serde_json::from_str(line).map_err(|e| format!("bad mjai line: {e}"))?;
        if e["type"] != "tsumo" || e["actor"] != json!(seat) {
            return Err(format!("seat {seat}'s draw is not the last mjai line"));
        }
        e["pai"] = json!(kind_name(w));
        *line = e.to_string();
    }
    Ok(u)
}

/// The tile type whose next (as a dora indicator) is `k`.
fn indicator_of(k: u8) -> u8 {
    match k {
        0 | 9 | 18 => k + 8,
        27 => 30,
        31 => 33,
        _ => k - 1,
    }
}

/// The seat's tsumo now, scored by the engine on a copy without ura dora (its ura indicators replaced by a type
/// whose dora the seat does not hold).
fn tsumo_win(st: &GameState, seat: u8) -> Result<Option<TsumoWin>, String> {
    let s = usize::from(seat);
    let Some(a) = st._get_legal_actions_internal(seat).into_iter().find(|a| a.action_type == ActionType::Tsumo) else {
        return Ok(None);
    };
    let mut c = st.clone();
    let ura_indicators = if c.players[s].riichi_declared { c.wall.dora_indicators.len() } else { 0 };
    if ura_indicators > 0 {
        let mut held = [false; 34];
        for &t in c.players[s].hand.iter().chain(c.players[s].melds.iter().flat_map(|m| m.tiles.iter())) {
            held[usize::from(t / 4)] = true;
        }
        let dora = (0..34u8).find(|&k| !held[usize::from(k)]).ok_or("a hand of every tile type")?;
        let ind = indicator_of(dora) * 4 + 1;
        for i in 0..c.wall.dora_indicators.len() {
            // As `GameState::_get_ura_indicators` reads them.
            let idx = (5 + 2 * i).saturating_sub(usize::from(c.wall.rinshan_draw_count));
            if idx < c.wall.tiles.len() {
                c.wall.tiles[idx] = ind;
            }
        }
    }
    c.step(&HashMap::from([(seat, a)]));
    if let Some(e) = &c.last_error {
        return Err(format!("riichienv-core rejected the tsumo: {e}"));
    }
    // What the `hora` line would carry (`insert_win`: the win's han, fu, yakuman and sorted yaku; its deltas the
    // scores' change), read off the state, so the engine may run without its log.
    let w = c.win_results.get(&seat).ok_or("the tsumo made no win")?;
    let mut yaku = w.yaku.clone();
    yaku.sort_unstable();
    Ok(Some(TsumoWin {
        han: w.han,
        fu: w.fu,
        yaku,
        yakuman: w.yakuman,
        deltas: std::array::from_fn(|i| c.players[i].score - st.players[i].score),
        ura_indicators,
    }))
}

/// The seat's view right after the draw at `events[event]` (a `tsumo`) of a logged kyoku had it drawn each of
/// `tiles` (mjai kinds, a red five as `"5mr"`) instead: per tile its observation and, when a tsumo is legal, the win
/// (`TsumoWin`). The kyoku is replayed once, to that draw; a tile the wall does not hold is taken from another seat's
/// hand (the seat's legal actions and its win do not depend on the other hands).
pub fn observations_after_draw(k: &Logged, event: usize, tiles: &[&str])
        -> Result<Vec<(Observation, Option<TsumoWin>)>, String> {
    each_draw(k, event, tiles, true, |st, seat| Ok((kyoku_observation(st, seat), tsumo_win(st, seat)?)))
}

/// `observations_after_draw` without the observation: per tile the seat's legal moves (`observation_entries`'s, from
/// the engine's state) and its tsumo win. The engine runs without its mjai log.
pub fn moves_after_draw(k: &Logged, event: usize, tiles: &[&str])
        -> Result<Vec<(Vec<(Value, Action, bool)>, Option<TsumoWin>)>, String> {
    each_draw(k, event, tiles, false, |st, seat| Ok((state_entries(st, seat), tsumo_win(st, seat)?)))
}

/// The draw at `events[event]` of a logged kyoku redone with each of `tiles` (`redraw`): the kyoku replayed once to
/// it (`log`: with mjai lines), then `f` on a copy of the state per tile.
fn each_draw<T>(k: &Logged, event: usize, tiles: &[&str], log: bool,
                f: impl Fn(&mut GameState, u8) -> Result<T, String>) -> Result<Vec<T>, String> {
    let i = k.src.iter().position(|&j| j == event).filter(|&i| matches!(k.evs[i], Ev::Tsumo { .. }))
        .ok_or_else(|| format!("events[{event}] is not a tsumo of the kyoku"))?;
    let ws: Vec<Kind> = tiles
        .iter()
        .map(|t| parse_kind(t)?.ok_or_else(|| format!("{t:?} is not a tile")))
        .collect::<Result<_, _>>()?;
    let evs = &k.evs[..=i];
    let lay = lay_out_logged(&k.start, evs, None)?;
    let (mut slot, _) = deal(&k.start, evs, &lay, false, log)?;
    replay(&mut slot, evs, &k.src, &lay.draws, &lay.shuffled, &mut |_, _, _| Ok(()))?;
    let seat = slot.state.current_player;
    ws.iter()
        .map(|&w| {
            let mut st = slot.state.clone();
            redraw(&mut st, seat, w)?;
            f(&mut st, seat)
        })
        .collect()
}
