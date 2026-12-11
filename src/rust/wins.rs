//! A seat's own hand from what it sees (`external::score_wins`, `external::hand_waits`): its wins scored as the
//! engine scores them, and its waits. Only the seat's observation and its view of the kyoku's events are read (no
//! other hand, no wall), so an agent can use them in a game.
//!
//! The engine keeps the situational flags of a win (double riichi, ippatsu, rinshan, chankan, the first turn) in its
//! state; an observation does not carry them, so they are read off the events by the engine's own rules: the first
//! turn lasts while no call or kan has been made and fewer than four tiles have been discarded; a riichi declared then
//! is a double riichi; ippatsu holds from the declaration discard until the seat discards again or anyone calls or
//! kans (the kakan a ron robs is not made yet); a draw right after the seat's kan is rinshan; a ron on a kakan (or an
//! ankan) is chankan. Haitei and houtei are the draw and discard with no live tile left (`drawable_count` 0).

use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::observation::Observation;
use riichienv_core::rule::GameRule;
use riichienv_core::score::calculate_score;
use riichienv_core::types::{Conditions, Wind};
use serde_json::Value;

use crate::playout::{kind_name, kind_of_tid, parse_kind, tids_of};

/// A win of the seat's own hand as the engine scores it, without ura dora (`score_wins`).
#[derive(Clone, Debug, PartialEq)]
pub struct WinScore {
    pub han: u32,
    pub fu: u32,
    /// The yaku ids (riichienv's, ascending; dora and red fives included, ura dora never).
    pub yaku: Vec<u32>,
    pub yakuman: bool,
    /// A ron's payment by the discarder, honba included (0 for a tsumo).
    pub ron: u32,
    /// A tsumo's payments, honba included: by the dealer (0 when the seat deals) and by each other seat (0 for a
    /// ron). The riichi sticks on the table go to the winner on top of these.
    pub tsumo_oya: u32,
    pub tsumo_ko: u32,
    /// The ura indicators the win turns over (one per dora indicator) when the seat is in riichi, else 0.
    pub ura_indicators: usize,
}

/// What a win depends on beyond the hand, read off the seat's view of the kyoku (the module's rules).
#[derive(Debug, Default, PartialEq)]
struct Situation {
    double_riichi: bool,
    ippatsu: bool,
    /// The seat's last draw followed its own kan.
    rinshan: bool,
    /// The last move is another seat's kakan or ankan (a ron on it robs it).
    chankan: bool,
    first_turn: bool,
}

fn situation(seat: usize, events: &[Value]) -> Situation {
    let ty = |e: &Value| e.get("type").and_then(Value::as_str).unwrap_or_default().to_string();
    let by = |e: &Value, s: usize| e.get("actor").and_then(Value::as_u64) == Some(s as u64);
    let evs = &events[events.iter().rposition(|e| ty(e) == "start_kyoku").map_or(0, |i| i + 1)..];
    let last = evs.iter().rposition(|e| ty(e) != "dora");
    let chankan = last.is_some_and(|i| matches!(ty(&evs[i]).as_str(), "kakan" | "ankan") && !by(&evs[i], seat));
    // A call or kan that took effect (not the kan a ron robs).
    let called = |i: usize| matches!(ty(&evs[i]).as_str(), "chi" | "pon" | "daiminkan" | "ankan" | "kakan")
        && !(chankan && Some(i) == last);
    let first_turn_at = |end: usize| {
        !(0..end).any(called) && evs[..end].iter().filter(|e| ty(e) == "dahai").count() < 4
    };
    let declared = evs
        .iter()
        .rposition(|e| ty(e) == "reach" && by(e, seat))
        .and_then(|r| (r + 1..evs.len()).find(|&i| ty(&evs[i]) == "dahai" && by(&evs[i], seat)));
    let tsumo = evs.iter().rposition(|e| ty(e) == "tsumo" && by(e, seat));
    Situation {
        double_riichi: declared.is_some_and(first_turn_at),
        ippatsu: declared
            .is_some_and(|d| !(d + 1..evs.len()).any(|i| called(i) || (ty(&evs[i]) == "dahai" && by(&evs[i], seat)))),
        rinshan: tsumo.is_some_and(|t| {
            evs[..t].iter().rev().find(|e| ty(e) != "dora")
                .is_some_and(|e| matches!(ty(e).as_str(), "ankan" | "kakan" | "daiminkan") && by(e, seat))
        }),
        chankan,
        first_turn: first_turn_at(evs.len()),
    }
}

/// The seat's wins: with `tsumo`, a tsumo on its drawn tile (`tiles` naming it); else a ron on each of `tiles` (mjai
/// kinds). `None` for a tile that does not complete the hand with a yaku. As the engine scores them (Tenhou's rule,
/// its caps on double yakuman), without ura dora; the honba go to the seat (as to the first of several ron winners),
/// furiten is not checked, pao is not applied.
pub fn score_wins(obs: &Observation, kyoku_events: &[Value], tiles: &[&str], tsumo: bool)
        -> Result<Vec<Option<WinScore>>, String> {
    let seat = obs.player_id;
    let s = usize::from(seat);
    let hand: Vec<u8> = obs.hands[s].iter().map(|&t| t as u8).collect();
    let melds = obs.melds[s].clone();
    let n = hand.len() + 3 * melds.len();
    if n != if tsumo { 14 } else { 13 } {
        return Err(format!("seat {seat} holds {n} tiles, not the {} of a {}", if tsumo { 14 } else { 13 },
                           if tsumo { "tsumo" } else { "ron" }));
    }
    let sit = situation(s, kyoku_events);
    let riichi = obs.riichi_declared[s];
    let cond = Conditions {
        tsumo,
        riichi,
        double_riichi: riichi && sit.double_riichi,
        ippatsu: riichi && sit.ippatsu,
        haitei: tsumo && obs.drawable_count == 0 && !sit.rinshan,
        houtei: !tsumo && obs.drawable_count == 0 && !sit.chankan,
        rinshan: tsumo && sit.rinshan,
        chankan: !tsumo && sit.chankan,
        tsumo_first_turn: tsumo && sit.first_turn,
        player_wind: Wind::from((seat + 4 - obs.oya) % 4),
        round_wind: Wind::from(obs.round_wind),
        riichi_sticks: obs.riichi_sticks,
        honba: u32::from(obs.honba),
        ..Default::default()
    };
    let dora: Vec<u8> = obs.dora_indicators.iter().map(|&t| t as u8).collect();
    let calc = HandEvaluator::new(hand, melds);
    let rule = GameRule::default_tenhou();
    let oya = seat == obs.oya;
    tiles
        .iter()
        .map(|t| {
            let k = parse_kind(t)?.ok_or_else(|| format!("{t:?} is not a tile"))?;
            let win_tile = if tsumo {
                obs.drawn_tile.filter(|&d| kind_of_tid(d) == k).ok_or_else(|| {
                    format!("a tsumo wins on the drawn tile ({}), not {t}", obs.drawn_tile.map_or("none".into(), |d| kind_name(kind_of_tid(d))))
                })?
            } else {
                tids_of(k)[0]
            };
            let mut res = calc.calc(win_tile, dora.clone(), Vec::new(), Some(cond.clone()));
            if !(res.is_win && (res.yakuman || res.han >= 1)) {
                return Ok(None);
            }
            // The engine's cap on double yakuman the rule does not double (`GameState::step`).
            if res.yakuman && res.han > 13 {
                let cap: u32 = res
                    .yaku
                    .iter()
                    .map(|&y| match y {
                        47 if !rule.is_junsei_chuurenpoutou_double => 13,
                        48 if !rule.is_suuankou_tanki_double => 13,
                        49 if !rule.is_kokushi_musou_13machi_double => 13,
                        50 if !rule.is_daisuushii_double => 13,
                        _ => 0,
                    })
                    .sum();
                if cap > 0 {
                    res.han = res.han.saturating_sub(cap).max(13);
                    let sc = calculate_score(res.han as u8, 0, oya, tsumo, cond.honba, 4);
                    (res.ron_agari, res.tsumo_agari_oya, res.tsumo_agari_ko) = (sc.pay_ron, sc.pay_tsumo_oya, sc.pay_tsumo_ko);
                }
            }
            let mut yaku = res.yaku.clone();
            yaku.sort_unstable();
            Ok(Some(WinScore {
                han: res.han,
                fu: res.fu,
                yaku,
                yakuman: res.yakuman,
                ron: if tsumo { 0 } else { res.ron_agari },
                // `calculate_score` adds the honba to the dealer's share of a dealer's tsumo too, which nobody pays.
                tsumo_oya: if tsumo && !oya { res.tsumo_agari_oya } else { 0 },
                tsumo_ko: if tsumo { res.tsumo_agari_ko } else { 0 },
                ura_indicators: if riichi { obs.dora_indicators.len() } else { 0 },
            }))
        })
        .collect()
}

/// The tile types (0..34) the seat's 13 tiles wait on, as the engine counts them under a rule with this
/// `karaten_in_hand` (`HandEvaluator::get_waits_u8_with`, the waits of its riichi and exhaustive-draw tenpai): every
/// karaten is tenpai (a wait on tiles all visible, or on a type whose four copies the seat holds partly in its melds),
/// except, with `karaten_in_hand` off (the default rules), a wait on the fifth copy of a type held four times in the
/// hand.
pub fn hand_waits(obs: &Observation, karaten_in_hand: bool) -> Result<Vec<u8>, String> {
    let s = usize::from(obs.player_id);
    let hand: Vec<u8> = obs.hands[s].iter().map(|&t| t as u8).collect();
    let melds = &obs.melds[s];
    let n = hand.len() + 3 * melds.len();
    if n != 13 {
        return Err(format!("seat {} holds {n} tiles: waits are those of 13", obs.player_id));
    }
    Ok(HandEvaluator::new(hand, melds.clone()).get_waits_u8_with(karaten_in_hand))
}
