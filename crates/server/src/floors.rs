//! Per-lookahead endpointing settings: the least endpointing a client gets,
//! a smaller request raised to it, and the windows an endpoint's final waits
//! for the next token. One value for every lookahead, or one per lookahead.

use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Floors {
    Every(Duration),
    Each(BTreeMap<u32, Duration>),
}

/// The default floors, by lookahead, in ms.
const DEFAULTS: [(u32, u64); 4] = [(80, 480), (160, 320), (560, 400), (1120, 640)];

/// The floor at `lookahead_ms`: `given`'s, `None` where it sets none; else
/// the default floors', a lookahead they do not name taking the larger of
/// the two either side, or the nearest end's past the ends.
pub fn floor(given: Option<&Floors>, lookahead_ms: u32) -> Option<Duration> {
    if let Some(f) = given {
        return f.of(lookahead_ms);
    }
    let below = DEFAULTS.iter().rev().find(|&&(l, _)| l <= lookahead_ms);
    let above = DEFAULTS.iter().find(|&&(l, _)| l >= lookahead_ms);
    let ms = match (below, above) {
        (Some(&(_, b)), Some(&(_, a))) => b.max(a),
        (Some(&(_, b)), None) => b,
        (None, Some(&(_, a))) => a,
        (None, None) => unreachable!("the defaults are not empty"),
    };
    Some(Duration::from_millis(ms))
}

impl Floors {
    /// `DEFAULTS`, as `--min-endpointing-ms` writes them.
    pub const DEFAULT: &str = "80:480,160:320,560:400,1120:640";

    /// `<ms>` for every lookahead, or `<lookahead>:<ms>` pairs separated by
    /// commas.
    pub fn parse(spec: &str) -> Result<Self, String> {
        Ok(match per_lookahead(spec)? {
            PerLookahead::Every(ms) => Self::Every(Duration::from_millis(ms)),
            PerLookahead::Each(each) => Self::Each(
                each.into_iter()
                    .map(|(l, ms)| (l, Duration::from_millis(ms)))
                    .collect(),
            ),
        })
    }

    /// The floor at `lookahead_ms`; `None` when none is set for it.
    pub fn of(&self, lookahead_ms: u32) -> Option<Duration> {
        match self {
            Self::Every(floor) => Some(*floor),
            Self::Each(each) => each.get(&lookahead_ms).copied(),
        }
    }
}

/// The windows an endpoint's final waits for the next token, which
/// withdraws the end when it continues a word: one count for
/// every lookahead, or one per lookahead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Holds {
    Every(usize),
    Each(BTreeMap<u32, usize>),
}

impl Holds {
    /// None, until each lookahead's is measured and decided.
    pub const DEFAULT: &str = "0";

    /// `<windows>` for every lookahead, or `<lookahead>:<windows>` pairs
    /// separated by commas.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let windows = |n: u64| usize::try_from(n).map_err(|_| format!("{spec:?}: {n} windows"));
        Ok(match per_lookahead(spec)? {
            PerLookahead::Every(n) => Self::Every(windows(n)?),
            PerLookahead::Each(each) => Self::Each(
                each.into_iter()
                    .map(|(l, n)| Ok((l, windows(n)?)))
                    .collect::<Result<_, String>>()?,
            ),
        })
    }

    /// The hold at `lookahead_ms`; `None` when none is set for it.
    pub fn of(&self, lookahead_ms: u32) -> Option<usize> {
        match self {
            Self::Every(n) => Some(*n),
            Self::Each(each) => each.get(&lookahead_ms).copied(),
        }
    }
}

enum PerLookahead {
    Every(u64),
    Each(BTreeMap<u32, u64>),
}

/// `<n>` for every lookahead, or `<lookahead>:<n>` pairs separated by commas.
fn per_lookahead(spec: &str) -> Result<PerLookahead, String> {
    let bad = || format!("{spec:?}: not <n> or <lookahead>:<n>,...");
    let num = |s: &str| s.trim().parse::<u64>().map_err(|_| bad());
    if !spec.contains(':') {
        return Ok(PerLookahead::Every(num(spec)?));
    }
    let mut each = BTreeMap::new();
    for pair in spec.split(',') {
        let (lookahead, n) = pair.split_once(':').ok_or_else(bad)?;
        let lookahead = u32::try_from(num(lookahead)?).map_err(|_| bad())?;
        if each.insert(lookahead, num(n)?).is_some() {
            return Err(format!("{spec:?}: the {lookahead} ms lookahead twice"));
        }
    }
    Ok(PerLookahead::Each(each))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Option<Duration> {
        Some(Duration::from_millis(n))
    }

    #[test]
    fn one_number_is_every_lookaheads_floor() {
        let f = Floors::parse("240").unwrap();
        for lookahead in [80, 160, 560, 1120, 1234] {
            assert_eq!(f.of(lookahead), ms(240), "{lookahead} ms");
        }
        assert_eq!(Floors::parse("0").unwrap().of(160), ms(0));
    }

    #[test]
    fn pairs_give_each_lookahead_its_own_floor() {
        let f = Floors::parse("80:480, 160:320").unwrap();
        assert_eq!((f.of(80), f.of(160), f.of(560)), (ms(480), ms(320), None));
    }

    #[test]
    fn the_default_is_the_default_floors() {
        let f = Floors::parse(Floors::DEFAULT).unwrap();
        for (lookahead, want) in [(80, 480), (160, 320), (560, 400), (1120, 640)] {
            assert_eq!(f.of(lookahead), ms(want), "{lookahead} ms");
            assert_eq!(floor(None, lookahead), ms(want), "{lookahead} ms");
        }
    }

    /// A lookahead the default floors do not name takes the larger of the
    /// two either side, or the nearest end's past the ends; a
    /// spec that is given is taken as given.
    #[test]
    fn a_lookahead_between_the_defaults_takes_the_larger_floor_either_side() {
        for (lookahead, want) in [
            (80, 480),
            (160, 320),
            (240, 400),
            (320, 400),
            (560, 400),
            (800, 640),
            (1120, 640),
            (40, 480),
            (1600, 640),
        ] {
            assert_eq!(floor(None, lookahead), ms(want), "{lookahead} ms");
        }
        let given = Floors::parse("80:480,560:400").unwrap();
        assert_eq!(floor(Some(&given), 320), None);
        assert_eq!(floor(Some(&given), 560), ms(400));
    }

    #[test]
    fn malformed_floors_are_refused() {
        for bad in [
            "",
            " ",
            "80:",
            ":480",
            "80:480,80:320",
            "x",
            "80-480",
            "80:480,,160:320",
            "-5",
            "80:480,240",
            "80:480:1",
        ] {
            assert!(Floors::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn holds_read_as_floors_do_in_whole_windows() {
        let h = Holds::parse("2").unwrap();
        assert_eq!((h.of(80), h.of(1120)), (Some(2), Some(2)));
        let h = Holds::parse("80:3, 160:1").unwrap();
        assert_eq!((h.of(80), h.of(160), h.of(560)), (Some(3), Some(1), None));
        assert_eq!(Holds::parse(Holds::DEFAULT).unwrap().of(160), Some(0));
        for bad in ["", "1.5", "-1", "80:1,80:2", "80:", "x"] {
            assert!(Holds::parse(bad).is_err(), "{bad:?}");
        }
    }
}
