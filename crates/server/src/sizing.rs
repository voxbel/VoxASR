//! How many streams a server takes: the build bound, each group's step curve
//! timed at start, and the tick rule's count.

use std::time::Duration;

use voxasr_engine::admission::{Admission, Budget, Curve};
use voxasr_engine::backend::BackendSpec;

/// The host's fixed part of a tick.
pub const A: Duration = Duration::from_micros(320);

/// The host's part for each open stream, on one core, in ns.
const B_NS: u64 = 18_300;

/// The host's part for each row a tick steps, on one core, in ns.
const C_NS: u64 = 222_000;

/// What set a server's streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The tick rule admits no more in the cheapest group alone.
    Tick,
    /// The most streams the groups' tops let a tick step.
    Tops,
    /// The card's free memory less the reserve, or the fake's fit.
    Memory,
    /// `--max-streams`.
    MaxStreams,
}

impl Bound {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tick => "the tick",
            Self::Tops => "the groups' tops",
            Self::Memory => "the memory fit",
            Self::MaxStreams => "--max-streams",
        }
    }
}

/// The tick rule's constants and each group's curve.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    pub a: Duration,
    pub b: Duration,
    pub c: Duration,
    /// The cores the process may use, which b and c divide by.
    pub cores: usize,
    /// Each group's lookahead and curve, in the engine's group order.
    pub curves: Vec<(u32, Curve)>,
    /// The isolator's time a tick against its open streams; None without one.
    pub isolator: Option<Curve>,
}

impl Rule {
    /// a, and b and c over `cores`, with `curves`.
    pub fn new(cores: usize, curves: Vec<(u32, Curve)>) -> Self {
        let n = cores.max(1) as u64;
        Self {
            a: A,
            b: Duration::from_nanos(B_NS / n),
            c: Duration::from_nanos(C_NS / n),
            cores,
            curves,
            isolator: None,
        }
    }

    pub fn budget(&self, tick: Duration) -> Budget {
        Budget {
            tick,
            a: self.a,
            b: self.b,
            c: self.c,
            curves: self.curves.iter().map(|(_, c)| c.clone()).collect(),
            isolator: self.isolator.clone(),
        }
    }
}

/// The streams a server started with and how it came to them.
#[derive(Debug, Clone, PartialEq)]
pub struct Sizing {
    pub streams: usize,
    pub bound: Bound,
    pub tick: Duration,
    /// None with `--no-tick-rule`.
    pub rule: Option<Rule>,
}

impl std::fmt::Display for Sizing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} streams, set by {}, at a tick of {} ms",
            self.streams,
            self.bound.name(),
            ms(self.tick)
        )?;
        let Some(r) = &self.rule else {
            return f.write_str("; the tick rule is off");
        };
        write!(
            f,
            "; a {} ms, b {} ns and c {} ns on {} cores",
            ms(r.a),
            r.b.as_nanos(),
            r.c.as_nanos(),
            r.cores
        )?;
        for (lookahead, curve) in &r.curves {
            write!(f, "; {lookahead} ms:")?;
            for (rows, t) in &curve.points {
                write!(f, " {rows}:{}", ms(*t))?;
            }
        }
        if let Some(curve) = &r.isolator {
            f.write_str("; isolator:")?;
            for (streams, t) in &curve.points {
                write!(f, " {streams}:{}", ms(*t))?;
            }
        }
        Ok(())
    }
}

/// `d` in ms, to the ns: a harness recomputes the rule's count from the
/// start line.
fn ms(d: Duration) -> f64 {
    d.as_nanos() as f64 / 1e6
}

/// The rows a group's curve is timed at: one, every 64 below its top, and
/// its top. Most of a small step's time is fixed, so the line from zero
/// must end at one row.
pub fn curve_rows(top: usize) -> Vec<usize> {
    let mut rows = vec![1];
    rows.extend((64..top).step_by(64));
    if top > 1 {
        rows.push(top);
    }
    rows
}

/// The isolated counts the isolator's curve is timed at: one, each doubling
/// from 8 below `n`, and `n`.
pub fn isolator_counts(n: usize) -> Vec<usize> {
    let mut counts = vec![1];
    counts.extend(std::iter::successors(Some(8usize), |c| c.checked_mul(2)).take_while(|&c| c < n));
    if n > 1 {
        counts.push(n);
    }
    counts
}

/// The most isolated streams, counting up from one, whose isolator time with
/// `a` fits `tick`, up to the curve's top.
pub fn isolator_most(curve: &Curve, a: Duration, tick: Duration) -> usize {
    (1..=curve.top)
        .take_while(|&n| a + curve.time(n) <= tick)
        .last()
        .unwrap_or(0)
}

/// The most rows one step of each group runs, as the engine caps it.
pub fn tops(spec: &BackendSpec, max_step_rows: usize) -> Vec<usize> {
    let cap = if spec.by_index {
        max_step_rows.min(spec.max_span)
    } else {
        max_step_rows
    };
    spec.groups
        .iter()
        .map(|g| g.max_step_rows.map_or(cap, |c| c.min(cap)))
        .collect()
}

/// The slots under `budget`: the most streams the rule admits in the
/// cheapest group alone at a scale of 1, or `built` where fewer.
pub fn slots(
    built: (usize, Bound),
    budget: &Budget,
    spec: &BackendSpec,
    hop: usize,
) -> (usize, Bound) {
    let groups: Vec<(u32, usize, usize, Duration)> = spec
        .groups
        .iter()
        .map(|g| {
            let window = voxasr_engine::engine::window(&g.framing, hop);
            (g.lookahead_ms, built.0, 1, window)
        })
        .collect();
    let admission = Admission::new(built.0, &groups, Some(budget.clone()));
    let most = (0..groups.len())
        .filter_map(|g| admission.admits(g))
        .max()
        .unwrap_or(0);
    if most < built.0 {
        (most, Bound::Tick)
    } else {
        built
    }
}

#[cfg(test)]
mod tests;
