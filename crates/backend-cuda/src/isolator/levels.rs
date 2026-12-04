//! The isolator's capacity levels, measured as the server's capacity is (levels at rising stream counts, the
//! edge the highest count that holds) but on the isolator's ticks: a level steps its streams once a TICK_TIME,
//! each tick's audio due at its slot. A tick is behind by how far it ends past the next tick's slot. A level
//! holds when, after its warm-up, no tick is behind by more than one tick. A count's edge counts only where no
//! measured count below it fails.

use std::time::Duration;

/// A 20 ms tick: 320 samples at 16 kHz.
pub const TICK_TIME: Duration = Duration::from_millis(20);

/// Time for a level: now, and waiting for a moment (at once if it is past).
pub trait Clock {
    fn now(&self) -> Duration;
    fn wait_until(&mut self, at: Duration);
}

/// A tick as measured: its step's time and how far behind it ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tick {
    pub step: Duration,
    pub behind: Duration,
}

/// A level's ticks, the first `warmup` not counted.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub ticks: Vec<Tick>,
    pub warmup: usize,
}

/// `ticks` ticks of `step` (given the tick's number), each started at its slot or, if the last ran over, when it ends.
pub fn run<E>(
    clock: &mut dyn Clock,
    ticks: usize,
    warmup: usize,
    step: &mut dyn FnMut(usize) -> Result<(), E>,
) -> Result<Level, E> {
    let start = clock.now();
    let mut out = Vec::with_capacity(ticks);
    for t in 0..ticks {
        let slot = start + TICK_TIME * t as u32;
        clock.wait_until(slot);
        let begun = clock.now();
        step(t)?;
        let end = clock.now();
        out.push(Tick {
            step: end - begun,
            behind: end.saturating_sub(slot + TICK_TIME),
        });
    }
    Ok(Level { ticks: out, warmup })
}

impl Level {
    /// The counted ticks.
    pub fn counted(&self) -> &[Tick] {
        &self.ticks[self.warmup.min(self.ticks.len())..]
    }

    pub fn most_behind(&self) -> Duration {
        self.counted()
            .iter()
            .map(|t| t.behind)
            .max()
            .unwrap_or_default()
    }

    pub fn holds(&self) -> bool {
        !self.counted().is_empty() && self.most_behind() <= TICK_TIME
    }

    /// The counted steps' p-th percentile (0 to 100), by the nearest rank.
    pub fn step_percentile(&self, p: f64) -> Duration {
        self.step_percentile_where(p, |_| true)
    }

    /// The counted ticks whose number `keep` takes.
    pub fn counted_where(&self, keep: impl Fn(usize) -> bool) -> usize {
        (self.warmup..self.ticks.len()).filter(|&t| keep(t)).count()
    }

    /// The p-th percentile (0 to 100), by the nearest rank, of the counted steps whose tick number `keep` takes.
    pub fn step_percentile_where(&self, p: f64, keep: impl Fn(usize) -> bool) -> Duration {
        let mut v: Vec<Duration> = (self.warmup.min(self.ticks.len())..self.ticks.len())
            .filter(|&t| keep(t))
            .map(|t| self.ticks[t].step)
            .collect();
        if v.is_empty() {
            return Duration::ZERO;
        }
        v.sort_unstable();
        let rank = ((p / 100.0) * v.len() as f64).ceil() as usize;
        v[rank.clamp(1, v.len()) - 1]
    }
}

/// When a level's streams join: stream i of n at tick i x cycle / n; all at tick 0; or each at a tick drawn uniformly
/// over the cycle from the seed, afresh each level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Joins {
    Regular,
    Aligned,
    Random(u64),
}

impl Joins {
    pub fn name(self) -> &'static str {
        match self {
            Self::Regular => "regular",
            Self::Aligned => "aligned",
            Self::Random(_) => "random",
        }
    }
}

/// Each of `n` streams' join tick in `level`, within a cycle of `cycle` ticks.
pub fn join_ticks(joins: Joins, n: usize, cycle: usize, level: usize) -> Vec<usize> {
    match joins {
        Joins::Regular => (0..n).map(|i| i * cycle / n).collect(),
        Joins::Aligned => vec![0; n],
        Joins::Random(seed) => {
            // SplitMix64 from the seed and the level.
            let mut x = seed ^ (level as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            (0..n)
                .map(|_| {
                    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = x;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    ((z ^ (z >> 31)) % cycle as u64) as usize
                })
                .collect()
        }
    }
}

/// The edge over measured counts, each with whether it held: the highest holding count below the lowest failing
/// one, or the highest count if none fails; None when nothing below the lowest failure holds.
pub fn edge(counts: &[(usize, bool)]) -> Option<usize> {
    let lowest_fail = counts
        .iter()
        .filter(|c| !c.1)
        .map(|c| c.0)
        .min()
        .unwrap_or(usize::MAX);
    counts
        .iter()
        .filter(|c| c.1 && c.0 < lowest_fail)
        .map(|c| c.0)
        .max()
}

/// Released samples' delays, in 0.1 ms bins: from each sample's arrival in real time to the end of the tick that
/// released it. Tick t's push carries the samples that arrived over the TICK_TIME before its slot (t x TICK_TIME),
/// so sample s of a stream joined at tick j, `tick` samples a tick, arrives at (j + s / tick - 1) x TICK_TIME plus
/// (s % tick + 1) samples; output sample o carries input sample o - `delay` (the FIRs').
#[derive(Default)]
pub struct Delays {
    bins: Vec<u64>,
    count: u64,
    max: f64,
}

/// 16 kHz samples a millisecond.
const PER_MS: f64 = 16.0;

impl Delays {
    pub fn add(
        &mut self,
        join: usize,
        first: u64,
        count: usize,
        end_ms: f64,
        tick: usize,
        delay: u64,
    ) {
        let tick_ms = TICK_TIME.as_secs_f64() * 1e3;
        for o in first.max(delay)..first + count as u64 {
            let s = (o - delay) as usize;
            let arrival =
                (join + s / tick) as f64 * tick_ms - tick_ms + (s % tick + 1) as f64 / PER_MS;
            let d = (end_ms - arrival).max(0.0);
            let bin = (d * 10.0) as usize;
            if self.bins.len() <= bin {
                self.bins.resize(bin + 1, 0);
            }
            self.bins[bin] += 1;
            self.count += 1;
            self.max = self.max.max(d);
        }
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn max(&self) -> f64 {
        self.max
    }

    /// The p-th percentile (0 to 100), by the nearest rank, to a bin's 0.1 ms.
    pub fn percentile(&self, p: f64) -> f64 {
        let rank = ((p / 100.0) * self.count as f64).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (b, &n) in self.bins.iter().enumerate() {
            seen += n;
            if seen >= rank {
                return b as f64 / 10.0;
            }
        }
        self.max
    }
}

#[cfg(test)]
mod tests;
