//! Which connects get a stream: the server's slots, each
//! lookahead group's capacity, and draining. Sessions ask here before any
//! audio is accepted; the engine gives a stream's place back when it ends.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("the server is draining")]
    Draining,
    #[error("every stream slot is taken")]
    Full,
    #[error("the {lookahead_ms} ms group is at capacity")]
    GroupFull { lookahead_ms: u32 },
    #[error("no {lookahead_ms} ms lookahead is loaded")]
    NoLookahead { lookahead_ms: u32 },
    #[error("the engine has stopped")]
    Stopped,
    #[error("the tick has no room for another stream in the {lookahead_ms} ms group")]
    Tick { lookahead_ms: u32 },
    #[error("every isolated stream the isolator takes is open")]
    IsolatorFull,
}

/// What one tick may hold, the tick rule: a load is admitted while the
/// host's part, `a + s (b N + c R)` at scale `s` for `N` open streams and
/// `R` rows a tick, each group's step at its rows, and the isolator's time
/// at its open isolated streams fit in `tick`. A group's rows are its live
/// streams times tick over window plus its files, at most `admitted_rows`
/// of its top.
#[derive(Debug, Clone, PartialEq)]
pub struct Budget {
    pub tick: Duration,
    /// The host's fixed part.
    pub a: Duration,
    /// The host's part for each open stream.
    pub b: Duration,
    /// The host's part for each row a tick steps.
    pub c: Duration,
    /// One a group, in the engine's group order.
    pub curves: Vec<Curve>,
    /// The isolator's time a tick against its isolated streams, its top the
    /// most it takes; none without an isolator. It runs beside the steps, so
    /// adding it overstates a tick where they overlap.
    pub isolator: Option<Curve>,
}

/// A group's step time against its rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    /// The most rows one step runs.
    pub top: usize,
    /// Rows and the step's time at them, rows ascending.
    pub points: Vec<(usize, Duration)>,
}

impl Curve {
    /// The step's time at `rows`, in seconds: linear between points, from
    /// zero at zero below the first, and on the last two points' line past
    /// the last.
    pub(crate) fn at(&self, rows: f64) -> f64 {
        let mut below = (0.0, 0.0);
        let mut last = below;
        for &(r, t) in &self.points {
            let point = (r as f64, t.as_secs_f64());
            if rows <= point.0 {
                return line(below, point, rows);
            }
            (last, below) = (below, point);
        }
        line(last, below, rows)
    }

    /// The step's time at `rows`, as the tick rule reads it.
    pub fn time(&self, rows: usize) -> Duration {
        Duration::from_secs_f64(self.at(rows as f64).max(0.0))
    }
}

/// The line through `p` and `q` at `x`; `p`'s value where they share an x.
fn line(p: (f64, f64), q: (f64, f64), x: f64) -> f64 {
    if q.0 <= p.0 {
        return q.1;
    }
    p.1 + (q.1 - p.1) * (x - p.0) / (q.0 - p.0)
}

impl Budget {
    /// One tick's work, in seconds, with `open` streams, `rows` rows in each
    /// group and `isolated` isolated streams: the host's part at `scale`,
    /// each group's step and the isolator's time.
    fn work(
        &self,
        scale: f64,
        open: usize,
        rows: impl Iterator<Item = f64>,
        isolated: usize,
    ) -> f64 {
        let (mut total, mut steps) = (0.0, 0.0);
        for (curve, r) in self.curves.iter().zip(rows) {
            total += r;
            steps += curve.at(r);
        }
        self.a.as_secs_f64() + scale * self.x(open, total) + steps + self.isolating(isolated)
    }

    /// The isolator's time a tick at `isolated` streams, in seconds.
    fn isolating(&self, isolated: usize) -> f64 {
        match (&self.isolator, isolated) {
            (Some(c), n) if n > 0 => c.at(n as f64),
            _ => 0.0,
        }
    }

    /// b N + c R, in seconds.
    fn x(&self, open: usize, rows: f64) -> f64 {
        self.b.as_secs_f64() * open as f64 + self.c.as_secs_f64() * rows
    }
}

impl Group {
    /// The rows one tick steps for the group's open streams, `live` more
    /// live and `files` more files.
    fn rows(&self, tick: Duration, live: usize, files: usize) -> f64 {
        live_rows(self.open - self.files + live, tick, self.window) + (self.files + files) as f64
    }

    /// Whether the group's open streams, `live` more live and `files` more
    /// files, step at most `admitted_rows(top)` rows a tick: exact, so the
    /// stream that brings a group to that is admitted.
    fn within(&self, tick: Duration, top: usize, live: usize, files: usize) -> bool {
        let live = (self.open - self.files + live) as u128;
        let files = (self.files + files) as u128;
        let window = self.window.as_nanos();
        live * tick.as_nanos() + files * window <= admitted_rows(top) as u128 * window
    }
}

/// The most rows a tick may step in a group of `top`: the top less its
/// root, rounded up. The rows due in a tick vary about their mean by about
/// the root, and at the top a tick's excess waits for the next, so the
/// backlog grows.
fn admitted_rows(top: usize) -> usize {
    let root = top.isqrt();
    top - if root * root < top { root + 1 } else { root }
}

/// The rows `live` streams of `window` step a tick.
fn live_rows(live: usize, tick: Duration, window: Duration) -> f64 {
    live as f64 * tick.as_secs_f64() / window.as_secs_f64()
}

impl State {
    /// Whether the tick rule takes one more stream in `group`, isolated or
    /// not.
    fn fits(&self, budget: &Budget, group: usize, file: bool, isolate: bool) -> bool {
        let (live, files) = if file { (0, 1) } else { (1, 0) };
        let rows = |i: usize, g: &Group| {
            if i == group {
                g.rows(budget.tick, live, files)
            } else {
                g.rows(budget.tick, 0, 0)
            }
        };
        if !self.groups[group].within(budget.tick, budget.curves[group].top, live, files) {
            return false;
        }
        let work = budget.work(
            self.scale,
            self.open + 1,
            self.groups.iter().enumerate().map(|(i, g)| rows(i, g)),
            self.isolated + usize::from(isolate),
        );
        work <= budget.tick.as_secs_f64()
    }
}

/// A place granted: the stream's id, its group's index, and whether it is
/// counted among the isolated streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub id: u64,
    pub group: usize,
    pub isolated: bool,
}

pub struct Admission {
    state: Mutex<State>,
}

struct State {
    max: usize,
    open: usize,
    groups: Vec<Group>,
    draining: bool,
    next_id: u64,
    budget: Option<Budget>,
    scale: f64,
    /// The most isolated streams open at once; none sets no limit.
    isolator_streams: Option<usize>,
    /// Isolated streams open: admitted with isolation, and not yet ended or
    /// fallen back to the client's audio.
    isolated: usize,
}

struct Group {
    lookahead_ms: u32,
    /// In live streams.
    capacity: usize,
    /// What a file costs the group, in live streams.
    file: usize,
    /// The group's window period: a live stream steps tick / window rows a
    /// tick.
    window: Duration,
    used: usize,
    open: usize,
    files: usize,
}

impl Group {
    fn cost(&self, file: bool) -> usize {
        if file { self.file } else { 1 }
    }
}

impl Admission {
    /// `groups`: each loaded lookahead, its capacity in live streams, what
    /// a file costs it in live streams, and its window period. A file costs
    /// at most the whole capacity, so an idle group runs one file however
    /// small it is. `budget`'s curves are the groups', in their order.
    pub fn new(
        max: usize,
        groups: &[(u32, usize, usize, Duration)],
        budget: Option<Budget>,
    ) -> Self {
        Self {
            state: Mutex::new(State {
                max,
                open: 0,
                groups: groups
                    .iter()
                    .map(|&(lookahead_ms, capacity, file, window)| Group {
                        lookahead_ms,
                        capacity,
                        file: file.min(capacity).max(1),
                        window,
                        used: 0,
                        open: 0,
                        files: 0,
                    })
                    .collect(),
                draining: false,
                next_id: 1,
                budget,
                scale: 1.0,
                isolator_streams: None,
                isolated: 0,
            }),
        }
    }

    /// The most isolated streams open at once, from now.
    pub fn set_isolator_streams(&self, n: usize) {
        self.state().isolator_streams = Some(n);
    }

    /// Isolated streams open.
    pub fn isolated(&self) -> usize {
        self.state().isolated
    }

    /// An isolated stream fell back to the client's audio: it is no longer
    /// counted among the isolated, and its release is not isolated.
    pub fn unisolate(&self) {
        let mut s = self.state();
        assert!(s.isolated > 0, "a fall back with no isolated stream open");
        s.isolated -= 1;
    }

    /// The host's scale the tick rule (`Budget`) takes from now.
    pub fn set_scale(&self, scale: f64) {
        self.state().scale = scale;
    }

    pub fn scale(&self) -> f64 {
        self.state().scale
    }

    /// The most live streams of `group` alone the tick rule admits at the
    /// current scale, the slots not counted; none without a budget.
    pub fn admits(&self, group: usize) -> Option<usize> {
        let s = self.state();
        let budget = s.budget.as_ref()?;
        let g = &s.groups[group];
        let tick = budget.tick.as_secs_f64();
        let (tick_ns, window_ns) = (budget.tick.as_nanos(), g.window.as_nanos());
        let top = admitted_rows(budget.curves[group].top);
        let fits = |n: usize| {
            let rows = live_rows(n, budget.tick, g.window);
            n as u128 * tick_ns <= top as u128 * window_ns
                && budget.work(
                    s.scale,
                    n,
                    (0..s.groups.len()).map(|i| if i == group { rows } else { 0.0 }),
                    0,
                ) <= tick
        };
        // The most streams whose rows are at most `rows`.
        let streams =
            |rows: usize| usize::try_from(rows as u128 * window_ns / tick_ns).unwrap_or(usize::MAX);
        // A curve may fall between points, so the count is the first that
        // fails, as `admit` finds it. Between two points the work is linear
        // in the streams: where a piece's ends fit, all of it does.
        let curve = &budget.curves[group];
        let mut ends: Vec<usize> = curve
            .points
            .iter()
            .map(|&(rows, _)| streams(rows))
            .chain([streams(top).saturating_add(1)])
            .collect();
        ends.sort_unstable();
        let mut last = 0;
        for end in ends.into_iter().filter(|&end| end > 0) {
            if end <= last {
                continue;
            }
            if !fits(last + 1) {
                return Some(last);
            }
            if fits(end) {
                last = end;
                continue;
            }
            let mut fails = end;
            while fails - last > 1 {
                let mid = last + (fails - last) / 2;
                if fits(mid) {
                    last = mid;
                } else {
                    fails = mid;
                }
            }
            return Some(last);
        }
        Some(last)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A file holds one slot and as much of its group's
    /// capacity as it costs; an isolated stream one of the isolator's too.
    pub fn admit(&self, lookahead_ms: u32, file: bool, isolate: bool) -> Result<Place, Refusal> {
        let mut s = self.state();
        let group = s
            .groups
            .iter()
            .position(|g| g.lookahead_ms == lookahead_ms)
            .ok_or(Refusal::NoLookahead { lookahead_ms })?;
        if s.draining {
            return Err(Refusal::Draining);
        }
        if s.open >= s.max {
            return Err(match &s.budget {
                Some(budget) if !s.fits(budget, group, file, isolate) => {
                    Refusal::Tick { lookahead_ms }
                }
                _ => Refusal::Full,
            });
        }
        if isolate && s.isolator_streams.is_some_and(|n| s.isolated >= n) {
            return Err(Refusal::IsolatorFull);
        }
        let g = &s.groups[group];
        let cost = g.cost(file);
        if g.used + cost > g.capacity {
            return Err(Refusal::GroupFull { lookahead_ms });
        }
        let idle_file = file && s.open == 0;
        if let Some(budget) = &s.budget
            && !idle_file
            && !s.fits(budget, group, file, isolate)
        {
            return Err(Refusal::Tick { lookahead_ms });
        }
        let g = &mut s.groups[group];
        g.used += cost;
        g.open += 1;
        g.files += usize::from(file);
        s.open += 1;
        s.isolated += usize::from(isolate);
        let id = s.next_id;
        s.next_id += 1;
        Ok(Place {
            id,
            group,
            isolated: isolate,
        })
    }

    /// A stream admitted to `group`, a file or not, has ended, still counted
    /// among the isolated or not.
    pub fn release(&self, group: usize, file: bool, isolated: bool) {
        let mut s = self.state();
        let open = s.open;
        assert!(
            !isolated || s.isolated > 0,
            "an isolated release with no isolated stream open"
        );
        s.isolated -= usize::from(isolated);
        let g = &mut s.groups[group];
        let cost = g.cost(file);
        assert!(
            open > 0 && g.open > 0 && g.used >= cost && g.files >= usize::from(file),
            "a release with no such stream open in group {group}"
        );
        g.used -= cost;
        g.open -= 1;
        g.files -= usize::from(file);
        s.open -= 1;
    }

    /// Refuse every connect from now on; streams already open carry on.
    pub fn drain(&self) {
        self.state().draining = true;
    }

    pub fn draining(&self) -> bool {
        self.state().draining
    }

    /// Per group: its lookahead, its capacity and what a file costs it, in
    /// live streams.
    pub fn costs(&self) -> Vec<(u32, usize, usize)> {
        self.state()
            .groups
            .iter()
            .map(|g| (g.lookahead_ms, g.capacity, g.file))
            .collect()
    }

    /// Streams open, in all and per group.
    pub fn open(&self) -> (usize, Vec<usize>) {
        let s = self.state();
        (s.open, s.groups.iter().map(|g| g.open).collect())
    }
}

/// How long a tick's record counts toward the scale.
const FIT_SPAN: Duration = Duration::from_secs(60);

/// A scale under 1 fitted at one load carries to the next, past what the
/// constants admit.
const MIN_SCALE: f64 = 1.0;

/// The host's scale in `Budget`'s rule, fitted over the last minute's ticks.
pub(crate) struct Fit {
    budget: Budget,
    ticks: VecDeque<Ticked>,
}

struct Ticked {
    at: Instant,
    /// b N + c R, in seconds.
    x: f64,
    /// The unmodelled part less a, in seconds.
    u: f64,
    /// The curves at the rows stepped plus the host's part at a scale of 1.
    modelled: f64,
}

impl Fit {
    pub(crate) fn new(budget: Budget) -> Self {
        Self {
            budget,
            ticks: VecDeque::new(),
        }
    }

    /// A tick at `at` that took `took` with `open` streams open, `stepped`
    /// rows in each group and `isolated` streams in the isolator's job; the
    /// scale over the ticks kept. The isolator's time is modelled as the
    /// steps are, and the part left is the host's, floored at 0 on a tick
    /// with isolated streams.
    pub(crate) fn add(
        &mut self,
        at: Instant,
        open: usize,
        stepped: &[(usize, usize)],
        isolated: usize,
        took: Duration,
    ) -> f64 {
        let b = &self.budget;
        let mut steps = b.isolating(isolated);
        let mut rows = 0;
        for &(group, r) in stepped {
            steps += b.curves[group].at(r as f64);
            rows += r;
        }
        let x = b.x(open, rows as f64);
        let a = b.a.as_secs_f64();
        self.ticks.push_back(Ticked {
            at,
            x,
            u: match isolated {
                0 => took.as_secs_f64() - steps - a,
                // The isolator runs beside the steps, so a tick can take less than their sum.
                _ => (took.as_secs_f64() - steps - a).max(0.0),
            },
            modelled: steps + a + x,
        });
        while self
            .ticks
            .front()
            .is_some_and(|t| at.saturating_duration_since(t.at) > FIT_SPAN)
        {
            self.ticks.pop_front();
        }
        let n = self.ticks.len() as f64;
        let modelled = self.ticks.iter().map(|t| t.modelled).sum::<f64>() / n;
        let xx: f64 = self.ticks.iter().map(|t| t.x * t.x).sum();
        if modelled < b.tick.as_secs_f64() / 4.0 || xx == 0.0 {
            return 1.0;
        }
        let ux: f64 = self.ticks.iter().map(|t| t.u * t.x).sum();
        (ux / xx).max(MIN_SCALE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn us(n: u64) -> Duration {
        Duration::from_micros(n)
    }

    fn admission() -> Admission {
        Admission::new(3, &[(160, 2, 1, ms(160)), (560, 3, 1, ms(560))], None)
    }

    #[test]
    fn a_connect_past_the_slots_or_the_group_is_refused_and_counts_stay() {
        let a = admission();
        assert_eq!(a.admit(160, false, false).map(|p| p.group), Ok(0));
        assert_eq!(a.admit(160, false, false).map(|p| p.group), Ok(0));
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 })
        );
        assert_eq!(a.open(), (2, vec![2, 0]));
        assert_eq!(a.admit(560, false, false).map(|p| p.group), Ok(1));
        assert_eq!(a.admit(560, false, false), Err(Refusal::Full));
        assert_eq!(a.open(), (3, vec![2, 1]));
    }

    #[test]
    fn an_unloaded_lookahead_is_refused() {
        let a = admission();
        assert_eq!(
            a.admit(80, false, false),
            Err(Refusal::NoLookahead { lookahead_ms: 80 })
        );
        assert_eq!(a.open(), (0, vec![0, 0]));
    }

    #[test]
    fn draining_refuses_every_connect_and_leaves_open_streams() {
        let a = admission();
        a.admit(160, false, false).unwrap();
        a.drain();
        assert_eq!(a.admit(560, false, false), Err(Refusal::Draining));
        assert_eq!(a.open(), (1, vec![1, 0]));
        a.release(0, false, false);
        assert_eq!(a.admit(160, false, false), Err(Refusal::Draining));
    }

    #[test]
    fn a_file_takes_a_slot_and_its_speed_up_of_its_groups_capacity() {
        let a = Admission::new(20, &[(160, 10, 8, ms(160)), (1120, 60, 56, ms(1120))], None);
        for _ in 0..3 {
            a.admit(160, false, false).unwrap();
        }
        assert_eq!(
            a.admit(160, true, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 }),
            "7 of 10 left, and a file costs 8"
        );
        assert_eq!(
            a.admit(160, false, false).map(|p| p.group),
            Ok(0),
            "a live connect still fits"
        );
        a.release(0, false, false);
        a.release(0, false, false);
        assert_eq!(a.admit(160, true, false).map(|p| p.group), Ok(0), "8 left");
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 })
        );
        assert_eq!(a.open(), (3, vec![3, 0]), "streams, the file one of them");
        a.release(0, true, false);
        for _ in 0..8 {
            a.admit(160, false, false).unwrap();
        }
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 }),
            "the file gave back its 8 and no more"
        );
    }

    #[test]
    fn a_file_costs_no_more_than_its_groups_whole_capacity() {
        let a = Admission::new(8, &[(160, 4, 8, ms(160)), (560, 0, 28, ms(560))], None);
        assert_eq!(a.costs(), [(160, 4, 4), (560, 0, 1)]);
        assert_eq!(
            a.admit(160, true, false).map(|p| p.group),
            Ok(0),
            "an idle group of 4 runs one file"
        );
        assert_eq!(
            a.admit(160, true, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 })
        );
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 })
        );
        a.release(0, true, false);
        for _ in 0..4 {
            a.admit(160, false, false).unwrap();
        }
        assert_eq!(
            a.admit(560, true, false),
            Err(Refusal::GroupFull { lookahead_ms: 560 }),
            "a group with no capacity takes no file"
        );
    }

    #[test]
    fn a_file_holds_one_slot_and_is_refused_while_draining() {
        let a = Admission::new(2, &[(1120, 60, 56, ms(1120))], None);
        a.admit(1120, true, false).unwrap();
        a.admit(1120, false, false).unwrap();
        assert_eq!(a.admit(1120, false, false), Err(Refusal::Full));
        a.release(0, false, false);
        a.drain();
        assert_eq!(a.admit(1120, true, false), Err(Refusal::Draining));
    }

    #[test]
    fn a_place_comes_back_when_its_stream_ends() {
        let a = admission();
        let ids: Vec<u64> = (0..2)
            .map(|_| a.admit(160, false, false).unwrap().id)
            .collect();
        a.release(0, false, false);
        let again = a.admit(160, false, false).unwrap();
        assert!(!ids.contains(&again.id), "ids are not reused");
        assert_eq!(a.open(), (2, vec![2, 0]));
    }

    #[test]
    fn isolated_streams_are_admitted_up_to_the_isolators_streams() {
        let a = Admission::new(10, &[(160, 10, 1, ms(160))], None);
        a.set_isolator_streams(2);
        let p = a.admit(160, false, true).unwrap();
        assert!(p.isolated);
        a.admit(160, false, true).unwrap();
        assert_eq!(a.admit(160, false, true), Err(Refusal::IsolatorFull));
        assert!(
            !a.admit(160, false, false).unwrap().isolated,
            "a stream without isolation still fits"
        );
        assert_eq!((a.open().0, a.isolated()), (3, 2));
        a.release(0, false, true);
        assert_eq!(a.isolated(), 1);
        assert!(a.admit(160, false, true).is_ok());
    }

    #[test]
    fn with_no_isolator_streams_set_isolation_is_not_limited() {
        let a = Admission::new(3, &[(160, 3, 1, ms(160))], None);
        for _ in 0..3 {
            a.admit(160, false, true).unwrap();
        }
        assert_eq!(a.admit(160, false, true), Err(Refusal::Full));
        assert_eq!(a.isolated(), 3);
    }

    /// `budget()`'s 160 ms group alone with an isolator of 1 ms a stream: N
    /// streams step N/8 rows, and the tick holds 1.9 + 0.2875 N ms and the
    /// isolator's ms.
    fn isolating() -> Admission {
        let a = budgeted(
            10_000,
            Budget {
                isolator: Some(Curve {
                    top: 64,
                    points: vec![(10, ms(10))],
                }),
                ..budget()
            },
        );
        a.set_isolator_streams(64);
        a
    }

    #[test]
    fn an_isolated_stream_is_admitted_only_where_its_isolator_time_fits_too() {
        let a = isolating();
        // 1.9 + 1.2875 N <= 20: 14.
        assert_eq!(
            fill(&a, 160, false, true),
            (14, Refusal::Tick { lookahead_ms: 160 })
        );
        assert_eq!(a.isolated(), 14);
    }

    /// A stream asking for isolation counts its own isolator time: at 2 ms an
    /// isolated stream, after 7 an 8th isolated one is 1.9 + 0.2875 x 8 + 16
    /// = 20.2 ms and refused, where an 8th without isolation is 18.2 ms.
    #[test]
    fn a_stream_asking_for_isolation_counts_its_own_isolator_time() {
        let a = budgeted(
            10_000,
            Budget {
                isolator: Some(Curve {
                    top: 64,
                    points: vec![(10, ms(20))],
                }),
                ..budget()
            },
        );
        a.set_isolator_streams(64);
        assert_eq!(
            fill(&a, 160, false, true),
            (7, Refusal::Tick { lookahead_ms: 160 })
        );
        assert!(!a.admit(160, false, false).unwrap().isolated);
    }

    #[test]
    fn a_stream_without_isolation_is_refused_where_isolated_streams_fill_the_tick() {
        let a = isolating();
        for _ in 0..14 {
            a.admit(160, false, true).unwrap();
        }
        // 1.9 + 0.2875 x 15 + 14 = 20.2 ms.
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 })
        );
        a.release(0, false, true);
        // 1.9 + 0.2875 x 14 + 13 = 18.9 ms.
        assert!(!a.admit(160, false, false).unwrap().isolated);
        // Without the isolator's curve the same 14 streams leave room for 62.
        let plain = budgeted(10_000, budget());
        assert_eq!(
            fill(&plain, 160, false, false),
            (62, Refusal::Tick { lookahead_ms: 160 })
        );
    }

    #[test]
    fn the_isolated_count_falls_once_at_a_fall_back_and_once_at_an_end() {
        let a = Admission::new(10, &[(160, 10, 1, ms(160))], None);
        a.set_isolator_streams(4);
        let fell = a.admit(160, false, true).unwrap();
        let ends = a.admit(160, false, true).unwrap();
        assert_eq!(a.isolated(), 2);
        a.unisolate();
        assert_eq!(a.isolated(), 1, "the fall back");
        a.release(fell.group, false, false);
        assert_eq!(
            (a.open().0, a.isolated()),
            (1, 1),
            "its end counts it no more"
        );
        a.release(ends.group, false, ends.isolated);
        assert_eq!((a.open().0, a.isolated()), (0, 0));
    }

    /// A 160 ms group whose step costs 1 ms a row to 8 rows and 0.5 ms a
    /// row past them, and a 1120 ms group at 1 ms a row to its top of 4;
    /// the host's part 1.9 ms, 0.1 ms a stream and 0.5 ms a row.
    fn budget() -> Budget {
        Budget {
            tick: ms(20),
            a: us(1900),
            b: us(100),
            c: us(500),
            curves: vec![
                Curve {
                    top: 16,
                    points: vec![(8, ms(8)), (16, ms(12))],
                },
                Curve {
                    top: 4,
                    points: vec![(4, ms(4))],
                },
            ],
            isolator: None,
        }
    }

    fn budgeted(max: usize, budget: Budget) -> Admission {
        Admission::new(
            max,
            &[(160, 10_000, 1, ms(160)), (1120, 10_000, 1, ms(1120))],
            Some(budget),
        )
    }

    /// Admits `lookahead_ms` streams until a refusal; how many and the refusal.
    fn fill(a: &Admission, lookahead_ms: u32, file: bool, isolate: bool) -> (usize, Refusal) {
        let mut n = 0;
        loop {
            match a.admit(lookahead_ms, file, isolate) {
                Ok(_) => n += 1,
                Err(e) => return (n, e),
            }
        }
    }

    #[test]
    fn a_curve_is_linear_between_its_points_and_from_zero_below_them() {
        let c = &budget().curves[0];
        for (rows, want) in [
            (0.0, 0.0),
            (4.0, 4.0),
            (8.0, 8.0),
            (12.0, 10.0),
            (16.0, 12.0),
            (20.0, 14.0),
        ] {
            assert!(
                (c.at(rows) - want / 1e3).abs() < 1e-12,
                "{rows} rows: {} s, want {want} ms",
                c.at(rows)
            );
        }
        let one = &budget().curves[1];
        assert!(
            (one.at(2.0) - 0.002).abs() < 1e-12,
            "one point: a line from zero"
        );
    }

    /// `Curve`: most of a small step's time is fixed.
    fn fixed_cost() -> Curve {
        Curve {
            top: 64,
            points: vec![(1, ms(10)), (64, us(16_300))],
        }
    }

    #[test]
    fn a_one_row_point_is_charged_at_one_row_half_at_half_and_the_line_past_it() {
        let c = fixed_cost();
        for (rows, want) in [(0.5, 5.0), (1.0, 10.0), (32.0, 13.1), (64.0, 16.3)] {
            assert!(
                (c.at(rows) - want / 1e3).abs() < 1e-12,
                "{rows} rows: {} s, want {want} ms",
                c.at(rows)
            );
        }
    }

    #[test]
    fn a_group_at_a_few_rows_a_tick_is_charged_its_one_row_time() {
        // 112 streams of 1120 ms step 2 rows a 20 ms tick, 10.1 ms; a 160 ms
        // stream is an eighth of a row at 0.07 ms a row, so 9.9 ms holds
        // 1,131.4 of them; a line from zero at 64 rows would let in the
        // 160 ms group's top, 1,920.
        let budget = Budget {
            tick: ms(20),
            a: Duration::ZERO,
            b: Duration::ZERO,
            c: Duration::ZERO,
            curves: vec![
                Curve {
                    top: 256,
                    points: vec![(1, us(70)), (256, us(17_920))],
                },
                fixed_cost(),
            ],
            isolator: None,
        };
        let a = budgeted(100_000, budget);
        for _ in 0..112 {
            a.admit(1120, false, false).unwrap();
        }
        assert_eq!(
            fill(&a, 160, false, false),
            (1131, Refusal::Tick { lookahead_ms: 160 })
        );
    }

    #[test]
    fn one_group_is_admitted_up_to_the_tick_and_the_next_refused() {
        // 1.9 + 0.1 N + 0.5 N/8 + N/8 ms: 19.725 at 62 streams, 20.0125 at 63.
        let a = budgeted(10_000, budget());
        assert_eq!(
            fill(&a, 160, false, false),
            (62, Refusal::Tick { lookahead_ms: 160 })
        );
        assert_eq!(a.open(), (62, vec![62, 0]), "the refusal took nothing");
    }

    #[test]
    fn a_mix_counts_every_groups_steps_and_the_hosts_part() {
        // 32 streams at 160 ms are 4 rows; with M at 1120 ms the tick is
        // 11.1 + 0.12679 M ms: 19.975 at 70, 20.10 at 71.
        let a = budgeted(10_000, budget());
        for _ in 0..32 {
            a.admit(160, false, false).unwrap();
        }
        assert_eq!(
            fill(&a, 1120, false, false),
            (70, Refusal::Tick { lookahead_ms: 1120 })
        );
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 }),
            "20.26 ms with one more at 160 ms"
        );
        a.release(1, false, false);
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 }),
            "a 160 ms stream costs more than the 1120 ms one gone: 20.14 ms"
        );
        assert!(a.admit(1120, false, false).is_ok());
    }

    #[test]
    fn a_file_costs_one_row_a_tick() {
        // 8 live streams are 1 row; with F files the rows are 1 + F and the
        // tick 1.9 + 0.1 (8 + F) + 0.5 (1 + F) + step(1 + F) ms: 19.8 at 11
        // files, 20.9 at 12.
        let a = budgeted(10_000, budget());
        for _ in 0..8 {
            a.admit(160, false, false).unwrap();
        }
        assert_eq!(
            fill(&a, 160, true, false),
            (11, Refusal::Tick { lookahead_ms: 160 })
        );
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 }),
            "a live stream's eighth of a row: 20.025 ms"
        );
        a.release(0, true, false);
        assert!(a.admit(160, false, false).is_ok(), "a file's row back");
    }

    #[test]
    fn a_connect_past_its_groups_top_is_refused() {
        let budget = Budget {
            tick: ms(20),
            a: Duration::ZERO,
            b: Duration::ZERO,
            c: Duration::ZERO,
            curves: vec![Curve {
                top: 9,
                points: vec![(9, ms(1))],
            }],
            isolator: None,
        };
        let a = Admission::new(100, &[(160, 100, 1, ms(160))], Some(budget));
        assert_eq!(
            fill(&a, 160, true, false),
            (6, Refusal::Tick { lookahead_ms: 160 }),
            "a seventh file is past a top of 9 less its root, 6 rows, though the tick has room"
        );
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 }),
            "an eighth of a row past the top"
        );
    }

    #[test]
    fn an_idle_server_admits_one_file_whatever_its_cost() {
        let mut b = budget();
        b.a = ms(25);
        let a = budgeted(10_000, b);
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 }),
            "a live stream is held to the rule on an idle server"
        );
        assert!(
            a.admit(1120, true, false).is_ok(),
            "the tick's fixed part alone is 25 ms"
        );
        assert_eq!(
            a.admit(1120, true, false),
            Err(Refusal::Tick { lookahead_ms: 1120 })
        );
        a.release(1, true, false);
        assert!(a.admit(160, true, false).is_ok(), "idle again");
    }

    #[test]
    fn slots_draining_and_the_groups_capacity_come_before_the_tick() {
        let mut b = budget();
        b.a = ms(25);
        let a = Admission::new(
            2,
            &[(160, 1, 1, ms(160))],
            Some(Budget {
                curves: vec![b.curves[0].clone()],
                ..b
            }),
        );
        a.admit(160, true, false).unwrap();
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::GroupFull { lookahead_ms: 160 })
        );
        a.release(0, true, false);
        let a = Admission::new(
            1,
            &[(160, 4, 1, ms(160))],
            Some(Budget {
                curves: vec![budget().curves[0].clone()],
                a: ms(25),
                ..budget()
            }),
        );
        a.admit(160, true, false).unwrap();
        // At the slots with the rule failing too, the refusal is the rule's.
        assert_eq!(
            a.admit(160, false, false),
            Err(Refusal::Tick { lookahead_ms: 160 })
        );
        assert_eq!(
            a.admit(80, false, false),
            Err(Refusal::NoLookahead { lookahead_ms: 80 })
        );
        a.drain();
        assert_eq!(a.admit(160, false, false), Err(Refusal::Draining));
    }

    /// At the slots, a connect the rule would take is refused as full, and
    /// one it would not as the tick's: a server whose slots are the rule's
    /// count says why it is at its count.
    #[test]
    fn at_the_slots_the_refusal_is_the_ticks_where_the_rule_fails_too() {
        // 62 streams of 160 ms alone fit the tick (admits_is_each_group_alone...).
        let a = budgeted(62, budget());
        assert_eq!(
            fill(&a, 160, false, false),
            (62, Refusal::Tick { lookahead_ms: 160 })
        );
        let a = budgeted(61, budget());
        assert_eq!(fill(&a, 160, false, false), (61, Refusal::Full));
        let a = budgeted(63, budget());
        assert_eq!(
            fill(&a, 160, false, false),
            (62, Refusal::Tick { lookahead_ms: 160 })
        );
    }

    #[test]
    fn a_scale_of_two_lowers_the_count_as_the_arithmetic_says() {
        // 1.9 + 2 (0.1 N + 0.0625 N) + 0.125 N ms: 19.9 at 40, 20.35 at 41.
        let a = budgeted(10_000, budget());
        a.set_scale(2.0);
        assert_eq!(a.scale(), 2.0);
        assert_eq!(
            fill(&a, 160, false, false),
            (40, Refusal::Tick { lookahead_ms: 160 })
        );
    }

    #[test]
    fn admits_is_each_group_alone_at_the_current_scale() {
        let a = budgeted(1, budget());
        assert_eq!(
            (a.admits(0), a.admits(1)),
            (Some(62), Some(112)),
            "the slots not counted; the 1120 ms group stops at its top of 4 less its root, 2 rows"
        );
        a.set_scale(2.0);
        assert_eq!((a.admits(0), a.admits(1)), (Some(40), Some(76)));
        a.admit(160, false, false).unwrap();
        assert_eq!(a.admits(1), Some(76), "with nothing else open");
        assert_eq!(admission().admits(0), None, "no budget");
    }

    /// `admits` is what `admit` lets in from an idle server, so the gauge
    /// agrees with the connects.
    fn admits_what_admit_lets_in(
        budget: Budget,
        groups: &[(u32, usize, usize, Duration)],
    ) -> Vec<usize> {
        (0..groups.len())
            .map(|group| {
                let a = Admission::new(100_000, groups, Some(budget.clone()));
                let (n, e) = fill(&a, groups[group].0, false, false);
                assert_eq!(
                    e,
                    Refusal::Tick {
                        lookahead_ms: groups[group].0
                    }
                );
                assert_eq!(a.admits(group), Some(n), "group {group}");
                n
            })
            .collect()
    }

    #[test]
    fn admits_reads_each_groups_own_curve_and_top() {
        // 2 ms a row in the first group, 0.5 ms in the second, whose top of
        // 16 rows less its root binds at 12 rows, 96 streams, with 6 ms of
        // work.
        let budget = Budget {
            tick: ms(20),
            a: Duration::ZERO,
            b: Duration::ZERO,
            c: Duration::ZERO,
            curves: vec![
                Curve {
                    top: 1000,
                    points: vec![(10, ms(20))],
                },
                Curve {
                    top: 16,
                    points: vec![(10, ms(5))],
                },
            ],
            isolator: None,
        };
        let groups = [(160, 100_000, 1, ms(160)), (560, 100_000, 1, ms(160))];
        assert_eq!(admits_what_admit_lets_in(budget, &groups), [80, 96]);
    }

    #[test]
    fn a_group_is_admitted_up_to_its_top_less_the_root_of_the_top() {
        // A step that costs nothing, so the top alone binds. At 80 ms and a
        // 20 ms tick a stream steps a quarter of a row: a top of 1,024 rows
        // admits 992 rows, 3,968 streams, and one of 16 admits 12, 48.
        for (top, streams) in [(1024, 3968), (16, 48)] {
            let budget = Budget {
                tick: ms(20),
                a: Duration::ZERO,
                b: Duration::ZERO,
                c: Duration::ZERO,
                curves: vec![Curve {
                    top,
                    points: vec![(top, Duration::ZERO)],
                }],
                isolator: None,
            };
            assert_eq!(
                admits_what_admit_lets_in(budget, &[(80, 100_000, 1, ms(80))]),
                [streams],
                "top {top}"
            );
        }
    }

    #[test]
    fn admits_stops_where_admit_does_on_a_curve_that_falls() {
        // The tick is passed at 125.3 rows, 1,002 streams, and has room
        // again from 155 rows to 198.
        let budget = Budget {
            tick: ms(20),
            a: us(320),
            b: Duration::ZERO,
            c: Duration::ZERO,
            curves: vec![Curve {
                top: 390,
                points: vec![
                    (64, ms(10)),
                    (128, us(20_100)),
                    (192, us(19_100)),
                    (256, ms(25)),
                    (390, ms(40)),
                ],
            }],
            isolator: None,
        };
        assert_eq!(
            admits_what_admit_lets_in(budget, &[(160, 100_000, 1, ms(160))]),
            [1002]
        );
    }

    #[test]
    fn a_top_binds_at_its_exact_count() {
        // 56 streams of a 80 ms window at a 20 ms tick are 14 rows, a top of
        // 19 less its root, which 56 x 0.02 / 0.08 makes 14.000000000000002.
        let budget = Budget {
            tick: ms(20),
            a: Duration::ZERO,
            b: Duration::ZERO,
            c: Duration::ZERO,
            curves: vec![Curve {
                top: 19,
                points: vec![(19, ms(1))],
            }],
            isolator: None,
        };
        assert_eq!(
            admits_what_admit_lets_in(budget, &[(80, 100_000, 1, ms(80))]),
            [56]
        );
    }

    #[test]
    fn admits_finds_a_peak_between_two_pieces_ends() {
        // At a 30 ms tick a 160 ms stream is 3/16 of a row: the peak at 11
        // rows is 58.7 streams, and the curve is under the tick again by 20.
        let budget = Budget {
            tick: ms(30),
            a: Duration::ZERO,
            b: Duration::ZERO,
            c: Duration::ZERO,
            curves: vec![Curve {
                top: 100,
                points: vec![(10, ms(1)), (11, us(33_500)), (20, ms(5)), (30, ms(40))],
            }],
            isolator: None,
        };
        assert_eq!(
            admits_what_admit_lets_in(budget, &[(160, 100_000, 1, ms(160))]),
            [58]
        );
    }

    #[test]
    fn without_a_budget_the_scale_changes_nothing() {
        let a = Admission::new(100, &[(160, 64, 8, ms(160))], None);
        a.set_scale(100.0);
        assert_eq!(
            fill(&a, 160, false, false),
            (64, Refusal::GroupFull { lookahead_ms: 160 })
        );
    }

    /// Curves of 0.5 ms a row and 0.2 ms a row; the host's part 1 ms,
    /// 0.01 ms a stream and 0.1 ms a row.
    fn fit() -> Fit {
        Fit::new(fit_budget())
    }

    fn fit_budget() -> Budget {
        Budget {
            tick: ms(20),
            a: ms(1),
            b: us(10),
            c: us(100),
            curves: vec![
                Curve {
                    top: 100,
                    points: vec![(10, ms(5))],
                },
                Curve {
                    top: 100,
                    points: vec![(10, ms(2))],
                },
            ],
            isolator: None,
        }
    }

    fn close(got: f64, want: f64) -> bool {
        (got - want).abs() < 1e-9
    }

    // 200 streams and 20 rows in group 0: the curve 10 ms, b N + c R 4 ms,
    // modelled work 15 ms, over a quarter of the tick.
    fn busy(f: &mut Fit, at: Instant, took_ms: f64) -> f64 {
        f.add(
            at,
            200,
            &[(0, 20)],
            0,
            Duration::from_secs_f64(took_ms / 1e3),
        )
    }

    #[test]
    fn a_tick_taking_a_the_steps_and_the_isolators_time_fits_a_scale_of_one() {
        let mut f = Fit::new(Budget {
            isolator: Some(Curve {
                top: 64,
                points: vec![(32, ms(6))],
            }),
            ..fit_budget()
        });
        // 200 streams and 20 rows: the curve 10 ms and a 1 ms; 32 isolated
        // streams 6 ms.
        let took = ms(10) + ms(1) + ms(6);
        let t = Instant::now();
        let s = (0..10)
            .map(|i| f.add(t + ms(20) * i, 200, &[(0, 20)], 32, took))
            .last()
            .unwrap();
        assert_eq!(s, 1.0);
        // The same ticks with the isolator unmodelled read its 6 ms as the
        // host's: 6 / 4.
        let s = fit().add(t, 200, &[(0, 20)], 0, took);
        assert!(close(s, 1.5), "{s}");
    }

    /// Two ticks, 16 ms over the model and 4 ms under it, at a host part of
    /// 4 ms: without isolated streams the one under counts against the
    /// scale, (64 - 16) / 32; with them it is floored at 0, 64 / 32.
    #[test]
    fn a_tick_under_its_model_is_floored_at_0_only_with_isolated_streams() {
        let t = Instant::now();
        let mut plain = fit();
        plain.add(t, 200, &[(0, 20)], 0, ms(10) + ms(1) + ms(16));
        let s = plain.add(t + ms(20), 200, &[(0, 20)], 0, ms(10) + ms(1) - ms(4));
        assert!(close(s, 1.5), "{s}");
        let mut isolating = Fit::new(Budget {
            isolator: Some(Curve {
                top: 64,
                points: vec![(32, ms(6))],
            }),
            ..fit_budget()
        });
        let busy = ms(10) + ms(1) + ms(6);
        isolating.add(t, 200, &[(0, 20)], 32, busy + ms(16));
        let s = isolating.add(t + ms(20), 200, &[(0, 20)], 32, busy - ms(4));
        assert!(close(s, 2.0), "{s}");
    }

    #[test]
    fn a_host_twice_the_constants_fits_a_scale_of_two() {
        let mut f = fit();
        let t = Instant::now();
        let s = (0..10)
            .map(|i| busy(&mut f, t + ms(20) * i, 10.0 + 1.0 + 8.0))
            .last()
            .unwrap();
        assert!(close(s, 2.0), "{s}");
    }

    #[test]
    fn steps_slower_than_their_curve_raise_the_scale() {
        let mut f = fit();
        let s = busy(&mut f, Instant::now(), 15.0 + 1.0 + 4.0);
        assert!(close(s, 2.25), "(20 - 10 - 1) x 4 / 16: {s}");
    }

    #[test]
    fn a_quiet_minute_leaves_the_scale_at_one_in_either_group() {
        for group in [0, 1] {
            let mut f = fit();
            let t = Instant::now();
            // 10 streams, 2 rows: at most 1 + 0.3 + 1 ms of modelled work.
            let s = (0..10)
                .map(|i| f.add(t + ms(20) * i, 10, &[(group, 2)], 0, ms(15)))
                .last()
                .unwrap();
            assert_eq!(s, 1.0, "group {group}");
        }
    }

    #[test]
    fn the_quiet_minutes_gate_counts_the_hosts_modelled_part() {
        let mut f = fit();
        // 400 streams and 2 rows: the curve 1 ms and a 1 ms, under a quarter
        // of the tick; b N + c R 4.2 ms takes it to 6.2 ms.
        let s = f.add(Instant::now(), 400, &[(0, 2)], 0, us(10_400));
        assert!(close(s, 2.0), "(10.4 - 1 - 1) / 4.2: {s}");
    }

    #[test]
    fn the_scale_never_falls_below_one() {
        let mut f = fit();
        let s = busy(&mut f, Instant::now(), 10.0 + 1.0 + 0.4);
        assert_eq!(s, 1.0);
    }

    #[test]
    fn a_host_faster_than_the_constants_is_admitted_the_constants_count() {
        // `MIN_SCALE`: a scale under 1 fitted at one load would carry to
        // the next. The host's part here is 0.4 ms against the constants'
        // 4 ms, a fit of 0.1. At 160 ms alone a stream is an eighth of a row:
        // 1 + 0.085 N ms at a scale of 1 holds 223 streams, at 0.5 257.
        let mut f = fit();
        let s = busy(&mut f, Instant::now(), 10.0 + 1.0 + 0.4);
        let at = |scale: f64| {
            let a = budgeted(10_000, fit_budget());
            a.set_scale(scale);
            a.admits(0).unwrap()
        };
        assert_eq!((at(1.0), at(0.5)), (223, 257));
        assert_eq!(at(s), 223, "the fitted scale {s}");
    }

    #[test]
    fn ticks_older_than_a_minute_are_dropped() {
        let mut f = fit();
        let t = Instant::now();
        busy(&mut f, t, 10.0 + 1.0 + 16.0);
        let s = busy(&mut f, t + Duration::from_secs(30), 10.0 + 1.0 + 8.0);
        assert!(close(s, 3.0), "both kept: {s}");
        let mut f = fit();
        busy(&mut f, t, 10.0 + 1.0 + 16.0);
        let s = busy(&mut f, t + Duration::from_secs(60), 10.0 + 1.0 + 8.0);
        assert!(close(s, 3.0), "a tick 60 s old is kept: {s}");
        let s = busy(&mut f, t + Duration::from_secs(61), 10.0 + 1.0 + 8.0);
        assert!(close(s, 2.0), "the first dropped: {s}");
    }
}
