//! The row-range search's choices, apart from the card: the fewest ranges
//! that fit the limit, when a bucket counts as over it, and the order its
//! first timing takes.

/// Ranges over the buckets, each `(i, j, floor)`.
pub type Ranges = Vec<(usize, usize, bool)>;

/// The fewest ranges over `nb` buckets, each `(i, j, floor)`. Without
/// `floor`, buckets `i` to `j` at the range's own picks, whose worst ratio
/// `fit(i, j)` gives (`None` where a product has no clean pick there).
/// With it, bucket `i` alone at the heuristic's own pick for every
/// product, which reads 1 by what it is, taken only where `floor_at(i)`
/// allows it and the bucket's own range does not fit. `None` where no
/// partition fits.
pub fn partition(
    nb: usize,
    limit: f64,
    fit: impl Fn(usize, usize) -> Option<f64>,
    floor_at: impl Fn(usize) -> bool,
) -> Option<Ranges> {
    // The fewest ranges to bucket j, and the last range's start and floor.
    let mut best: Vec<Option<(usize, usize, bool)>> = vec![None; nb + 1];
    best[0] = Some((0, 0, false));
    for j in 0..nb {
        for i in 0..=j {
            let Some((count, _, _)) = best[i] else {
                continue;
            };
            let floor = if fit(i, j).is_some_and(|w| w <= limit) {
                false
            } else if i == j && floor_at(i) {
                true
            } else {
                continue;
            };
            if best[j + 1].is_none_or(|(c, _, _)| count + 1 < c) {
                best[j + 1] = Some((count + 1, i, floor));
            }
        }
    }
    let mut found = Vec::new();
    let mut j = nb;
    while j > 0 {
        let (_, i, floor) = best[j]?;
        found.push((i, j - 1, floor));
        j = i;
    }
    found.reverse();
    Some(found)
}

/// A bucket's ratio at a range's picks, `first` by one measure: over
/// `limit`, it is measured `again`, and it counts as over only if both
/// measures are. The ratio kept, and the second measure where there was
/// one.
pub fn kept(first: f64, limit: f64, again: impl FnOnce() -> f64) -> (f64, Option<f64>) {
    if first <= limit {
        return (first, None);
    }
    let second = again();
    (first.min(second), Some(second))
}

/// The fewest ranges over `nb` buckets once the floors are fixed: each run
/// of `forced` buckets closes at the heuristic's own picks, one range a
/// bucket except where `same_own(b)` says bucket `b` and `b + 1` have the
/// same own pick for every product, and the buckets between the runs are
/// partitioned by `partition` with no floor of their own.
pub fn partition_around(
    nb: usize,
    limit: f64,
    fit: impl Fn(usize, usize) -> Option<f64>,
    forced: &[bool],
    same_own: impl Fn(usize) -> bool,
) -> Option<Ranges> {
    let mut found = Vec::new();
    let mut b = 0;
    while b < nb {
        if forced[b] {
            let start = b;
            while b + 1 < nb && forced[b + 1] && same_own(b) {
                b += 1;
            }
            found.push((start, b, true));
            b += 1;
            continue;
        }
        let start = b;
        while b < nb && !forced[b] {
            b += 1;
        }
        let gap = partition(
            b - start,
            limit,
            |i, j| fit(start + i, start + j),
            |_| false,
        )?;
        found.extend(gap.into_iter().map(|(i, j, f)| (start + i, start + j, f)));
    }
    Some(found)
}

/// What one pass of a search gives: its picks failed a range's accepting
/// draws and it partitions again (`Again`); it measured buckets over the
/// limit by both measures (`Over`); or every bucket is within it (`Done`).
pub enum Pass<T> {
    Again,
    Over(Vec<usize>),
    Done(T),
}

/// Runs `pass` until it is done: each call gets the buckets ever over by
/// both measures and whether this validation pass is past `eager_from`
/// passes, from which those buckets close at the heuristic's own picks.
/// The result and the validation passes it took; an error where `pass`
/// finds no partition, or after `most` validation passes.
pub fn settle<T>(
    nb: usize,
    eager_from: usize,
    most: usize,
    mut pass: impl FnMut(&[bool], bool) -> Option<Pass<T>>,
) -> Result<(T, usize), String> {
    let mut floors = vec![false; nb];
    let mut passes = 0;
    loop {
        match pass(&floors, passes + 1 >= eager_from) {
            None => return Err(format!("no partition after {passes} validation passes")),
            Some(Pass::Again) => continue,
            Some(Pass::Done(t)) => return Ok((t, passes)),
            Some(Pass::Over(over)) => {
                passes += 1;
                for b in over {
                    floors[b] = true;
                }
                if passes >= most {
                    return Err(format!("{passes} validation passes and still buckets over"));
                }
            }
        }
    }
}

/// A way to time a pair of products: `rounds` rounds of one timing each,
/// after a timing thrown away (`settle`), the second product leading on odd
/// rounds (`swap`), each product keeping its least timing or its median.
#[derive(Debug, Clone, Copy)]
pub struct Measure {
    pub rounds: usize,
    pub settle: bool,
    pub swap: bool,
    pub median: bool,
}

/// The 5% check's first pass over every bucket, and the measure that
/// decides a bucket the first pass leaves near the limit; the search
/// accepts by the second. Each side keeps its median: an L4 slows its clock
/// under load, so what is timed first after a pause runs faster, and the
/// least of a side's timings is that one. By the least the heuristic's own
/// picks against themselves read 0.96 to 0.99 there with the table's side
/// leading, in either order of the rounds; by the median, 1.00
/// (`probe_measures_of_the_own_picks_against_themselves`).
pub const QUICK: Measure = Measure {
    rounds: 3,
    settle: false,
    swap: true,
    median: true,
};
pub const STEADY: Measure = Measure {
    rounds: 9,
    settle: false,
    swap: true,
    median: true,
};

/// A pair timed by `how`: `time(true)` times the first, `time(false)` the
/// second. Each one's kept timing.
pub fn pair(how: Measure, mut time: impl FnMut(bool) -> f64) -> (f64, f64) {
    if how.settle {
        time(true);
    }
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for round in 0..how.rounds {
        if how.swap && round % 2 == 1 {
            tb.push(time(false));
            ta.push(time(true));
        } else {
            ta.push(time(true));
            tb.push(time(false));
        }
    }
    let kept = |mut t: Vec<f64>| {
        t.sort_by(f64::total_cmp);
        if how.median { t[t.len() / 2] } else { t[0] }
    };
    (kept(ta), kept(tb))
}

/// One bucket's first timing of `n` candidates against the heuristic's own
/// pick there: each candidate's time over the own pick's, and the own
/// pick's time, the median of its timings. `time(None)` times the own pick,
/// `time(Some(i))` candidate `i`. The own pick is timed once and the reading
/// thrown away, then before the first candidate and after each, and a
/// candidate's time is taken over the mean of the own pick's on either side
/// of it: a card that slows its clock through the run, or reads fast after
/// a pause, moves both sides of each ratio alike.
pub fn first_ratios(n: usize, mut time: impl FnMut(Option<usize>) -> f64) -> (Vec<f64>, f64) {
    time(None);
    let mut owns = vec![time(None)];
    let ratios = (0..n)
        .map(|i| {
            let t = time(Some(i));
            let before = owns[owns.len() - 1];
            let after = time(None);
            owns.push(after);
            t / ((before + after) / 2.0)
        })
        .collect();
    owns.sort_by(f64::total_cmp);
    (ratios, owns[owns.len() / 2])
}

/// How many of each product's cheapest candidates at a bucket the
/// confirmation round times again (`first_times`).
pub const SHORTLIST: usize = 5;

/// One bucket's first timing (`first_ratios`) and its confirmation round:
/// the `SHORTLIST` cheapest of the candidates `clean` allows, by the first
/// timing, each timed again against the own pick by `how`, which replaces
/// its first ratio. Of some hundred candidates timed once, the cheapest is
/// often one timed at a good moment: on an L4 the first timing's cheapest
/// read 2 to 3% dearer by `QUICK`. Each candidate's ratio to the own pick,
/// the own pick's time, the seconds each part took, and the candidates the
/// round timed again.
pub fn first_times(
    n: usize,
    clean: impl Fn(usize) -> bool,
    how: Measure,
    mut time: impl FnMut(Option<usize>) -> f64,
) -> (Vec<f64>, f64, [f64; 2], Vec<usize>) {
    let begun = std::time::Instant::now();
    let (mut ratios, own) = first_ratios(n, &mut time);
    let first = begun.elapsed().as_secs_f64();
    let mut order: Vec<usize> = (0..n).filter(|&i| clean(i)).collect();
    order.sort_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));
    order.truncate(SHORTLIST);
    for &i in &order {
        let (ours, theirs) = pair(how, |cand| time(if cand { Some(i) } else { None }));
        ratios[i] = ours / theirs;
    }
    (
        ratios,
        own,
        [first, begun.elapsed().as_secs_f64() - first],
        order,
    )
}

/// The wider round, over a partition `found` and each range's chosen
/// candidate for each product (`chosen`): each such candidate at every
/// bucket of its range, given to `confirm(product, candidate, bucket)`,
/// which times it again by `QUICK` where it is not yet confirmed there and
/// says whether it did. Floors run the own picks and are not given.
/// Whether any was timed again: the partition is then found again on the
/// new times.
pub fn confirm_ranges(
    found: &Ranges,
    chosen: &[Vec<usize>],
    mut confirm: impl FnMut(usize, usize, usize) -> bool,
) -> bool {
    let mut any = false;
    for (&(i, j, floor), picks) in found.iter().zip(chosen) {
        if floor {
            continue;
        }
        for (p, &c) in picks.iter().enumerate() {
            for b in i..=j {
                any |= confirm(p, c, b);
            }
        }
    }
    any
}

#[test]
fn a_partition_takes_the_fewest_ranges_that_fit() {
    // Four buckets: 0 to 1 fit together and 2 to 3 do, nothing wider.
    let fit = |i: usize, j: usize| Some(if (i < 2) == (j < 2) { 1.0 } else { 1.2 });
    assert_eq!(
        partition(4, 1.036, fit, |_| true),
        Some(vec![(0, 1, false), (2, 3, false)])
    );
}

#[test]
fn a_bucket_no_range_fits_is_a_floor_where_its_own_picks_are_clean() {
    // Every range holding bucket 1 is over.
    let fit = |i: usize, j: usize| Some(if (i..=j).contains(&1) { 1.05 } else { 1.0 });
    assert_eq!(
        partition(3, 1.036, fit, |_| true),
        Some(vec![(0, 0, false), (1, 1, true), (2, 2, false)])
    );
    // A bucket whose own picks are not clean gets none, and nothing fits.
    assert_eq!(partition(3, 1.036, fit, |b| b != 1), None);
}

#[test]
fn a_floor_only_where_the_buckets_own_range_does_not_fit() {
    // Bucket 1 alone fits; with 0 or 2 beside it, not.
    let fit = |i: usize, j: usize| {
        Some(if i < j && (i..=j).contains(&1) {
            1.05
        } else {
            1.0
        })
    };
    assert_eq!(
        partition(3, 1.036, fit, |_| true),
        Some(vec![(0, 0, false), (1, 1, false), (2, 2, false)])
    );
}

#[test]
fn a_bucket_over_is_measured_again_and_over_only_if_both_measures_are() {
    let never = || -> f64 { panic!("measured again under the limit") };
    assert_eq!(kept(1.020, 1.036, never), (1.020, None));
    // Over, then under: within.
    assert_eq!(kept(1.041, 1.036, || 1.030), (1.030, Some(1.030)));
    // Over twice: over, at the lower of the two.
    assert_eq!(kept(1.045, 1.036, || 1.039), (1.039, Some(1.039)));
    assert_eq!(kept(1.039, 1.036, || 1.045), (1.039, Some(1.045)));
}

/// A search whose every range fits by its times and whose every partition
/// measures the first bucket of its own picks over the limit: from the
/// eager pass on, each pass closes one more bucket at the own picks.
fn adversary(
    nb: usize,
    eager_from: usize,
    most: usize,
    same: bool,
) -> Result<(Ranges, usize), String> {
    let mut calls = 0;
    settle(nb, eager_from, most, |floors, eager| {
        calls += 1;
        assert!(calls <= most, "pass {calls} of at most {most}");
        let found = if eager {
            partition_around(nb, 1.036, |_, _| Some(1.0), floors, |_| same)?
        } else {
            partition(nb, 1.036, |_, _| Some(1.0), |_| false)?
        };
        Some(match found.iter().find(|r| !r.2) {
            Some(r) => Pass::Over(vec![r.0]),
            None => Pass::Done(found),
        })
    })
}

#[test]
fn a_search_that_keeps_finding_buckets_over_ends_with_a_table_once_floors_are_eager() {
    // Six buckets, eager from the fourth validation pass: three passes find
    // bucket 0 over in the one range that fits, and from the fourth each
    // floors the buckets found so far and finds the next over, to bucket 5.
    let (found, passes) = adversary(6, 4, 20, false).expect("a table");
    assert_eq!(passes, 3 + 5, "three passes over before the eager one");
    assert!(found.iter().all(|r| r.2), "{found:?}");
    assert_eq!(
        found.len(),
        6,
        "one floor a bucket where no own picks match: {found:?}"
    );
    // Never eager, the same search runs out of passes.
    assert!(adversary(6, usize::MAX, 20, false).is_err());
}

#[test]
fn floors_are_eager_from_the_pass_asked_and_partitioning_again_is_no_pass() {
    // Over, again, over, over, over, done: the fourth validation pass is the
    // fifth call.
    let mut script = vec![
        Pass::Over(vec![]),
        Pass::Again,
        Pass::Over(vec![]),
        Pass::Over(vec![]),
        Pass::Over(vec![]),
        Pass::Done(()),
    ]
    .into_iter();
    let mut eager = Vec::new();
    let ((), passes) = settle(1, 4, 20, |_, e| {
        eager.push(e);
        script.next()
    })
    .expect("done");
    assert_eq!(eager, [false, false, false, false, true, true]);
    assert_eq!(passes, 4);
}

#[test]
fn a_search_still_over_after_the_most_passes_ends_there_with_an_error() {
    let mut calls = 0;
    let ended = settle::<()>(1, usize::MAX, 3, |_, _| {
        calls += 1;
        assert!(calls <= 3, "a fourth pass of at most three");
        Some(Pass::Over(vec![0]))
    });
    assert_eq!(
        ended.unwrap_err(),
        "3 validation passes and still buckets over"
    );
}

#[test]
fn adjacent_floors_merge_only_where_every_products_own_pick_is_the_same() {
    let forced = [true, true, false, true, true];
    let fits = |_: usize, _: usize| Some(1.0);
    assert_eq!(
        partition_around(5, 1.036, fits, &forced, |b| b == 0),
        Some(vec![
            (0, 1, true),
            (2, 2, false),
            (3, 3, true),
            (4, 4, true)
        ])
    );
    // The same own picks at a floor and at the bucket after it, which is
    // none: the floor ends there.
    assert_eq!(
        partition_around(5, 1.036, fits, &forced, |_| true),
        Some(vec![(0, 1, true), (2, 2, false), (3, 4, true)])
    );
}

#[test]
fn a_bucket_between_the_floors_that_no_range_fits_leaves_no_partition() {
    // Every range holding bucket 2 is over, and it was never over by both
    // measures: it takes no floor.
    let fit = |i: usize, j: usize| Some(if (i..=j).contains(&2) { 1.05 } else { 1.0 });
    assert_eq!(
        partition_around(4, 1.036, fit, &[true, false, false, false], |_| false),
        None
    );
    // Once it has been, it closes at its own picks.
    assert_eq!(
        partition_around(4, 1.036, fit, &[true, false, true, false], |_| false),
        Some(vec![
            (0, 0, true),
            (1, 1, false),
            (2, 2, true),
            (3, 3, false)
        ])
    );
}

/// A card's readings of work that costs `cost`: each reading `drift` slower
/// than the one before it, as a card that slows its clock under load reads,
/// and the first `fast` faster, as what is timed first after a pause does.
struct Clock {
    calls: usize,
    drift: f64,
    fast: f64,
}

impl Clock {
    fn read(&mut self, cost: f64) -> f64 {
        let k = self.calls;
        self.calls += 1;
        cost * (1.0 + self.drift * k as f64) * if k == 0 { 1.0 - self.fast } else { 1.0 }
    }
}

#[test]
fn a_candidate_that_is_the_own_pick_reads_one_whatever_the_clock_does_in_between() {
    // Forty candidates: the last is the own pick's own algorithm, the one
    // before it 10% dearer, the rest cheaper.
    let cost = |i: usize| match i {
        39 => 1.0,
        38 => 1.1,
        _ => 0.9,
    };
    for (drift, fast) in [(0.002, 0.0), (0.0, 0.05), (0.002, 0.05), (-0.001, 0.03)] {
        let mut clock = Clock {
            calls: 0,
            drift,
            fast,
        };
        let (ratios, own) = first_ratios(40, |c| clock.read(c.map_or(1.0, cost)));
        // The own pick's 41 kept readings are the 2nd, 4th, ... 82nd: their median the 42nd.
        assert!(
            (own - (1.0 + drift * 41.0)).abs() < 1e-9,
            "drift {drift}, first reading {fast} fast: the own pick's time {own:.6}, not its median timing"
        );
        for (i, want) in [(39, 1.0), (38, 1.1), (0, 0.9), (20, 0.9)] {
            assert!(
                (ratios[i] - want).abs() < 1e-9,
                "drift {drift}, first reading {fast} fast: candidate {i} reads {:.4} of the own pick, not {want}",
                ratios[i]
            );
        }
    }
}

/// Twelve candidates' readings at one bucket, the own pick's 1: candidate 3
/// costs 0.95 and 7 costs 0.97, but 7's first two readings run 10% fast, as
/// a single timing taken at a good moment does; 0 costs 0.90 and is not
/// clean; the rest cost 1.06 and more.
fn lucky_clock() -> impl FnMut(Option<usize>) -> f64 {
    let mut reads = [0usize; 12];
    move |c| match c {
        None => 1.0,
        Some(i) => {
            reads[i] += 1;
            let cost = match i {
                0 => 0.90,
                3 => 0.95,
                7 => 0.97,
                _ => 1.05 + 0.01 * i as f64,
            };
            cost * if i == 7 && reads[i] <= 2 { 0.9 } else { 1.0 }
        }
    }
}

#[test]
fn the_round_rejects_a_worse_candidate_its_single_timing_flattered() {
    let clean = |i: usize| i != 0;
    let cheapest = |r: &[f64]| {
        (0..r.len())
            .filter(|&i| clean(i))
            .min_by(|&a, &b| r[a].total_cmp(&r[b]))
            .unwrap()
    };
    let (first, _) = first_ratios(12, lucky_clock());
    assert_eq!(cheapest(&first), 7, "the first timing alone: {first:?}");
    let (ratios, own, _, short) = first_times(12, clean, QUICK, lucky_clock());
    assert_eq!(
        cheapest(&ratios),
        3,
        "after the round, the cheapest clean candidate is the one that costs least: {ratios:?}"
    );
    for (i, want) in [(3, 0.95), (7, 0.97)] {
        assert!(
            (ratios[i] - want).abs() < 1e-9,
            "candidate {i} reads {:.4} after the round, not {want}",
            ratios[i]
        );
    }
    assert!((own - 1.0).abs() < 1e-9, "the own pick's time {own}");
    assert_eq!(
        short,
        vec![7, 3, 1, 2, 4],
        "the round's five, cheapest first by the first timing"
    );
}

#[test]
fn the_round_takes_its_five_from_the_clean_candidates_alone() {
    // An unclean candidate cheapest, four clean ones next, and a fifth clean
    // one that costs 1.10 but reads 0.95 on its first timing: its place on the
    // shortlist is the fifth clean one's, so the round must time it again.
    let mut reads = [0usize; 9];
    let time = |c: Option<usize>| match c {
        None => 1.0,
        Some(i) => {
            reads[i] += 1;
            match i {
                0 => 0.80,
                1..=4 => 0.89 + 0.01 * i as f64,
                5 if reads[i] == 1 => 0.95,
                5 => 1.10,
                _ => 0.95 + 0.01 * i as f64,
            }
        }
    };
    let (ratios, _, _, _) = first_times(9, |i| i != 0, QUICK, time);
    assert!(
        (ratios[5] - 1.10).abs() < 1e-9,
        "the fifth-cheapest clean candidate reads {:.4} after the round, not its 1.10: it was not timed again",
        ratios[5]
    );
}

/// A toy search over two products and six buckets: each product's
/// candidates' times at each bucket as the first timing read them, and as
/// a second timing reads them. A range takes, for each product, the
/// candidate cheapest over the range, and its worst bucket's sum.
struct Toy {
    first: Vec<Vec<Vec<f64>>>,
    honest: Vec<Vec<Vec<f64>>>,
}

impl Toy {
    fn fit(t: &[Vec<Vec<f64>>], i: usize, j: usize) -> (f64, Vec<usize>) {
        let chosen: Vec<usize> = t
            .iter()
            .map(|cands| {
                (0..cands.len())
                    .min_by(|&a, &b| {
                        let sum = |c: usize| (i..=j).map(|x| cands[c][x]).sum::<f64>();
                        sum(a).total_cmp(&sum(b))
                    })
                    .unwrap()
            })
            .collect();
        let worst = (i..=j)
            .map(|x| {
                t.iter()
                    .zip(&chosen)
                    .map(|(cands, &c)| cands[c][x])
                    .sum::<f64>()
                    / t.len() as f64
            })
            .fold(0.0, f64::max);
        (worst, chosen)
    }

    /// The partition, found again while the wider round times anything
    /// again; each range's worst bucket by the second timing.
    fn search(&self, wider: bool) -> (Ranges, Vec<f64>) {
        let mut t = self.first.clone();
        let mut confirmed = vec![vec![vec![false; 6]; 3]; 2];
        for _ in 0..20 {
            let found = partition(6, 1.02, |i, j| Some(Self::fit(&t, i, j).0), |_| false).unwrap();
            let chosen: Vec<Vec<usize>> = found
                .iter()
                .map(|&(i, j, _)| Self::fit(&t, i, j).1)
                .collect();
            let again = wider
                && confirm_ranges(&found, &chosen, |p, c, b| {
                    if std::mem::replace(&mut confirmed[p][c][b], true) {
                        return false;
                    }
                    t[p][c][b] = self.honest[p][c][b];
                    true
                });
            if !again {
                let worst = found
                    .iter()
                    .zip(&chosen)
                    .map(|(&(i, j, _), ch)| Self::fit_at(&self.honest, ch, i, j))
                    .collect();
                return (found, worst);
            }
        }
        panic!("the wider round did not settle in 20 partitions")
    }

    fn fit_at(t: &[Vec<Vec<f64>>], chosen: &[usize], i: usize, j: usize) -> f64 {
        (i..=j)
            .map(|x| {
                t.iter()
                    .zip(chosen)
                    .map(|(cands, &c)| cands[c][x])
                    .sum::<f64>()
                    / t.len() as f64
            })
            .fold(0.0, f64::max)
    }
}

#[test]
fn the_wider_round_times_a_ranges_pick_again_where_one_timing_flattered_it() {
    // Product 0's three candidates read alike every time. Product 1's
    // candidate 1 costs 0.98 at buckets 0 to 2 and 1.08 at 3 to 5, but its one
    // timing there read 0.98; candidate 2 costs 0.99 at 3 to 5; candidate 0
    // is the own pick's 1.
    let p0 = vec![vec![1.0; 6], vec![1.03; 6], vec![1.04; 6]];
    let honest1 = vec![
        vec![1.0; 6],
        vec![0.98, 0.98, 0.98, 1.08, 1.08, 1.08],
        vec![1.03, 1.03, 1.03, 0.99, 0.99, 0.99],
    ];
    let mut first1 = honest1.clone();
    first1[1] = vec![0.98; 6];
    let toy = Toy {
        first: vec![p0.clone(), first1],
        honest: vec![p0, honest1],
    };
    let (found, worst) = toy.search(false);
    assert_eq!(
        found,
        vec![(0, 5, false)],
        "without the round, one range on the flattering timing"
    );
    assert!(
        worst[0] > 1.02,
        "and its worst bucket over the limit by the second timing: {worst:?}"
    );
    let (_, worst) = toy.search(true);
    assert!(
        worst.iter().all(|&w| w <= 1.02),
        "with it, every range is within the limit by the second timing: {worst:?}"
    );
}
