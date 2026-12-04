use std::cell::Cell;
use std::rc::Rc;

use super::*;

/// A clock that moves only when waited on or when a step takes its time.
struct Virtual(Rc<Cell<Duration>>);

impl Clock for Virtual {
    fn now(&self) -> Duration {
        self.0.get()
    }
    fn wait_until(&mut self, at: Duration) {
        self.0.set(self.0.get().max(at));
    }
}

fn ms(v: u64) -> Duration {
    Duration::from_millis(v)
}

/// A level of `n` ticks, `warmup` not counted, each tick's step taking `take(t)`.
fn level(n: usize, warmup: usize, take: impl Fn(usize) -> Duration) -> Level {
    let now = Rc::new(Cell::new(ms(1000)));
    let mut clock = Virtual(now.clone());
    run::<()>(&mut clock, n, warmup, &mut |t| {
        now.set(now.get() + take(t));
        Ok(())
    })
    .unwrap()
}

#[test]
fn steps_under_a_tick_hold_and_are_never_behind() {
    let l = level(500, 50, |_| ms(19));
    assert_eq!(l.ticks.len(), 500);
    assert_eq!(l.most_behind(), Duration::ZERO);
    assert!(l.holds());
    assert_eq!(l.step_percentile(50.0), ms(19));
}

#[test]
fn a_percentile_is_the_step_at_its_nearest_rank() {
    // Steps of 1 to 10 ms: the p-th percentile is the step at rank ceil(p / 100 x 10), at least the first.
    let l = level(10, 0, |t| ms(t as u64 + 1));
    for (p, want) in [
        (0.0, 1),
        (10.0, 1),
        (15.0, 2),
        (33.0, 4),
        (50.0, 5),
        (91.0, 10),
        (100.0, 10),
    ] {
        assert_eq!(l.step_percentile(p), ms(want), "p{p}");
    }
}

#[test]
fn a_percentile_over_chosen_ticks_counts_only_them_and_only_past_the_warmup() {
    // Ticks 0 to 9 of 1 to 10 ms, 2 of warm-up: the even counted ticks (2, 4, 6, 8) take 3, 5, 7 and 9 ms, the odd
    // ones (3, 5, 7, 9) 4, 6, 8 and 10.
    let l = level(10, 2, |t| ms(t as u64 + 1));
    let even = |t: usize| t.is_multiple_of(2);
    assert_eq!(l.counted_where(even), 4);
    assert_eq!(l.step_percentile_where(50.0, even), ms(5));
    assert_eq!(l.step_percentile_where(100.0, even), ms(9));
    assert_eq!(l.step_percentile_where(50.0, |t| !even(t)), ms(6));
    assert_eq!(l.step_percentile_where(50.0, |_| false), Duration::ZERO);
}

#[test]
fn steps_over_a_tick_fall_further_behind_each_tick_and_fail() {
    let l = level(100, 0, |_| ms(21));
    // Tick t ends at (t + 1) x 21 ms, its next slot at (t + 1) x 20 ms.
    for (t, tick) in l.ticks.iter().enumerate() {
        assert_eq!(tick.behind, ms(t as u64 + 1), "tick {t}");
    }
    assert_eq!(l.most_behind(), ms(100));
    assert!(!l.holds());
}

#[test]
fn one_long_step_holds_while_it_ends_within_a_tick_of_the_next_slot() {
    let at = |long: u64| level(200, 10, move |t| if t == 100 { ms(long) } else { ms(5) });
    let ok = at(40);
    assert_eq!(ok.most_behind(), ms(20));
    assert!(ok.holds(), "behind by exactly one tick");
    let late = at(41);
    assert_eq!(late.most_behind(), ms(21));
    assert!(!late.holds(), "behind by more than one tick");
}

#[test]
fn the_warmups_ticks_are_not_counted_but_the_lag_they_leave_is() {
    // 10 ticks of 30 ms leave 100 ms behind, cleared at 15 ms a tick well before tick 100.
    let cleared = level(300, 100, |t| if t < 10 { ms(30) } else { ms(5) });
    assert!(cleared.ticks[..10].iter().any(|k| k.behind > TICK_TIME));
    assert_eq!(cleared.counted().len(), 200);
    assert!(cleared.holds());
    // 100 ticks of 30 ms leave 1 s behind at the first counted tick.
    let carried = level(300, 100, |t| if t < 100 { ms(30) } else { ms(5) });
    assert!(carried.counted()[0].behind > TICK_TIME);
    assert!(!carried.holds());
}

#[test]
fn the_edge_is_the_highest_hold_below_the_lowest_failure() {
    assert_eq!(
        edge(&[(100, true), (120, true), (140, false), (160, true)]),
        Some(120)
    );
    assert_eq!(
        edge(&[(160, true), (100, true), (140, false), (120, true)]),
        Some(120)
    );
    assert_eq!(edge(&[(100, true), (120, true)]), Some(120));
    assert_eq!(
        edge(&[(100, true), (120, false), (140, true), (160, false)]),
        Some(100)
    );
    assert_eq!(edge(&[(100, false), (120, true)]), None);
    assert_eq!(edge(&[]), None);
}

/// A stream joined at tick 0 releases output samples 80 to 399 when tick 5 ends at 100 ms: they carry input
/// samples 0 to 319 (the FIRs' delay of 80), which arrived over the 20 ms before tick 0's slot.
#[test]
fn a_released_samples_delay_is_from_its_arrival_to_the_releasing_ticks_end() {
    let mut d = Delays::default();
    d.add(0, 0, 80, 100.0, 320, 80);
    assert_eq!(d.count(), 0, "the FIRs' delay holds no input sample");
    d.add(0, 80, 320, 100.0, 320, 80);
    assert_eq!(d.count(), 320);
    // Sample 0 arrived 1/16 ms after -20 ms, sample 319 at 0 ms.
    assert!(
        (d.max() - (100.0 + 20.0 - 1.0 / 16.0)).abs() < 1e-9,
        "{}",
        d.max()
    );
    assert!(
        (d.percentile(50.0) - 110.0).abs() <= 0.1,
        "{}",
        d.percentile(50.0)
    );
    assert!(
        (d.percentile(0.0) - 100.0).abs() <= 0.1,
        "{}",
        d.percentile(0.0)
    );
    // A stream joined at tick 3: its sample 320 arrived at tick 4's slot less 20 ms plus 1/16 ms.
    let mut e = Delays::default();
    e.add(3, 400, 1, 200.0, 320, 80);
    assert!(
        (e.max() - (200.0 - (4.0 * 20.0 - 20.0 + 1.0 / 16.0))).abs() < 1e-9,
        "{}",
        e.max()
    );
}

#[test]
fn regular_joins_spread_over_the_cycle_and_aligned_ones_share_tick_0() {
    assert_eq!(join_ticks(Joins::Regular, 4, 300, 0), vec![0, 75, 150, 225]);
    assert_eq!(join_ticks(Joins::Regular, 100, 300, 3)[1..4], [3, 6, 9]);
    assert_eq!(join_ticks(Joins::Aligned, 5, 300, 2), vec![0; 5]);
}

#[test]
fn random_joins_are_uniform_over_the_cycle_seeded_and_drawn_afresh_each_level() {
    let a = join_ticks(Joins::Random(7), 2000, 300, 0);
    assert_eq!(
        a,
        join_ticks(Joins::Random(7), 2000, 300, 0),
        "the same seed and level"
    );
    assert_ne!(
        a,
        join_ticks(Joins::Random(7), 2000, 300, 1),
        "another level"
    );
    assert_ne!(
        a,
        join_ticks(Joins::Random(8), 2000, 300, 0),
        "another seed"
    );
    assert!(a.iter().all(|&t| t < 300));
    // Each third of the cycle holds about a third of the joins, and both parities about half.
    for third in 0..3 {
        let k = a.iter().filter(|&&t| t / 100 == third).count();
        assert!((600..=733).contains(&k), "third {third}: {k}");
    }
    let odd = a.iter().filter(|&&t| t % 2 == 1).count();
    assert!((900..=1100).contains(&odd), "{odd} odd");
}
