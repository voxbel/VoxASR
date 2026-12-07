use std::time::Duration;

use voxasr_engine::admission::Curve;

use super::*;

fn ms(n: f64) -> Duration {
    Duration::from_secs_f64(n / 1e3)
}

/// The fake package's backend at `lookaheads`, `rows` rows.
#[cfg(feature = "fake")]
fn spec(lookaheads: &[u32], rows: usize) -> BackendSpec {
    let dir = tempfile::tempdir().unwrap();
    crate::fake::write_package(dir.path()).unwrap();
    let p = voxasr_model::Package::open(dir.path()).unwrap();
    use voxasr_engine::backend::Backend;
    crate::fake::scripted(&p.model(), rows, rows, lookaheads)
        .spec()
        .clone()
}

/// The most live streams of one group the rule takes, counted one by one:
/// the host's part and the curve at the rows they step fit in the tick,
/// and the rows are at most the top.
#[cfg(feature = "fake")]
fn by_hand(rule: &Rule, tick: Duration, window: Duration, top: usize) -> usize {
    let curve = &rule.curves[0].1;
    let step = |rows: f64| {
        // Linear through the points from zero, on the last two past the last.
        let mut pts = vec![(0.0, 0.0)];
        pts.extend(
            curve
                .points
                .iter()
                .map(|&(r, t)| (r as f64, t.as_secs_f64())),
        );
        let i = pts
            .iter()
            .position(|p| p.0 >= rows)
            .unwrap_or(pts.len() - 1)
            .max(1);
        let (p, q) = (pts[i - 1], pts[i]);
        p.1 + (q.1 - p.1) * (rows - p.0) / (q.0 - p.0)
    };
    let fits = |n: usize| {
        let rows = n as f64 * tick.as_secs_f64() / window.as_secs_f64();
        let host =
            rule.a.as_secs_f64() + rule.b.as_secs_f64() * n as f64 + rule.c.as_secs_f64() * rows;
        rows <= top as f64 && host + step(rows) <= tick.as_secs_f64()
    };
    let mut n = 0;
    while fits(n + 1) {
        n += 1;
    }
    n
}

#[test]
fn the_constants_divide_b_and_c_by_the_cores() {
    let r = Rule::new(4, vec![]);
    assert_eq!(r.a, Duration::from_micros(320));
    assert_eq!(r.b, Duration::from_nanos(18_300 / 4));
    assert_eq!(r.c, Duration::from_nanos(222_000 / 4));
    assert_eq!(Rule::new(1, vec![]).b, Duration::from_nanos(18_300));
}

#[cfg(feature = "fake")]
#[test]
fn the_slots_are_what_the_rule_admits_in_the_cheapest_group_or_the_build_bound() {
    let tick = ms(20.0);
    let spec = spec(&[160, 1120], 4098);
    let curve = |per_row: f64| Curve {
        top: 512,
        points: curve_rows(512)
            .into_iter()
            .map(|r| (r, ms(1.0 + per_row * r as f64)))
            .collect(),
    };
    // The 1120 ms group steps a seventh of the 160 ms one's rows a tick.
    let rule = Rule::new(2, vec![(160, curve(0.05)), (1120, curve(0.05))]);
    let want = by_hand(&rule, tick, ms(1120.0), 512);
    assert!(want > by_hand(&rule, tick, ms(160.0), 512));
    let budget = rule.budget(tick);
    assert_eq!(
        slots((4096, Bound::Tops), &budget, &spec, 160),
        (want, Bound::Tick)
    );
    // Fewer built than the rule takes: the build bound and its name.
    assert_eq!(
        slots((want, Bound::Memory), &budget, &spec, 160),
        (want, Bound::Memory)
    );
    assert_eq!(
        slots((want - 1, Bound::Tops), &budget, &spec, 160),
        (want - 1, Bound::Tops)
    );
}

#[test]
fn the_rows_a_curve_is_timed_at_are_one_every_64_and_the_top() {
    assert_eq!(curve_rows(200), [1, 64, 128, 192, 200]);
    assert_eq!(curve_rows(128), [1, 64, 128]);
    assert_eq!(curve_rows(40), [1, 40]);
    assert_eq!(curve_rows(2), [1, 2]);
    assert_eq!(curve_rows(1), [1]);
}

#[cfg(feature = "fake")]
#[test]
fn a_groups_top_is_the_engines_step_cap() {
    let mut spec = spec(&[160, 1120], 100);
    assert_eq!(tops(&spec, 256), [256, 256]);
    spec.groups[1].max_step_rows = Some(64);
    assert_eq!(tops(&spec, 256), [256, 64]);
    spec.by_index = true;
    assert_eq!(tops(&spec, 256), [100, 64]);
}

#[test]
fn the_start_line_names_every_field() {
    let rule = Rule::new(
        8,
        vec![
            (
                80,
                Curve {
                    top: 100,
                    points: vec![(64, ms(1.25)), (100, Duration::from_nanos(1_500_123))],
                },
            ),
            (
                160,
                Curve {
                    top: 64,
                    points: vec![(64, ms(2.0))],
                },
            ),
        ],
    );
    let s = Sizing {
        streams: 812,
        bound: Bound::Tick,
        tick: ms(20.0),
        rule: Some(rule),
    };
    assert_eq!(
        s.to_string(),
        "812 streams, set by the tick, at a tick of 20 ms; a 0.32 ms, b 2287 ns and c 27750 ns \
         on 8 cores; 80 ms: 64:1.25 100:1.500123; 160 ms: 64:2",
        "b and c as the rule holds them, whole ns, and each point to the ns, so the count can be \
         recomputed from the line"
    );
    for (bound, name) in [
        (Bound::Tops, "the groups' tops"),
        (Bound::Memory, "the memory fit"),
        (Bound::MaxStreams, "--max-streams"),
    ] {
        let off = Sizing {
            streams: 4,
            bound,
            tick: ms(20.0),
            rule: None,
        };
        assert_eq!(
            off.to_string(),
            format!("4 streams, set by {name}, at a tick of 20 ms; the tick rule is off")
        );
    }
}

#[test]
fn the_isolators_curve_is_timed_at_one_each_doubling_from_8_and_its_cap() {
    assert_eq!(isolator_counts(1), vec![1]);
    assert_eq!(isolator_counts(8), vec![1, 8]);
    assert_eq!(isolator_counts(9), vec![1, 8, 9]);
    assert_eq!(isolator_counts(64), vec![1, 8, 16, 32, 64]);
    assert_eq!(isolator_counts(72), vec![1, 8, 16, 32, 64, 72]);
}

#[test]
fn the_most_isolated_streams_are_those_whose_time_with_a_fits_the_tick() {
    // 1 ms a stream: with a of 2 ms, 18 fit a 20 ms tick and 19 do not.
    let curve = Curve {
        top: 64,
        points: vec![(1, ms(1.0)), (64, ms(64.0))],
    };
    assert_eq!(isolator_most(&curve, ms(2.0), ms(20.0)), 18);
    assert_eq!(isolator_most(&curve, ms(2.0), ms(2.5)), 0);
    // Never past the curve's top, however long the tick.
    assert_eq!(isolator_most(&curve, ms(2.0), ms(1000.0)), 64);
}
