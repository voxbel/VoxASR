use super::*;
use crate::isolator::stream::FRAMES;
use crate::isolator::stream::{CROSSFADE, WINDOW};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

#[test]
fn rows_are_held_once_and_a_freed_row_is_taken_again_lowest_first() {
    let mut rows = Rows::new(4);
    assert_eq!(
        (rows.take(), rows.take(), rows.take()),
        (Some(0), Some(1), Some(2))
    );
    assert!(rows.free(1));
    assert!(!rows.free(1), "a row freed twice");
    assert!(!rows.free(9), "a row past the slab");
    assert_eq!(rows.take(), Some(1));
    assert_eq!(rows.take(), Some(3));
    assert_eq!(rows.take(), None, "a full slab");
    assert_eq!(rows.held(), 4);
}

/// A stream of the simulation: its row and the frames it has computed.
struct Live {
    row: usize,
    frames: u64,
}

/// Streams joining and leaving at random over `ticks` ticks, each stepping FRAMES frames a tick once joined, as
/// 960-sample pushes give them; every step's plan checked against each member's own schedule.
fn simulate(windows: bool, seed: u64, ticks: usize) -> (usize, usize, usize) {
    let mut rng = Lcg(seed);
    let mut rows = Rows::new(16);
    let mut live: Vec<Live> = Vec::new();
    let (mut seconds, mut starts, mut swaps) = (0, 0, 0);
    for _ in 0..ticks {
        if rng.next().is_multiple_of(7)
            && let Some(row) = rows.take()
        {
            live.push(Live { row, frames: 0 });
        }
        if !live.is_empty() && rng.next().is_multiple_of(11) {
            let i = (rng.next() as usize) % live.len();
            assert!(rows.free(live.remove(i).row));
        }
        // A plain stream holds 800 frames; it leaves before.
        live.retain(|s| windows || s.frames + FRAMES as u64 <= 800 || !rows.free(s.row));
        let members: Vec<Member> = live
            .iter()
            .map(|s| Member {
                row: s.row,
                first: s.frames,
            })
            .collect();
        let p = plan(&members, FRAMES, windows);
        let mains = members.len();
        assert_eq!(p.lanes.len(), mains + p.blends.len());
        for (i, m) in members.iter().enumerate() {
            let a = at(m.first, windows);
            assert_eq!(
                p.lanes[i],
                Lane {
                    member: i,
                    row: m.row,
                    second: false,
                    age: a.main_age
                },
                "{m:?}"
            );
            let blend = p.blends.iter().find(|b| b.0 == i);
            match (a.second, blend) {
                (Some((age, _)), Some(&(main, second, w))) => {
                    assert_eq!(main, i);
                    assert_eq!(
                        p.lanes[second],
                        Lane {
                            member: i,
                            row: m.row,
                            second: true,
                            age
                        }
                    );
                    for (f, wf) in w.iter().enumerate() {
                        let want = if f < FRAMES {
                            at(m.first + f as u64, windows).second.map(|(_, w)| w)
                        } else {
                            Some(0.0)
                        };
                        assert_eq!(Some(*wf), want, "{m:?} {f}");
                    }
                    assert_eq!(p.starts.contains(&m.row), age == 0, "{m:?}");
                    seconds += 1;
                    starts += usize::from(age == 0);
                }
                (None, None) => assert!(!p.starts.contains(&m.row)),
                other => panic!("{m:?}: {other:?}"),
            }
            let swap = windows && at(m.first + FRAMES as u64 - 1, true).swap_after;
            assert_eq!(p.swaps.contains(&m.row), swap, "{m:?}");
            swaps += usize::from(swap);
        }
        // The second lanes follow every main lane, in the members' order.
        let order: Vec<usize> = p.lanes[mains..].iter().map(|l| l.member).collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]), "{order:?}");
        for s in &mut live {
            s.frames += FRAMES as u64;
        }
    }
    (seconds, starts, swaps)
}

#[test]
fn each_streams_lanes_in_a_batch_are_its_own_schedule_through_joins_and_leaves() {
    for seed in 1..=8 {
        let (seconds, starts, swaps) = simulate(true, seed, 4000);
        // The run reaches every kind of step: second lanes, their starts and swaps.
        assert!(
            seconds > 0 && starts > 0 && swaps > 0,
            "seed {seed}: {seconds} {starts} {swaps}"
        );
    }
}

#[test]
fn a_plain_batch_has_no_second_lanes() {
    for seed in 1..=4 {
        assert_eq!(simulate(false, seed, 2000), (0, 0, 0));
    }
}

#[test]
fn streams_at_different_window_phases_share_one_step() {
    // One stream mid-window, one starting its crossfade, one ending its window, one just joined.
    let members = [
        Member { row: 0, first: 100 },
        Member {
            row: 1,
            first: WINDOW - CROSSFADE,
        },
        Member {
            row: 2,
            first: 2 * WINDOW - 2,
        },
        Member { row: 3, first: 0 },
    ];
    let p = plan(&members, FRAMES, true);
    assert_eq!(p.lanes.len(), 6);
    assert_eq!(p.starts, vec![1]);
    assert_eq!(p.swaps, vec![2]);
    assert_eq!(
        p.lanes[4],
        Lane {
            member: 1,
            row: 1,
            second: true,
            age: 0
        }
    );
    assert_eq!(
        p.lanes[5],
        Lane {
            member: 2,
            row: 2,
            second: true,
            age: (CROSSFADE - 2) as usize
        }
    );
    assert_eq!(p.blends[1].2, [199.0 / 200.0, 1.0, 0.0, 0.0]);
}

#[test]
fn a_bucket_holds_its_count_one_or_a_multiple_of_the_spacing_or_the_most() {
    use crate::backend::SPACING;
    for most in [1, 3, 16, 64, 100, 257] {
        for n in 1..=most {
            let b = bucket(n, most);
            assert!(b >= n && b <= most, "{n} of at most {most}: bucket {b}");
            assert!(
                b == 1 || b.is_multiple_of(SPACING) || b == most,
                "{n} of at most {most}: bucket {b}"
            );
            assert!(
                b < n + SPACING,
                "{n} of at most {most}: bucket {b}, a spacing or more past the count"
            );
        }
    }
}

#[test]
fn a_bucket_of_one_or_none_is_its_count() {
    for most in [1, 3, 16, 64, 100, 257] {
        assert_eq!(bucket(1, most), 1, "one of at most {most}");
        assert_eq!(bucket(0, most), 0, "none of at most {most}");
    }
}

/// A step's members in a crossfade and out of one, at different frames.
fn crossfading_step() -> (Vec<Member>, Vec<u64>, Plan) {
    let members = vec![
        Member { row: 3, first: 0 },
        Member {
            row: 0,
            first: WINDOW - CROSSFADE,
        },
        Member {
            row: 5,
            first: 1000,
        },
    ];
    let totals = vec![960, 200_000, 500_000];
    let p = plan(&members, FRAMES, true);
    assert!(p.lanes.len() > members.len(), "the step has a second lane");
    (members, totals, p)
}

#[test]
fn a_steps_tables_name_each_lane_and_stream_by_its_own_row() {
    let (members, totals, p) = crossfading_step();
    let t = tables(
        &members,
        &totals,
        &p,
        FRAMES,
        8,
        members.len(),
        p.lanes.len(),
    );
    for (i, me) in members.iter().enumerate() {
        let f = t.frames[i];
        assert_eq!((f.row, f.count), (me.row as i32, FRAMES as i32));
        assert_eq!(f.first, me.first as i64 * HOP as i64 - (N_FFT / 2) as i64);
        assert_eq!(f.total, totals[i] as i64);
        assert_eq!(
            (t.ring[i].row, t.ring[i].first),
            (me.row as i32, me.first as i64)
        );
    }
    for (l, lr) in p.lanes.iter().zip(&t.lanes) {
        assert_eq!(lr.hist, l.row as i32);
        assert_eq!(lr.fade, i32::from(l.second));
        assert_eq!(
            lr.slots,
            if l.second { FADE_SLOTS } else { MAIN_SLOTS } as i32
        );
        assert_eq!(lr.first, l.age as i32);
        assert_eq!(lr.state, (2 * l.row + usize::from(l.second)) as i32);
        assert_eq!(lr.stream, l.member as i32);
    }
    for (i, b) in t.blends.iter().enumerate() {
        assert_eq!(b.main, i as i32);
        match p.blends.iter().find(|x| x.0 == i) {
            Some(&(_, second, w)) => assert_eq!((b.second, b.w), (second as i32, w)),
            None => assert_eq!(b.second, -1),
        }
    }
}

#[test]
fn a_padded_steps_extra_rows_read_and_write_only_the_scratch_row_and_the_real_ones_are_unchanged() {
    let (members, totals, p) = crossfading_step();
    let (n, nl, scratch) = (members.len(), p.lanes.len(), 8);
    let exact = tables(&members, &totals, &p, FRAMES, scratch, n, nl);
    for (bm, bl) in [(n, 8), (4, nl), (4, 8), (8, 16)] {
        let t = tables(&members, &totals, &p, FRAMES, scratch, bm, bl);
        assert_eq!(
            (t.frames.len(), t.ring.len(), t.blends.len(), t.lanes.len()),
            (bm, bm, bm, bl)
        );
        assert_eq!(
            (&t.frames[..n], &t.ring[..n], &t.blends[..n]),
            (&exact.frames[..], &exact.ring[..], &exact.blends[..])
        );
        assert_eq!(&t.lanes[..nl], &exact.lanes[..]);
        for f in t.frames[n..].iter().chain(&t.ring[n..]) {
            assert_eq!(
                (f.row, f.total),
                (scratch as i32, 0),
                "{bm} {bl}: a padding stream {f:?}"
            );
        }
        for l in &t.lanes[nl..] {
            assert_eq!(
                (l.hist, l.state, l.fade),
                (scratch as i32, 2 * scratch as i32, 0),
                "{bm} {bl}: {l:?}"
            );
            assert!((0..bm as i32).contains(&l.stream), "{bm} {bl}: {l:?}");
        }
        for b in &t.blends[n..] {
            assert_eq!(b.second, -1, "{bm} {bl}: {b:?}");
            assert!((0..bl as i32).contains(&b.main), "{bm} {bl}: {b:?}");
            assert!(
                b.main as usize >= nl
                    || t.lanes[b.main as usize].hist == scratch as i32
                    || bl == nl,
                "{bm} {bl}: a padding stream blends a real lane while a padding lane is free: {b:?}"
            );
        }
    }
}

/// Worked by hand at SPACING 8: members' buckets of 8 rows are 1 and 8, lanes' buckets of 16 are 1, 8 and 16.
#[test]
fn keys_cover_every_lanes_bucket_a_crossfade_reaches() {
    let at = |bm: usize, bls: &[usize]| -> Vec<(usize, usize, usize)> {
        let mut v: Vec<_> = (1..=4)
            .flat_map(|c| bls.iter().map(move |&bl| (c, bm, bl)))
            .collect();
        v.sort_unstable();
        v
    };
    // One member, a lane or two.
    assert_eq!(keys(8, 4, true, 1), at(1, &[1, 8]));
    // Two to eight members, two to sixteen lanes.
    assert_eq!(keys(8, 4, true, 3), at(8, &[8, 16]));
    assert_eq!(keys(8, 4, true, 8), at(8, &[8, 16]));
    // Past the capacity is the capacity's bucket.
    assert_eq!(keys(8, 4, true, 20), at(8, &[8, 16]));
    // Without windows, no second lane.
    assert_eq!(keys(8, 4, false, 3), at(8, &[8]));
    assert_eq!(keys(8, 2, false, 1), vec![(1, 1, 1), (2, 1, 1)]);
    // At 24 rows the members' bucket 16 (9 to 16 members) reaches lanes' buckets 16 to 32.
    assert_eq!(keys(24, 4, true, 12), at(16, &[16, 24, 32]));
}
