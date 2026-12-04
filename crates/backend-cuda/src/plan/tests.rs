use std::collections::HashMap;

use voxasr_engine::layout::Layout;

use super::*;

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A row's state after a step on `input`; inputs differ per slot, so states do too.
fn stepped(state: u64, input: u64) -> u64 {
    mix(state ^ mix(input))
}

const START: u64 = 0x5ee0;

/// The engine's layout over random joins and leaves, each step applied to two
/// sets as the engine means them and to one set through `plan`; every live
/// slot's state, computed apart from both, must be found in each. The steps
/// whose copies depend on their order, a copy writing a row an earlier copy
/// in the step read, are counted.
fn check(seed: u64, slots: usize, rows: usize, max_span: usize, steps: usize) -> usize {
    let mut ordered = 0;
    let mut rng = seed;
    let mut next = |n: usize| -> usize {
        rng = mix(rng);
        (rng % n as u64) as usize
    };
    let mut layout = Layout::new(slots, rows, max_span);
    let garbage = |row: usize, set: usize| mix(0xdead ^ (row as u64) << 8 ^ set as u64);
    let mut two: HashMap<(usize, usize), u64> = HashMap::new();
    let mut one: Vec<u64> = (0..rows).map(|r| garbage(r, 2)).collect();
    let mut want: HashMap<usize, u64> = HashMap::new();
    let mut open = vec![false; slots];
    for k in 0..steps {
        match next(10) {
            0 => {
                let s = next(slots);
                layout.reset(s);
                want.remove(&s);
                open[s] = true;
            }
            1 => {
                let s = next(slots);
                layout.release(s);
                want.remove(&s);
                open[s] = false;
            }
            _ => {}
        }
        let step: Vec<usize> = (0..slots).filter(|&s| open[s] && next(3) > 0).collect();
        if step.is_empty() {
            continue;
        }
        let input: Vec<u64> = step
            .iter()
            .map(|&s| mix((s as u64) << 32 | k as u64))
            .collect();
        let runs = layout.plan(&step).unwrap();
        for (pos, &s) in step.iter().enumerate() {
            let base = want.get(&s).copied().unwrap_or(START);
            want.insert(s, stepped(base, input[pos]));
        }
        // Two sets, run by run, every row a run spans.
        for run in &runs {
            let (read, write) = (run.read, 1 - run.read);
            for &(src, set, dst) in &run.copies {
                let v = *two.get(&(src, set)).unwrap_or(&garbage(src, set));
                two.insert((dst, read), v);
            }
            for &row in &run.inits {
                two.insert((row, read), START);
            }
            for row in run.start..run.start + run.len {
                let input = run
                    .members
                    .iter()
                    .find(|&&(_, r)| r == row)
                    .map_or(0xb01e, |&(pos, _)| input[pos]);
                let v = *two.get(&(row, read)).unwrap_or(&garbage(row, read));
                two.insert((row, write), stepped(v, input));
            }
        }
        // One set, through the plan.
        let p = plan(&runs).unwrap();
        if p.copies
            .iter()
            .enumerate()
            .any(|(i, &(_, dst))| p.copies[..i].iter().any(|&(src, _)| src == dst))
        {
            ordered += 1;
        }
        for &(src, dst) in &p.copies {
            one[dst] = one[src];
        }
        for &row in &p.inits {
            one[row] = START;
        }
        assert_eq!(p.rows.len(), step.len(), "seed {seed} step {k}");
        for (pos, &row) in p.rows.iter().enumerate() {
            one[row] = stepped(one[row], input[pos]);
        }
        for (&s, &v) in &want {
            assert!(
                two.values().any(|&x| x == v),
                "seed {seed} step {k}: the two-set model lost slot {s}"
            );
            assert!(
                one.contains(&v),
                "seed {seed} step {k}: one set lost slot {s}; runs {runs:?}"
            );
        }
    }
    ordered
}

#[test]
fn one_set_holds_every_live_slot_as_two_sets_do() {
    let mut ordered = 0;
    for seed in 0..200 {
        ordered += check(seed, 12, 15, 6, 300);
        ordered += check(seed + 1000, 8, 8, 8, 300);
        ordered += check(seed + 2000, 24, 30, 30, 200);
    }
    // The layout moves a stray out of a run's way, then copies a member into
    // the row it left, so the order the plan keeps is under test.
    assert!(ordered > 0, "no step's copies depended on their order");
    eprintln!("{ordered} steps whose copies depend on their order");
}

/// What this backend is given, its spec saying `by_index`: the
/// engine's layout by index over random joins and leaves, each step applied
/// to one set through `plan`. Every live slot's state, computed apart, is in
/// the row the plan steps it in, which is the row of its first step, and no
/// step copies a row.
fn check_by_index(seed: u64, slots: usize, steps: usize) {
    let mut rng = seed;
    let mut next = |n: usize| -> usize {
        rng = mix(rng);
        (rng % n as u64) as usize
    };
    let mut layout = Layout::by_index(slots, slots);
    let mut one: Vec<u64> = (0..slots).map(|r| mix(0xdead ^ r as u64)).collect();
    let mut want: HashMap<usize, u64> = HashMap::new();
    let mut row_of: HashMap<usize, usize> = HashMap::new();
    let mut open = vec![false; slots];
    for k in 0..steps {
        match next(10) {
            0 => {
                let s = next(slots);
                layout.reset(s);
                want.remove(&s);
                row_of.remove(&s);
                open[s] = true;
            }
            1 => {
                let s = next(slots);
                layout.release(s);
                want.remove(&s);
                row_of.remove(&s);
                open[s] = false;
            }
            _ => {}
        }
        let step: Vec<usize> = (0..slots).filter(|&s| open[s] && next(3) > 0).collect();
        if step.is_empty() {
            continue;
        }
        let input: Vec<u64> = step
            .iter()
            .map(|&s| mix((s as u64) << 32 | k as u64))
            .collect();
        let runs = layout.plan(&step).unwrap();
        for (pos, &s) in step.iter().enumerate() {
            let base = want.get(&s).copied().unwrap_or(START);
            want.insert(s, stepped(base, input[pos]));
        }
        let p = plan(&runs).unwrap();
        assert!(p.copies.is_empty(), "seed {seed} step {k}: {runs:?}");
        for &row in &p.inits {
            one[row] = START;
        }
        assert_eq!(p.rows.len(), step.len(), "seed {seed} step {k}");
        for (pos, &row) in p.rows.iter().enumerate() {
            one[row] = stepped(one[row], input[pos]);
            assert_eq!(
                *row_of.entry(step[pos]).or_insert(row),
                row,
                "seed {seed} step {k}: slot {} moved",
                step[pos]
            );
        }
        for (&s, &v) in &want {
            assert_eq!(one[row_of[&s]], v, "seed {seed} step {k}: slot {s}");
        }
    }
}

#[test]
fn by_index_one_set_holds_every_live_slot_in_its_first_row_and_copies_nothing() {
    for seed in 0..200 {
        check_by_index(seed, 12, 300);
        check_by_index(seed + 1000, 24, 200);
    }
}

/// Two sets' result for `copies` into set `read`, from rows 0..4 holding
/// a different value in each set, against one set's through the plan.
fn two_sets_and_one(
    read: usize,
    copies: Vec<(usize, usize, usize)>,
) -> (Vec<u64>, Result<Vec<u64>, PlanError>) {
    let value = |row: usize, set: usize| (10 * row + set) as u64;
    let mut two: Vec<[u64; 2]> = (0..4).map(|r| [value(r, 0), value(r, 1)]).collect();
    for &(src, set, dst) in &copies {
        two[dst][read] = two[src][set];
    }
    let runs = vec![Run {
        start: 0,
        len: 1,
        read,
        members: vec![(0, 3)],
        copies,
        inits: vec![],
    }];
    // One set starts with each row's state in set `read`'s copy, the live one.
    let one = plan(&runs).map(|p| {
        let mut one: Vec<u64> = (0..4).map(|r| value(r, read)).collect();
        for &(src, dst) in &p.copies {
            one[dst] = one[src];
        }
        one
    });
    (two.iter().map(|r| r[read]).collect(), one)
}

#[test]
fn a_chain_or_swap_within_the_set_it_writes_is_what_two_sets_give() {
    // A to B, then B to C, the second reading what the first wrote.
    let (two, one) = two_sets_and_one(0, vec![(0, 0, 1), (1, 0, 2)]);
    assert_eq!(one.unwrap(), two);
    // A to B, then B to A, the same.
    let (two, one) = two_sets_and_one(1, vec![(0, 1, 1), (1, 1, 0)]);
    assert_eq!(one.unwrap(), two);
}

#[test]
fn a_chain_or_swap_reading_the_other_set_is_refused() {
    // B's second copy reads the set the first did not write: one set has only
    // what the first wrote there.
    for copies in [vec![(0, 1, 1), (1, 1, 2)], vec![(0, 1, 1), (1, 1, 0)]] {
        let (_, one) = two_sets_and_one(0, copies.clone());
        assert!(
            matches!(
                one,
                Err(PlanError::OtherSet {
                    row: 1,
                    read: 1,
                    written: 0
                })
            ),
            "{copies:?}: {one:?}"
        );
    }
}

#[test]
fn copies_keep_the_engines_order_and_starting_states_come_after() {
    let runs = vec![
        Run {
            start: 4,
            len: 2,
            read: 0,
            members: vec![(0, 4), (2, 5)],
            // A stray in row 4 moves to row 9, then a copy reads it there.
            copies: vec![(4, 1, 9), (9, 0, 4)],
            inits: vec![],
        },
        Run {
            start: 7,
            len: 1,
            read: 1,
            members: vec![(1, 7)],
            copies: vec![],
            inits: vec![7],
        },
    ];
    let p = plan(&runs).unwrap();
    assert_eq!(p.copies, [(4, 9), (9, 4)]);
    assert_eq!((p.inits, p.rows), (vec![7], vec![4, 7, 5]));
}

#[test]
fn a_copy_within_its_own_row_is_no_copy() {
    let runs = vec![Run {
        start: 0,
        len: 1,
        read: 1,
        members: vec![(0, 0)],
        copies: vec![(0, 0, 0)],
        inits: vec![],
    }];
    assert!(plan(&runs).unwrap().copies.is_empty());
}

#[test]
fn a_copy_reading_a_row_written_in_the_other_set_is_refused() {
    let runs = vec![Run {
        start: 0,
        len: 2,
        read: 0,
        members: vec![(0, 0), (1, 1)],
        // Two sets swap these; one set would copy row 1's state into both.
        copies: vec![(1, 1, 0), (0, 1, 1)],
        inits: vec![],
    }];
    assert_eq!(
        plan(&runs),
        Err(PlanError::OtherSet {
            row: 0,
            read: 1,
            written: 0
        })
    );
}

#[test]
fn a_step_that_misplaces_a_member_or_writes_a_row_twice_is_refused() {
    let run = |members: Vec<(usize, usize)>, copies| Run {
        start: 0,
        len: 4,
        read: 0,
        members,
        copies,
        inits: vec![],
    };
    assert_eq!(
        plan(&[run(vec![(0, 0), (0, 1)], vec![])]),
        Err(PlanError::Twice(0))
    );
    assert_eq!(
        plan(&[run(vec![(0, 0), (2, 1)], vec![])]),
        Err(PlanError::Missing(1))
    );
    assert_eq!(
        plan(&[run(vec![(0, 0)], vec![(1, 0, 0), (2, 0, 0)])]),
        Err(PlanError::WrittenTwice(0))
    );
}
