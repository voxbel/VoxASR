use super::*;
use crate::ENGLISH_CACHE;

/// The encoder's 24 layers and greedy search's 2 LSTM layers of 640, at
/// right context `right`, its attention core in fp16 at 80 ms (R=0) as the
/// package's graph has it.
fn nemotron(right: usize) -> Layout {
    let core = if right == 0 { Core::Fp16 } else { Core::Fp8 };
    Layout::new(
        24,
        640,
        2,
        Shape::of_right(right, ENGLISH_CACHE).with_core(core),
    )
}

#[test]
fn a_row_is_the_rings_heads_and_greedy_state_a_row_holds() {
    // (right, the K and V rings' slots, the convolution ring's, MB a row).
    for (right, frames, slots, mb) in [
        (0, 71, 9, 7.4..7.5),
        (1, 72, 10, 3.8..4.1),
        (6, 77, 15, 4.5..4.6),
        (13, 84, 22, 5.2..5.3),
    ] {
        let l = nemotron(right);
        // 24 layers of two rings of FRAMES x 1,024 (FP8, or fp16 at 80 ms)
        // and an fp16 ring of CONV_SLOTS x 1,024, three i32s, and five f32
        // vectors of 640, each part aligned.
        let kv = if right == 0 { 2 } else { 1 };
        let exact = 24 * (2 * frames * 1024 * kv + slots * 1024 * 2) + 3 * 4 + 5 * 640 * 4;
        assert!(
            l.row >= exact && l.row < exact + 4 * ALIGN,
            "R={right}: {} for {exact}",
            l.row
        );
        // About 3.9 MB a row at 160 ms.
        assert!(mb.contains(&(l.row as f64 / 1e6)), "R={right}: {}", l.row);
    }
}

#[test]
fn a_rows_parts_are_aligned_and_apart() {
    for right in [0, 1, 6, 13] {
        let (l, s) = (nemotron(right), Shape::of_right(right, ENGLISH_CACHE));
        let kv = if right == 0 { 2 } else { 1 };
        for at in [
            l.v,
            l.conv,
            l.layer,
            l.meta,
            l.greedy,
            l.h(0),
            l.c(0),
            l.row,
        ] {
            assert_eq!(at % 16, 0, "{at} in {l:?}");
        }
        assert!(l.v >= s.frames() * D * kv && l.conv >= l.v + s.frames() * D * kv);
        assert!(l.layer >= l.conv + s.conv_slots() * D * 2);
        assert!(l.meta >= l.layers * l.layer && l.greedy >= l.meta + 12);
        // g, then each layer's h, then each layer's c, as the package's
        // init_state.bin and greedy search's state take them.
        assert_eq!(
            [l.greedy, l.h(0), l.h(1), l.c(0), l.c(1)],
            [0, 1, 2, 3, 4].map(|k| l.greedy + k * 640 * 4)
        );
        assert!(l.c(1) + 640 * 4 <= l.row);
    }
}

#[test]
fn the_slab_holds_the_scratch_and_starting_rows_and_the_rows_that_fit() {
    let l = nemotron(1);
    let slab = |rows| Slab::new(rows, &[l]);
    assert_eq!(slab(0).bytes(), 2 * l.row as u64);
    assert_eq!((slab(184).scratch(0), slab(184).start(0)), (184, 185));
    for rows in [0, 1, 184, 3600] {
        assert_eq!(slab(0).rows_that_fit(slab(rows).bytes()), rows);
        assert_eq!(
            slab(0).rows_that_fit(slab(rows).bytes() + l.row as u64 - 1),
            rows
        );
    }
    assert_eq!(slab(0).rows_that_fit(slab(184).bytes() - 1), 183);
    assert_eq!(slab(0).rows_that_fit(l.row as u64), 0);
    // 2,880 streams with their spare rows: about 14 GB.
    assert!((13e9..15e9).contains(&(slab(3600).bytes() as f64)));
}

/// Groups share one row space, every row the
/// largest group's, each group's layout inside it, as alone.
#[test]
fn one_slab_takes_the_largest_groups_row_and_each_layout_lies_in_it_as_alone() {
    let alone: Vec<Layout> = [1, 6, 0, 13].map(nemotron).to_vec();
    let slab = Slab::new(100, &alone);
    // 80 ms (R=0, fp16 rings) is the widest, third in the groups' order.
    assert_eq!((slab.row, slab.widest()), (alone[2].used, 2));
    for (l, a) in slab.layouts.iter().zip(&alone) {
        assert_eq!(l.row, slab.row);
        assert_eq!(*l, a.within(slab.row));
        assert_eq!(
            (l.used, l.v, l.conv, l.layer, l.meta, l.greedy),
            (a.used, a.v, a.conv, a.layer, a.meta, a.greedy)
        );
        assert!(l.c(1) + 640 * 4 <= l.used && l.used <= l.row);
    }
    let extra: Vec<usize> = (0..4)
        .flat_map(|g| [slab.scratch(g), slab.start(g)])
        .collect();
    let mut sorted = extra.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (100..108).collect::<Vec<_>>(), "{extra:?}");
    assert_eq!(slab.bytes(), 108 * slab.row as u64);
    assert_eq!(slab.rows_that_fit(slab.bytes()), 100);
    // Without 80 ms, 1120 ms's rings set the row.
    let three = Slab::new(100, &[alone[0], alone[1], alone[3]]);
    assert_eq!((three.row, three.widest()), (alone[3].used, 2));
}

#[test]
#[should_panic(expected = "holds no layout")]
fn a_layout_is_not_put_in_a_row_smaller_than_it() {
    let l = nemotron(13);
    let _ = l.within(l.used - 1);
}

/// In fp16 every lookahead's rings are fp16, so a row grows with its frames:
/// 1120 ms's is the widest, where in FP8 80 ms's
/// fp16 rings make its the widest.
#[test]
fn in_fp16_a_row_grows_with_its_lookahead() {
    let rows: Vec<usize> = [0, 1, 6, 13]
        .into_iter()
        .map(|right| {
            Layout::new(
                24,
                640,
                2,
                Shape::of_right(right, ENGLISH_CACHE).with_core(Core::Fp16),
            )
            .row
        })
        .collect();
    assert!(rows.windows(2).all(|w| w[0] < w[1]), "{rows:?}");
    let fp8 = |right| nemotron(right).row;
    assert!(
        (1..4).all(|i| fp8([0, 1, 6, 13][i]) < fp8(0)),
        "FP8: 80 ms's is the widest"
    );
}
