//! Lookahead groups in one cuda backend: streams of every lookahead in one
//! server equal each alone, a row one group left holds nothing of it for
//! another, the weights are held once, and start-up names the group that
//! does not fit, in each precision.

use cudarc::driver::result::mem_get_info;
use cudarc::driver::{CudaContext, sys};

use super::*;

/// `all` as the package has them, the order the engine sees the groups in.
fn package_order(all: &[u32]) -> Vec<u32> {
    crate::LOOKAHEADS_MS
        .iter()
        .copied()
        .filter(|ms| all.contains(ms))
        .collect()
}

/// `all` in an order to load them in that leaves none where the package has
/// it: the package's order turned by one, which with all four has the
/// default first, as the server asks. Loaded in the package's order, a
/// backend's mapping from load order to group is the identity.
fn load_order(all: &[u32]) -> Vec<u32> {
    let mut order = package_order(all);
    order.rotate_left(1);
    order
}

fn ms_of(spec: &BackendSpec) -> Vec<u32> {
    spec.groups.iter().map(|g| g.lookahead_ms).collect()
}

/// A backend of `lookaheads`, each group's buckets in the range of this
/// card's table that holds 8 rows, so its steps run the algorithms a
/// backend of its lookahead alone runs (`one_range`). Its steps stop at the
/// smallest of those ranges' tops: a table whose first range ends below a
/// step's rows (the L4's at 160 ms, at 16) leaves no bucket for the step.
fn groups_options(lookaheads: &[u32], precision: Precision, rows: usize, span: usize) -> Options {
    let buckets: Vec<(u32, Vec<usize>)> = lookaheads
        .iter()
        .map(|&ms| (ms, one_range(ms, precision).unwrap()))
        .collect();
    let top = buckets.iter().filter_map(|(_, b)| b.last().copied()).min();
    Options {
        lookaheads: lookaheads.to_vec(),
        buckets,
        max_step_rows: top.filter(|&t| t < span),
        ..cuda_options(lookaheads[0], precision, rows, span, None)
    }
}

/// A backend of `lookaheads` at their own buckets, to their tables' tops.
fn plain_options(lookaheads: &[u32], precision: Precision, rows: usize, span: usize) -> Options {
    Options {
        lookaheads: lookaheads.to_vec(),
        ..cuda_options(lookaheads[0], precision, rows, span, None)
    }
}

/// The last top of this card's table at `ms` in `precision`: the most rows
/// one of that group's steps runs.
fn top_of(ms: u32, precision: Precision) -> usize {
    *super::super::tops(&Ranges::of(&super::super::device().0, ms, precision).unwrap())
        .last()
        .unwrap()
}

/// The lookahead whose rows are widest in `precision` among `all`: 80 ms's
/// fp16 core and rings in FP8, where the others' rings are FP8; in fp16,
/// where every ring is fp16, the most frames.
fn widest(all: &[u32], precision: Precision) -> u32 {
    match precision {
        Precision::Fp8 if all.contains(&80) => 80,
        _ => *all.iter().max().expect("a lookahead"),
    }
}

fn free() -> u64 {
    mem_get_info().unwrap().0 as u64
}

/// Hands back to the card what the stream-ordered allocator's pool and the
/// graphs' memory pool keep of what dropped backends freed, so `free` counts
/// it: a later backend would take it from the pools, and the card's free
/// memory would not move.
fn trim(ctx: &CudaContext) {
    ctx.synchronize().unwrap();
    let mut pool = std::mem::MaybeUninit::uninit();
    // SAFETY: the device is the context's, and the pool its default one.
    unsafe {
        sys::cuDeviceGetDefaultMemPool(pool.as_mut_ptr(), ctx.cu_device())
            .result()
            .unwrap();
        sys::cuMemPoolTrimTo(pool.assume_init(), 0)
            .result()
            .unwrap();
        sys::cuDeviceGraphMemTrim(ctx.cu_device()).result().unwrap();
    }
}

/// Every clip at every lookahead in one backend, staggered so a tick steps
/// several groups and a group's steps several members: each stream's
/// tokens are its tokens alone, in a backend of its lookahead only.
#[test]
fn streams_of_every_lookahead_in_one_backend_equal_each_alone() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let (package, clips) = (package(), clips());
        let all = super::super::lookaheads();
        let order = load_order(&all);
        let (mut at, mut streams) = (Vec::new(), Vec::new());
        for (k, &ms) in all.iter().enumerate() {
            for (j, (_, audio)) in clips.iter().enumerate() {
                at.push(ms);
                streams.push((k + 3 * j, &audio[..]));
            }
        }
        let slots = streams.len();
        let together = run_at(&package.model(), &at, &streams, slots, |rows, span| {
            CudaBackend::new(&package, &groups_options(&order, precision, rows, span)).unwrap()
        });
        for (i, got) in together.iter().enumerate() {
            let (ms, id) = (at[i], &clips[i % clips.len()].0);
            assert!(got.len() > 10, "{ms} ms, {id}: {} tokens", got.len());
            // On as many slots, so its steps stop where the group's do.
            let alone = run_with(
                &package.model(),
                ms,
                &[(0, streams[i].1)],
                slots,
                |rows, span| {
                    CudaBackend::new(&package, &groups_options(&[ms], precision, rows, span))
                        .unwrap()
                },
            )
            .remove(0);
            assert_eq!(got, &alone, "{ms} ms, {id}");
        }
    }
}

/// Each clip in two halves on two slots, the halves' lookaheads in turn, so
/// a row one group's stream left is another's next: each half's tokens are
/// its tokens alone.
#[test]
fn halves_of_every_lookahead_joining_and_leaving_two_slots_equal_each_alone() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let (package, clips) = (package(), clips());
        let all = super::super::lookaheads();
        let order = load_order(&all);
        let streams = joining_and_leaving(&clips, 2);
        let at: Vec<u32> = (0..streams.len()).map(|k| all[k % all.len()]).collect();
        let together = run_at(&package.model(), &at, &streams, 2, |rows, span| {
            CudaBackend::new(&package, &groups_options(&order, precision, rows, span)).unwrap()
        });
        for (k, ((_, h), got)) in streams.iter().zip(&together).enumerate() {
            let alone = cuda_run(
                &package,
                at[k],
                precision,
                &[(0, h)],
                2,
                one_range(at[k], precision),
            )
            .remove(0);
            assert_eq!(got, &alone, "half {k}, {} ms", at[k]);
        }
    }
}

/// Where byte `at` of a row of `l` is, past its layout too.
fn place(l: &voxasr_backend_cuda::state::Layout, at: usize) -> String {
    if at >= l.used {
        format!("past the layout, byte {}", at - l.used)
    } else {
        part(l, at)
    }
}

/// A row the widest group's stream left (80 ms in FP8, 1120 ms in fp16),
/// then taken by a 560 ms stream, and again by a 160 ms one: each stream's
/// state, the whole row, and its tokens are step for step those of the same
/// stream on a row no stream used, in a backend of the same groups. The
/// widest group's stream leaves bytes past the smaller groups' layouts.
#[test]
fn a_row_the_widest_groups_stream_left_steps_as_a_fresh_row_at_560_and_160_ms() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let package = package();
        let wide = widest(&[80, 1120], precision);
        let all = load_order(&[wide, 160, 560]);
        let rows = 8;
        let new =
            || CudaBackend::new(&package, &groups_options(&all, precision, rows, rows)).unwrap();
        let (mut used, mut fresh) = (new(), new());
        let spec = used.spec().clone();
        let group = |ms: u32| {
            spec.groups
                .iter()
                .position(|g| g.lookahead_ms == ms)
                .unwrap()
        };
        let per = |g: usize| spec.n_mels * spec.groups[g].framing.window();
        let per_tok = |g: usize| spec.groups[g].framing.frames() * spec.symbols;
        let mut seed = 11u64;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 33) % 2001) as f32 / 200.0 - 5.0
                })
                .collect()
        };
        let run = |row: usize, init: bool| Run {
            start: 0,
            len: rows,
            read: 0,
            members: vec![(0, row)],
            copies: vec![],
            inits: if init { vec![row] } else { vec![] },
        };
        let gw = group(wide);
        for ms in [560, 160] {
            for k in 0..8 {
                let mut t = vec![spec.blank; per_tok(gw)];
                used.step(gw, &[run(7, k == 0)], &[], &noise(per(gw)), &mut t)
                    .unwrap();
            }
            let (g, l) = (group(ms), *used.layout(group(ms)));
            assert!(
                used.state_row(7).unwrap()[l.used..].iter().any(|&b| b != 0),
                "the {wide} ms stream left nothing past the {ms} ms layout"
            );
            for k in 0..6 {
                let x = noise(per(g));
                let (mut a, mut b) = (vec![spec.blank; per_tok(g)], vec![spec.blank; per_tok(g)]);
                used.step(g, &[run(7, k == 0)], &[], &x, &mut a).unwrap();
                fresh.step(g, &[run(5, k == 0)], &[], &x, &mut b).unwrap();
                let (u, f) = (used.state_row(7).unwrap(), fresh.state_row(5).unwrap());
                if let Some(first) = u.iter().zip(&f).position(|(x, y)| x != y) {
                    let n = u.iter().zip(&f).filter(|(x, y)| x != y).count();
                    panic!(
                        "{ms} ms in {precision}, step {k}: {n} bytes differ from a fresh row's, the first {}",
                        place(&l, first)
                    );
                }
                assert_eq!(a, b, "{ms} ms in {precision}, step {k}'s tokens");
            }
        }
    }
}

/// One copy of the weights for four groups as for one, and the
/// start-up order, the default first. Each group is built to its table's
/// top, so each holds its graphs, hundreds of MiB: at a few rows a later
/// group takes a few MiB, under what a card's free memory can tell apart,
/// and an L4 ran out in the first group with 8 MiB less than the four took.
/// With half the largest later group's bytes less room than the four take,
/// start-up names a group after the first with every group before it
/// loaded (an L4's 80 ms group in fp16 took no MiB of its own); with
/// room for half the first, the first with none loaded; and then the card
/// still starts all four. Which later group runs out is the allocator's: a
/// group's load takes more for a moment than it keeps, and an RTX PRO 6000
/// ran out in the third of four 16 MiB short of what the four took.
#[test]
fn the_weights_are_held_once_and_start_up_names_the_group_that_does_not_fit() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let package = package();
        let all = load_order(&super::super::lookaheads());
        assert!(all.len() > 1, "VOXASR_LOOKAHEADS names one lookahead");
        // Rows past every table's top, so each group's steps go to its own.
        let rows = all.iter().map(|&ms| top_of(ms, precision)).max().unwrap() + 16;
        // The card's memory is asked for on this thread's context.
        let (ctx, stream) = super::super::device();
        let four = CudaBackend::new(&package, &plain_options(&all, precision, rows, rows)).unwrap();
        let one =
            CudaBackend::new(&package, &plain_options(&all[..1], precision, rows, rows)).unwrap();
        assert_eq!(four.weight_bytes(), one.weight_bytes());
        assert!(
            four.weight_bytes() > 500 << 20,
            "{} bytes of weights",
            four.weight_bytes()
        );
        drop((four, one));
        trim(&ctx);
        // What a second backend in the process takes: the first's also loads
        // what stays loaded once it is gone (cuBLASLt's own kernels among it).
        let before = free();
        let four = CudaBackend::new(&package, &plain_options(&all, precision, rows, rows)).unwrap();
        let took = before - free();
        let loaded = four.group_bytes().to_vec();
        eprintln!(
            "{all:?}: {} MiB in all, {} MiB of weights, {} MiB of slab, by group {:?} MiB",
            took >> 20,
            four.weight_bytes() >> 20,
            four.rows().bytes() >> 20,
            loaded
                .iter()
                .map(|(ms, b)| (*ms, b >> 20))
                .collect::<Vec<_>>()
        );
        let groups: u64 = loaded.iter().map(|g| g.1).sum();
        let shared = took - four.rows().bytes() - groups;
        let ahead = four.rows().bytes() + shared;
        drop(four);
        trim(&ctx);
        let later = loaded[1..].iter().map(|g| g.1).max().unwrap();
        assert!(
            later >= 8 << 20,
            "{loaded:?}: no later group takes enough of its own to be told apart from the free memory's grain"
        );
        for (room, first) in [(took - later / 2, false), (ahead + loaded[0].1 / 2, true)] {
            let hog = stream
                .alloc_zeros::<u8>(free().checked_sub(room).expect("the room is free") as usize)
                .expect("the card's memory but the room");
            let e = CudaBackend::new(&package, &plain_options(&all, precision, rows, rows))
                .err()
                .expect("four groups in less room than they take");
            eprintln!("{} MiB of room: {e}", room >> 20);
            match &e {
                Error::NoRoom {
                    failed: ms,
                    loaded,
                    rest,
                    ..
                } => {
                    let k = all.iter().position(|a| a == ms).expect("a group asked");
                    assert_eq!(k == 0, first, "{e}");
                    assert_eq!(
                        loaded.iter().map(|g| g.0).collect::<Vec<_>>(),
                        all[..k],
                        "{e}"
                    );
                    assert_eq!(&rest[..], &all[k..], "{e}");
                }
                e => panic!("not the group that does not fit: {e}"),
            }
            drop(hog);
            trim(&ctx);
        }
        CudaBackend::new(&package, &plain_options(&all, precision, rows, rows)).unwrap();
    }
}

/// A step's padding rows run on its own group's scratch row, and leave the
/// other groups' as they were: another group's bytes there could give a
/// padding row ring heads past its own rings.
#[test]
fn padding_rows_run_on_their_own_groups_scratch_row() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let package = package();
        let all = load_order(&[80, 160, 560]);
        let rows = 8;
        let mut b =
            CudaBackend::new(&package, &plain_options(&all, precision, rows, rows)).unwrap();
        let spec = b.spec().clone();
        let slab = b.rows().clone();
        let scratch = |b: &mut CudaBackend| -> Vec<Vec<u8>> {
            (0..spec.groups.len())
                .map(|g| b.state_row(slab.scratch(g)).unwrap())
                .collect()
        };
        for (g, ms) in ms_of(&spec).into_iter().enumerate() {
            let before = scratch(&mut b);
            let per = spec.n_mels * spec.groups[g].framing.window();
            let per_tok = spec.groups[g].framing.frames() * spec.symbols;
            // Two members in a bucket of more: the rest are padding rows.
            assert!(b.buckets(g).iter().any(|&n| n > 2), "{:?}", b.buckets(g));
            let run = Run {
                start: 0,
                len: rows,
                read: 0,
                members: vec![(0, 3), (1, 4)],
                copies: vec![],
                inits: vec![3, 4],
            };
            let mut t = vec![spec.blank; 2 * per_tok];
            b.step(g, &[run], &[], &vec![0.4f32; 2 * per], &mut t)
                .unwrap();
            let after = scratch(&mut b);
            for (k, (x, y)) in before.iter().zip(&after).enumerate() {
                assert_eq!(
                    x != y,
                    k == g,
                    "a step of group {g} ({ms} ms) {} group {k}'s scratch row",
                    if x == y { "left" } else { "wrote" }
                );
            }
        }
    }
}

/// The slab's refusal names the row's size and the group whose rows set it,
/// wherever it is in the order loaded (`widest`).
#[test]
fn rows_past_the_cards_memory_name_the_group_whose_rows_set_their_size() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let package = package();
        let all = load_order(&super::super::lookaheads());
        let rows = (1usize << 40) / (4 << 20);
        let e = CudaBackend::new(&package, &plain_options(&all, precision, rows, 64))
            .err()
            .expect("1 TiB of state rows fit on the card");
        eprintln!("{e}");
        let wide = widest(&all, precision);
        assert!(
            matches!(e, Error::Rows { rows: r, widest: w, .. } if r == rows && w == wide),
            "{e}"
        );
    }
}

/// Each group's step cap is its own table's last top on this card, and the
/// backend's span their largest: the engine caps every group at the span,
/// so a group whose table ends lower is held to it by its own cap alone.
/// The groups are in the package's order whatever order they loaded in.
/// The spec says the backend takes a step's members as row indices, which
/// is what keeps the engine from moving a row for it (`BackendSpec::by_index`
/// in crates/engine/src/backend.rs).
#[test]
fn each_groups_step_cap_is_its_own_tables_last_top() {
    for precision in super::super::precisions() {
        eprintln!("in {precision}");
        let package = package();
        let all = super::super::lookaheads();
        let order = load_order(&all);
        let span = all.iter().map(|&ms| top_of(ms, precision)).max().unwrap();
        // The server's rows are past its span, and its span here past every top.
        let rows = span + 16;
        let b = CudaBackend::new(&package, &plain_options(&order, precision, rows, rows)).unwrap();
        let spec = b.spec();
        let caps: Vec<(u32, Option<usize>)> = spec
            .groups
            .iter()
            .map(|g| (g.lookahead_ms, g.max_step_rows))
            .collect();
        eprintln!(
            "loaded as {order:?}: step caps {caps:?}, span {}",
            spec.max_span
        );
        assert_eq!(ms_of(spec), package_order(&all));
        assert!(
            spec.by_index,
            "the cuda backend's spec must say it takes row indices"
        );
        assert_eq!(
            b.group_bytes().iter().map(|g| g.0).collect::<Vec<_>>(),
            order
        );
        for (ms, cap) in caps {
            assert_eq!(cap, Some(top_of(ms, precision)), "{ms} ms");
        }
        assert_eq!(spec.max_span, span);
    }
}

/// A probe, run by name: what all four groups take at each count of
/// streams with the server's spare and scratch rows, and what the card has
/// left (the start-up memory check's figures). The first count's figures include
/// what the process loads once and keeps (cuBLASLt's own kernels among it),
/// as a server's start does; the later counts', what a later start adds.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_start_with_every_group_by_streams() {
    let package = package();
    let precision = super::super::search_precision();
    let all = super::super::lookaheads();
    let (ctx, _stream) = super::super::device();
    let streams: Vec<usize> = std::env::var("VOXASR_PROBE_STREAMS")
        .unwrap_or_else(|_| "1024,2048,3072,4096,5120,6144".into())
        .split(',')
        .map(|n| n.trim().parse().unwrap())
        .collect();
    for n in streams {
        // The server's rows: a quarter spare, 8 scratch, its two of its own.
        let rows = n + n / 4 + 8 + 2;
        let before = free();
        let t0 = Instant::now();
        let b = CudaBackend::new(&package, &plain_options(&all, precision, rows, n + 8 + 2));
        match b {
            Ok(b) => eprintln!(
                "{n} streams, {rows} rows: {:.1} s, {:.2} GiB in all ({:.2} GiB slab of {} byte rows, the {} ms group's; {:.2} GiB weights; by group {:?}), {:.2} GiB left",
                t0.elapsed().as_secs_f64(),
                (before - free()) as f64 / (1u64 << 30) as f64,
                b.rows().bytes() as f64 / (1u64 << 30) as f64,
                b.rows().row,
                b.spec().groups[b.rows().widest()].lookahead_ms,
                b.weight_bytes() as f64 / (1u64 << 30) as f64,
                b.group_bytes()
                    .iter()
                    .map(|(ms, by)| format!("{ms} ms {:.2} GiB", *by as f64 / (1u64 << 30) as f64))
                    .collect::<Vec<_>>(),
                free() as f64 / (1u64 << 30) as f64
            ),
            Err(e) => eprintln!("{n} streams, {rows} rows: {e}"),
        }
        trim(&ctx);
    }
}
