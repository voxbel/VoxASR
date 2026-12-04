use serde_json::{Value, json};
use voxasr_model::{Meta, Precision};

use super::*;
use crate::ENGLISH_CACHE;

/// The package's four lookaheads, as its meta.json frames them.
fn package_lookaheads() -> Value {
    let l = |ms: u32, right: usize, first: usize, window: usize, frames: usize| {
        json!({
            "lookahead_ms": ms, "right": right,
            "framing": {"first": first, "window": window, "shift": first, "frames": frames},
            "encoder": format!("encoder-r{right}.onnx"), "greedy": format!("greedy-r{right}.onnx")
        })
    };
    json!([
        l(80, 0, 8, 17, 1),
        l(160, 1, 16, 25, 2),
        l(560, 6, 56, 65, 7),
        l(1120, 13, 112, 121, 14)
    ])
}

fn meta(lookaheads: Value) -> Meta {
    serde_json::from_value(json!({
        "features": {"n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": 128, "preemph": 0.97, "log_guard": 5.960_464_5e-8},
        "encoder": {"cache_last_channel": [24, 70, 1024], "cache_last_time": [24, 1024, 8]},
        "decoder": {"blank": 1024, "symbols": 10, "pred_hidden": 640, "pred_layers": 2, "enc_dim": 1024},
        "punctuation": ["."],
        "lookaheads": lookaheads,
    }))
    .unwrap()
}

/// The lookaheads `asked` gives, in the order loaded, each with its shape.
fn loaded(m: &Meta, asked: &[u32]) -> Vec<(u32, usize, usize, usize)> {
    lookaheads(&m.framed(), ENGLISH_CACHE, asked)
        .unwrap()
        .iter()
        .map(|(l, shape)| {
            assert_eq!(*shape, Shape::of_right(l.right, ENGLISH_CACHE));
            (l.lookahead_ms, l.right, l.framing.window, shape.t)
        })
        .collect()
}

#[test]
fn any_of_80_160_560_and_1120_ms_load_in_the_order_asked_each_once() {
    let m = meta(package_lookaheads());
    let (r80, r160, r560, r1120) = (
        (80, 0, 17, 1),
        (160, 1, 25, 2),
        (560, 6, 65, 7),
        (1120, 13, 121, 14),
    );
    for (asked, want) in [
        (&[80][..], vec![r80]),
        (&[160], vec![r160]),
        (&[560], vec![r560]),
        (&[1120], vec![r1120]),
        (&[560, 560], vec![r560]),
        (&[160, 560], vec![r160, r560]),
        (&[1120, 80, 560, 160], vec![r1120, r80, r560, r160]),
        (&[80, 160, 80], vec![r80, r160]),
    ] {
        assert_eq!(loaded(&m, asked), want, "{asked:?}");
    }
    // The server names the lookaheads; none is not a choice.
    let e = lookaheads(&m.framed(), ENGLISH_CACHE, &[]).unwrap_err();
    assert!(
        matches!(&e, Error::Lookahead { asked, .. } if asked.is_empty()),
        "{e}"
    );
    // Every lookahead of the package, 80 ms's too: R + 1 frames of 80 ms.
    for l in &m.lookaheads {
        let s = Shape::of_right(l.right, ENGLISH_CACHE);
        assert_eq!((s.t, s.ms()), (l.framing.frames, l.lookahead_ms), "{l:?}");
    }
}

#[test]
fn another_lookahead_among_those_asked_is_refused_by_name() {
    let m = meta(package_lookaheads());
    for asked in [&[40][..], &[160, 40], &[40, 560], &[80, 1120, 240]] {
        let e = lookaheads(&m.framed(), ENGLISH_CACHE, asked).unwrap_err();
        assert!(
            matches!(&e, Error::Lookahead { asked: a, .. } if a == asked),
            "{e}"
        );
        let text = e.to_string();
        for ms in asked.iter().chain(&[80, 160, 560, 1120]) {
            assert!(text.contains(&ms.to_string()), "{ms} in {text}");
        }
    }
}

/// A lookahead the model lists loads, 320 ms among them; one it lacks is
/// refused naming the model's set.
#[test]
fn a_lookahead_the_model_lists_loads_and_one_it_lacks_is_refused_naming_its_set() {
    let mut ls = package_lookaheads();
    let l320 = json!({
        "lookahead_ms": 320, "right": 3,
        "framing": {"first": 32, "window": 41, "shift": 32, "frames": 4},
        "encoder": "encoder-r3.onnx", "greedy": "greedy-r3.onnx"
    });
    ls.as_array_mut().unwrap().insert(2, l320);
    let m = meta(ls);
    assert_eq!(loaded(&m, &[320]), [(320, 3, 41, 4)]);
    assert_eq!(loaded(&m, &[320, 80]), [(320, 3, 41, 4), (80, 0, 17, 1)]);
    let e = lookaheads(&m.framed(), ENGLISH_CACHE, &[240])
        .unwrap_err()
        .to_string();
    assert_eq!(
        e,
        "the model runs the [80, 160, 320, 560, 1120] ms lookaheads, not [240]"
    );
    let mut ls = package_lookaheads();
    ls.as_array_mut().unwrap().remove(1);
    let e = lookaheads(&meta(ls).framed(), ENGLISH_CACHE, &[80, 160])
        .unwrap_err()
        .to_string();
    assert_eq!(
        e,
        "the model runs the [80, 560, 1120] ms lookaheads, not [80, 160]"
    );
}

/// layer.cu's two limits on a lookahead at a cache: the softmax's 96
/// frames, and the attention core's static shared memory, 4 T FRAMES +
/// 3,072 T bytes within 49,152 (`shape::fits`).
#[test]
fn the_kernels_fit_a_lookahead_within_the_softmaxs_frames_and_the_cores_shared_memory() {
    let fits = BUILT_FOR.fits;
    for (cached, t) in [(70, 1), (70, 2), (70, 7), (70, 14), (56, 14), (56, 1)] {
        assert_eq!(fits(cached, t), Ok(()), "a cache of {cached}, T {t}");
    }
    assert_eq!(
        fits(90, 7),
        Err(
            "97 frames a step, the cache's 90 and 7 new, where layer.cu's softmax takes at most 96"
                .into()
        )
    );
    assert_eq!(fits(89, 7), Ok(()), "96 frames, 24,192 bytes");
    assert_eq!(
        fits(56, 15),
        Err("50340 bytes of the attention core's shared memory at 71 frames, 15 of them new, where a block takes at most 49152".into())
    );
}

#[test]
fn a_framing_the_kernels_cannot_take_is_refused_by_its_window() {
    // (the lookahead's place in the package, ms, frames a step, framings
    // whose windows do not give them and the graph's two dropped frames).
    for (at, ms, t, bad) in [
        (0, 80, 1, [(8, 25, 1), (8, 17, 2), (18, 17, 1)]),
        (1, 160, 2, [(16, 33, 2), (16, 25, 3), (26, 25, 2)]),
        (2, 560, 7, [(56, 73, 7), (56, 65, 6), (66, 65, 7)]),
        (
            3,
            1120,
            14,
            [(112, 129, 14), (112, 121, 13), (122, 121, 14)],
        ),
    ] {
        for (first, window, frames) in bad {
            let mut ls = package_lookaheads();
            ls[at]["framing"] =
                json!({"first": first, "window": window, "shift": first, "frames": frames});
            let e = lookaheads(&meta(ls).framed(), ENGLISH_CACHE, &[ms]).unwrap_err();
            assert!(
                matches!(e, Error::Framing { ms: m, first: f, window: w, frames: n, want } if (m, f, w, n, want) == (ms, first, window, frames, t)),
                "{ms}: {e}"
            );
            let text = e.to_string();
            assert!(
                text.contains(&format!("windows of {window}"))
                    && text.contains(&format!("{ms} ms")),
                "{text}"
            );
        }
    }
    // The whole first window is the framing's own edge, and the kernels take it.
    let mut ls = package_lookaheads();
    ls[1]["framing"] = json!({"first": 25, "window": 25, "shift": 16, "frames": 2});
    assert!(lookaheads(&meta(ls).framed(), ENGLISH_CACHE, &[160]).is_ok());
    for (at, ms) in [(0, 80), (1, 160), (2, 560), (3, 1120)] {
        let mut ls = package_lookaheads();
        ls.as_array_mut().unwrap().remove(at);
        let e = lookaheads(&meta(ls).framed(), ENGLISH_CACHE, &[ms]).unwrap_err();
        assert!(
            matches!(&e, Error::Lookahead { asked, .. } if asked == &[ms]),
            "{e}"
        );
        assert!(e.to_string().ends_with(&format!("not [{ms}]")), "{e}");
    }
    // One lookahead the kernels cannot take, or the package lacks, among several.
    let mut ls = package_lookaheads();
    ls[2]["framing"] = json!({"first": 56, "window": 73, "shift": 56, "frames": 7});
    let e = lookaheads(&meta(ls).framed(), ENGLISH_CACHE, &[160, 560, 1120]).unwrap_err();
    assert!(matches!(e, Error::Framing { ms: 560, .. }), "{e}");
    let mut ls = package_lookaheads();
    ls.as_array_mut().unwrap().remove(3);
    let e = lookaheads(&meta(ls).framed(), ENGLISH_CACHE, &[80, 1120]).unwrap_err();
    assert!(
        matches!(&e, Error::Lookahead { asked, .. } if asked == &[80, 1120]),
        "{e}"
    );
}

#[test]
fn buckets_are_one_then_every_8_rows_then_the_most() {
    assert_eq!(buckets(1), [1]);
    assert_eq!(buckets(7), [1, 7]);
    assert_eq!(buckets(8), [1, 8]);
    assert_eq!(buckets(20), [1, 8, 16, 20]);
    let b = buckets(184);
    assert_eq!(b.len(), 1 + 184 / 8);
    assert_eq!(b[..4], [1, 8, 16, 24]);
    assert_eq!(b[b.len() - 2..], [176, 184]);
    for most in [1, 2, 7, 8, 9, 184, 200, 512, 513, 3600] {
        let b = buckets(most);
        assert!(b.windows(2).all(|w| w[0] < w[1]), "{most}: {b:?}");
        assert_eq!(*b.last().unwrap(), most);
        assert!(
            b[..b.len() - 1].iter().all(|&n| n == 1 || n % SPACING == 0),
            "{most}: {b:?}"
        );
        assert!(
            b.windows(2).all(|w| w[1] - w[0] <= SPACING),
            "{most}: {b:?}"
        );
    }
}

#[test]
fn a_step_takes_the_smallest_bucket_that_holds_its_members() {
    let b = buckets(184);
    assert_eq!(bucket(&b, 1), Some(0));
    assert_eq!(bucket(&b, 2), Some(1));
    assert_eq!(bucket(&b, 8), Some(1));
    assert_eq!(bucket(&b, 9), Some(2));
    assert_eq!(bucket(&b, 177), Some(b.len() - 1));
    assert_eq!(bucket(&b, 184), Some(b.len() - 1));
    assert_eq!(bucket(&b, 185), None);
}

#[test]
fn the_position_table_is_the_graphs_slice_around_the_centre() {
    // The GPU machine's package: pos_enc.pe has 9,999 rows, and the references' own
    // `pos` (the graph's /pos_enc/Slice) at 160 ms equals rows 4,928 to
    // 5,070 exactly, and no others.
    assert_eq!(
        position_first(9999, Shape::of_right(1, ENGLISH_CACHE)),
        4928
    );
    // At every lookahead the slice's 2 FRAMES - 1 rows sit around the
    // table's centre row.
    for right in [1, 6, 13] {
        let s = Shape::of_right(right, ENGLISH_CACHE);
        for rows in [9999, 10_001, 2 * s.frames() - 1] {
            let first = position_first(rows, s);
            assert_eq!(
                first + s.frames() - 1,
                (rows - 1) / 2,
                "R={right}, {rows} rows"
            );
            assert!(first + 2 * s.frames() - 1 <= rows);
        }
    }
}

#[test]
fn a_step_runs_at_most_the_tables_last_top_and_a_larger_ask_is_refused_by_both_numbers() {
    assert_eq!(most_step_rows(512, 187, None).unwrap(), 187);
    assert_eq!(most_step_rows(512, 2883, None).unwrap(), 512);
    assert_eq!(most_step_rows(512, 2883, Some(256)).unwrap(), 256);
    assert_eq!(most_step_rows(512, 100, Some(256)).unwrap(), 100);
    assert_eq!(most_step_rows(512, 2883, Some(512)).unwrap(), 512);
    let e = most_step_rows(512, 2883, Some(1024)).unwrap_err();
    assert!(
        matches!(
            e,
            Error::StepRows {
                asked: 1024,
                most: 512
            }
        ),
        "{e}"
    );
    let text = e.to_string();
    assert!(text.contains("1024") && text.contains("512"), "{text}");
}

/// The start-up memory check, slab first: the refusal names the row's size
/// and the group whose rows set it, and its rows times a row's bytes are
/// the bytes it says they need.
#[test]
fn the_rows_refusal_names_the_row_and_the_group_that_sets_it() {
    let e = Error::Rows {
        rows: 14_090,
        row: 7_435_008,
        widest: 80,
        need: (14_090 + 8) * 7_435_008,
        free: 101_388_517_376,
        fit: 13_625,
        precision: Precision::Fp8,
    };
    let text = e.to_string();
    for want in [
        "14090 state rows and 8 of the lookahead groups' own",
        "each of 7435008 bytes",
        "the 80 ms group's in fp8",
        "need 104818742784 bytes",
        "101388517376 free",
        "13625 state rows fit, as the driver allocates now",
    ] {
        assert!(text.contains(want), "{want} in {text}");
    }
}

/// In fp16 the core and its K and V rings are
/// fp16 whatever scales the runtime file holds, about 7.5 MB a row at
/// 160 ms against FP8's 3.9, which the start-up memory check counts.
#[test]
fn an_fp16_group_has_an_fp16_core_and_rows_of_about_7_5_mb_at_160_ms() {
    for has in [true, false] {
        assert_eq!(core_of(Precision::Fp16, 24, |_, _| has), Ok(Core::Fp16));
    }
    assert_eq!(core_of(Precision::Fp8, 24, |_, _| true), Ok(Core::Fp8));
    assert_eq!(core_of(Precision::Fp8, 24, |_, _| false), Ok(Core::Fp16));
    let row = |core| {
        Layout::new(
            24,
            640,
            2,
            Shape::of_right(1, ENGLISH_CACHE).with_core(core),
        )
        .row as f64
            / 1e6
    };
    let (fp16, fp8) = (row(Core::Fp16), row(Core::Fp8));
    assert!((7.5..7.6).contains(&fp16), "{fp16} MB in fp16");
    assert!((3.8..4.1).contains(&fp8), "{fp8} MB in FP8");
}

/// The groups load in turn, the default first, and the first that
/// does not fit is named with what loaded before it and what to drop.
#[test]
fn a_group_that_does_not_fit_is_named_with_what_loaded_and_what_to_drop() {
    let e = Error::NoRoom {
        failed: 560,
        cause: "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into(),
        loaded: vec![(160, 2 << 30), (80, 1 << 30)],
        free: 512 << 20,
        rest: vec![560, 1120],
    };
    let text = e.to_string();
    for want in [
        "the 560 ms lookahead does not fit",
        "out of memory",
        "160 ms (2.0 GiB), 80 ms (1.0 GiB)",
        "0.5 GiB free",
        "Drop the 560 and 1120 ms lookaheads, or ask for fewer rows",
    ] {
        assert!(text.contains(want), "{want} in {text}");
    }
    let first = Error::NoRoom {
        failed: 160,
        cause: "out of memory".into(),
        loaded: vec![],
        free: 0,
        rest: vec![160],
    };
    assert!(
        first
            .to_string()
            .ends_with("Loaded before it: none; 0.0 GiB free. Ask for fewer rows"),
        "{first}"
    );
}

#[test]
fn out_of_memory_is_told_from_other_failures_as_cuda_and_cublaslt_word_it() {
    for cause in [
        "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")",
        "cuBLASLt: CUBLAS_STATUS_ALLOC_FAILED",
    ] {
        assert!(out_of_memory(cause), "{cause}");
    }
    for cause in [
        "DriverError(CUDA_ERROR_INVALID_VALUE, \"invalid argument\")",
        "NVRTC: compilation failed",
    ] {
        assert!(!out_of_memory(cause), "{cause}");
    }
}

/// The driver keeps part of what cuMemGetInfo counts as free from one
/// allocation: 20,885,391 bytes on the RTX PRO 6000 and 35,074,788 on the
/// L4 under driver 580 (probe_largest_allocation_against_free).
/// The check's fit is the most rows whose slab the driver allocates now,
/// exact to the row, in at most 16 tries; all of them where it takes all.
#[test]
fn the_checks_fit_is_the_most_rows_whose_slab_allocates_now() {
    for (free, kept, row, groups) in [
        (101_388_517_376u64, 20_885_391u64, 7_435_008u64, 8u64),
        (101_388_517_376, 20_885_391, 9_351_936, 8),
        (23_455_727_616, 35_074_788, 7_435_008, 2),
        (23_455_727_616, 35_074_788, 9_351_936, 2),
        (1 << 30, 0, 4 << 20, 2),
    ] {
        let most = free - kept;
        let want = (most / row - groups) as usize;
        let mut tries = 0;
        let got = most_that_allocate((free / row - groups) as usize, |k| {
            tries += 1;
            (k as u64 + groups) * row <= most
        });
        assert_eq!(
            got, want,
            "{free} free, {most} in one allocation, rows of {row}"
        );
        assert!(tries <= 16, "{tries} tries");
    }
}

/// A state slab the driver refuses for memory is the start-up check's own
/// refusal, naming the precision and the group whose rows set the size,
/// not the driver's string; any other failure is the driver's (the
/// start-up memory check, in fp16 as in FP8).
#[test]
fn a_slab_the_driver_refuses_for_memory_is_refused_as_the_check_refuses() {
    let refusal = || Error::Rows {
        rows: 10_833,
        row: 9_351_936,
        widest: 1120,
        need: 10_841 * 9_351_936,
        free: 101_388_517_376,
        fit: 10_833,
        precision: Precision::Fp16,
    };
    let oom = "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".to_owned();
    let e = slab_allocated::<()>(Err(oom), refusal).unwrap_err();
    let msg = e.to_string();
    assert!(matches!(e, Error::Rows { .. }), "{msg}");
    for part in [
        "10833 state rows",
        "the 1120 ms group's in fp16",
        "at most 10833 state rows fit",
    ] {
        assert!(msg.contains(part), "{part:?} missing from {msg}");
    }
    let other = "DriverError(CUDA_ERROR_INVALID_VALUE, \"invalid argument\")".to_owned();
    let e = slab_allocated::<()>(Err(other.clone()), refusal).unwrap_err();
    assert!(matches!(&e, Error::Start(s) if *s == other), "{e}");
    assert_eq!(slab_allocated(Ok(7), refusal).unwrap(), 7);
}

/// Its FP8 products need compute capability 8.9 (Ada) or newer
/// (`backend::FP8_FLOOR`), and its fp16 kernels
/// 7.5 (Turing): the image's NVRTC builds them for nothing older (pinned on
/// NVRTC by every_kernel_module_builds_for_the_fp16_floor_and_none_below).
#[test]
fn fp8_needs_compute_capability_8_9_or_newer_and_fp16_7_5_or_newer() {
    assert_eq!(FP16_FLOOR, (7, 5));
    for c in [(8, 9), (9, 0), (10, 0), (12, 0)] {
        assert!(serves(c, Precision::Fp8), "{c:?}");
        assert!(serves(c, Precision::Fp16), "{c:?}");
    }
    for c in [(8, 6), (8, 0), (7, 5)] {
        assert!(!serves(c, Precision::Fp8), "{c:?}");
        assert!(serves(c, Precision::Fp16), "{c:?}");
    }
    for c in [(7, 2), (7, 0), (6, 1), (5, 0)] {
        assert!(!serves(c, Precision::Fp8), "{c:?}");
        assert!(!serves(c, Precision::Fp16), "{c:?}");
    }
}

#[test]
fn a_card_it_does_not_serve_is_refused_by_name_and_capability() {
    let card = |name: &str, capability| Card {
        name: name.to_owned(),
        capability,
        driver: DRIVER_FLOOR,
    };
    let ada = card("NVIDIA L4", (8, 9));
    assert_eq!(served(ada.clone(), Precision::Fp8).unwrap(), ada);
    let ampere = card("NVIDIA A100-SXM4-80GB", (8, 0));
    assert_eq!(served(ampere.clone(), Precision::Fp16).unwrap(), ampere);
    let e = served(ampere, Precision::Fp8).unwrap_err().to_string();
    for part in [
        "NVIDIA A100-SXM4-80GB",
        "compute capability 8.0",
        "8.9 or newer",
        "FP8",
    ] {
        assert!(e.contains(part), "{part:?} missing from {e}");
    }
    let volta = card("Tesla V100-SXM2-16GB", (7, 0));
    let e = served(volta, Precision::Fp16).unwrap_err().to_string();
    for part in [
        "Tesla V100-SXM2-16GB",
        "compute capability 7.0",
        "fp16 kernels",
        "7.5 or newer",
    ] {
        assert!(e.contains(part), "{part:?} missing from {e}");
    }
}

/// cuDriverGetVersion's number (1000 x major + 10 x minor) as CUDA's version.
#[test]
fn a_driver_version_reads_as_cudas_major_and_minor() {
    for (driver, version) in [(12_090, "12.9"), (13_000, "13.0"), (13_020, "13.2")] {
        assert_eq!(cuda_version(driver), version, "{driver}");
    }
}

/// A release this backend takes is of its width.
#[test]
fn the_release_reader_takes_what_the_kernels_are_built_for() {
    let b = &BUILT_FOR;
    assert_eq!(b.heads * b.head_width, crate::D);
    assert_eq!(crate::pre::D, crate::D);
}

#[test]
fn a_slab_with_no_rows_asked_holds_what_the_tops_let_a_tick_step() {
    let tick = Duration::from_millis(20);
    // 512 x 80 / 20 + 512 x 160 / 20 streams, and the engine's two rows.
    let tops = [(512, 80), (512, 160)];
    assert_eq!(
        sized(&tops, tick, usize::MAX),
        (2048 + 4096 + 2, Bound::Tops)
    );
    assert_eq!(sized(&tops, tick, 6146), (6146, Bound::Tops));
    assert_eq!(sized(&tops, tick, 6145), (6145, Bound::Memory));
    assert_eq!(sized(&tops, tick, 1000), (1000, Bound::Memory));
    // Each group's streams are whole: 100 x 30 / 20 is 150, 7 x 30 / 20 is 10.5.
    assert_eq!(
        sized(&[(100, 30), (7, 30)], tick, usize::MAX),
        (150 + 10 + 2, Bound::Tops)
    );
    // 512 x 80 / 30 is 1365.3.
    assert_eq!(
        sized(&[(512, 80)], Duration::from_millis(30), usize::MAX),
        (1365 + 2, Bound::Tops)
    );
    // The top alone, with no span to cap it: 1024 x 1120 / 20.
    assert_eq!(
        sized(&[(1024, 1120)], tick, usize::MAX),
        (57_344 + 2, Bound::Tops)
    );
}

#[test]
fn the_memory_bound_leaves_the_reserve_free() {
    let layout = Layout::new(
        24,
        640,
        2,
        Shape::of_right(1, ENGLISH_CACHE).with_core(Core::Fp8),
    );
    let slab = Slab::new(10, &[layout, layout]);
    let row = slab.row as u64;
    // Each group's scratch and starting rows come out of the fit too.
    let free = RESERVE + (100 + 4) * row;
    assert_eq!(memory_rows(&slab, free), 100);
    assert_eq!(memory_rows(&slab, free + row - 1), 100);
    assert_eq!(memory_rows(&slab, free + row), 101);
    assert_eq!(memory_rows(&slab, RESERVE), 0);
    assert_eq!(memory_rows(&slab, RESERVE / 2), 0);
}

/// A lookahead the kernels cannot take behind the cache is refused naming
/// the lookahead and the limit; a package does not pass the release
/// reader's check (`shape::fits`).
#[test]
fn a_lookahead_past_the_kernels_limit_behind_the_cache_is_refused() {
    let m = meta(package_lookaheads());
    assert_eq!(
        lookaheads(&m.framed(), 89, &[560]).unwrap()[0].1,
        Shape::of_right(6, 89),
        "96 frames a step, the softmax's limit"
    );
    let e = lookaheads(&m.framed(), 90, &[560]).unwrap_err().to_string();
    assert!(
        e.contains("the 560 ms lookahead: 97 frames a step") && e.contains("takes at most 96"),
        "{e}"
    );
}

/// On a host with no CUDA driver library the card is not read, and the
/// refusal says what to do: install the driver, or in a container run with
/// `--gpus all` and the NVIDIA Container Toolkit.
#[test]
fn without_the_driver_library_the_refusal_names_the_remedies() {
    let e = read_card(false, 0).unwrap_err().to_string();
    for part in [
        "no CUDA driver library (libcuda) on this host",
        "install the NVIDIA driver",
        "--gpus all",
        "NVIDIA Container Toolkit",
    ] {
        assert!(e.contains(part), "{part:?} in {e:?}");
    }
}
