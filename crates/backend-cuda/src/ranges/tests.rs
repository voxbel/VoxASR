use std::sync::{Arc, Mutex};

use super::*;

#[test]
fn rows_fall_in_the_first_range_whose_top_holds_them() {
    let tops = [1, 8, 32, 48, 64, 160, 224, 320, 384, 512];
    for (streams, want) in [
        (1, 0),
        (2, 1),
        (8, 1),
        (9, 2),
        (32, 2),
        (33, 3),
        (48, 3),
        (49, 4),
        (320, 7),
        (321, 8),
        (384, 8),
        (385, 9),
        (512, 9),
        (2048, 9),
    ] {
        assert_eq!(range(&tops, streams), want, "{streams} streams");
    }
}

#[test]
fn a_table_names_one_card_cublaslt_lookahead_and_precision() {
    for t in TABLES {
        let found = table(t.card, t.cublaslt, t.lookahead_ms, t.precision).unwrap();
        assert_eq!(
            (found.card, found.lookahead_ms, found.precision, found.tops),
            (t.card, t.lookahead_ms, t.precision, t.tops)
        );
        assert!(
            table(t.card, t.cublaslt + 1, t.lookahead_ms, t.precision).is_none(),
            "{}",
            t.card
        );
        assert!(
            table(t.card, t.cublaslt, 40, t.precision).is_none(),
            "{}",
            t.card
        );
        for p in [Precision::Fp8, Precision::Fp16] {
            if let Some(other) = table(t.card, t.cublaslt, t.lookahead_ms, p) {
                assert_eq!(other.precision, p, "{} at {} ms", t.card, t.lookahead_ms);
            }
        }
    }
    let t = &TABLES[0];
    assert!(
        table(
            "NVIDIA A100-SXM4-80GB",
            t.cublaslt,
            t.lookahead_ms,
            t.precision
        )
        .is_none()
    );
    let mut seen: Vec<_> = TABLES
        .iter()
        .map(|t| (t.card, t.cublaslt, t.lookahead_ms, t.precision))
        .collect();
    seen.sort();
    seen.dedup();
    assert_eq!(
        seen.len(),
        TABLES.len(),
        "two tables for one card, cuBLASLt, lookahead and precision"
    );
}

#[test]
fn a_product_takes_its_pick_at_every_count_of_each_range() {
    for t in TABLES {
        for &(key @ (kind, m, k, per), picks) in t.picks {
            for (r, &top) in t.tops.iter().enumerate() {
                let low = if r == 0 { 1 } else { t.tops[r - 1] + 1 };
                for streams in [low, top] {
                    assert_eq!(
                        pinned(Some(t), kind, m, k, per, streams),
                        picks[r],
                        "{}: {key:?} at {streams} streams",
                        t.card
                    );
                }
            }
        }
    }
}

#[test]
fn products_of_one_shape_are_told_apart_by_their_rows_a_stream_row() {
    let t = &TABLES[0];
    let of = |per| {
        t.picks
            .iter()
            .find(|(key, _)| *key == (Kind::Fp16, 256, 256, per))
            .unwrap()
            .1
    };
    let (conv3, conv6) = (of(231), of(68));
    assert_ne!(
        conv3, conv6,
        "the table must tell the two apart for this test to"
    );
    for (r, &top) in t.tops.iter().enumerate() {
        assert_eq!(pinned(Some(t), Kind::Fp16, 256, 256, 231, top), conv3[r]);
        assert_eq!(pinned(Some(t), Kind::Fp16, 256, 256, 68, top), conv6[r]);
    }
}

#[test]
fn without_a_pick_a_product_takes_the_heuristics_own_pick_at_its_ranges_top() {
    let t = &TABLES[0];
    for (r, &top) in t.tops.iter().enumerate() {
        let low = if r == 0 { 1 } else { t.tops[r - 1] + 1 };
        // A product the table does not name, and a card without a table.
        assert_eq!(pinned(Some(t), Kind::Fp8, 512, 512, 2, low), (top, 0, None));
        assert_eq!(pinned(None, Kind::Fp16, 1024, 4352, 4, low), (top, 0, None));
    }
    let last = *t.tops.last().unwrap();
    assert_eq!(
        pinned(None, Kind::Fp8, 1024, 1024, 2, 4 * last),
        (last, 0, None)
    );
}

#[test]
fn a_pin_is_the_picks_bucket_in_rows_and_its_candidate() {
    let ranges = Ranges::with(Some(&TABLES[0]));
    let (key, picks) = TABLES[0].picks[0];
    let (kind, m, k, per) = key;
    let (bucket, choice, algo) = picks[0];
    assert!(algo.is_some());
    assert_eq!(
        ranges.pin("q", kind, m as usize, k as usize, per, 1),
        Pin {
            rows: (bucket * per) as u64,
            choice,
            fallback: false,
            algo,
        }
    );
}

/// Events' fields at one level, as `name=value` lines.
struct Warnings(Arc<Mutex<Vec<String>>>, tracing::Level);

impl tracing::Subscriber for Warnings {
    fn enabled(&self, m: &tracing::Metadata<'_>) -> bool {
        *m.level() == self.1
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, e: &tracing::Event<'_>) {
        struct Fields(Vec<String>);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                self.0.push(format!("{}={v:?}", f.name()));
            }
        }
        let mut fields = Fields(Vec::new());
        e.record(&mut fields);
        self.0.lock().unwrap().push(fields.0.join(" "));
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn warnings(f: impl FnOnce()) -> Vec<String> {
    logged(tracing::Level::WARN, f)
}

fn logged(level: tracing::Level, f: impl FnOnce()) -> Vec<String> {
    let log = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Warnings(log.clone(), level), f);
    Arc::try_unwrap(log).unwrap().into_inner().unwrap()
}

/// A card, lookahead and precision the committed tables lack is logged at
/// info, as what the server does, and nothing at warn; no table is taken.
#[test]
fn a_card_with_no_table_is_told_at_info_not_warn() {
    let lookup = || {
        assert!(looked_up("No Such Card", 120_000, 160, Precision::Fp8).is_none());
    };
    assert_eq!(warnings(lookup), Vec::<String>::new());
    let info = logged(tracing::Level::INFO, lookup);
    assert_eq!(info.len(), 1, "{info:#?}");
    assert!(
        info[0].contains("cuBLASLt's own pick") && info[0].contains("card=\"No Such Card\""),
        "{info:#?}"
    );
    assert!(
        Ranges::with(None)
            .to_string()
            .contains("cuBLASLt's own pick"),
        "{}",
        Ranges::with(None)
    );
}

#[test]
fn a_product_the_table_lacks_is_named_in_the_log_once() {
    let log = warnings(|| {
        let ranges = Ranges::with(Some(&TABLES[0]));
        let ((kind, m, k, per), _) = TABLES[0].picks[0];
        for streams in [1, 8, 512] {
            ranges.pin("q", kind, m as usize, k as usize, per, streams);
            ranges.pin("q at 80 ms", Kind::Fp8, 1024, 1024, 1, streams);
        }
    });
    assert_eq!(log.len(), 1, "{log:#?}");
    for field in [
        "what=\"q at 80 ms\"",
        "kind=Fp8",
        "m=1024",
        "k=1024",
        "per=1",
    ] {
        assert!(log[0].contains(field), "{field} in {log:#?}");
    }
}

#[test]
fn without_a_table_one_line_at_start_names_the_fallback_not_each_product() {
    let log = warnings(|| {
        Ranges::with(None).pin("q at 80 ms", Kind::Fp8, 1024, 1024, 1, 8);
    });
    assert!(log.is_empty(), "{log:#?}");
}

#[test]
fn every_table_has_a_pick_for_each_range() {
    for t in TABLES {
        assert!(
            t.tops.windows(2).all(|w| w[0] < w[1]),
            "{}: tops in order",
            t.card
        );
        for (key, picks) in t.picks {
            assert_eq!(picks.len(), t.tops.len(), "{}: {key:?}", t.card);
        }
    }
}

/// The products a step at right context `right` with feature windows of
/// `window` runs in `precision`, as layer.rs's and layer16.rs's `gemms`,
/// greedy.rs's `plans` and pre.rs's `gemms` pin them: (kind, m, k, product
/// rows a stream row).
fn step_products(right: usize, window: usize, precision: Precision) -> Vec<Key> {
    use crate::pre::{CH, MEL, conv_len};
    let t = crate::Shape::of_right(right, crate::ENGLISH_CACHE).t;
    let (t2, t3) = (
        conv_len(conv_len(window)),
        conv_len(conv_len(conv_len(window))),
    );
    let (m2, m3) = (conv_len(conv_len(MEL)), conv_len(conv_len(conv_len(MEL))));
    let layer = match precision {
        Precision::Fp8 => Kind::Fp8,
        Precision::Fp16 => Kind::Fp16,
    };
    let mut keys = vec![
        (layer, 1024, 1024, t),
        (layer, 2048, 1024, t),
        (layer, 4096, 1024, t),
        (layer, 1024, 4096, t),
        (Kind::Tf32, 640, 1024, t),
        (Kind::Tf32, 640, 640, 1),
        (Kind::Tf32, 1025, 640, 1),
        (Kind::Tf32, 2560, 640, 1),
        (Kind::Tf32Accumulate, 2560, 640, 1),
        (Kind::Fp16, CH as u64, CH as u64, t2 * m2),
        (Kind::Fp16, CH as u64, CH as u64, t3 * m3),
        (Kind::Fp16, 1024, (CH * m3) as u64, t3),
    ];
    keys.sort_by_key(|&(kind, m, k, per)| (kind as u8, m, k, per));
    keys
}

/// Every table names each product its lookahead's step runs, once, and no
/// other.
#[test]
fn every_table_names_each_product_of_its_lookaheads_step_once() {
    // The package's framings: (ms, right, window).
    let framing = |ms| {
        [(80, 0, 17), (160, 1, 25), (560, 6, 65), (1120, 13, 121)]
            .into_iter()
            .find(|f| f.0 == ms)
            .unwrap_or_else(|| panic!("no framing for {ms} ms"))
    };
    // 160 ms's pre-encoder products, as the first tables were found with.
    assert_eq!(
        step_products(1, 25, Precision::Fp8)
            .iter()
            .filter(|k| k.0 == Kind::Fp16)
            .map(|k| (k.2, k.3))
            .collect::<Vec<_>>(),
        [(256, 68), (256, 231), (4352, 4)]
    );
    for t in TABLES {
        let (_, right, window) = framing(t.lookahead_ms);
        let mut keys: Vec<Key> = t.picks.iter().map(|(key, _)| *key).collect();
        keys.sort_by_key(|&(kind, m, k, per)| (kind as u8, m, k, per));
        assert_eq!(
            keys,
            step_products(right, window, t.precision),
            "{} at {} ms in {}",
            t.card,
            t.lookahead_ms,
            t.precision
        );
    }
}

#[test]
fn the_checks_fail_on_a_product_the_table_lacks_and_name_it() {
    let ranges = Ranges::with(Some(&TABLES[0]));
    let ((kind, m, k, per), _) = TABLES[0].picks[0];
    ranges.pin("q", kind, m as usize, k as usize, per, 8);
    assert!(ranges.require_picks().is_ok());
    ranges.pin("q at 80 ms", Kind::Fp8, 1024, 1024, 1, 8);
    ranges.pin("pw2 at 80 ms", Kind::Fp8, 1024, 1024, 1, 64);
    assert_eq!(
        ranges.missing(),
        [("q at 80 ms".to_owned(), (Kind::Fp8, 1024, 1024, 1))]
    );
    let err = ranges.require_picks().unwrap_err().to_string();
    assert!(err.contains("q at 80 ms"), "{err}");
    // No table: the card's fallback is the start log's, not the checks' failure.
    let none = Ranges::with(None);
    none.pin("q at 80 ms", Kind::Fp8, 1024, 1024, 1, 8);
    assert!(none.missing().is_empty() && none.require_picks().is_ok());
}

/// The English release's lookaheads, which the committed tables cover.
const ENGLISH_MS: [u32; 4] = [80, 160, 560, 1120];

/// A card with a committed table has one
/// at every lookahead of the English release.
#[test]
fn each_card_with_a_table_has_one_at_each_lookahead_the_backend_runs() {
    let missing: Vec<_> = TABLES
        .iter()
        .flat_map(|t| {
            ENGLISH_MS
                .into_iter()
                .filter(|&ms| table(t.card, t.cublaslt, ms, Precision::Fp8).is_none())
                .map(move |ms| {
                    format!(
                        "{} and cuBLASLt {}: no table at {ms} ms",
                        t.card, t.cublaslt
                    )
                })
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    assert!(missing.is_empty(), "{missing:#?}");
}

/// A card with a committed table has
/// one in fp16 at each lookahead of the English release.
#[test]
fn each_card_with_a_table_has_one_in_fp16_at_each_of_its_fp16_lookaheads() {
    let missing: Vec<_> = TABLES
        .iter()
        .flat_map(|t| {
            ENGLISH_MS
                .into_iter()
                .filter(|&ms| table(t.card, t.cublaslt, ms, Precision::Fp16).is_none())
                .map(move |ms| {
                    format!(
                        "{} and cuBLASLt {}: no fp16 table at {ms} ms",
                        t.card, t.cublaslt
                    )
                })
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    assert!(missing.is_empty(), "{missing:#?}");
}

/// The choices `make` was asked for, and what a pin's product came to, when
/// `make` gives the errors in `answers` by choice.
fn tried(pin: Pin, answers: &[fn(usize) -> lt::LtError]) -> (Vec<usize>, lt::LtError) {
    let asked = std::cell::RefCell::new(Vec::new());
    let made = pin.product(|choice| {
        asked.borrow_mut().push(choice);
        Err(answers[choice.min(answers.len() - 1)](choice))
    });
    (
        asked.into_inner(),
        made.err().expect("no product is made here"),
    )
}

fn barred(choice: usize) -> lt::LtError {
    lt::LtError::Barred {
        what: "ff linear1".into(),
        pinned: 2,
        choice,
        config: "algo 67 tile 13 stages 36 split-K 1".into(),
        algo: [67, 13, 36, 1, 0, 0, 0, 0, 0],
    }
}

fn none(_: usize) -> lt::LtError {
    lt::LtError::NoAlgorithm {
        what: "ff linear1".into(),
        m: 4096,
        n: 2,
        k: 1024,
        why: "the heuristic returned 0 algorithms, none at 0".into(),
    }
}

#[test]
fn a_tables_pick_is_taken_as_it_is_and_the_heuristics_own_passes_over_a_barred_one() {
    let at = |choice, fallback| Pin {
        rows: 2,
        choice,
        fallback,
        algo: None,
    };
    let (asked, made) = tried(at(1, false), &[barred, barred, none]);
    assert_eq!(asked, [1]);
    assert!(
        matches!(made, lt::LtError::Barred { choice: 1, .. }),
        "{made}"
    );
    let (asked, made) = tried(at(0, true), &[barred, barred, none]);
    assert_eq!(asked, [0, 1, 2]);
    assert!(matches!(made, lt::LtError::NoAlgorithm { .. }), "{made}");
    let (asked, made) = tried(at(0, true), &[none]);
    assert_eq!(asked, [0]);
    assert!(matches!(made, lt::LtError::NoAlgorithm { .. }), "{made}");
    // Past lt::PAST_BARRED of the heuristic's next, the last barred one is the answer.
    let (asked, made) = tried(at(0, true), &[barred]);
    assert_eq!(asked, (0..=lt::PAST_BARRED).collect::<Vec<_>>());
    assert!(
        matches!(
            made,
            lt::LtError::Barred {
                choice: lt::PAST_BARRED,
                ..
            }
        ),
        "{made}"
    );
}

#[test]
fn a_pin_stands_in_for_the_heuristic_where_no_table_picks_the_product() {
    let (key, _) = TABLES[0].picks[0];
    let (kind, m, k, per) = key;
    let pin = |table| Ranges::with(table).pin("q", kind, m as usize, k as usize, per, 1);
    assert!(!pin(Some(&TABLES[0])).fallback);
    assert!(pin(None).fallback);
    let other = Ranges::with(Some(&TABLES[0])).pin("q", kind, m as usize + 1, k as usize, per, 1);
    assert!(other.fallback);
}

#[test]
fn no_recorded_algorithm_is_barred_and_every_table_records_its_picks() {
    let mut unrecorded = Vec::new();
    for t in TABLES {
        let picks: Vec<&Pick> = t.picks.iter().flat_map(|(_, p)| p.iter()).collect();
        for &&(bucket, choice, algo) in &picks {
            if let Some(a) = algo {
                assert!(
                    !lt::barred(&a),
                    "{} at {} ms: ({bucket}, {choice}) records barred {a:?}",
                    t.card,
                    t.lookahead_ms
                );
            }
        }
        match picks.iter().filter(|p| p.2.is_none()).count() {
            0 => {}
            n if n == picks.len() => unrecorded.push((t.card, t.lookahead_ms)),
            n => panic!(
                "{} at {} ms: {n} of {} picks unrecorded",
                t.card,
                t.lookahead_ms,
                picks.len()
            ),
        }
    }
    assert!(
        unrecorded.is_empty(),
        "tables recording no algorithm: {unrecorded:?}"
    );
}

/// A product as `Ranges::product` sees it: the algorithm it runs.
#[derive(Debug, PartialEq)]
struct Made(lt::Config);

impl Algorithm for Made {
    fn config(&self) -> lt::Config {
        self.0
    }
}

const RECORDED: lt::Config = [67, 9, 37, 1, 0, 0, 0, 0, 0];
// One attribute past the four the bar matches on: another algorithm all the same.
const OTHER: lt::Config = [67, 9, 37, 1, 0, 1, 0, 0, 0];

static ONE: Table = Table {
    card: "a card",
    cublaslt: 1,
    lookahead_ms: 160,
    precision: Precision::Fp8,
    tops: &[32, 64],
    picks: &[(
        (Kind::Fp8, 1024, 1024, 2),
        &[(8, 1, Some(RECORDED)), (40, 2, None)],
    )],
};

/// What `Ranges::product` asked `make` for, and gave, at `streams`, when
/// `make(rows, choice)` gives `answer`.
fn asked(
    ranges: &Ranges,
    streams: usize,
    answer: impl Fn(u64, usize) -> Result<Made, lt::LtError>,
) -> (Vec<(u64, usize)>, Result<Made, lt::LtError>) {
    let calls = std::cell::RefCell::new(Vec::new());
    let made = ranges.product(
        "ff linear1",
        Kind::Fp8,
        1024,
        1024,
        2,
        streams,
        |rows, choice| {
            calls.borrow_mut().push((rows, choice));
            answer(rows, choice)
        },
    );
    (calls.into_inner(), made)
}

#[test]
fn a_pick_that_still_gives_its_recorded_algorithm_is_taken() {
    let ranges = Ranges::with(Some(&ONE));
    let (calls, made) = asked(&ranges, 20, |_, _| Ok(Made(RECORDED)));
    assert_eq!(calls, [(16, 1)]);
    assert_eq!(made.unwrap(), Made(RECORDED));
    assert!(ranges.moved().is_empty() && ranges.require_picks().is_ok());
}

#[test]
fn a_pick_that_moved_is_treated_as_missing_and_noted_once() {
    let ranges = Ranges::with(Some(&ONE));
    // The pick now gives another algorithm: the range's top, the heuristic's own pick.
    let (calls, made) = asked(&ranges, 20, |_, _| Ok(Made(OTHER)));
    assert_eq!(calls, [(16, 1), (64, 0)]);
    assert_eq!(made.unwrap(), Made(OTHER));
    // A barred algorithm where it was: the heuristic's own, passing over a barred one.
    let barred = |rows: u64, choice: usize| -> Result<Made, lt::LtError> {
        if (rows, choice) == (64, 0) || rows == 16 {
            Err(lt::LtError::Barred {
                what: "ff linear1".into(),
                pinned: rows,
                choice,
                config: "algo 67 tile 13 stages 36 split-K 1".into(),
                algo: [67, 13, 36, 1, 0, 0, 0, 0, 0],
            })
        } else {
            Ok(Made(OTHER))
        }
    };
    let (calls, made) = asked(&ranges, 30, barred);
    assert_eq!(calls, [(16, 1), (64, 0), (64, 1)]);
    assert_eq!(made.unwrap(), Made(OTHER));
    assert_eq!(ranges.moved().len(), 1, "{:?}", ranges.moved());
    assert!(ranges.require_picks().is_err());
}

#[test]
fn a_pick_with_no_recorded_algorithm_that_is_barred_is_treated_as_missing() {
    let ranges = Ranges::with(Some(&ONE));
    let barred_at_pick = |rows: u64, choice: usize| -> Result<Made, lt::LtError> {
        if (rows, choice) == (80, 2) {
            Err(lt::LtError::Barred {
                what: "ff linear1".into(),
                pinned: rows,
                choice,
                config: "algo 67 tile 313 stages 36 split-K 1".into(),
                algo: [67, 313, 36, 1, 0, 0, 0, 0, 0],
            })
        } else {
            Ok(Made(OTHER))
        }
    };
    let (calls, made) = asked(&ranges, 50, barred_at_pick);
    assert_eq!(calls, [(80, 2), (128, 0)]);
    assert_eq!(made.unwrap(), Made(OTHER));
    assert_eq!(ranges.moved().len(), 1, "{:?}", ranges.moved());
}

#[test]
fn a_pick_with_no_recorded_algorithm_is_taken_as_it_is() {
    let ranges = Ranges::with(Some(&ONE));
    let (calls, made) = asked(&ranges, 50, |_, _| Ok(Made(OTHER)));
    assert_eq!(calls, [(80, 2)]);
    assert_eq!(made.unwrap(), Made(OTHER));
    assert!(ranges.moved().is_empty());
}

/// An fp16-output product's split-K must add its partials in fp32, as its
/// products accumulate, so no committed pick of
/// an FP8 or fp16 product (both put out fp16) adds them in fp16
/// (`lt::reduces_outside_compute`).
#[test]
fn no_committed_fp16_out_pick_adds_its_split_k_partials_in_fp16() {
    let mut bad = Vec::new();
    for t in TABLES {
        for (key, picks) in t.picks {
            if !matches!(key.0, Kind::Fp8 | Kind::Fp16) {
                continue;
            }
            for (r, &(streams, choice, config)) in picks.iter().enumerate() {
                if let Some(c) = config
                    && lt::reduces_outside_compute(&c)
                {
                    bad.push(format!(
                        "{} at {} ms in {}: {key:?}, range {r} (to {} streams), pick ({streams}, {choice}) {c:?}",
                        t.card, t.lookahead_ms, t.precision, t.tops[r]
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} picks: {bad:#?}", bad.len());
}
