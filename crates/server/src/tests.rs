use super::*;

#[test]
fn the_slabs_hold_a_quarter_more_rows_than_the_stream_limit_by_default() {
    assert_eq!(state_rows(2048, 0.25), 2048 + 512 + 2);
    assert_eq!(state_rows(2048, 0.0), 2048 + 2);
    // A part of a row is a row: three streams get one spare.
    assert_eq!(state_rows(3, 0.25), 3 + 1 + 2);
}

#[test]
fn the_most_streams_that_fit_count_their_spare_rows() {
    for spare in [0.25, 0.0, 0.5, 0.1] {
        for fit in 2..3000 {
            let most = streams_that_fit(fit, spare);
            assert!(
                state_rows(most, spare) <= fit && state_rows(most + 1, spare) > fit,
                "{most} streams for {fit} rows, --spare-rows {spare}"
            );
        }
    }
}

/// A cuda rows error in the server's flags: the rows asked for and the
/// most streams whose rows fit.
#[test]
fn a_cuda_rows_error_names_the_most_streams_whose_rows_fit() {
    let e = voxasr_backend_cuda::backend::Error::Rows {
        rows: 14_082,
        row: 7_435_008,
        widest: 80,
        need: (14_082 + 8) * 7_435_008,
        free: 101_388_517_376,
        fit: 13_628,
        precision: voxasr_model::Precision::Fp8,
    };
    let msg = cuda_startup_error(e, Some(14_080)).to_string();
    for part in [
        "--max-streams 14080 asks for 14082 state rows",
        "the rows alone fit to --max-streams 13626",
    ] {
        assert!(msg.contains(part), "{part:?} missing from {msg}");
    }
}

#[test]
fn spare_rows_widen_the_slabs_and_not_a_run() {
    // A run spans at most the streams: the per-step buffers are sized by the
    // span, not the slabs.
    for spare in [0.0, 0.25, 1.0] {
        assert_eq!(
            backend_rows(2048, spare),
            (state_rows(2048, spare), 2048 + 2),
            "--spare-rows {spare}"
        );
    }
}

#[test]
fn a_cuda_step_past_the_range_table_names_the_max_step_rows_that_runs() {
    let e = voxasr_backend_cuda::backend::Error::StepRows {
        asked: 1024,
        most: 512,
    };
    let msg = cuda_startup_error(e, Some(2048)).to_string();
    for part in ["1024", "--max-step-rows 512 at most"] {
        assert!(msg.contains(part), "{part:?} missing from {msg}");
    }
}

/// The cuda backend's settings on CUDA device `device`.
fn cuda(device: usize) -> Cuda {
    Cuda {
        device,
        cuda_include: Some("include".into()),
        cubin_cache: "cubins".into(),
    }
}

/// A start's options, asking for `device`.
fn asking(device: Device) -> Options {
    Options {
        model: Source::Dir("package".into()),
        cache: "cache".into(),
        lookaheads: vec![],
        max_streams: Some(64),
        tick_rule: true,
        cores: 8,
        spare_rows: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        grpc: None,
        precision: None,
        tls: None,
        api_keys: vec![],
        device,
        tick: Duration::from_millis(20),
        idle_timeout: Duration::from_secs(10),
        lame_duck: Duration::ZERO,
        drain_timeout: Duration::from_secs(30),
        segment: Duration::from_secs(10),
        min_endpointing: Some(Floors::Every(Duration::ZERO)),
        word_hold: Holds::Every(0),
        cache_lock_timeout: Duration::from_secs(60),
        max_step_runs: 16,
        max_step_rows: None,
        calibration_audio: None,
        max_file_bytes: 25 << 20,
        language: None,
        isolator: Default::default(),
        turns: Default::default(),
    }
}

type Read = Box<dyn FnOnce(usize) -> Result<Card, voxasr_backend_cuda::backend::Error>>;

/// The driver reading CUDA device 3 as `name` of `capability`, the driver
/// at CUDA 13.0.
fn found(name: &'static str, capability: (i32, i32)) -> Read {
    found_on(name, capability, 13_000)
}

/// The driver at `driver` (cuDriverGetVersion's number) reading CUDA device 3
/// as `name` of `capability`.
fn found_on(name: &'static str, capability: (i32, i32), driver: i32) -> Read {
    Box::new(move |device| {
        assert_eq!(device, 3, "the device asked for");
        Ok(Card {
            name: name.to_owned(),
            capability,
            driver,
        })
    })
}

/// No card read, for `why` in the driver's words.
fn no_card(why: &'static str) -> Read {
    Box::new(move |_| Err(voxasr_backend_cuda::backend::Error::Start(why.to_owned())))
}

/// What `options` start on with `read` reading the card, or the refusal.
fn chose(options: &Options, read: Read) -> Result<Choice, String> {
    choose(options, read).map_err(|e| e.to_string())
}

/// The cuda backend on CUDA device 3, read as `name` of `capability`.
fn on(name: &'static str, capability: (i32, i32)) -> Chosen {
    chose(&asking(Device::Cuda(cuda(3))), found(name, capability))
        .unwrap()
        .chosen
}

/// With no card the cuda backend runs on, the start is refused, naming why: in
/// the driver's words where it reads none, both versions where the driver is
/// older than CUDA 13.0, and the card and the floor where it is older than 7.5.
/// Nothing names a CPU path or a `--device` to take one.
#[test]
fn no_card_the_cuda_backend_runs_on_refuses_the_start_naming_why() {
    for (read, parts) in [
        (
            no_card("no CUDA driver library (libcuda) on this host"),
            vec!["no CUDA driver library (libcuda) on this host"],
        ),
        (
            found_on("NVIDIA L4", (8, 9), 12_090),
            vec!["CUDA 12.9", "CUDA 13.0"],
        ),
        (
            found("Tesla V100-SXM2-16GB", (7, 0)),
            vec![
                "Tesla V100-SXM2-16GB is compute capability 7.0",
                "7.5 or newer",
            ],
        ),
    ] {
        let e = chose(&asking(Device::Cuda(cuda(3))), read).unwrap_err();
        for part in ["no card the cuda backend runs on"]
            .into_iter()
            .chain(parts)
        {
            assert!(e.contains(part), "{part:?} missing from {e}");
        }
        for gone in ["--device", "ONNX Runtime", "CPU"] {
            assert!(!e.contains(gone), "{gone:?} in {e}");
        }
    }
}

/// A card the cuda backend runs on runs it, at the fp16 kernels' floor
/// (7.5) too, and the start log says which card.
#[test]
fn a_card_the_cuda_backend_runs_on_runs_it() {
    for (name, capability) in [("NVIDIA L4", (8, 9)), ("Tesla T4", (7, 5))] {
        let c = chose(&asking(Device::Cuda(cuda(3))), found(name, capability)).unwrap();
        match &c.chosen {
            Chosen::Cuda {
                device,
                cuda_include,
                cubin_cache,
                card,
            } => assert_eq!(
                (*device, cuda_include, cubin_cache, card.capability),
                (3, &"include".into(), &"cubins".into(), capability),
                "{name}"
            ),
            #[cfg(feature = "fake")]
            other => panic!("{name}: the cuda backend, not {other:?}"),
        }
        let (major, minor) = capability;
        for part in [name, &format!("compute capability {major}.{minor}")] {
            assert!(c.why.contains(part), "{part:?} missing from {}", c.why);
        }
        assert_eq!(c.chosen.name(), "cuda");
    }
}

/// A driver at CUDA 13.0 runs the cuda backend; one older refuses the
/// start (no_card_the_cuda_backend_runs_on_refuses_the_start_naming_why).
#[test]
fn a_driver_at_cuda_13_runs_the_cuda_backend() {
    let c = chose(
        &asking(Device::Cuda(cuda(3))),
        found_on("NVIDIA L4", (8, 9), 13_000),
    )
    .unwrap();
    assert!(matches!(c.chosen, Chosen::Cuda { .. }), "{c:?}");
}

/// The cuda backend's kernels compile at start: with no CUDA headers the
/// start is refused, naming the flag.
#[test]
fn a_start_with_no_cuda_headers_is_refused_naming_the_flag() {
    let headless = Cuda {
        cuda_include: None,
        ..cuda(3)
    };
    let e = chose(&asking(Device::Cuda(headless)), found("NVIDIA L4", (8, 9))).unwrap_err();
    assert!(e.contains("--cuda-include"), "{e}");
}

/// What the cuda backend refuses on the card is refused at the choice.
#[test]
fn the_card_refuses_what_the_cuda_backend_refuses() {
    let spare = Options {
        spare_rows: Some(0.25),
        ..asking(Device::Cuda(cuda(3)))
    };
    let e = chose(&spare, found("NVIDIA L4", (8, 9))).unwrap_err();
    assert!(e.contains("--spare-rows 0.25 on the cuda backend"), "{e}");
    let fp8 = Options {
        precision: Some(Precision::Fp8),
        ..asking(Device::Cuda(cuda(3)))
    };
    let e = chose(&fp8, found("NVIDIA A100-SXM4-80GB", (8, 0))).unwrap_err();
    assert!(
        e.contains("--precision fp8 on NVIDIA A100-SXM4-80GB"),
        "{e}"
    );
}

/// The turn models run where the backend runs: on the cuda backend's card,
/// with its CUDA headers and cubin cache, and beside the fake backend on ONNX
/// Runtime's CPU provider.
#[test]
fn the_turn_models_run_on_the_backends_card() {
    assert_eq!(
        turn_place(&on("NVIDIA L4", (8, 9))),
        TurnPlace::Card {
            device: 3,
            kernels: voxasr_turn::cuda::Kernels {
                include: "include".into(),
                cache: "cubins".into(),
            },
        }
    );
    #[cfg(feature = "fake")]
    {
        let fake = Chosen::Fake(FakeDevice {
            warm_up: Duration::ZERO,
            fp8: true,
            ..Default::default()
        });
        assert_eq!(turn_place(&fake), TurnPlace::OrtCpu { threads: 4 });
    }
}

/// A card without FP8, picked through the seam start-up reads it by: auto on an
/// FP8 package runs fp16 there and says why, naming the card as one this
/// project does not test; an explicit fp8 is refused, naming fp16; an explicit
/// fp16 runs.
#[test]
fn a_card_without_fp8_runs_fp16_under_auto_naming_it_untested_and_refuses_fp8() {
    let a100 = on("NVIDIA A100-SXM4-80GB", (8, 0));
    let (p, why) = running(None, FP8, &a100).unwrap();
    assert_eq!(p, Precision::Fp16);
    let why = why.expect("a reason");
    for part in [
        "NVIDIA A100-SXM4-80GB",
        "compute capability 8.0",
        "FP8",
        "not a card this project tests",
    ] {
        assert!(why.contains(part), "{part:?} missing from {why}");
    }
    let e = running(Some(Precision::Fp8), FP8, &a100).unwrap_err();
    for part in [
        "--precision fp8",
        "NVIDIA A100-SXM4-80GB",
        "compute capability 8.0",
        "--precision fp16",
    ] {
        assert!(e.contains(part), "{part:?} missing from {e}");
    }
    assert_eq!(
        running(Some(Precision::Fp16), FP8, &a100),
        Ok((Precision::Fp16, None))
    );
    let l4 = on("NVIDIA L4", (8, 9));
    assert_eq!(running(None, FP8, &l4), Ok((Precision::Fp8, None)));
    let t4 = on("Tesla T4", (7, 5));
    let (p, why) = running(None, FP8, &t4).unwrap();
    assert_eq!(p, Precision::Fp16);
    assert!(why.is_some_and(|w| w.contains("not a card this project tests")));
}

/// A card that runs no FP8 calibrates nothing: a release's start there
/// runs fp16 for the card's reason and writes no scales file.
#[cfg(feature = "fake")]
#[test]
fn a_card_without_fp8_does_not_calibrate_a_release() {
    let (release, cache, audio) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    voxasr_model::synthetic::write_release(release.path());
    std::fs::create_dir_all(audio.path().join("synthetic")).unwrap();
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures/steps.flac"),
        audio.path().join("synthetic/steps.flac"),
    )
    .unwrap();
    let stop = AtomicBool::new(false);
    let files = release_files(&Source::Dir(release.path().into()), cache.path(), &stop).unwrap();
    let chosen = Chosen::Fake(FakeDevice {
        warm_up: Duration::ZERO,
        fp8: false,
        ..Default::default()
    });
    let (_, running) = release_loaded(
        files,
        cache.path(),
        None,
        &chosen,
        Some(audio.path().into()),
        &stop,
    )
    .unwrap();
    assert_eq!(running.running, Precision::Fp16);
    assert!(
        running
            .instead
            .as_deref()
            .is_some_and(|w| w.contains("without FP8")),
        "{running:?}"
    );
    assert_eq!(running.scales, None);
    assert!(!cache.path().join("scales").exists(), "a scales file");
}

/// The slab's check counts the rows alone, so the count it gives is not one
/// that starts: the message says which it is.
#[test]
fn too_many_cuda_rows_name_the_max_streams_the_rows_alone_fit_to() {
    let e = voxasr_backend_cuda::backend::Error::Rows {
        rows: 14_090,
        row: 7_435_008,
        widest: 160,
        need: (14_090 + 8) * 7_435_008,
        free: 101_388_517_376,
        fit: 13_628,
        precision: voxasr_model::Precision::Fp16,
    };
    let msg = cuda_startup_error(e, Some(14_080)).to_string();
    for part in [
        "14090 state rows and 8 of the lookahead groups' own",
        "the 160 ms group's in fp16",
        "--max-streams 14080 asks for 14090 state rows",
        "the rows alone fit to --max-streams 13626",
        "the weights, step buffers and graphs need room too",
    ] {
        assert!(msg.contains(part), "{part:?} missing from {msg}");
    }
    assert!(
        !msg.contains("13626 at most") && !msg.contains("--spare-rows"),
        "{msg}"
    );
}

/// `/metrics` adds up the rows each lookahead's steps copied.
#[test]
fn the_metrics_count_the_rows_the_steps_copied_by_lookahead() {
    use voxasr_engine::engine::{Report, StepReport};
    let step = |group, copies| StepReport {
        group,
        members: 4,
        rows: 4,
        runs: 1,
        copies,
        tokens: 0,
        took: Duration::from_millis(5),
        live: 4,
        closing: 0,
        overdue: 0,
        files: 0,
    };
    let m = Metrics::new();
    for copies in [(3, 0), (2, 0)] {
        let report = Report {
            steps: vec![step(0, copies.0), step(1, copies.1)],
            ..Report::default()
        };
        m.observe(&report, &[160, 560], &[0, 0], 0);
    }
    let text = m.text();
    for series in [
        "voxasr_step_row_copies_total{lookahead_ms=\"160\"} 5\n",
        "voxasr_step_row_copies_total{lookahead_ms=\"560\"} 0\n",
    ] {
        assert!(text.contains(series), "{series:?} in\n{text}");
    }
}

/// A connect the tick rule refuses (`admission::Budget`'s rule) is answered as
/// a full server's on every protocol, and counted as "tick".
#[tokio::test]
async fn a_tick_refusal_is_answered_as_a_full_server_on_every_protocol() {
    use voxasr_engine::admission::Refusal;
    let tick = connect::Refused::Admission(Refusal::Tick { lookahead_ms: 160 });
    let full = connect::Refused::Admission(Refusal::Full);
    async fn read(r: axum::response::Response) -> (u16, Option<String>, serde_json::Value) {
        let status = r.status().as_u16();
        let retry = r
            .headers()
            .get("retry-after")
            .map(|v| v.to_str().unwrap().to_owned());
        let body = axum::body::to_bytes(r.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, retry, serde_json::from_slice(&body).unwrap())
    }
    let said = "the tick has no room for another stream in the 160 ms group";
    let (status, _, body) = read(deepgram::refusal(&tick, "r")).await;
    assert_eq!(
        (status, &body["err_code"], &body["err_msg"]),
        (503, &"SERVICE_UNAVAILABLE".into(), &said.into()),
        "Deepgram and Flux"
    );
    let (status, _, body) = read(openai::refusal(&tick)).await;
    assert_eq!(
        (status, &body["error"]["code"], &body["error"]["message"]),
        (503, &"unavailable".into(), &said.into()),
        "OpenAI Realtime"
    );
    let (status, retry, body) = read(openai::file::file_refusal(&tick)).await;
    assert_eq!(
        (status, retry.as_deref(), &body["error"]["code"]),
        (503, Some("1"), &"unavailable".into()),
        "OpenAI files"
    );
    assert_eq!(riva::refusal(&tick).code(), tonic::Code::ResourceExhausted);
    assert_eq!(riva::refusal(&tick).message(), said);
    for (what, a, b) in [
        (
            "Deepgram",
            read(deepgram::refusal(&tick, "r")).await,
            read(deepgram::refusal(&full, "r")).await,
        ),
        (
            "OpenAI",
            read(openai::refusal(&tick)).await,
            read(openai::refusal(&full)).await,
        ),
        (
            "files",
            read(openai::file::file_refusal(&tick)).await,
            read(openai::file::file_refusal(&full)).await,
        ),
    ] {
        assert_eq!(
            (a.0, a.1),
            (b.0, b.1),
            "{what}: the status and Retry-After of a full server"
        );
    }
    assert_eq!(riva::refusal(&full).code(), tonic::Code::ResourceExhausted);
    assert_eq!(tick.reason(), "tick");
}

/// A Realtime reopen waits out a refusal for room, the tick's included,
/// and gives any other at once.
#[tokio::test(start_paused = true)]
async fn a_reopen_waits_out_a_tick_refusal_as_it_does_a_full_one() {
    use voxasr_engine::admission::Refusal;
    for (e, tries) in [
        (Refusal::Full, connect::REOPEN_TRIES + 1),
        (
            Refusal::GroupFull { lookahead_ms: 160 },
            connect::REOPEN_TRIES + 1,
        ),
        (
            Refusal::Tick { lookahead_ms: 160 },
            connect::REOPEN_TRIES + 1,
        ),
        (Refusal::Draining, 1),
        (Refusal::NoLookahead { lookahead_ms: 160 }, 1),
        (Refusal::Stopped, 1),
    ] {
        let mut asked = 0;
        let got = connect::retried(|| -> Result<(), Refusal> {
            asked += 1;
            Err(e.clone())
        })
        .await;
        assert_eq!((got, asked), (Err(e.clone()), tries), "{e:?}");
    }
    let mut asked = 0;
    let got = connect::retried(|| {
        asked += 1;
        if asked < 3 {
            Err(Refusal::Tick { lookahead_ms: 160 })
        } else {
            Ok(asked)
        }
    })
    .await;
    assert_eq!(got, Ok(3), "a stream once room is made");
}

/// With a budget, the metrics give the host's scale and the most streams
/// of each group alone the rule admits, as admission works them out, after
/// each tick; without one, neither.
#[test]
fn the_metrics_give_the_tick_rules_scale_and_admits_only_with_a_budget() {
    use voxasr_engine::admission::{Admission, Budget, Curve};
    let ms = Duration::from_millis;
    let budget = Budget {
        tick: ms(20),
        a: Duration::from_micros(1900),
        b: Duration::from_micros(100),
        c: Duration::from_micros(500),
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
    };
    let groups = [(160, 10_000, 1, ms(160)), (1120, 10_000, 1, ms(1120))];
    let none = Admission::new(64, &groups, None);
    let m = Metrics::new();
    m.tick_rule(&none, &[160, 1120]);
    let text = m.text();
    assert!(
        !text.contains("voxasr_tick_scale") && !text.contains("voxasr_tick_admits"),
        "{text}"
    );
    let a = Admission::new(64, &groups, Some(budget));
    let m = Metrics::new();
    for scale in [1.0, 2.0] {
        a.set_scale(scale);
        m.tick_rule(&a, &[160, 1120]);
        let text = m.text();
        let value = |name: &str| -> f64 {
            text.lines()
                .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
                .unwrap_or_else(|| panic!("{name} in\n{text}"))
        };
        assert_eq!(value("voxasr_tick_scale"), scale);
        for (group, ms) in [(0, 160), (1, 1120)] {
            let want = a.admits(group).unwrap() as f64;
            assert_eq!(
                value(&format!("voxasr_tick_admits{{lookahead_ms=\"{ms}\"}}")),
                want,
                "{ms} ms at {scale}"
            );
        }
    }
    assert_eq!((a.admits(0), a.admits(1)), (Some(40), Some(76)), "at 2");
}

/// Each tick's time and the host's part of it, the tick less its steps'
/// time: a 12 ms tick with steps of 3 and 5 ms in two
/// groups leaves 4 ms, and a 20 ms tick with no step is the host's alone.
#[test]
fn the_metrics_give_each_ticks_time_and_the_hosts_part() {
    use voxasr_engine::engine::{Report, StepReport};
    let step = |group, ms| StepReport {
        group,
        members: 4,
        rows: 4,
        runs: 1,
        copies: 0,
        tokens: 0,
        took: Duration::from_millis(ms),
        live: 4,
        closing: 0,
        overdue: 0,
        files: 0,
    };
    let m = Metrics::new();
    let stepped = Report {
        steps: vec![step(0, 3), step(1, 5)],
        took: Duration::from_millis(12),
        host: Duration::from_millis(4),
        ..Report::default()
    };
    m.tick(&stepped);
    m.tick(&Report {
        took: Duration::from_millis(20),
        host: Duration::from_millis(20),
        ..Report::default()
    });
    let text = m.text();
    let value = |name: &str| -> f64 {
        text.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
            .unwrap_or_else(|| panic!("{name} in\n{text}"))
    };
    // A millisecond a bucket to 100 ms: the 12 ms tick is past 0.011 and at
    // 0.012, the 4 ms host's part past 0.003 and at 0.004.
    for (name, count, sum, le, under) in [
        ("voxasr_tick_seconds", 2.0, 0.032, "0.011", 0.0),
        ("voxasr_tick_seconds", 2.0, 0.032, "0.012", 1.0),
        ("voxasr_tick_seconds", 2.0, 0.032, "0.1", 2.0),
        ("voxasr_tick_host_seconds", 2.0, 0.024, "0.003", 0.0),
        ("voxasr_tick_host_seconds", 2.0, 0.024, "0.004", 1.0),
        ("voxasr_tick_host_seconds", 2.0, 0.024, "1.6", 2.0),
    ] {
        assert_eq!(value(&format!("{name}_count")), count, "{name}");
        assert!(
            (value(&format!("{name}_sum")) - sum).abs() < 1e-12,
            "{name}: {}",
            value(&format!("{name}_sum"))
        );
        assert_eq!(
            value(&format!("{name}_bucket{{le=\"{le}\"}}")),
            under,
            "{name} at or under {le}"
        );
    }
}

/// `/metrics` adds up each lookahead's step members by class.
#[test]
fn the_metrics_count_the_steps_members_by_class() {
    use voxasr_engine::engine::{Report, StepReport};
    let step = StepReport {
        group: 0,
        members: 8,
        rows: 8,
        runs: 1,
        copies: 1,
        tokens: 0,
        took: Duration::from_millis(5),
        live: 3,
        closing: 2,
        overdue: 1,
        files: 1,
    };
    let m = Metrics::new();
    for _ in 0..2 {
        let report = Report {
            steps: vec![step.clone()],
            ..Report::default()
        };
        m.observe(&report, &[160], &[0], 0);
    }
    let text = m.text();
    for (class, n) in [("live", 6), ("closing", 4), ("overdue", 2), ("file", 2)] {
        let series = format!(
            "voxasr_step_class_members_total{{class=\"{class}\",lookahead_ms=\"160\"}} {n}\n"
        );
        assert!(text.contains(&series), "{series:?} in\n{text}");
    }
}

/// `/metrics` gives the finishes running at the last tick and each finish's
/// ticks from its ask to its answer.
#[test]
fn the_metrics_give_the_finishes_running_and_each_finishs_ticks() {
    use voxasr_engine::engine::Report;
    let m = Metrics::new();
    for (running, ticks) in [(5, vec![2, 3]), (2, vec![2])] {
        let report = Report {
            finishes: running,
            finish_ticks: ticks,
            ..Report::default()
        };
        m.observe(&report, &[160], &[0], 0);
    }
    let text = m.text();
    for series in [
        "voxasr_finishes_running 2\n",
        "voxasr_finish_ticks_bucket{le=\"2\"} 2\n",
        "voxasr_finish_ticks_bucket{le=\"3\"} 3\n",
        "voxasr_finish_ticks_sum 7\n",
        "voxasr_finish_ticks_count 3\n",
    ] {
        assert!(text.contains(series), "{series:?} in\n{text}");
    }
    for gone in [
        "voxasr_scratch_rows",
        "voxasr_finish_rows",
        "voxasr_finishes_waiting",
    ] {
        assert!(!text.contains(gone), "{gone} in\n{text}");
    }
}

/// The cuda backend on an L4.
fn cuda_device() -> Chosen {
    on("NVIDIA L4", (8, 9))
}

/// A backend that steps rows by index holds no spare rows. With the cuda
/// backend the slab is `--max-streams` rows and two more, and a share above
/// none is refused with the reason; where the engine packs, the share is a
/// quarter unless told.
#[test]
fn the_cuda_backend_holds_no_spare_rows_and_refuses_a_share_above_none() {
    for asked in [None, Some(0.0)] {
        let spare = spare_rows(&cuda_device(), asked).unwrap();
        assert_eq!(spare, 0.0, "{asked:?}");
        assert_eq!(backend_rows(2048, spare), (2048 + 2, 2048 + 2), "{asked:?}");
    }
    for share in [0.25, 0.01, 1.0] {
        let msg = spare_rows(&cuda_device(), Some(share))
            .unwrap_err()
            .to_string();
        for part in [
            format!("--spare-rows {share} on the cuda backend"),
            "steps rows by index".to_owned(),
            "a row a stream and two more".to_owned(),
            "leave --spare-rows out".to_owned(),
        ] {
            assert!(msg.contains(&part), "{part:?} missing from {msg}");
        }
        assert!(!msg.contains("--max-streams"), "a flag not given: {msg}");
    }
    #[cfg(feature = "fake")]
    {
        let fake = Chosen::Fake(FakeDevice {
            warm_up: Duration::ZERO,
            fp8: true,
            ..Default::default()
        });
        assert_eq!(spare_rows(&fake, None).unwrap(), 0.25);
        assert_eq!(spare_rows(&fake, Some(0.5)).unwrap(), 0.5);
        assert_eq!(spare_rows(&fake, Some(0.0)).unwrap(), 0.0);
    }
}

#[test]
fn a_cuda_lookahead_the_model_lacks_names_the_ones_it_runs() {
    for asked in [vec![40], vec![160, 40]] {
        let e = voxasr_backend_cuda::backend::Error::Lookahead {
            asked: asked.clone(),
            runs: vec![80, 320, 560],
        };
        let msg = cuda_startup_error(e, Some(2048)).to_string();
        assert!(
            msg.contains(&format!("{asked:?}"))
                && msg.contains("--lookahead of 80, 320 and 560 ms, any of them"),
            "{msg}"
        );
    }
}

#[test]
fn a_cuda_lookahead_that_does_not_fit_names_the_flags_that_start() {
    let no_room = |loaded: Vec<(u32, u64)>| voxasr_backend_cuda::backend::Error::NoRoom {
        failed: 560,
        cause: "out of memory".into(),
        loaded,
        free: 0,
        rest: vec![560, 1120],
    };
    let msg =
        cuda_startup_error(no_room(vec![(160, 1 << 30), (80, 1 << 30)]), Some(2048)).to_string();
    assert!(
        msg.ends_with("start with --lookahead 160,80 or a smaller --max-streams"),
        "{msg}"
    );
    let msg = cuda_startup_error(no_room(vec![]), Some(2048)).to_string();
    assert!(msg.ends_with("start with a smaller --max-streams"), "{msg}");
}

/// Without `--max-streams` the backend was sized from the card: its
/// refusals say what ran out at the build bound, and name the flag only as
/// the way to start with fewer, never as asked.
#[test]
fn a_start_sized_from_the_card_is_refused_without_naming_a_flag_as_given() {
    let rows = voxasr_backend_cuda::backend::Error::Rows {
        rows: 2,
        row: 7_435_008,
        widest: 160,
        need: (2 + 8) * 7_435_008,
        free: 101_388_517_376,
        fit: 1,
        precision: voxasr_model::Precision::Fp8,
    };
    let no_room = |loaded: Vec<(u32, u64)>| voxasr_backend_cuda::backend::Error::NoRoom {
        failed: 560,
        cause: "out of memory".into(),
        loaded,
        free: 0,
        rest: vec![560, 1120],
    };
    let msgs = [
        cuda_startup_error(rows, None).to_string(),
        cuda_startup_error(no_room(vec![(160, 1 << 30)]), None).to_string(),
        cuda_startup_error(no_room(vec![]), None).to_string(),
    ];
    for msg in &msgs {
        assert!(!msg.contains("--max-streams 2"), "a flag not given: {msg}");
        assert!(
            !msg.contains("a smaller --max-streams"),
            "a flag not given: {msg}"
        );
        assert!(
            msg.contains("build bound") && msg.contains("6 GiB reserve"),
            "{msg}"
        );
    }
    assert!(
        msgs[0].contains("the rows alone fit to 0 streams"),
        "{}",
        msgs[0]
    );
    assert!(
        msgs[1].contains("start with --lookahead 160 or --max-streams under"),
        "{}",
        msgs[1]
    );
    assert!(
        msgs[2].contains("start with --max-streams under"),
        "{}",
        msgs[2]
    );
}

/// The recogniser on ONNX Runtime is not the server's: voxasr-backend-ort is
/// none of the server's dependencies, and the cuda backend takes it as a
/// dev-dependency alone, its GPU tests' fp32 reference.
#[test]
fn guard_onnx_runtimes_recogniser_is_no_dependency_of_the_server() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let sections = |name: &str| -> Vec<String> {
        let text = std::fs::read_to_string(crates.join(name).join("Cargo.toml")).unwrap();
        let mut at = String::new();
        let mut found = Vec::new();
        for line in text.lines() {
            if line.starts_with('[') {
                at = line.trim().to_owned();
            } else if line.trim_start().starts_with("voxasr-backend-ort") {
                found.push(at.clone());
            }
        }
        found
    };
    assert_eq!(
        sections("server"),
        Vec::<String>::new(),
        "crates/server/Cargo.toml"
    );
    assert_eq!(
        sections("backend-cuda"),
        ["[dev-dependencies]"],
        "crates/backend-cuda/Cargo.toml"
    );
}

/// jemalloc is the server's default allocator, and the image's
/// build keeps the server's default features.
#[test]
fn guard_the_server_and_its_image_build_with_jemalloc_by_default() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    assert!(
        manifest
            .lines()
            .any(|l| l.trim() == r#"default = ["jemalloc"]"#),
        "the server's default features are not jemalloc alone"
    );
    let dockerfile = std::fs::read_to_string(root.join("../../Dockerfile")).unwrap();
    let build: Vec<&str> = dockerfile
        .lines()
        .filter(|l| l.contains("cargo build") && l.contains("-p voxasr-server"))
        .collect();
    assert_eq!(build.len(), 1, "one build of the server: {build:?}");
    assert!(
        !build[0].contains("--no-default-features"),
        "the image builds the server without its default features: {}",
        build[0]
    );
}

/// The image carries Smart Turn's model for `--turn-scorer smart-turn` and Silero VAD's for
/// `--turn-vad`, each checked by SHA-256, with Smart Turn's BSD-2-Clause notice, the MIT notice of
/// Whisper, whose encoder it is built on, and Silero VAD's MIT notice.
#[test]
fn guard_the_image_carries_its_turn_models_and_their_notices() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    for (env, model, sha) in [
        (
            "VOXASR_SMART_TURN",
            "/opt/voxasr/turn/smart-turn-v3.2-gpu.onnx",
            "SMART_TURN_SHA256",
        ),
        (
            "VOXASR_TURN_VAD",
            "/opt/voxasr/turn/silero_vad.onnx",
            "SILERO_VAD_SHA256",
        ),
    ] {
        assert!(
            dockerfile.contains(&format!("{env}={model}")),
            "the image names no {env}"
        );
        assert!(
            dockerfile.contains(&format!("echo \"${sha}  {model}\" | sha256sum -c -")),
            "{model} is not checked by {sha}"
        );
    }
    assert!(
        dockerfile
            .lines()
            .any(|l| l.starts_with("COPY tools/image/licenses ")),
        "the image carries no notices"
    );
    for (file, licence) in [
        ("smart-turn.LICENSE", "BSD 2-Clause License"),
        ("whisper.LICENSE", "MIT License"),
        ("silero-vad.LICENSE", "MIT License"),
    ] {
        let text = std::fs::read_to_string(root.join("tools/image/licenses").join(file))
            .unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(text.starts_with(licence), "{file} is not the {licence}");
    }
}

/// Only the voxasr binary sets the global allocator: a library that set it
/// would set it for every crate that links it, and two settings fail to link.
#[test]
fn guard_only_the_binary_sets_the_global_allocator() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut setters = Vec::new();
    for entry in walk(&src) {
        let text = std::fs::read_to_string(&entry).unwrap();
        if text.lines().any(|l| l.trim() == "#[global_allocator]") {
            setters.push(entry.strip_prefix(&src).unwrap().display().to_string());
        }
    }
    assert_eq!(
        setters,
        ["main.rs"],
        "the global allocator set outside main.rs"
    );
}

/// Every .rs file under `dir`, sorted.
fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// The session loops over a socket in memory, against an engine stream the
/// test holds: its input takes one message and is read only when the test
/// says, as the engine holds a stream's input while its finishes wait.
mod sessions {
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use axum::extract::ws::Message;
    use base64::Engine as _;
    use tokio::sync::mpsc;
    use tokio::time::Instant;
    use voxasr_engine::engine::{self, Event, Input};
    use voxasr_engine::framing::Framing;
    use voxasr_engine::text::Text;

    use super::*;

    const IDLE: Duration = Duration::from_millis(500);
    const CHUNK: Duration = Duration::from_millis(20);

    /// The client's messages in, the server's out.
    struct Socket {
        client: mpsc::Receiver<Message>,
        server: mpsc::UnboundedSender<Message>,
    }

    impl futures_util::Stream for Socket {
        type Item = Result<Message, axum::Error>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.client.poll_recv(cx).map(|m| m.map(Ok))
        }
    }

    impl futures_util::Sink<Message> for Socket {
        type Error = axum::Error;

        fn poll_ready(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(self: Pin<&mut Self>, m: Message) -> Result<(), Self::Error> {
            self.server.send(m).map_err(axum::Error::new)
        }

        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn poll_close(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    struct Held {
        /// The client's side of the socket: room for one message.
        client: mpsc::Sender<Message>,
        server: mpsc::UnboundedReceiver<Message>,
        input: mpsc::Receiver<(std::time::Instant, Input)>,
        events: mpsc::Sender<Event>,
    }

    fn state() -> Arc<State> {
        Arc::new(State {
            serving: OnceLock::new(),
            keys: Vec::new(),
            metrics: Arc::new(Metrics::new()),
            ready: AtomicBool::new(true),
            close_all: watch::channel(false).0,
            sessions: AtomicUsize::new(0),
            ended: Notify::new(),
            idle_timeout: IDLE,
            max_file_bytes: 1 << 20,
            turns: TurnOptions {
                idle_timeout: IDLE,
                ..Default::default()
            },
        })
    }

    /// A socket, a live session and an engine stream whose input holds one.
    fn held() -> (Socket, Live, engine::Session, Held) {
        let (client, from_client) = mpsc::channel(1);
        let (to_client, server) = mpsc::unbounded_channel();
        let (input, input_rx) = mpsc::channel(1);
        let (events_tx, events) = mpsc::channel(16);
        let socket = Socket {
            client: from_client,
            server: to_client,
        };
        let stream = engine::Session {
            id: 1,
            input,
            events,
            voice: None,
            isolated: false,
        };
        let held = Held {
            client,
            server,
            input: input_rx,
            events: events_tx,
        };
        (socket, Live::new(state(), "deepgram"), stream, held)
    }

    fn text() -> Arc<Text> {
        Arc::new(Text::new(vec!["<unk>".into(), "\u{2581}a".into()], &[]).unwrap())
    }

    fn timeline() -> Timeline {
        Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160)
    }

    fn deepgram() -> voxasr_protocol::deepgram::Session {
        let setup = Arc::new(voxasr_protocol::deepgram::Setup {
            model: Model {
                uuid: "00000000-0000-0000-0000-000000000001".into(),
                info: ModelInfo {
                    name: "voxasr-160".into(),
                    version: "1".into(),
                    arch: "voxasr".into(),
                },
            },
            text: text(),
            timeline: timeline(),
            segment_s: 10.0,
        });
        let params =
            voxasr_protocol::deepgram::Params::parse("encoding=linear16&sample_rate=16000")
                .unwrap();
        voxasr_protocol::deepgram::Session::new(setup, params, "r".into(), "t".into())
    }

    fn realtime() -> voxasr_protocol::openai::Session {
        let setup = Arc::new(voxasr_protocol::openai::Setup {
            lookahead_ms: 160,
            lookaheads: vec![160],
            floor_ms: 0,
            text: text(),
            timeline: timeline(),
            prompts: None,
        });
        voxasr_protocol::openai::Session::new(
            setup,
            voxasr_protocol::openai::Config::for_model(None),
            "s".into(),
        )
    }

    /// 20 ms of a tone at 16 kHz as linear16.
    fn linear16(samples: usize) -> Vec<u8> {
        (0..samples)
            .flat_map(|i| (((i as f32 * 0.1).sin() * 8000.0) as i16).to_le_bytes())
            .collect()
    }

    /// `samples` at the Realtime default of 24 kHz linear16, as an append.
    fn append(samples: usize) -> Message {
        let audio = base64::engine::general_purpose::STANDARD.encode(linear16(samples));
        Message::Text(
            serde_json::json!({"type": "input_audio_buffer.append", "audio": audio})
                .to_string()
                .into(),
        )
    }

    /// Sends `message()` every 20 ms for `n` messages, each read off the
    /// socket before the next goes; the instant of the last.
    async fn send_every_chunk(h: &Held, n: usize, message: impl Fn() -> Message) -> Instant {
        for i in 0..n {
            tokio::time::sleep(CHUNK).await;
            if h.client.try_send(message()).is_err() {
                panic!("the session left message {i} of {n} unread, 20 ms after the one before");
            }
        }
        Instant::now()
    }

    /// The server's messages so far: none may be a close.
    fn no_close(h: &mut Held) {
        while let Ok(m) = h.server.try_recv() {
            assert!(!matches!(m, Message::Close(_)), "closed: {m:?}");
        }
    }

    /// The idle timeout counts from the client's last message: a client that
    /// sends every 20 ms is not closed for idle while its Finalize waits on the
    /// engine, and the idle close comes the idle timeout after its last
    /// message.
    #[tokio::test(start_paused = true)]
    async fn a_deepgram_client_sending_every_20_ms_is_not_closed_for_idle_while_its_finalize_waits()
    {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::deepgram::run(socket, live, stream, deepgram()));
        h.client
            .try_send(Message::Text(r#"{"type":"Finalize"}"#.into()))
            .unwrap();
        // Ten idle timeouts of audio.
        let last = send_every_chunk(&h, 250, || Message::Binary(linear16(320).into())).await;
        no_close(&mut h);
        let close = loop {
            match h.server.recv().await.expect("a close") {
                Message::Close(c) => break c.expect("a close frame"),
                _ => continue,
            }
        };
        assert_eq!(
            (close.code, close.reason.as_str()),
            (1011, "NET-0001"),
            "the idle close"
        );
        let waited = Instant::now() - last;
        assert!(
            waited >= IDLE && waited < IDLE + CHUNK,
            "the idle close came {waited:?} after the last message"
        );
        session.await.unwrap();
    }

    /// The same for a Realtime client whose commit waits; its idle
    /// ends the stream with a close, which the engine reads once it reads again.
    #[tokio::test(start_paused = true)]
    async fn a_realtime_client_sending_every_20_ms_is_not_closed_for_idle_while_its_commit_waits() {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::openai::run(socket, live, stream, realtime()));
        h.client
            .try_send(Message::Text(
                r#"{"type":"session.update","session":{}}"#.into(),
            ))
            .unwrap();
        tokio::time::sleep(CHUNK).await;
        h.client.try_send(append(480)).unwrap();
        tokio::time::sleep(CHUNK).await;
        h.client
            .try_send(Message::Text(
                r#"{"type":"input_audio_buffer.commit"}"#.into(),
            ))
            .unwrap();
        let last = send_every_chunk(&h, 250, || append(480)).await;
        no_close(&mut h);
        // The engine reads again; the stream's close comes the idle timeout after the last message.
        let closed = loop {
            match h.input.try_recv() {
                Ok((_, Input::Close { .. })) => break Instant::now(),
                Ok(_) => continue,
                Err(_) => tokio::time::sleep(Duration::from_millis(1)).await,
            }
        };
        let waited = closed - last;
        assert!(
            waited >= IDLE && waited < IDLE + CHUNK,
            "the stream was closed {waited:?} after the last message"
        );
        drop(h);
        session.await.unwrap();
    }

    /// A session holds at most 30 s of audio the engine has not taken; past
    /// that it stops reading its socket, and its idle timer stops with it
    /// until it reads again, when it reads what the client sent meanwhile
    /// first. A client silent since its last message is closed at once.
    #[tokio::test(start_paused = true)]
    async fn past_30_s_of_audio_held_a_session_stops_reading_and_its_idle_timer_with_it() {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::deepgram::run(socket, live, stream, deepgram()));
        // Two seconds a message: the session holds 30 s after sixteen.
        let two_s = || Message::Binary(linear16(32_000).into());
        send_every_chunk(&h, 16, two_s).await;
        let mut unread = 0;
        for _ in 0..5 {
            tokio::time::sleep(CHUNK).await;
            unread += usize::from(h.client.try_send(two_s()).is_err());
        }
        assert!(unread >= 4, "the session read on past its bound");
        tokio::time::sleep(IDLE * 10).await;
        no_close(&mut h);
        // The engine takes the audio from here; the message the client sent
        // past the bound is read, and the idle close comes a timeout after.
        let resumed = Instant::now();
        let waited = idle_close(&mut h).await - resumed;
        assert!(
            waited >= IDLE && waited < IDLE + 2 * CHUNK,
            "the idle close came {waited:?} after the session read again"
        );
        session.await.unwrap();

        // Silent since its last message read: closed once the engine reads.
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::deepgram::run(socket, live, stream, deepgram()));
        send_every_chunk(&h, 16, two_s).await;
        tokio::time::sleep(IDLE * 10).await;
        no_close(&mut h);
        let resumed = Instant::now();
        let waited = idle_close(&mut h).await - resumed;
        assert!(
            waited < CHUNK,
            "the idle close came {waited:?} after the session read again"
        );
        session.await.unwrap();
    }

    /// The engine reading again, the Deepgram idle close and when it came.
    async fn idle_close(h: &mut Held) -> Instant {
        let close = loop {
            while h.input.try_recv().is_ok() {}
            match h.server.try_recv() {
                Ok(Message::Close(c)) => break c.expect("a close frame"),
                Ok(_) => continue,
                Err(_) => tokio::time::sleep(Duration::from_millis(1)).await,
            }
        };
        assert_eq!((close.code, close.reason.as_str()), (1011, "NET-0001"));
        Instant::now()
    }

    /// The same bound for a Realtime session, whose idle ends the stream with
    /// a close the engine reads once it reads again.
    #[tokio::test(start_paused = true)]
    async fn past_30_s_of_audio_held_a_realtime_session_stops_reading_and_its_idle_timer_with_it() {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::openai::run(socket, live, stream, realtime()));
        h.client
            .try_send(Message::Text(
                r#"{"type":"session.update","session":{}}"#.into(),
            ))
            .unwrap();
        // Two seconds at 24 kHz a message.
        send_every_chunk(&h, 16, || append(48_000)).await;
        let mut unread = 0;
        for _ in 0..5 {
            tokio::time::sleep(CHUNK).await;
            unread += usize::from(h.client.try_send(append(48_000)).is_err());
        }
        assert!(unread >= 4, "the session read on past its bound");
        tokio::time::sleep(IDLE * 10).await;
        no_close(&mut h);
        let resumed = Instant::now();
        let closed = loop {
            match h.input.try_recv() {
                Ok((_, Input::Close { .. })) => break Instant::now(),
                Ok(_) => continue,
                Err(_) => tokio::time::sleep(Duration::from_millis(1)).await,
            }
        };
        let waited = closed - resumed;
        assert!(
            waited >= IDLE && waited < IDLE + 2 * CHUNK,
            "the stream was closed {waited:?} after the session read again"
        );
        drop(h);
        session.await.unwrap();
    }

    fn flux() -> voxasr_protocol::flux::Session {
        let setup = Arc::new(voxasr_protocol::flux::Setup {
            text: text(),
            timeline: timeline(),
            pause_ms: 500,
            rescore_ms: 100,
        });
        let params = voxasr_protocol::flux::Params::parse(
            "model=flux-general-en&encoding=linear16&sample_rate=16000",
        )
        .unwrap();
        voxasr_protocol::flux::Session::new(setup, params, "r".into())
    }

    fn riva() -> voxasr_protocol::riva::Session {
        use voxasr_riva::AudioEncoding;
        use voxasr_riva::asr::{RecognitionConfig, StreamingRecognitionConfig};
        let setup = Arc::new(voxasr_protocol::riva::Setup {
            text: text(),
            timeline: timeline(),
        });
        let config = StreamingRecognitionConfig {
            config: Some(RecognitionConfig {
                encoding: AudioEncoding::LinearPcm.into(),
                sample_rate_hertz: 16_000,
                language_code: "en-US".into(),
                ..Default::default()
            }),
            interim_results: true,
        };
        let params =
            voxasr_protocol::riva::Params::streaming(&config, &[160], Default::default()).unwrap();
        voxasr_protocol::riva::Session::new(setup, &params, None)
    }

    /// The same bound for a `/v2` session, whose idle closes 1011 with
    /// `NET-0001` as Deepgram's does.
    #[tokio::test(start_paused = true)]
    async fn past_30_s_of_audio_held_a_flux_session_stops_reading_and_its_idle_timer_with_it() {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::flux::run(socket, live, stream, flux()));
        let two_s = || Message::Binary(linear16(32_000).into());
        send_every_chunk(&h, 16, two_s).await;
        let mut unread = 0;
        for _ in 0..5 {
            tokio::time::sleep(CHUNK).await;
            unread += usize::from(h.client.try_send(two_s()).is_err());
        }
        assert!(unread >= 4, "the session read on past its bound");
        tokio::time::sleep(IDLE * 10).await;
        no_close(&mut h);
        let resumed = Instant::now();
        let waited = idle_close(&mut h).await - resumed;
        assert!(
            waited >= IDLE && waited < IDLE + 2 * CHUNK,
            "the idle close came {waited:?} after the session read again"
        );
        session.await.unwrap();
    }

    /// The same bound for a Riva stream, whose idle finishes it as its
    /// half-close would, with a close the engine reads once it reads again.
    #[tokio::test(start_paused = true)]
    async fn past_30_s_of_audio_held_a_riva_stream_stops_reading_and_its_idle_timer_with_it() {
        use voxasr_riva::asr::StreamingRecognizeRequest;
        use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
        let (_socket, live, stream, mut h) = held();
        let (client, requests) = mpsc::channel(1);
        let requests = Box::pin(futures_util::stream::unfold(requests, |mut r| async move {
            r.recv().await.map(|m| (m, r))
        }));
        let (out, _answers) = mpsc::channel(32);
        let session = tokio::spawn(crate::riva::run(requests, live, stream, riva(), out));
        let two_s = || {
            Ok::<_, tonic::Status>(StreamingRecognizeRequest {
                streaming_request: Some(StreamingRequest::AudioContent(linear16(32_000))),
                ..Default::default()
            })
        };
        for i in 0..16 {
            tokio::time::sleep(CHUNK).await;
            assert!(
                client.try_send(two_s()).is_ok(),
                "the stream left request {i} of 16 unread, 20 ms after the one before"
            );
        }
        let mut unread = 0;
        for _ in 0..5 {
            tokio::time::sleep(CHUNK).await;
            unread += usize::from(client.try_send(two_s()).is_err());
        }
        assert!(unread >= 4, "the stream read on past its bound");
        tokio::time::sleep(IDLE * 10).await;
        let resumed = Instant::now();
        let closed = loop {
            match h.input.try_recv() {
                Ok((_, Input::Close { .. })) => break Instant::now(),
                Ok(_) => continue,
                Err(_) => tokio::time::sleep(Duration::from_millis(1)).await,
            }
        };
        let waited = closed - resumed;
        assert!(
            waited >= IDLE && waited < IDLE + 2 * CHUNK,
            "the stream was closed {waited:?} after it read again"
        );
        drop((h, client));
        session.await.unwrap();
    }

    /// The server's messages until its close.
    async fn closed(h: &mut Held) -> Option<axum::extract::ws::CloseFrame> {
        loop {
            if let Message::Close(c) = h.server.recv().await.expect("a close") {
                return c;
            }
        }
    }

    /// A closing session reads its client no more, and its idle timer stops
    /// with it (`drive::drive`): a CloseStream whose end the engine holds for ten
    /// idle timeouts closes at the end, normally.
    #[tokio::test(start_paused = true)]
    async fn a_deepgram_close_stream_waits_out_the_engine_past_the_idle_timeout() {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::deepgram::run(socket, live, stream, deepgram()));
        h.client
            .try_send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
            .unwrap();
        tokio::time::sleep(IDLE * 10).await;
        no_close(&mut h);
        h.events.send(Event::Closed).await.unwrap();
        let close = closed(&mut h).await.expect("a close frame");
        assert_eq!(close.code, 1000, "{close:?}");
        session.await.unwrap();
    }

    /// The same for a `/v2` session's CloseStream.
    #[tokio::test(start_paused = true)]
    async fn a_flux_close_stream_waits_out_the_engine_past_the_idle_timeout() {
        let (socket, live, stream, mut h) = held();
        let session = tokio::spawn(crate::flux::run(socket, live, stream, flux()));
        h.client
            .try_send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
            .unwrap();
        tokio::time::sleep(IDLE * 10).await;
        no_close(&mut h);
        h.events.send(Event::Closed).await.unwrap();
        assert_eq!(closed(&mut h).await, None, "a close with no frame");
        session.await.unwrap();
    }

    /// The same for a Riva stream its idle timeout has closed: the close
    /// reaches the engine once, and the stream ends OK at the engine's end.
    #[tokio::test(start_paused = true)]
    async fn a_riva_stream_closed_for_idle_waits_out_the_engine_past_the_idle_timeout() {
        use voxasr_riva::asr::StreamingRecognizeRequest;
        use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
        let (_socket, live, stream, mut h) = held();
        let (client, requests) = mpsc::channel(1);
        let requests = Box::pin(futures_util::stream::unfold(requests, |mut r| async move {
            r.recv().await.map(|m| (m, r))
        }));
        let (out, mut answers) = mpsc::channel(32);
        let session = tokio::spawn(crate::riva::run(requests, live, stream, riva(), out));
        client
            .try_send(Ok::<_, tonic::Status>(StreamingRecognizeRequest {
                streaming_request: Some(StreamingRequest::AudioContent(linear16(320))),
                ..Default::default()
            }))
            .unwrap();
        let mut closes = 0;
        for _ in 0..10 {
            tokio::time::sleep(IDLE).await;
            while let Ok((_, i)) = h.input.try_recv() {
                closes += usize::from(matches!(i, Input::Close { .. }));
            }
        }
        assert_eq!(closes, 1, "the idle's close, once");
        assert!(
            answers.try_recv().is_err(),
            "nothing sent before the engine's end"
        );
        h.events.send(Event::Closed).await.unwrap();
        session.await.unwrap();
        assert!(answers.recv().await.is_none(), "the stream ends OK");
        drop(client);
    }

    /// The engine's events come before the client's next message
    /// (`drive::drive`): with the engine's end and a client's audio both
    /// waiting, a Deepgram session ends without reading the audio.
    #[tokio::test(start_paused = true)]
    async fn a_deepgram_session_takes_the_engines_end_before_a_waiting_message() {
        let (socket, live, stream, mut h) = held();
        h.events.try_send(Event::Closed).unwrap();
        h.client
            .try_send(Message::Binary(linear16(320).into()))
            .unwrap();
        crate::deepgram::run(socket, live, stream, deepgram()).await;
        assert!(h.input.try_recv().is_err(), "the audio was read first");
    }

    /// The same for a `/v2` session.
    #[tokio::test(start_paused = true)]
    async fn a_flux_session_takes_the_engines_end_before_a_waiting_message() {
        let (socket, live, stream, mut h) = held();
        h.events.try_send(Event::Closed).unwrap();
        h.client
            .try_send(Message::Binary(linear16(320).into()))
            .unwrap();
        crate::flux::run(socket, live, stream, flux()).await;
        assert!(h.input.try_recv().is_err(), "the audio was read first");
    }

    /// The same for a Realtime session, which holds its first audio, so the
    /// message is one it answers with an error.
    #[tokio::test(start_paused = true)]
    async fn a_realtime_session_takes_the_engines_end_before_a_waiting_message() {
        let (socket, live, stream, mut h) = held();
        h.events.try_send(Event::Closed).unwrap();
        h.client
            .try_send(Message::Text(r#"{"type":"no.such.event"}"#.into()))
            .unwrap();
        crate::openai::run(socket, live, stream, realtime()).await;
        while let Ok(m) = h.server.try_recv() {
            if let Message::Text(t) = m {
                assert!(
                    !t.contains(r#""type":"error""#),
                    "the message was read first: {t}"
                );
            }
        }
    }

    /// The same for a Riva stream.
    #[tokio::test(start_paused = true)]
    async fn a_riva_stream_takes_the_engines_end_before_a_waiting_request() {
        use voxasr_riva::asr::StreamingRecognizeRequest;
        use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
        let (_socket, live, stream, mut h) = held();
        h.events.try_send(Event::Closed).unwrap();
        let request = Ok::<_, tonic::Status>(StreamingRecognizeRequest {
            streaming_request: Some(StreamingRequest::AudioContent(linear16(320))),
            ..Default::default()
        });
        let (out, _answers) = mpsc::channel(32);
        let requests = futures_util::stream::iter([request]);
        crate::riva::run(requests, live, stream, riva(), out).await;
        assert!(h.input.try_recv().is_err(), "the audio was read first");
    }

    /// The engine's events channel, closed: the engine ended the stream.
    fn end_the_stream(h: &mut Held) {
        drop(std::mem::replace(&mut h.events, mpsc::channel(1).0));
    }

    /// The engine ending the stream is the session's loss (a `drive::Protocol`
    /// hook): Deepgram closes 1011 with `NET-0000`.
    #[tokio::test(start_paused = true)]
    async fn a_deepgram_session_whose_stream_the_engine_ends_closes_1011() {
        let (socket, live, stream, mut h) = held();
        end_the_stream(&mut h);
        crate::deepgram::run(socket, live, stream, deepgram()).await;
        let close = closed(&mut h).await.expect("a close frame");
        assert_eq!((close.code, close.reason.as_str()), (1011, "NET-0000"));
    }

    /// The same for `/v2`: 1011 with `NET-0000`.
    #[tokio::test(start_paused = true)]
    async fn a_flux_session_whose_stream_the_engine_ends_closes_1011() {
        let (socket, live, stream, mut h) = held();
        end_the_stream(&mut h);
        crate::flux::run(socket, live, stream, flux()).await;
        let close = closed(&mut h).await.expect("a close frame");
        assert_eq!((close.code, close.reason.as_str()), (1011, "NET-0000"));
    }

    /// The same for Realtime: 1011.
    #[tokio::test(start_paused = true)]
    async fn a_realtime_session_whose_stream_the_engine_ends_closes_1011() {
        let (socket, live, stream, mut h) = held();
        end_the_stream(&mut h);
        crate::openai::run(socket, live, stream, realtime()).await;
        let close = closed(&mut h).await.expect("a close frame");
        assert_eq!(close.code, 1011);
    }

    /// The same for Riva: the stream ends `INTERNAL`.
    #[tokio::test(start_paused = true)]
    async fn a_riva_stream_the_engine_ends_ends_internal() {
        let (_socket, live, stream, mut h) = held();
        end_the_stream(&mut h);
        let (out, mut answers) = mpsc::channel(32);
        let requests = futures_util::stream::pending::<
            Result<voxasr_riva::asr::StreamingRecognizeRequest, tonic::Status>,
        >();
        crate::riva::run(requests, live, stream, riva(), out).await;
        let status = answers.recv().await.expect("an end").expect_err("a status");
        assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
    }
}

fn running(
    asked: Option<Precision>,
    package: Option<voxasr_model::Precision>,
    chosen: &Chosen,
) -> Result<(Precision, Option<String>), String> {
    precision(asked, package, chosen)
        .map(|r| {
            assert_eq!((r.asked, r.package), (asked, package));
            (r.running, r.instead)
        })
        .map_err(|e| e.to_string())
}

const FP8: Option<voxasr_model::Precision> = Some(voxasr_model::Precision::Fp8);
const FP16: Option<voxasr_model::Precision> = Some(voxasr_model::Precision::Fp16);

/// Auto runs the precision the package's manifest names.
#[test]
fn auto_runs_the_packages_own_precision() {
    assert_eq!(
        running(None, FP8, &cuda_device()),
        Ok((Precision::Fp8, None))
    );
    assert_eq!(
        running(None, FP16, &cuda_device()),
        Ok((Precision::Fp16, None))
    );
}

/// An explicit precision is never changed, whatever the package's.
#[test]
fn an_explicit_precision_is_run_as_asked() {
    for package in [FP8, FP16, None] {
        for (asked, device) in [
            (Precision::Fp8, cuda_device()),
            (Precision::Fp16, cuda_device()),
        ] {
            assert_eq!(
                running(Some(asked), package, &device),
                Ok((asked, None)),
                "{asked:?} on {device:?}, the package's {package:?}"
            );
        }
    }
}

/// A manifest that names no precision has nothing for auto to run.
#[test]
fn auto_on_a_manifest_that_names_no_precision_is_refused_naming_the_field_and_the_flag() {
    for device in [cuda_device()] {
        let e = running(None, None, &device).unwrap_err();
        for part in [
            "manifest.json",
            "precision",
            "--precision fp8",
            "--precision fp16",
        ] {
            assert!(e.contains(part), "{part:?} in {e:?}");
        }
    }
}

/// Each precision's name, as the flag, the log and /metrics give it.
#[test]
fn precisions_are_named_as_the_flag_names_them() {
    assert_eq!(
        [Precision::Fp8, Precision::Fp16].map(|p| p.to_string()),
        ["fp8", "fp16"]
    );
    assert_eq!(
        Precision::from(voxasr_model::Precision::Fp16),
        Precision::Fp16
    );
}

/// The cuda backend checks and maps its precision's runtime file alone
/// where the package has both.
#[cfg(feature = "fake")]
#[test]
fn a_cuda_start_checks_its_precisions_runtime_file_alone() {
    let dir = tempfile::tempdir().unwrap();
    crate::fake::write_package(dir.path()).unwrap();
    let meta_path = dir.path().join(voxasr_model::META);
    let mut meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    meta["runtime"] =
        serde_json::json!({"fp8": "runtime.fp8.safetensors", "fp16": "runtime.fp16.safetensors"});
    std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    std::fs::write(dir.path().join("runtime.fp8.safetensors"), b"fp8").unwrap();
    std::fs::write(dir.path().join("runtime.fp16.safetensors"), b"fp16").unwrap();
    crate::fake::seal(dir.path()).unwrap();
    for (precision, file, other) in [
        (
            Precision::Fp8,
            "runtime.fp8.safetensors",
            "runtime.fp16.safetensors",
        ),
        (
            Precision::Fp16,
            "runtime.fp16.safetensors",
            "runtime.fp8.safetensors",
        ),
    ] {
        let mut p = Package::open(dir.path()).unwrap();
        let set = check(&mut p, &cuda_device(), &[], precision).unwrap();
        assert_eq!(set, [file], "{precision}");
        assert!(p.path(other).is_err(), "{precision}");
    }
}

/// The `created` timestamp's format: RFC 3339 in UTC to the millisecond,
/// sub-millisecond time cut off, against each instant's string as Python's
/// datetime gives it. An instant before the epoch reads as the epoch.
#[test]
fn rfc3339_millis_gives_utc_to_the_millisecond() {
    use std::time::{Duration, UNIX_EPOCH};
    for (ms, want) in [
        (0, "1970-01-01T00:00:00.000Z"),
        (951_782_400_001, "2000-02-29T00:00:00.001Z"),
        (1_709_210_096_789, "2024-02-29T12:34:56.789Z"),
        (1_704_067_199_999, "2023-12-31T23:59:59.999Z"),
        (1_794_915_497_533, "2026-11-17T11:38:17.533Z"),
        (4_107_542_400_000, "2100-03-01T00:00:00.000Z"),
        (253_402_300_799_999, "9999-12-31T23:59:59.999Z"),
    ] {
        let t = UNIX_EPOCH + Duration::from_millis(ms);
        assert_eq!(crate::deepgram::rfc3339_millis(t), want, "{ms} ms");
    }
    let last_nanosecond = UNIX_EPOCH + Duration::from_nanos(1_704_067_199_999_999_999);
    assert_eq!(
        crate::deepgram::rfc3339_millis(last_nanosecond),
        "2023-12-31T23:59:59.999Z"
    );
    assert_eq!(
        crate::deepgram::rfc3339_millis(UNIX_EPOCH - Duration::from_secs(1)),
        "1970-01-01T00:00:00.000Z"
    );
}

#[test]
fn the_turn_models_warm_at_one_and_each_power_of_two_up_to_the_stream_limit() {
    assert_eq!(warm_sizes(1), [1]);
    assert_eq!(warm_sizes(4), [1, 2, 4]);
    assert_eq!(
        warm_sizes(1000),
        [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000]
    );
    assert_eq!(
        warm_sizes(1024),
        [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    );
}

/// A release's precision: with its FP8 activation scales, auto runs FP8 where
/// the card does and fp16 where it does not; with none, auto runs fp16 and says
/// why there are none, and an explicit FP8 is refused naming why and fp16.
#[test]
fn a_release_runs_fp8_only_with_its_scales() {
    let r = |asked, scales, chosen: &Chosen| {
        release_precision(asked, scales, chosen)
            .map(|r| (r.running, r.instead))
            .map_err(|e| e.to_string())
    };
    let none = "calibration did not run: the audio is not there";
    let t4 = on("Tesla T4", (7, 5));
    assert_eq!(r(None, Ok(()), &cuda_device()), Ok((Precision::Fp8, None)));
    let (p, why) = r(None, Ok(()), &t4).unwrap();
    assert_eq!(p, Precision::Fp16);
    assert!(why.is_some_and(|w| w.contains("FP8")), "the card's reason");
    assert_eq!(
        r(None, Err(none), &cuda_device()),
        Ok((Precision::Fp16, Some(none.into())))
    );
    assert_eq!(
        r(Some(Precision::Fp8), Ok(()), &cuda_device()),
        Ok((Precision::Fp8, None))
    );
    assert_eq!(
        r(Some(Precision::Fp16), Err(NO_SCALES), &cuda_device()),
        Ok((Precision::Fp16, None))
    );
    let e = r(Some(Precision::Fp8), Err(none), &cuda_device()).unwrap_err();
    for part in ["--precision fp8", none, "--precision fp16"] {
        assert!(e.contains(part), "{part:?} in {e:?}");
    }
}

/// The loop itself (`drive::drive`): a scripted protocol that logs each hook it
/// is called on, over a transport in memory, against an engine stream the
/// test holds. One test for each wait and each hook.
mod drive_loop {
    use std::sync::Mutex;

    use tokio::sync::mpsc;
    use voxasr_engine::engine::{self, Event, Input};
    use voxasr_protocol::Action;

    use super::*;
    use crate::drive::{Actions, Incoming, Protocol, Stream, Transport, drive};
    use crate::pending::{MOST, Pending};

    const IDLE: Duration = Duration::from_millis(500);

    type Log = Arc<Mutex<Vec<String>>>;

    /// The client's messages, numbered, in; the session's strings and its
    /// close out.
    struct Fake {
        client: mpsc::Receiver<Incoming<u32>>,
        sent: mpsc::UnboundedSender<String>,
        log: Log,
        fail_sends: bool,
    }

    impl Transport for Fake {
        type In = u32;
        type Out = String;
        type Close = &'static str;

        async fn next(&mut self) -> Incoming<u32> {
            self.client.recv().await.unwrap_or(Incoming::Gone)
        }
        async fn send(&mut self, m: String) -> bool {
            !self.fail_sends && self.sent.send(m).is_ok()
        }
        async fn close(&mut self, close: &'static str) {
            self.log.lock().unwrap().push(format!("closed {close}"));
        }
    }

    /// What the scripted session answers: message `n` is active when `n` is
    /// even, a message of 1,000 asks the engine for more than the queue
    /// holds, 7 asks for an extra, 9 closes; after 5 the session is closing.
    struct Scripted {
        log: Log,
        pings: bool,
        closing: bool,
    }

    impl Scripted {
        fn note(&self, what: impl Into<String>) {
            self.log.lock().unwrap().push(what.into());
        }
    }

    impl Protocol for Scripted {
        type In = u32;
        type Out = String;
        type Close = &'static str;
        type Extra = u32;

        fn start(&mut self) -> Actions<Self> {
            self.note("start");
            vec![Action::Send("hello".into())]
        }
        fn event(&mut self, _: Event) -> Actions<Self> {
            self.note("event");
            Vec::new()
        }
        fn lost(&mut self) -> Actions<Self> {
            self.note("lost");
            vec![Action::Close("lost")]
        }
        fn drain(&mut self) -> Actions<Self> {
            self.note("drain");
            Vec::new()
        }
        fn idle(&mut self) -> Actions<Self> {
            self.note("idle");
            vec![Action::Close("idle")]
        }
        fn idle_timeout(&self) -> Duration {
            IDLE
        }
        fn half_close(&mut self) -> Actions<Self> {
            self.note("half-close");
            Vec::new()
        }
        fn message(&mut self, n: u32) -> (bool, Actions<Self>) {
            self.note(format!("message {n}"));
            self.closing |= n == 5;
            let out = match n {
                1000 => vec![Action::Engine(Input::Audio(vec![0.0; MOST]))],
                7 => vec![Action::Extra(7), Action::Send("after the extra".into())],
                9 => vec![Action::Close("asked")],
                _ => Vec::new(),
            };
            (n.is_multiple_of(2), out)
        }
        fn ping_is_activity(&self) -> bool {
            self.pings
        }
        fn closing(&self) -> bool {
            self.closing
        }
        async fn extra(&mut self, x: u32, _: &mut Stream, _: &mut Pending) -> Actions<Self> {
            self.note(format!("extra {x}"));
            vec![Action::Send("the extra's".into())]
        }
    }

    struct Rig {
        client: mpsc::Sender<Incoming<u32>>,
        sent: mpsc::UnboundedReceiver<String>,
        input: mpsc::Receiver<(std::time::Instant, Input)>,
        events: Option<mpsc::Sender<Event>>,
        log: Log,
        state: Arc<State>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Rig {
        fn log(&self) -> Vec<String> {
            self.log.lock().unwrap().clone()
        }
    }

    /// The loop over a fresh transport and session; the engine's input
    /// holds one message and is read only when the test reads it.
    fn rig(pings: bool, fail_sends: bool) -> Rig {
        let state = Arc::new(State {
            serving: OnceLock::new(),
            keys: Vec::new(),
            metrics: Arc::new(Metrics::new()),
            ready: AtomicBool::new(true),
            close_all: watch::channel(false).0,
            sessions: AtomicUsize::new(0),
            ended: Notify::new(),
            idle_timeout: IDLE,
            max_file_bytes: 1 << 20,
            turns: Default::default(),
        });
        let log: Log = Arc::default();
        let (client, from_client) = mpsc::channel(16);
        let (to_client, sent) = mpsc::unbounded_channel();
        let (input_tx, input) = mpsc::channel(1);
        let (events_tx, events_rx) = mpsc::channel(16);
        let transport = Fake {
            client: from_client,
            sent: to_client,
            log: log.clone(),
            fail_sends,
        };
        let session = Scripted {
            log: log.clone(),
            pings,
            closing: false,
        };
        let stream = engine::Session {
            id: 1,
            input: input_tx,
            events: events_rx,
            voice: None,
            isolated: false,
        };
        let live = Live::new(state.clone(), "test");
        let task = tokio::spawn(drive(transport, live, stream, session));
        Rig {
            client,
            sent,
            input,
            events: Some(events_tx),
            log,
            state,
            task,
        }
    }

    async fn settle() {
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_messages_go_before_anything_is_read() {
        let mut r = rig(false, false);
        r.client.send(Incoming::Message(2)).await.unwrap();
        settle().await;
        assert_eq!(r.sent.recv().await.as_deref(), Some("hello"));
        assert_eq!(r.log()[..2], ["start", "message 2"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_engines_events_come_before_the_client() {
        let r = rig(false, false);
        r.events
            .as_ref()
            .unwrap()
            .send(Event::Closed)
            .await
            .unwrap();
        r.client.send(Incoming::Message(2)).await.unwrap();
        settle().await;
        assert_eq!(r.log()[1..3], ["event", "message 2"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_client_is_read_only_while_the_engines_queue_has_room() {
        let mut r = rig(false, false);
        // The first fills the engine's one place, the second the queue.
        r.client.send(Incoming::Message(1000)).await.unwrap();
        r.client.send(Incoming::Message(1000)).await.unwrap();
        r.client.send(Incoming::Message(2)).await.unwrap();
        settle().await;
        assert!(!r.log().contains(&"message 2".to_string()), "{:?}", r.log());
        r.input.recv().await.unwrap();
        settle().await;
        assert!(r.log().contains(&"message 2".to_string()), "{:?}", r.log());
    }

    #[tokio::test(start_paused = true)]
    async fn the_drain_asks_the_session_once() {
        let r = rig(false, false);
        settle().await;
        r.state.close_all.send(true).unwrap();
        settle().await;
        r.state.close_all.send(true).unwrap();
        settle().await;
        assert_eq!(
            r.log().iter().filter(|l| *l == "drain").count(),
            1,
            "{:?}",
            r.log()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_closing_session_is_read_no_more() {
        let r = rig(false, false);
        r.client.send(Incoming::Message(5)).await.unwrap();
        r.client.send(Incoming::Message(2)).await.unwrap();
        settle().await;
        assert!(!r.log().contains(&"message 2".to_string()), "{:?}", r.log());
    }

    #[tokio::test(start_paused = true)]
    async fn the_idle_timer_fires_without_activity() {
        let r = rig(false, false);
        tokio::time::sleep(IDLE + Duration::from_millis(10)).await;
        settle().await;
        assert_eq!(
            r.log().last().map(String::as_str),
            Some("closed idle"),
            "{:?}",
            r.log()
        );
        assert!(r.task.is_finished());
    }

    #[tokio::test(start_paused = true)]
    async fn activity_puts_the_idle_timer_back_and_other_messages_do_not() {
        let r = rig(false, false);
        for _ in 0..4 {
            tokio::time::sleep(IDLE / 2).await;
            r.client.send(Incoming::Message(2)).await.unwrap();
            settle().await;
        }
        assert!(
            !r.log().contains(&"idle".to_string()),
            "active: {:?}",
            r.log()
        );
        for _ in 0..4 {
            tokio::time::sleep(IDLE / 2).await;
            let _ = r.client.send(Incoming::Message(3)).await;
            settle().await;
        }
        assert!(
            r.log().contains(&"idle".to_string()),
            "inactive: {:?}",
            r.log()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_ping_is_activity_only_where_the_protocol_says() {
        for pings in [true, false] {
            let r = rig(pings, false);
            for _ in 0..4 {
                tokio::time::sleep(IDLE / 2).await;
                let _ = r.client.send(Incoming::Ping).await;
                settle().await;
            }
            assert_eq!(
                !r.log().contains(&"idle".to_string()),
                pings,
                "pings {pings}: {:?}",
                r.log()
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_half_close_asks_the_session_and_the_client_is_read_no_more() {
        let r = rig(false, false);
        r.client.send(Incoming::HalfClose).await.unwrap();
        r.client.send(Incoming::Message(2)).await.unwrap();
        settle().await;
        let log = r.log();
        assert!(log.contains(&"half-close".to_string()), "{log:?}");
        assert!(!log.contains(&"message 2".to_string()), "{log:?}");
        tokio::time::sleep(IDLE * 2).await;
        settle().await;
        assert!(
            !r.log().contains(&"idle".to_string()),
            "no idle timer once half-closed: {:?}",
            r.log()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_client_gone_ends_the_loop_with_nothing_sent() {
        let r = rig(false, false);
        r.client.send(Incoming::Gone).await.unwrap();
        settle().await;
        assert!(r.task.is_finished());
        assert!(
            !r.log().iter().any(|l| l.starts_with("closed")),
            "{:?}",
            r.log()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_engine_ending_the_stream_is_the_sessions_loss() {
        let mut r = rig(false, false);
        drop(r.events.take());
        settle().await;
        assert_eq!(r.log()[1..], ["lost", "closed lost"]);
        assert!(r.task.is_finished());
    }

    #[tokio::test(start_paused = true)]
    async fn an_extras_answer_runs_after_the_actions_already_there() {
        let mut r = rig(false, false);
        r.client.send(Incoming::Message(7)).await.unwrap();
        settle().await;
        assert_eq!(r.sent.recv().await.as_deref(), Some("hello"));
        assert_eq!(r.sent.recv().await.as_deref(), Some("after the extra"));
        assert_eq!(r.sent.recv().await.as_deref(), Some("the extra's"));
        assert!(r.log().contains(&"extra 7".to_string()), "{:?}", r.log());
    }

    #[tokio::test(start_paused = true)]
    async fn a_close_ends_the_loop_through_the_transport() {
        let r = rig(false, false);
        r.client.send(Incoming::Message(9)).await.unwrap();
        settle().await;
        assert_eq!(r.log().last().map(String::as_str), Some("closed asked"));
        assert!(r.task.is_finished());
    }

    #[tokio::test(start_paused = true)]
    async fn a_send_that_cannot_go_ends_the_loop() {
        let r = rig(false, true);
        settle().await;
        assert!(
            r.task.is_finished(),
            "the first message failed: {:?}",
            r.log()
        );
    }
}

/// The synthetic release of other sizes: 80, 320 and 560 ms, its default 320 ms.
#[cfg(feature = "fake")]
fn other_model() -> voxasr_model::Model {
    let d = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_release_of(d.path(), &voxasr_model::synthetic::OTHER);
    voxasr_model::release::Release::open(d.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model
}

/// Without --lookahead a start loads 160 ms where the model lists it, else
/// the release's default; one asked is loaded as asked.
#[cfg(feature = "fake")]
#[test]
fn a_start_loads_160_ms_where_listed_else_the_releases_default() {
    let other = other_model();
    assert_eq!(chosen_lookaheads(&[], &other), [320]);
    assert_eq!(chosen_lookaheads(&[560, 80], &other), [560, 80]);
    let d = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_release(d.path());
    let english = voxasr_model::release::Release::open(d.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model;
    assert_eq!(english.default_lookahead_ms, Some(1120));
    assert_eq!(chosen_lookaheads(&[], &english), [160]);
}

/// Each loaded lookahead's record takes its floor by the default floors'
/// gap rule where no --min-endpointing-ms is given: 400 ms at 320 ms.
#[cfg(feature = "fake")]
#[test]
fn the_floor_at_320_ms_is_400_ms_without_a_spec() {
    let mut o = asking(Device::Fake(FakeDevice::default()));
    o.min_endpointing = None;
    o.lookaheads = vec![320, 80];
    let records = lookahead_records(&o, &other_model()).unwrap();
    let floors: Vec<(u32, u32)> = records.values().map(|l| (l.ms, l.floor_ms)).collect();
    assert_eq!(floors, [(80, 480), (320, 400)]);
    o.lookaheads = vec![160];
    let e = lookahead_records(&o, &other_model())
        .err()
        .unwrap()
        .to_string();
    assert_eq!(
        e,
        "--lookahead 160: the model runs the 80, 320 and 560 ms lookaheads, any of them"
    );
}

#[cfg(feature = "fake")]
fn prompted_model() -> voxasr_model::Model {
    let d = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(d.path());
    voxasr_model::release::Release::open(d.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model
}

/// `--language` resolves through the release's dictionary to one prompt for
/// every stream, the release's default without it; a locale the dictionary does
/// not give, or any on a release without prompts, is refused naming it.
#[cfg(feature = "fake")]
#[test]
fn the_language_resolves_to_its_prompt_and_is_refused_where_none_is() {
    let m = prompted_model();
    assert_eq!(language_prompt(Some("de-DE"), &m), Ok(Some(9)));
    assert_eq!(
        language_prompt(Some("ja"), &m),
        Ok(Some(10)),
        "ja through ja-JP"
    );
    assert_eq!(language_prompt(None, &m), Ok(Some(101)), "auto");
    assert_eq!(
        language_prompt(Some("xx"), &m),
        Err("--language xx: the model's prompt dictionary gives no prompt for it".into())
    );
    let english = other_model();
    assert_eq!(language_prompt(None, &english), Ok(None));
    assert_eq!(
        language_prompt(Some("de-DE"), &english),
        Err("--language de-DE: the model has no language prompts, so it takes no language".into())
    );
}
