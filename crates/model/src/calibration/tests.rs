use sha2::{Digest, Sha256};

use super::*;

/// The list is the package's own: its SHA-256 is the one nemotron-ae09ba91d227's
/// manifest gives calibration.json.
#[test]
fn the_windows_are_the_packages_calibration_json() {
    let sha: String = Sha256::digest(WINDOWS.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        sha,
        "34cfd799af0b8681c25b5d93afdf355963d9801be622713006dc96ab0bfb439c"
    );
    let l = list(Kind::LibriSpeech);
    assert_eq!((l.samples, l.seed), (128, 0));
    assert_eq!(l.sets, ["dev-clean", "dev-other"]);
    assert_eq!(l.encodings, ["linear16", "mulaw"]);
}

/// calibrate.py's draw: at each lookahead, 128 samples, 32 of each set and
/// encoding, every id a LibriSpeech one of its set's.
#[test]
fn each_lookahead_has_32_samples_of_each_set_and_encoding() {
    for ms in [80, 160, 560, 1120] {
        let w = windows(Kind::LibriSpeech, ms).unwrap_or_else(|| panic!("{ms} ms"));
        assert_eq!(w.len(), 128, "{ms} ms");
        for set in ["dev-clean", "dev-other"] {
            for audio in [Audio::Linear16, Audio::Mulaw] {
                let n = w
                    .iter()
                    .filter(|s| s.set == set && s.audio == audio)
                    .count();
                assert_eq!(n, 32, "{ms} ms, {set}, {audio:?}");
            }
        }
        for s in w {
            let parts: Vec<&str> = s.id.split('-').collect();
            assert!(
                parts.len() == 3
                    && parts
                        .iter()
                        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())),
                "{ms} ms: {}",
                s.id
            );
        }
    }
    assert!(windows(Kind::LibriSpeech, 240).is_none());
}

/// tools/export/calibrate.py's FLEURS draw for 3.5: at each of its lookaheads,
/// 144 windows, 12 of each configuration and encoding, each a recording named
/// by FLEURS's file name.
#[test]
fn the_fleurs_windows_are_12_of_each_configuration_and_encoding_at_each_lookahead() {
    let l = list(Kind::Fleurs);
    let sets = ["en_us", "de_de", "es_419", "fr_fr", "ja_jp", "cmn_hans_cn"];
    assert_eq!((l.samples, l.seed), (144, 0));
    assert_eq!(l.sets, sets);
    assert_eq!(
        l.lookaheads.keys().collect::<Vec<_>>(),
        ["1120", "320", "560", "80"]
    );
    for ms in [80, 320, 560, 1120] {
        let w = windows(Kind::Fleurs, ms).unwrap_or_else(|| panic!("{ms} ms"));
        assert_eq!(w.len(), 144, "{ms} ms");
        for set in sets {
            for audio in [Audio::Linear16, Audio::Mulaw] {
                let n = w
                    .iter()
                    .filter(|s| s.set == set && s.audio == audio)
                    .count();
                assert_eq!(n, 12, "{ms} ms, {set}, {audio:?}");
            }
        }
        for s in w {
            let stem = s.id.strip_suffix(".wav").unwrap_or("");
            assert!(
                !stem.is_empty() && stem.bytes().all(|b| b.is_ascii_digit()),
                "{ms} ms: {}",
                s.id
            );
        }
    }
    assert!(windows(Kind::Fleurs, 160).is_none());
    assert!(
        utterances(Kind::Fleurs)
            .iter()
            .all(|(set, _)| sets.contains(set))
    );
}

/// A release takes FLEURS's windows where it has the prompt and LibriSpeech's
/// where it has none.
#[test]
fn a_release_with_the_prompt_takes_fleurs_windows() {
    assert_eq!(
        (Kind::of(true), Kind::of(false)),
        (Kind::Fleurs, Kind::LibriSpeech)
    );
}

/// Scales calibrated on one kind's windows are not taken for the other's: the
/// file names the windows list it was calibrated on.
#[test]
fn scales_of_one_kinds_windows_are_not_taken_for_the_others() {
    let cache = tempfile::tempdir().unwrap();
    write_scales(cache.path(), SHA, Kind::Fleurs, &some_scales()).unwrap();
    assert_eq!(
        read_scales(cache.path(), SHA, Kind::Fleurs),
        Ok(Some(some_scales()))
    );
    let e = read_scales(cache.path(), SHA, Kind::LibriSpeech).unwrap_err();
    assert!(e.contains("another windows list"), "{e}");
}

#[test]
fn the_utterances_are_every_one_a_sample_names() {
    let u = utterances(Kind::LibriSpeech);
    assert_eq!(u.len(), 495);
    assert!(
        u.iter()
            .all(|(set, _)| *set == "dev-clean" || *set == "dev-other")
    );
    assert!(u.contains(&("dev-clean", "3081-166546-0006")));
}

/// Each role's scale is the FP8 products' channel scale of its maximum
/// (ModelOpt 0.47.0's rule, held to ORT's and ModelOpt's own cases in
/// release::weights' tests), under the role's own name.
#[test]
fn each_roles_scale_is_the_rule_on_its_maximum() {
    let maxima = BTreeMap::from([
        ("r1.pos".to_owned(), 1.5f32),
        ("r1.layers.0.ff1_in".to_owned(), 12.25),
        ("r1.layers.0.ac".to_owned(), 0.0),
    ]);
    let got = scales(&maxima).unwrap();
    let want: BTreeMap<String, u16> = maxima
        .iter()
        .map(|(k, &m)| (k.clone(), channel_scale(m)))
        .collect();
    assert_eq!(got.0, want);
}

#[test]
fn a_maximum_not_finite_or_negative_is_refused_naming_its_role() {
    for bad in [f32::NAN, f32::INFINITY, -1.0] {
        let maxima = BTreeMap::from([
            ("r1.pos".to_owned(), 1.5f32),
            ("r1.layers.3.prob".to_owned(), bad),
        ]);
        let e = scales(&maxima).unwrap_err();
        assert!(
            e.contains("r1.layers.3.prob") && e.contains(&bad.to_string()),
            "{e}"
        );
    }
}

#[test]
fn the_larger_of_two_readings_keeps_a_nan_either_side() {
    assert_eq!(larger(1.0, 2.0), 2.0);
    assert_eq!(larger(2.0, 1.0), 2.0);
    assert!(larger(f32::NAN, 1.0).is_nan());
    assert!(larger(1.0, f32::NAN).is_nan());
    assert!(larger(0.0, f32::NAN).is_nan());
}

/// A layer's attention input and its cache's concatenation with it take
/// the larger of their maxima, each layer and lookahead on its own.
#[test]
fn a_group_takes_its_largest_maximum_in_each_layer_and_lookahead() {
    let maxima = BTreeMap::from([
        ("r1.layers.0.att_in".to_owned(), 1.0f32),
        ("r1.layers.0.kv_in".to_owned(), 3.0),
        ("r1.layers.1.att_in".to_owned(), 5.0),
        ("r1.layers.1.kv_in".to_owned(), 2.0),
        ("r13.layers.0.att_in".to_owned(), 0.5),
        ("r13.layers.0.kv_in".to_owned(), 0.25),
        ("r1.layers.0.ff1_in".to_owned(), 7.0),
    ]);
    let got = scales(&maxima).unwrap().0;
    let want = |m: f32| channel_scale(m);
    assert_eq!(got["r1.layers.0.att_in"], want(3.0));
    assert_eq!(got["r1.layers.0.kv_in"], want(3.0));
    assert_eq!(got["r1.layers.1.att_in"], want(5.0));
    assert_eq!(got["r1.layers.1.kv_in"], want(5.0));
    assert_eq!(got["r13.layers.0.att_in"], want(0.5));
    assert_eq!(got["r13.layers.0.kv_in"], want(0.5));
    assert_eq!(got["r1.layers.0.ff1_in"], want(7.0));
}

#[test]
fn a_group_without_one_of_its_roles_is_refused_naming_it() {
    let maxima = BTreeMap::from([
        ("r1.layers.0.att_in".to_owned(), 1.0f32),
        ("r1.layers.0.kv_in".to_owned(), 3.0),
        ("r1.layers.4.att_in".to_owned(), 1.0),
    ]);
    let e = scales(&maxima).unwrap_err();
    assert!(e.contains("r1.layers.4.kv_in"), "{e}");
}

const SHA: &str = "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473";

fn some_scales() -> ActivationScales {
    ActivationScales(BTreeMap::from([
        ("r1.layers.0.att_in".to_owned(), 0x2c00),
        ("r1.pos".to_owned(), 0x1234),
    ]))
}

/// What a calibration wrote, a later start reads, from
/// `<cache>/scales/<sha256>.json`, and nothing else is left there.
#[test]
fn written_scales_are_read_back_from_the_cache() {
    let cache = tempfile::tempdir().unwrap();
    assert_eq!(
        read_scales(cache.path(), SHA, Kind::LibriSpeech),
        Ok(None),
        "none before"
    );
    let path = write_scales(cache.path(), SHA, Kind::LibriSpeech, &some_scales()).unwrap();
    assert_eq!(
        path,
        cache.path().join("scales").join(format!("{SHA}.json"))
    );
    assert_eq!(
        read_scales(cache.path(), SHA, Kind::LibriSpeech),
        Ok(Some(some_scales()))
    );
    let names: Vec<_> = std::fs::read_dir(cache.path().join("scales"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, [std::ffi::OsString::from(format!("{SHA}.json"))]);
}

/// A file of another calibration, another model or no calibration at all is
/// not taken, and says why.
#[test]
fn a_scales_file_not_of_this_calibration_is_not_taken() {
    let cache = tempfile::tempdir().unwrap();
    let path = write_scales(cache.path(), SHA, Kind::LibriSpeech, &some_scales()).unwrap();
    let good: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (field, value, why) in [
        (
            "windows",
            serde_json::json!("0".repeat(64)),
            "another windows list",
        ),
        (
            "rule",
            serde_json::json!("modelopt-0.47.0-entropy"),
            "another rule",
        ),
        ("model", serde_json::json!("f".repeat(64)), "another model"),
        ("format", serde_json::json!("voxasr-scales/0"), "format"),
    ] {
        let mut v = good.clone();
        v[field] = value;
        std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
        let e = read_scales(cache.path(), SHA, Kind::LibriSpeech).unwrap_err();
        assert!(
            e.contains(why) && e.contains(&path.display().to_string()),
            "{field}: {e}"
        );
    }
    std::fs::write(&path, b"{").unwrap();
    assert!(read_scales(cache.path(), SHA, Kind::LibriSpeech).is_err());
    let mut v = good.clone();
    v["scales"] = serde_json::json!({"layers.0.att_in": 1});
    std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
    let e = read_scales(cache.path(), SHA, Kind::LibriSpeech).unwrap_err();
    assert!(e.contains("layers.0.att_in"), "{e}");
}

/// A path that cannot be read is said, not taken for no file.
#[test]
fn a_scales_path_that_cannot_be_read_is_refused_naming_it() {
    let cache = tempfile::tempdir().unwrap();
    let path = scales_path(cache.path(), SHA);
    std::fs::create_dir_all(&path).unwrap();
    let e = read_scales(cache.path(), SHA, Kind::LibriSpeech).unwrap_err();
    assert!(e.contains(&path.display().to_string()), "{e}");
}

/// The package's FP8 files' roles: 385 at the 80 ms lookahead (right 0, no core
/// scales) and 553 at each other, 2,044 in all for 24 layers, as the rule
/// check counted them in ModelOpt's graphs; no last layer's `out`.
#[test]
fn the_roles_are_todays_files() {
    let n = |right| roles(right, 24).len();
    assert_eq!((n(0), n(1), n(6), n(13)), (385, 553, 553, 553));
    let r0 = roles(0, 24);
    let r1 = roles(1, 24);
    assert!(r0.contains("r0.pre_out") && r0.contains("r0.pos") && r0.contains("r0.layers.0.kv_in"));
    assert!(!r0.contains("r0.layers.0.q_u") && r1.contains("r1.layers.0.q_u"));
    assert!(r1.contains("r1.layers.22.out") && !r1.contains("r1.layers.23.out"));
    for g in GROUPS {
        for m in *g {
            assert!(r0.contains(&format!("r0.layers.5.{m}")), "{m}");
        }
    }
}

/// A lookahead's maxima as the FP8 file takes them: its roles alone, and
/// one missing refused naming it.
#[test]
fn a_lookaheads_maxima_keep_its_roles_and_lack_none() {
    let want = roles(0, 2);
    let mut maxima: BTreeMap<String, f32> = want.iter().map(|r| (r.clone(), 1.0)).collect();
    maxima.insert("r0.layers.0.q_u".into(), 2.0);
    let kept = of_roles(maxima.clone(), 0, 2).unwrap();
    assert_eq!(kept.keys().cloned().collect::<BTreeSet<_>>(), want);
    maxima.remove("r0.layers.1.res3");
    let e = of_roles(maxima, 0, 2).unwrap_err();
    assert!(e.contains("r0.layers.1.res3"), "{e}");
}

/// Each kind reads its own list, whichever is read first in a process.
#[test]
fn each_kind_reads_its_own_windows_in_one_process() {
    for _ in 0..2 {
        let en = windows(Kind::LibriSpeech, 160).expect("LibriSpeech at 160 ms");
        assert_eq!(en.len(), 128);
        assert!(en.iter().all(|s| s.set.starts_with("dev-")), "LibriSpeech");
        assert!(windows(Kind::LibriSpeech, 320).is_none());
        let fl = windows(Kind::Fleurs, 320).expect("FLEURS at 320 ms");
        assert_eq!(fl.len(), 144);
        assert!(fl.iter().all(|s| s.id.ends_with(".wav")), "FLEURS");
        assert!(windows(Kind::Fleurs, 160).is_none());
    }
}
