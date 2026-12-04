//! `voxasr-wer stream`'s refusals, before it reads a manifest or dials a server.

fn stream(more: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
        .args([
            "stream",
            "--addr",
            "127.0.0.1:9",
            "--manifest",
            "/nonexistent/manifest.jsonl",
            "--audio",
            "linear16",
            "--lookahead-ms",
            "320",
            "--out",
            "/nonexistent/out.jsonl",
        ])
        .args(more)
        .output()
        .unwrap()
}

/// `--language` is `/v1/listen`'s; Riva keeps its `--language-code`.
#[test]
fn language_is_refused_outside_listen() {
    for protocol in ["realtime", "riva"] {
        let out = stream(&["--protocol", protocol, "--language", "de-DE"]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains("--language needs --protocol listen"),
            "{protocol}: {err}"
        );
    }
    for (what, more) in [
        ("riva without --language", &["--protocol", "riva"][..]),
        (
            "listen with --language",
            &["--protocol", "listen", "--language", "de-DE"][..],
        ),
    ] {
        let out = stream(more);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!err.contains("--language needs"), "{what}: {err}");
    }
}

/// `score`'s WER and CER over a manifest, counted by hand: a Japanese
/// utterance over two finals and an English one.
/// - Japanese: 今日は良い天気です, one word, against the finals 今日はいい and
///   天気でした, two: a substitution and an insertion. Over its 9 characters,
///   良 for い, す for し and た inserted: 3 edits.
/// - English: "Mr. Smith left early", 4 words, against "mister smith left":
///   mr for mister and early deleted, 2 edits. Over its 16 characters, "iste"
///   inserted and "early" deleted: 9 edits.
#[test]
fn score_reports_wer_and_cer_over_the_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("manifest.jsonl");
    let line = |id: &str, text: &str| {
        serde_json::json!({"id": id, "set": "s", "text": text, "s16": "x.s16", "ulaw": "", "samples": 1}).to_string()
    };
    std::fs::write(
        &manifest,
        [
            line("ja", "今日は良い天気です"),
            line("en", "Mr. Smith left early"),
        ]
        .join("\n")
            + "\n",
    )
    .unwrap();
    let hypotheses = dir.path().join("h.jsonl");
    std::fs::write(
        &hypotheses,
        [
            serde_json::json!({"id": "ja", "finals": ["今日はいい", "天気でした"]}).to_string(),
            serde_json::json!({"id": "en", "finals": ["mister smith left"]}).to_string(),
        ]
        .join("\n")
            + "\n",
    )
    .unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
        .args(["score", "--manifest"])
        .arg(&manifest)
        .arg("--hypotheses")
        .arg(&hypotheses)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["words"], 5, "{v}");
    assert_eq!(v["characters"], 25, "{v}");
    let edits = v["character_substitutions"].as_u64().unwrap()
        + v["character_deletions"].as_u64().unwrap()
        + v["character_insertions"].as_u64().unwrap();
    assert_eq!(edits, 12, "{v}");
    assert_eq!(v["cer"], 48.0, "{v}");
    assert_eq!(v["wer"], 80.0, "{v}");
}
