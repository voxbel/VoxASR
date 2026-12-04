//! The `voxasr-mutants` binary the workflow's steps run: `merge` of a spec
//! and two shards' reports, and its refusals.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_voxasr-mutants");

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("voxasr-mutants-cli-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("the binary runs")
}

const SPEC: &str = r#"[{"name": "a", "filter": "test(=a)"}, {"name": "b", "filter": "test(=b)"}]"#;

fn shard(shard: usize, entry: usize, outcome: &str) -> String {
    format!(
        r#"{{"shard": {shard}, "shards": 2, "first_build_seconds": 3.0, "baseline_seconds": 4.0,
            "reports": [{{"entry": {entry}, "name": "n{entry}", "filter": "test(=x)", {outcome},
                          "seconds": 5.0, "build_seconds": 0.0}}]}}"#
    )
}

/// Merged, two shards give one report in the spec's order and a summary
/// whose error row holds the message's last line.
#[test]
fn merge_writes_one_report_and_a_summary_with_each_row() {
    let dir = scratch("merge");
    let spec = dir.join("spec.json");
    fs::write(&spec, SPEC).unwrap();
    let (one, two) = (dir.join("shard-1.json"), dir.join("shard-2.json"));
    fs::write(&one, shard(1, 0, r#""outcome": "passed""#)).unwrap();
    fs::write(
        &two,
        shard(
            2,
            1,
            r#""outcome": "error", "message": "the first line\nthe last line\n""#,
        ),
    )
    .unwrap();
    let out = dir.join("mutants.json");
    let ran = run(&[
        "merge",
        "--spec",
        spec.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        one.to_str().unwrap(),
        two.to_str().unwrap(),
    ]);
    let stdout = String::from_utf8_lossy(&ran.stdout);
    assert!(
        ran.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert!(stdout.contains("1 error, 1 passed"), "{stdout}");
    assert!(
        stdout.contains("| 1 | n1 | error | 5 | 0 | the last line |"),
        "{stdout}"
    );
    let merged: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    let outcomes: Vec<&str> = merged
        .as_array()
        .unwrap()
        .iter()
        .map(|report| report["outcome"].as_str().unwrap())
        .collect();
    assert_eq!(outcomes, ["passed", "error"]);
    let _ = fs::remove_dir_all(&dir);
}

/// A missing option, an option with no value, and an unknown verb are each
/// refused with a non-zero exit and a line saying why.
#[test]
fn the_binary_refuses_what_it_cannot_run() {
    let dir = scratch("refuse");
    let spec = dir.join("spec.json");
    fs::write(&spec, SPEC).unwrap();
    let spec = spec.to_str().unwrap();
    for (args, why) in [
        (vec!["merge", "--spec", spec], "--out is required"),
        (vec!["merge", "--spec"], "--spec needs a value"),
        (vec!["merge"], "--spec is required"),
        (vec!["split", "--spec", spec], "split is not shard or merge"),
        (vec![], "usage: voxasr-mutants shard|merge"),
    ] {
        let ran = run(&args);
        let stderr = String::from_utf8_lossy(&ran.stderr);
        assert_eq!(ran.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(why), "{args:?}: {stderr}");
    }
    let _ = fs::remove_dir_all(&dir);
}
