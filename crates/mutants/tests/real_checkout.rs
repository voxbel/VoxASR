//! The nextest runner on a real VoxASR checkout: a killed mutant, a
//! survivor, a selection that fails on the unmutated commit, and a mutant
//! that hangs a test past nextest's slow timeout. Ignored by default, since
//! it builds and runs the workspace's tests in the clone or worktree
//! `VOXASR_MUTANTS_REPO` names, and run under libtest, which stops no test:
//!
//! ```sh
//! VOXASR_MUTANTS_REPO=<clone> VOXASR_MUTANTS_TOOLCHAIN=1.91 \
//!   cargo test -p voxasr-mutants --test real_checkout -- --ignored --nocapture
//! ```
//!
//! The mutants change `encode_mulaw` and a test of it in
//! `crates/audio/src/g711.rs`, which the clone must hold as they expect, and
//! its `.config/nextest.toml` must have the `mutants` profile. The run takes
//! `ORT_DYLIB_PATH` away, so voxasr-backend-ort's tests fail before any
//! mutant.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use voxasr_mutants::nextest::Nextest;
use voxasr_mutants::{Outcome, run_shard, spec, summary};

const SPEC: &str = r#"[
  {"name": "mu-law's clip code",
   "filter": "test(=g711::tests::every_sample_encodes_as_sox_and_g711s_table_encode_it)",
   "packages": ["voxasr-audio"],
   "path": "crates/audio/src/g711.rs",
   "old": "None => 0x7f,",
   "new": "None => 0x7e,"},
  {"name": "mu-law's clip code, under a test that never encodes",
   "filter": "test(=g711::tests::each_law_is_odd_symmetric_about_its_sign_bit)",
   "packages": ["voxasr-audio"],
   "path": "crates/audio/src/g711.rs",
   "old": "None => 0x7f,",
   "new": "None => 0x7e,"},
  {"name": "a selection that fails without ONNX Runtime",
   "filter": "test(=tests::the_cache_length_moves_with_its_row)",
   "packages": ["voxasr-backend-ort"],
   "path": "crates/audio/src/g711.rs",
   "old": "None => 0x7f,",
   "new": "None => 0x7e,"},
  {"name": "the encode test hangs",
   "filter": "test(=g711::tests::every_sample_encodes_as_sox_and_g711s_table_encode_it)",
   "packages": ["voxasr-audio"],
   "path": "crates/audio/src/g711.rs",
   "old": "assert_eq!(want.len(), 65536);",
   "new": "loop { std::thread::sleep(std::time::Duration::from_secs(1)); }"}
]"#;

/// What `git status` says of the checkout's files.
fn status(repo: &Path) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["status", "--porcelain"])
        .output()
        .expect("git runs");
    assert!(output.status.success(), "git status in {}", repo.display());
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
#[ignore = "builds and runs the workspace's tests in VOXASR_MUTANTS_REPO"]
#[allow(unsafe_code)]
fn a_real_checkout_reports_each_case() {
    let repo = std::env::var("VOXASR_MUTANTS_REPO")
        .expect("VOXASR_MUTANTS_REPO names the clone or worktree to run in");
    let repo = Path::new(&repo);
    // SAFETY: this binary's one test is the only thread that reads or
    // writes the environment, and it does so before the runner starts.
    unsafe {
        std::env::remove_var("ORT_DYLIB_PATH");
    }
    let before = status(repo);
    let entries = spec(SPEC).expect("the spec reads");
    let mut runner = Nextest::new(
        repo.to_path_buf(),
        "cargo".into(),
        std::env::var("VOXASR_MUTANTS_TOOLCHAIN").ok(),
        Duration::from_secs(20 * 60),
    );
    let report = run_shard(repo, &entries, (1, 1), &mut runner, None).expect("the shard runs");
    eprintln!(
        "{}",
        summary(&report.reports, std::slice::from_ref(&report))
    );
    let outcomes: Vec<Outcome> = report.reports.iter().map(|r| r.outcome.clone()).collect();
    let killer = "voxasr-audio g711::tests::every_sample_encodes_as_sox_and_g711s_table_encode_it";
    let Outcome::Killed {
        failed,
        stopped,
        messages,
    } = &outcomes[0]
    else {
        panic!("the first mutant: {:?}", outcomes[0]);
    };
    assert_eq!(failed, &vec![killer.to_owned()]);
    assert!(stopped.is_empty(), "{stopped:?}");
    assert!(
        messages
            .get(killer)
            .is_some_and(|message| message.contains(" panicked at ")),
        "the killer's message: {messages:?}"
    );
    assert_eq!(outcomes[1], Outcome::Survived);
    let ort = "voxasr-backend-ort tests::the_cache_length_moves_with_its_row";
    let Outcome::BaselineFailed {
        failed, messages, ..
    } = &outcomes[2]
    else {
        panic!("the third entry: {:?}", outcomes[2]);
    };
    assert_eq!(failed, &vec![ort.to_owned()]);
    assert!(
        messages
            .get(ort)
            .is_some_and(|message| message.contains("ORT_DYLIB_PATH")),
        "the baseline's message: {messages:?}"
    );
    assert_eq!(
        outcomes[3],
        Outcome::TimedOut {
            limit: None,
            running: vec![killer.to_owned()],
        }
    );
    assert_eq!(status(repo), before, "the checkout's files changed");
}
