use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::nextest::{self, Ended, Nextest};
use super::*;

const SOURCE: &str = "fn a() { ok }\nfn b() { twice twice }\n";

/// A repository of one file, `src/code.rs`, holding [`SOURCE`].
struct Repo(PathBuf);

impl Repo {
    fn new() -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "voxasr-mutants-test-{}-{}",
            std::process::id(),
            MADE.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/code.rs"), SOURCE).unwrap();
        Repo(dir)
    }

    fn code(&self) -> String {
        fs::read_to_string(self.0.join("src/code.rs")).unwrap()
    }
}

impl Drop for Repo {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Builds unless the code says `BROKEN`, taking `build` to; its tests fail
/// where the code says `BUG`, and always under the filter `failing`; the
/// filter `none` selects nothing, `stops` makes nextest stop, `hangs` never
/// finishes, and `hangs-unmutated` never finishes on the unmutated code.
/// Under `stalls` nextest stops a test at its slow timeout where the code
/// says `BUG`, under `stalls-beside` it stops one beside a test that fails,
/// and under `stalls-unmutated` it stops one on the unmutated code. Each run
/// is recorded with its selection and the code it ran on.
struct Fake<'a> {
    repo: &'a Repo,
    build: Duration,
    runs: Vec<(Tests, String)>,
}

impl<'a> Fake<'a> {
    fn new(repo: &'a Repo) -> Self {
        Fake {
            repo,
            build: Duration::ZERO,
            runs: Vec::new(),
        }
    }
}

impl Runner for Fake<'_> {
    fn list(&mut self, tests: &Tests) -> Listed {
        std::thread::sleep(self.build);
        if self.repo.code().contains("BROKEN") {
            return Listed::BuildFailed("error[E0425]: cannot find value `BROKEN`".to_owned());
        }
        match tests.filter.as_str() {
            "none" => Listed::Tests(0),
            "stops" => Listed::Error("nextest stopped".to_owned()),
            _ => Listed::Tests(2),
        }
    }

    fn run(&mut self, tests: &Tests) -> Ran {
        let code = self.repo.code();
        self.runs.push((tests.clone(), code.clone()));
        let bug = code.contains("BUG");
        match tests.filter.as_str() {
            "failing" => failed_with(ALREADY_FAILING, ALREADY),
            "hangs" => hung(5),
            "hangs-unmutated" if code == SOURCE => hung(5),
            "stalls" if bug => stalled(),
            "stalls-beside" if bug => Ran::Failed {
                failed: vec![CATCHES_IT.to_owned()],
                stopped: vec![STUCK.to_owned()],
                messages: messages(CATCHES_IT, CAUGHT),
                log: format!("the whole output\n{CAUGHT}"),
            },
            "stalls-unmutated" => stalled(),
            _ if bug => failed_with(CATCHES_IT, CAUGHT),
            _ => Ran::Passed,
        }
    }
}

/// The tests [`Fake`]'s runs name, as nextest's JUnit names a test: its
/// binary id and its name.
const ALREADY_FAILING: &str = "voxasr-server::files already_failing";
const CATCHES_IT: &str = "voxasr-server::files catches_it";
const SLOW: &str = "voxasr-engine slow";
const STUCK: &str = "voxasr-engine stuck";

/// The messages and output [`Fake`]'s runs give: a failure on the unmutated
/// code, a failure a mutant causes, and a run that hangs.
const ALREADY: &str = "thread 'already_failing' (1) panicked at a.rs:1:1:\nfailing already";
const CAUGHT: &str = "thread 'catches_it' (2) panicked at a.rs:2:2:\nthe mutant is caught";
const HUNG: &str = "    SLOW [> 60.000s] (───) voxasr-engine slow\n";

/// A failed run of the one test `test`, whose message is `message`, its log
/// the message and a line of its own.
fn failed_with(test: &str, message: &str) -> Ran {
    Ran::Failed {
        failed: vec![test.to_owned()],
        stopped: Vec::new(),
        messages: messages(test, message),
        log: format!("the whole output\n{message}"),
    }
}

/// A run the runner stopped after `limit` seconds, with [`SLOW`] running.
fn hung(limit: u64) -> Ran {
    Ran::TimedOut {
        limit: Some(limit),
        running: vec![SLOW.to_owned()],
        log: HUNG.to_owned(),
    }
}

/// A run whose one failing test, [`STUCK`], nextest stopped at its slow
/// timeout.
fn stalled() -> Ran {
    Ran::TimedOut {
        limit: None,
        running: vec![STUCK.to_owned()],
        log: format!("     TIMEOUT [ 180.002s] (1/2) {STUCK}\n"),
    }
}

fn messages(test: &str, message: &str) -> Messages {
    [(test.to_owned(), message.to_owned())].into()
}

fn mutant(name: &str, filter: &str, old: &str, new: &str) -> Entry {
    Entry {
        name: name.to_owned(),
        filter: filter.to_owned(),
        packages: Vec::new(),
        test: None,
        path: Some("src/code.rs".to_owned()),
        old: Some(old.to_owned()),
        new: Some(new.to_owned()),
    }
}

fn plain(name: &str, filter: &str) -> Entry {
    Entry {
        name: name.to_owned(),
        filter: filter.to_owned(),
        packages: Vec::new(),
        test: None,
        path: None,
        old: None,
        new: None,
    }
}

fn killed(failed: &str, message: &str) -> Outcome {
    Outcome::Killed {
        failed: vec![failed.to_owned()],
        stopped: Vec::new(),
        messages: messages(failed, message),
    }
}

/// Every outcome comes of its own case, in one shard; a test nextest stopped
/// at its slow timeout is a timeout, not a catch, unless another test failed
/// on its own beside it.
#[test]
fn each_outcome_comes_of_its_case() {
    let repo = Repo::new();
    let entries = vec![
        mutant("killed", "all", "ok", "BUG"),
        mutant("survived", "all", "ok", "fine"),
        mutant("not found", "all", "absent", "BUG"),
        mutant("found twice", "all", "twice", "BUG"),
        mutant("does not build", "all", "ok", "BROKEN"),
        mutant("selects nothing", "none", "ok", "BUG"),
        mutant("fails unmutated", "failing", "ok", "BUG"),
        plain("plain passes", "all"),
        plain("plain fails", "failing"),
        mutant("nextest stops", "stops", "ok", "BUG"),
        plain("plain selects nothing", "none"),
        mutant("hangs", "hangs-unmutated | other", "ok", "BUG"),
        plain("plain hangs", "hangs"),
        mutant("hangs unmutated", "hangs-unmutated", "ok", "BUG"),
        mutant("stalls", "stalls", "ok", "BUG"),
        mutant("stalls beside a catch", "stalls-beside", "ok", "BUG"),
        plain("plain stalls", "stalls-unmutated"),
        mutant("stalls unmutated", "stalls-unmutated", "ok", "BUG"),
    ];
    let mut runner = Fake::new(&repo);
    let report = run_shard(&repo.0, &entries, (1, 1), &mut runner, None).unwrap();
    let outcomes: Vec<Outcome> = report.reports.iter().map(|r| r.outcome.clone()).collect();
    assert_eq!(
        outcomes,
        vec![
            killed(CATCHES_IT, CAUGHT),
            Outcome::Survived,
            Outcome::NotApplied { found: 0 },
            Outcome::NotApplied { found: 2 },
            Outcome::BuildFailed {
                output: "error[E0425]: cannot find value `BROKEN`".to_owned()
            },
            Outcome::NoTests,
            Outcome::BaselineFailed {
                failed: vec![ALREADY_FAILING.to_owned()],
                stopped: Vec::new(),
                messages: messages(ALREADY_FAILING, ALREADY),
            },
            Outcome::Passed,
            Outcome::Failed {
                failed: vec![ALREADY_FAILING.to_owned()],
                stopped: Vec::new(),
                messages: messages(ALREADY_FAILING, ALREADY),
            },
            Outcome::Error {
                message: "nextest stopped".to_owned()
            },
            Outcome::NoTests,
            killed(CATCHES_IT, CAUGHT),
            Outcome::TimedOut {
                limit: Some(5),
                running: vec![SLOW.to_owned()],
            },
            Outcome::Error {
                message: "the unmutated commit's tests did not finish within 5 s".to_owned()
            },
            Outcome::TimedOut {
                limit: None,
                running: vec![STUCK.to_owned()],
            },
            Outcome::Killed {
                failed: vec![CATCHES_IT.to_owned()],
                stopped: vec![STUCK.to_owned()],
                messages: messages(CATCHES_IT, CAUGHT),
            },
            Outcome::TimedOut {
                limit: None,
                running: vec![STUCK.to_owned()],
            },
            Outcome::Error {
                message: "nextest stopped the unmutated commit's tests at its slow timeout"
                    .to_owned()
            },
        ]
    );
    assert_eq!(
        report.reports.iter().map(|r| r.entry).collect::<Vec<_>>(),
        (0..entries.len()).collect::<Vec<_>>()
    );
    assert_eq!(report.reports[0].name, "killed");
    assert_eq!(repo.code(), SOURCE, "the file is as it was");
}

/// A mutant whose tests do not finish is reported timed out with the
/// limit, apart from killed, and leaves its file as it was.
#[test]
fn a_mutant_whose_tests_hang_is_timed_out_and_restored() {
    let repo = Repo::new();
    let entries = vec![
        mutant("hangs", "hangs", "ok", "fine"),
        mutant("killed after", "all", "ok", "BUG"),
    ];
    // The baseline of "hangs" times out as well, so it gets a selection of
    // its own whose unmutated run passes.
    let mut runner = Fake::new(&repo);
    let report = run_shard(&repo.0, &entries, (1, 1), &mut runner, None).unwrap();
    assert_eq!(report.reports[0].outcome.label(), "error");
    assert_eq!(report.reports[1].outcome.label(), "killed");
    assert_eq!(repo.code(), SOURCE);
    let entries = vec![mutant("hangs", "hangs-unmutated | x", "ok", "fine")];
    let mut runner = HangsMutated(Fake::new(&repo));
    let report = run_shard(&repo.0, &entries, (1, 1), &mut runner, None).unwrap();
    assert_eq!(
        report.reports[0].outcome,
        Outcome::TimedOut {
            limit: Some(7),
            running: Vec::new(),
        }
    );
    assert_eq!(repo.code(), SOURCE, "the file is as it was");
}

/// [`Fake`], whose runs time out on any mutated code.
struct HangsMutated<'a>(Fake<'a>);

impl Runner for HangsMutated<'_> {
    fn list(&mut self, tests: &Tests) -> Listed {
        self.0.list(tests)
    }

    fn run(&mut self, tests: &Tests) -> Ran {
        if self.0.repo.code() == SOURCE {
            self.0.run(tests)
        } else {
            Ran::TimedOut {
                limit: Some(7),
                running: Vec::new(),
                log: String::new(),
            }
        }
    }
}

/// Each selection runs once on the unmutated code before any mutant, a
/// selection being its packages, its target and its filter, and a mutant's
/// tests run on the code it made, one at a time: no mutant runs on
/// another's change.
#[test]
fn a_baseline_runs_unmutated_and_each_mutant_alone() {
    let repo = Repo::new();
    let in_engine = |entry: Entry| Entry {
        packages: vec!["voxasr-engine".to_owned()],
        ..entry
    };
    let in_files = |entry: Entry| Entry {
        test: Some("files".to_owned()),
        ..entry
    };
    let entries = vec![
        mutant("first", "all", "ok", "BUG"),
        mutant("second", "all", "ok", "fine"),
        mutant("third", "other", "ok", "BUG"),
        in_engine(mutant("fourth", "all", "ok", "BUG")),
        in_files(mutant("fifth", "all", "ok", "BUG")),
    ];
    let mut runner = Fake::new(&repo);
    run_shard(&repo.0, &entries, (1, 1), &mut runner, None).unwrap();
    let runs: Vec<(Tests, &str)> = runner
        .runs
        .iter()
        .map(|(tests, code)| (tests.clone(), code.as_str()))
        .collect();
    let mutated = |new: &str| SOURCE.replacen("ok", new, 1);
    let (bug, fine) = (mutated("BUG"), mutated("fine"));
    let [first, second, third, fourth, fifth] = [0, 1, 2, 3, 4].map(|at| entries[at].tests());
    assert_eq!(second, first, "one selection");
    assert_eq!(
        runs,
        vec![
            (first.clone(), SOURCE),
            (third.clone(), SOURCE),
            (fourth.clone(), SOURCE),
            (fifth.clone(), SOURCE),
            (first.clone(), bug.as_str()),
            (first, fine.as_str()),
            (third, bug.as_str()),
            (fourth, bug.as_str()),
            (fifth, bug.as_str()),
        ]
    );
}

/// A mutant whose build fails still leaves its file as it was for the next.
#[test]
fn a_failed_build_restores_the_file() {
    let repo = Repo::new();
    let entries = vec![
        mutant("does not build", "all", "ok", "BROKEN"),
        mutant("killed after", "all", "ok", "BUG"),
    ];
    let mut runner = Fake::new(&repo);
    let report = run_shard(&repo.0, &entries, (1, 1), &mut runner, None).unwrap();
    assert_eq!(report.reports[1].outcome.label(), "killed");
    assert_eq!(repo.code(), SOURCE);
}

/// The shard reports its first build, all its baselines, and each mutant's
/// build; a plain run builds nothing of its own.
#[test]
fn a_shard_times_its_builds() {
    let repo = Repo::new();
    let entries = vec![
        mutant("killed", "all", "ok", "BUG"),
        plain("plain", "all"),
        mutant("other", "other", "ok", "fine"),
    ];
    let mut runner = Fake::new(&repo);
    runner.build = Duration::from_millis(30);
    let report = run_shard(&repo.0, &entries, (1, 1), &mut runner, None).unwrap();
    assert!(
        (0.03..0.06).contains(&report.first_build_seconds),
        "first build {}",
        report.first_build_seconds
    );
    assert!(
        report.baseline_seconds >= 0.06,
        "two baselines' builds in {}",
        report.baseline_seconds
    );
    let builds: Vec<f64> = report.reports.iter().map(|r| r.build_seconds).collect();
    assert!(builds[0] >= 0.03 && builds[2] >= 0.03, "{builds:?}");
    assert_eq!(builds[1], 0.0, "a plain run's build");
    assert!(
        report.reports.iter().all(|r| r.seconds >= r.build_seconds),
        "an entry's time holds its build"
    );
}

/// The shards take each entry once between them, and only shards 1 to N
/// exist.
#[test]
fn the_shards_take_each_entry_once() {
    for shards in 1..=8 {
        let mut taken: Vec<usize> = (1..=shards)
            .flat_map(|shard| share(11, (shard, shards)).unwrap())
            .collect();
        taken.sort_unstable();
        assert_eq!(taken, (0..11).collect::<Vec<_>>(), "{shards} shards");
    }
    assert_eq!(share(5, (2, 2)).unwrap(), vec![1, 3]);
    for wrong in [(0, 2), (3, 2), (1, 0)] {
        assert!(share(5, wrong).is_err(), "{wrong:?}");
    }
}

/// A spec reads as a JSON list of entries, each a plain run or a whole
/// change, its filter one filterset expression kept whole, spaces and all;
/// anything else is refused before a shard starts, a package or target
/// cargo would read as an option among them.
#[test]
fn a_spec_names_each_change_whole() {
    let read = spec(
        r#"[{"name": "m", "filter": "test(/admits/) | package(voxasr-server)",
             "packages": ["voxasr-engine", "voxasr-server"], "test": "files",
             "path": "a.rs", "old": "x", "new": "y"},
            {"name": "p", "filter": "-x"}]"#,
    )
    .unwrap();
    assert_eq!(read.len(), 2);
    assert_eq!(
        read[0].tests(),
        Tests {
            packages: vec!["voxasr-engine".to_owned(), "voxasr-server".to_owned()],
            test: Some("files".to_owned()),
            filter: "test(/admits/) | package(voxasr-server)".to_owned(),
        }
    );
    assert!(read[0].change().unwrap().is_some());
    assert!(read[1].change().unwrap().is_none());
    assert_eq!(read[1].tests().filter, "-x", "a filter is never an option");
    for wrong in [
        "[]",
        "not json",
        r#"[{"name": "m", "filter": "x", "path": "a.rs", "old": "x"}]"#,
        r#"[{"name": "m", "filter": "x", "path": "a.rs", "old": "", "new": "y"}]"#,
        r#"[{"name": "m", "filter": " "}]"#,
        r#"[{"name": "m", "filter": ""}]"#,
        r#"[{"name": "m", "filter": "x", "mutant": "x"}]"#,
        r#"[{"name": "m", "filter": "x", "exact": true}]"#,
        r#"[{"name": "m", "filter": "x", "packages": ["--workspace"]}]"#,
        r#"[{"name": "m", "filter": "x", "test": "-q"}]"#,
        r#"[{"name": "m", "filter": "x", "path": "/etc/hosts", "old": "x", "new": "y"}]"#,
        r#"[{"name": "m", "filter": "x", "path": "../other/a.rs", "old": "x", "new": "y"}]"#,
        r#"[{"name": "m", "filter": "x", "path": "src/../../a.rs", "old": "x", "new": "y"}]"#,
    ] {
        assert!(spec(wrong).is_err(), "{wrong}");
    }
}

fn report(entry: usize, outcome: Outcome) -> Report {
    Report {
        entry,
        name: format!("e{entry}"),
        filter: "all".to_owned(),
        outcome,
        seconds: 12.0,
        build_seconds: 4.0,
        log: None,
    }
}

fn shard(shard: usize, shards: usize, reports: Vec<Report>) -> ShardReport {
    ShardReport {
        shard,
        shards,
        first_build_seconds: 400.0,
        baseline_seconds: 520.0,
        reports,
    }
}

/// Merged, the shards' reports come back in the spec's order; an entry no
/// shard reported is an error, and one reported twice refuses the merge.
#[test]
fn a_merge_holds_each_entry_once_in_order() {
    let entries = vec![plain("a", "all"), plain("b", "all"), plain("c", "all")];
    let shards = vec![
        shard(2, 2, vec![report(1, Outcome::Survived)]),
        shard(1, 2, vec![report(0, Outcome::Passed)]),
    ];
    let merged = merge(&entries, &shards).unwrap();
    assert_eq!(
        merged.iter().map(|r| r.outcome.label()).collect::<Vec<_>>(),
        vec!["passed", "survived", "error"]
    );
    assert_eq!(merged[2].name, "c");
    let twice = vec![
        shard(1, 1, vec![report(0, Outcome::Passed)]),
        shard(1, 1, vec![report(0, Outcome::Passed)]),
    ];
    assert!(merge(&entries, &twice).is_err());
}

/// The summary counts each outcome, gives each shard's build times in shard
/// order, and gives a row to each entry with its times, a cell's pipes
/// escaped; a stop at nextest's slow timeout is named apart from the
/// runner's limit.
#[test]
fn a_summary_counts_times_and_lists_each_entry() {
    let reports = [
        report(
            0,
            Outcome::Killed {
                failed: vec!["voxasr-engine a|b".to_owned(), "voxasr-engine c".to_owned()],
                stopped: vec!["voxasr-engine d".to_owned()],
                messages: messages(
                    "voxasr-engine a|b",
                    "thread 'a|b' (3) panicked at a.rs:1:1:\nthe | reason\nand more",
                ),
            },
        ),
        report(1, Outcome::Survived),
        report(2, Outcome::Survived),
        report(
            3,
            Outcome::TimedOut {
                limit: Some(1800),
                running: Vec::new(),
            },
        ),
        report(
            4,
            Outcome::TimedOut {
                limit: Some(1800),
                running: vec![
                    "voxasr-engine a::slow".to_owned(),
                    "voxasr-turn b".to_owned(),
                ],
            },
        ),
        report(
            5,
            Outcome::TimedOut {
                limit: None,
                running: vec!["voxasr-engine a::stuck".to_owned()],
            },
        ),
    ];
    let shards = [
        shard(2, 2, vec![reports[1].clone()]),
        shard(1, 2, vec![reports[0].clone(), reports[2].clone()]),
    ];
    let text = summary(&reports, &shards);
    assert!(text.contains("1 killed, 2 survived, 3 timed out"), "{text}");
    let first = text
        .find("- shard 1 of 2: first build 400 s, baselines 520 s, 2 entries\n")
        .unwrap_or_else(|| panic!("{text}"));
    let second = text
        .find("- shard 2 of 2: first build 400 s, baselines 520 s, 1 entries\n")
        .unwrap_or_else(|| panic!("{text}"));
    assert!(first < second, "{text}");
    assert!(
        text.contains(
            "| 0 | e0 | killed | 12 | 4 | voxasr-engine a\\|b: the \\| reason; voxasr-engine c; \
             stopped at nextest's slow timeout: voxasr-engine d |"
        ),
        "{text}"
    );
    assert!(
        text.contains("| 3 | e3 | timed out | 12 | 4 | did not finish within 1800 s |"),
        "{text}"
    );
    assert!(
        text.contains(
            "| 4 | e4 | timed out | 12 | 4 | did not finish within 1800 s; still running: \
             voxasr-engine a::slow, voxasr-turn b |"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "| 5 | e5 | timed out | 12 | 4 | stopped at nextest's slow timeout: voxasr-engine a::stuck |"
        ),
        "{text}"
    );
    assert_eq!(text.matches("| survived |").count(), 2, "{text}");
    let failed_build = summary(
        &[report(
            0,
            Outcome::BuildFailed {
                output: "error[E0425]: cannot find value `x`\n  --> a.rs\nerror: could not compile `voxasr-engine`".to_owned(),
            },
        )],
        &[],
    );
    assert!(
        failed_build.contains("| build failed | 12 | 4 | error[E0425]: cannot find value `x` |"),
        "{failed_build}"
    );
}

fn tests(packages: &[&str], test: Option<&str>, filter: &str) -> Tests {
    Tests {
        packages: packages.iter().map(|p| (*p).to_owned()).collect(),
        test: test.map(str::to_owned),
        filter: filter.to_owned(),
    }
}

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|a| (*a).to_owned()).collect()
}

/// Each verb's arguments: the mutants profile, every feature, the lockfile,
/// the workspace or each package, the target, and the filterset as one
/// argument; a run fails on no tests, runs them all and prints each status.
#[test]
fn each_verb_builds_its_nextest_command_line() {
    let workspace = tests(&[], None, "test(/admits/) | package(voxasr-server)");
    let files = tests(
        &["voxasr-server", "voxasr-engine"],
        Some("files"),
        "test(=a) & not test(b)",
    );
    assert_eq!(
        nextest::list_args(&workspace),
        strings(&[
            "nextest",
            "list",
            "--profile",
            "mutants",
            "--all-features",
            "--locked",
            "--workspace",
            "--filterset=test(/admits/) | package(voxasr-server)",
            "--message-format",
            "json",
        ])
    );
    assert_eq!(
        nextest::run_args(&files),
        strings(&[
            "nextest",
            "run",
            "--profile",
            "mutants",
            "--all-features",
            "--locked",
            "-p",
            "voxasr-server",
            "-p",
            "voxasr-engine",
            "--test",
            "files",
            "--filterset=test(=a) & not test(b)",
            "--no-tests=fail",
            "--no-fail-fast",
            "--status-level",
            "all",
            "--verbose",
        ])
    );
}

/// The exit codes the runner reads, as nextest-metadata's `NextestExitCode`
/// defines them and nextest 0.9.143 gave them on recorded runs of the
/// fixture crate: a test that failed (`run`), a crate that did not compile
/// (`list` and `run`), and a filterset that matched nothing under
/// `--no-tests=fail`.
#[test]
fn the_exit_codes_are_nextest_0_9_143_s() {
    assert_eq!(nextest::TEST_RUN_FAILED, 100);
    assert_eq!(nextest::BUILD_FAILED, 101);
    assert_eq!(nextest::NO_TESTS_RUN, 4);
}

/// What `cargo nextest list --profile mutants --message-format json
/// --filterset='test(/asserts|passes/)'` wrote for the fixture crate: three
/// tests match, the rest are out by the expression or ignored, and a binary
/// is out by the default filter.
const LIST: &str = include_str!("fixtures/nextest_list.json");

/// A list counts the tests whose filter matches, whatever `test-count` says,
/// with cargo's own lines around it.
#[test]
fn a_list_counts_the_matching_tests() {
    let output = format!(
        "   Compiling fixture v0.1.0 (/work/fixture)\n    Finished `test` profile\n{LIST}\n"
    );
    assert_eq!(nextest::listed(&output), Ok(3));
    let none = LIST.replace(r#""status":"matches""#, r#""status":"mismatch""#);
    assert_eq!(nextest::listed(&none), Ok(0));
    assert!(nextest::listed("error: no such list\n").is_err());
}

/// The JUnit file nextest 0.9.143 wrote for the fixture crate's run under
/// the mutants profile, its slow timeout cut to a period of a second and
/// two periods: four failing tests across two binaries, one passing in
/// each, and one stopped at the slow timeout.
const JUNIT: &str = include_str!("fixtures/nextest_junit.xml");

/// The JUnit file nextest 0.9.143 wrote for a crate with a test that passes,
/// one that calls `std::process::abort()`, and one that panics with an
/// empty message.
const JUNIT_ABORT: &str = include_str!("fixtures/nextest_abort.xml");

/// The JUnit file of a run the runner stopped with SIGTERM: one test
/// passed, and the one still running was aborted by the signal.
const JUNIT_SIGTERM: &str = include_str!("fixtures/nextest_sigterm.xml");

/// A JUnit file's failures are named by binary id and test, the tests
/// nextest stopped at its slow timeout apart, and each failure's message is
/// kept under its name; a test aborted by SIGTERM is neither, and a passing
/// test has no message.
#[test]
fn a_junit_file_names_failures_stops_and_messages() {
    let read = nextest::junit(JUNIT).unwrap();
    assert_eq!(
        read.failed,
        vec![
            "fixture::other other_fails",
            "fixture tests::asserts_equal",
            "fixture tests::panics_with_two_lines",
            "fixture tests::prints_sixty_lines_then_panics",
        ]
    );
    assert_eq!(
        read.stopped,
        vec!["fixture tests::sleeps_past_the_slow_timeout"]
    );
    assert!(read.terminated.is_empty(), "{:?}", read.terminated);
    let asserted = &read.messages["fixture tests::asserts_equal"];
    assert!(
        asserted.starts_with("thread 'tests::asserts_equal' (")
            && asserted.contains(
                "assertion `left == right` failed: the sum of 1 and 1\n  left: 2\n right: 3"
            ),
        "{asserted}"
    );
    let panicked = &read.messages["fixture tests::panics_with_two_lines"];
    assert!(
        panicked.contains("the copy's lines differ\nand this is the second line"),
        "{panicked}"
    );
    assert!(
        !read.messages.keys().any(|test| test.ends_with("passes")),
        "a passing test's message: {:?}",
        read.messages.keys()
    );
    let terminated = nextest::junit(JUNIT_SIGTERM).unwrap();
    assert!(terminated.failed.is_empty() && terminated.stopped.is_empty());
    assert_eq!(
        terminated.terminated,
        vec!["fixture tests::sleeps_past_the_slow_timeout"]
    );
    let aborted = nextest::junit(JUNIT_ABORT).unwrap();
    assert_eq!(
        aborted.failed,
        vec![
            "fixture tests::aborts",
            "fixture tests::panics_with_no_message"
        ],
        "a SIGABRT of its own is a failure"
    );
    assert!(aborted.terminated.is_empty() && aborted.stopped.is_empty());
    assert_eq!(
        aborted.messages["fixture tests::aborts"],
        "process aborted with signal 6 (SIGABRT)"
    );
    assert!(nextest::junit("<testsuites").is_err());
}

/// A summary's line for a message: its panic's first message line, the
/// panic itself when the message is empty, or the first line without one.
#[test]
fn a_message_s_first_line_follows_its_panic() {
    let read = nextest::junit(JUNIT).unwrap();
    for (test, line) in [
        (
            "fixture tests::asserts_equal",
            "assertion `left == right` failed: the sum of 1 and 1",
        ),
        (
            "fixture tests::panics_with_two_lines",
            "the copy's lines differ",
        ),
        (
            "fixture tests::prints_sixty_lines_then_panics",
            "after sixty lines",
        ),
        ("fixture::other other_fails", "two and two"),
    ] {
        assert_eq!(first_line(&read.messages[test]), line, "{test}");
    }
    let empty =
        &nextest::junit(JUNIT_ABORT).unwrap().messages["fixture tests::panics_with_no_message"];
    assert!(
        empty.contains("\nnote: run with `RUST_BACKTRACE="),
        "the recorded empty panic: {empty}"
    );
    assert!(
        first_line(empty).starts_with("thread 'tests::panics_with_no_message' (")
            && first_line(empty).ends_with(" panicked at src/lib.rs:14:9:"),
        "{}",
        first_line(empty)
    );
    for (message, line) in [
        ("no panic here\nsecond", "no panic here"),
        ("[a bracket, not a cut]\nsecond", "[a bracket, not a cut]"),
        ("[3 lines cut]\nafter the cut", "after the cut"),
        (
            "the run panicked at noon\nsecond",
            "the run panicked at noon",
        ),
        (
            "thread 'a' (1) says hello\nsecond",
            "thread 'a' (1) says hello",
        ),
        ("", ""),
    ] {
        assert_eq!(first_line(message), line, "{message:?}");
    }
}

/// A long message is cut to the cap with a line saying how many went, its
/// panic kept when it sits far above the end, and its last lines kept when
/// it has no panic or the panic is among them.
#[test]
fn a_long_message_is_cut_and_keeps_its_panic() {
    let mut lines = vec!["thread 'a::late' (9) panicked at a.rs:3:3:", "the reason"];
    let printed: Vec<String> = (0..50).map(|n| format!("printed by a drop {n}")).collect();
    lines.extend(printed.iter().map(String::as_str));
    let block = nextest::capped(&lines);
    let kept: Vec<&str> = block.lines().collect();
    assert_eq!(kept.len(), nextest::MESSAGE_LINES, "{block}");
    assert_eq!(
        &kept[..3],
        [
            "[13 lines cut]",
            "thread 'a::late' (9) panicked at a.rs:3:3:",
            "the reason"
        ]
    );
    let short = nextest::capped(&["", "one", "two", ""]);
    assert_eq!(short, "one\ntwo");
    let sixty: Vec<String> = (0..60).map(|n| format!("line {n}")).collect();
    let mut late_panic: Vec<&str> = sixty.iter().map(String::as_str).collect();
    let no_panic = late_panic.clone();
    late_panic[55] = "thread 'a::late' (9) panicked at a.rs:3:3:";
    for (lines, what) in [
        (no_panic, "no panic"),
        (late_panic, "a panic in the last lines"),
    ] {
        let block = nextest::capped(&lines);
        let kept: Vec<&str> = block.lines().collect();
        assert_eq!(kept.len(), nextest::MESSAGE_LINES, "{what}: {block}");
        assert_eq!(kept[0], "[21 lines cut]", "{what}");
        assert_eq!(&kept[1..], &lines[21..], "{what}: the last 39");
    }
}

/// What nextest 0.9.143 printed under `--status-level all` for the run
/// [`JUNIT`] records: each status line, the stop, and a final summary.
const RUN: &str = include_str!("fixtures/nextest_run.txt");

/// What nextest 0.9.143 printed when the runner's SIGTERM reached it with
/// one test running.
const RUN_SIGTERM: &str = include_str!("fixtures/nextest_sigterm.txt");

/// What nextest 0.9.143 printed under `--verbose` when the runner's SIGTERM
/// reached it: three tests started, two ended, one still running.
const RUN_VERBOSE_SIGTERM: &str = include_str!("fixtures/nextest_verbose_sigterm.txt");

/// The tests nextest reported started or SLOW and has not reported ended,
/// before it cancelled the run on a signal: the one in flight at the
/// SIGTERM, the stopped test before its stop is printed and none after, and
/// none from a run that printed no start.
#[test]
fn the_tests_not_yet_ended_are_read_from_the_output() {
    assert_eq!(
        nextest::unended(RUN_VERBOSE_SIGTERM),
        vec!["fixture tests::sleeps_past_the_slow_timeout"]
    );
    assert!(nextest::unended(RUN).is_empty());
    let cut = RUN.find(" TERMINATING ").unwrap();
    assert_eq!(
        nextest::unended(&RUN[..cut]),
        vec!["fixture tests::sleeps_past_the_slow_timeout"]
    );
    let stopping = RUN.find("     TIMEOUT ").unwrap();
    assert_eq!(
        nextest::unended(&RUN[..stopping]),
        vec!["fixture tests::sleeps_past_the_slow_timeout"],
        "TERMINATING has not ended it"
    );
    assert!(nextest::unended(RUN_SIGTERM).is_empty());
    let leaked = "       START [         ] (1/1) fixture tests::leaks\n   LEAK-FAIL [   0.1s] (1/1) fixture tests::leaks\n";
    assert!(nextest::unended(leaked).is_empty(), "LEAK-FAIL ends a test");
}

fn shell(script: &str) -> Command {
    let mut command = Command::new("sh");
    command.args(["-c", script]);
    command
}

/// Whether `pid` is gone, or only a zombie left for its parent to reap.
fn gone(pid: u32) -> bool {
    fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            let (_, after) = stat.rsplit_once(')')?;
            after.split_whitespace().next().map(|state| state == "Z")
        })
        .unwrap_or(true)
}

/// The PID a script wrote to `file`, waited for.
fn written_pid(file: &std::path::Path) -> u32 {
    let began = Instant::now();
    loop {
        if let Some(pid) = fs::read_to_string(file)
            .ok()
            .and_then(|text| text.trim().parse().ok())
        {
            return pid;
        }
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "no PID in {file:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A command past its limit gets SIGTERM first and its output to then; one
/// that ends on it ends before the grace is out.
#[test]
fn a_command_past_its_limit_is_sent_sigterm_first() {
    let began = Instant::now();
    let ended = nextest::supervised(
        shell("trap 'echo terminated; exit 0' TERM; echo started; sleep 600 & wait"),
        Duration::from_secs(1),
        Duration::from_secs(30),
    )
    .unwrap();
    assert!(began.elapsed() < Duration::from_secs(10), "killed late");
    assert_eq!(
        ended,
        Ended::TimedOut {
            output: "started\nterminated\n".to_owned()
        }
    );
}

/// A command that outlasts its grace after SIGTERM is killed with every
/// process in its session, a child that moved to a process group of its
/// own included, as nextest's tests do.
#[test]
fn a_command_past_its_grace_is_killed_with_its_whole_session() {
    let dir = Repo::new();
    let child = dir.0.join("child");
    let script = format!(
        "trap '' TERM; perl -e 'setpgrp(0, 0); open(my $f, \">\", \"{}\"); print $f $$; close($f); sleep 600' & \
         echo started; sleep 600",
        child.display()
    );
    let began = Instant::now();
    let ended = nextest::supervised(
        shell(&script),
        Duration::from_secs(1),
        Duration::from_millis(500),
    )
    .unwrap();
    let elapsed = began.elapsed();
    assert!(
        elapsed >= Duration::from_millis(1500) && elapsed < Duration::from_secs(15),
        "killed after {elapsed:?}"
    );
    assert_eq!(
        ended,
        Ended::TimedOut {
            output: "started\n".to_owned()
        }
    );
    let child = written_pid(&child);
    let group = fs::read_to_string(format!("/proc/{child}/stat")).ok();
    assert!(
        gone(child),
        "the child {child} in a group of its own is still running: {group:?}"
    );
}

/// A command that exits in time gives its code and its output, stdout and
/// stderr in the order written; a process it left in its session is killed,
/// in a group of its own or not.
#[test]
fn a_command_that_exits_gives_its_code_and_output_and_its_strays_are_killed() {
    let dir = Repo::new();
    let (child, moved) = (dir.0.join("child"), dir.0.join("moved"));
    let script = format!(
        "sleep 600 & echo $! > {}; \
         perl -e 'setpgrp(0, 0); open(my $f, \">\", \"{}\"); print $f $$; close($f); sleep 600' & \
         while [ ! -s {} ]; do sleep 0.01; done; \
         echo out; echo err >&2; echo out again; exit 3",
        child.display(),
        moved.display(),
        moved.display()
    );
    let ended = nextest::supervised(
        shell(&script),
        Duration::from_secs(60),
        Duration::from_secs(1),
    )
    .unwrap();
    assert_eq!(
        ended,
        Ended::Exited {
            code: Some(3),
            output: "out\nerr\nout again\n".to_owned()
        }
    );
    for file in [&child, &moved] {
        let pid = written_pid(file);
        assert!(gone(pid), "the stray {pid} is still running");
    }
}

/// A nextest that records its arguments and the colour setting, and answers
/// as the files beside it say: `broken` fails the build, `answer` holds how
/// a run ends: `pass`, `fail` (a JUnit file with a failure), `stall` (one
/// with only a stop), `fail-beside` (both), `aborted` (one whose only failure
/// is a SIGTERM abort, with no limit reached), `no-tests`, `fail-quietly` (no
/// JUnit file), `stop` (an exit code of nextest's own), or `hang`, which
/// writes the JUnit file of a test aborted by SIGTERM when it gets one. Its
/// list names a target directory away from the repository, as one under
/// `CARGO_TARGET_DIR` does, while it writes the JUnit file under the
/// repository's `target/nextest`, where nextest 0.9.143 writes it.
fn fake_nextest(dir: &Repo) -> Nextest {
    let script = dir.0.join("cargo");
    let list = LIST.replace(
        "/work/fixture/target",
        &dir.0.join("elsewhere").display().to_string(),
    );
    fs::write(dir.0.join("list.json"), list).unwrap();
    fs::write(dir.0.join("junit.xml"), JUNIT).unwrap();
    fs::write(dir.0.join("sigterm.xml"), JUNIT_SIGTERM).unwrap();
    let stall = r#"<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="nextest-run" tests="2" failures="1">
    <testsuite name="fixture" tests="2" failures="1">
        <testcase name="tests::passes" classname="fixture" time="0.003"/>
        <testcase name="tests::sleeps_past_the_slow_timeout" classname="fixture" time="2.004">
            <failure type="test timeout"/>
        </testcase>
    </testsuite>
</testsuites>
"#;
    fs::write(dir.0.join("stall.xml"), stall).unwrap();
    let only_one = JUNIT.replace(r#"type="test timeout""#, r#"type="test failure""#);
    fs::write(dir.0.join("fail.xml"), only_one).unwrap();
    fs::write(
        &script,
        format!(
            r#"#!/bin/sh
cd {dir}
echo "$CARGO_TERM_COLOR $*" >> calls
junit=target/nextest/mutants/junit.xml
case "$*" in
  *" list "*)
    if [ -f broken ]; then
      printf '   Compiling voxasr-engine v0.1.0\nerror[E0425]: cannot find value `x`\nerror: could not compile `voxasr-engine`\n'
      for n in $(seq 1 30); do echo "  note $n"; done
      exit 101
    fi
    printf '    Finished `test` profile\n'
    cat list.json
    exit 0 ;;
esac
mkdir -p target/nextest/mutants
case "$(cat answer)" in
  pass) exit 0 ;;
  fail) cp fail.xml "$junit"; printf 'FAIL lines\n'; exit 100 ;;
  stall) cp stall.xml "$junit"; printf 'TIMEOUT line\n'; exit 100 ;;
  fail-beside) cp junit.xml "$junit"; printf 'FAIL and TIMEOUT lines\n'; exit 100 ;;
  no-tests) printf 'error: no tests to run\n'; exit 4 ;;
  aborted) cp sigterm.xml "$junit"; printf 'SIGTERM line\n'; exit 100 ;;
  fail-quietly) printf 'a leak, say\n'; exit 100 ;;
  stop) printf 'error: failed to parse filterset\n'; exit 94 ;;
  hang)
    trap 'cp sigterm.xml "$junit"; printf "SIGTERM line\n"; exit 100' TERM
    printf '       START [         ] (1/2) fixture tests::slow\n       START [         ] (1/2) fixture tests::quick\n        PASS [   0.003s] (1/2) fixture tests::quick\n'
    sleep 600 &
    wait ;;
esac
"#,
            dir = dir.0.display()
        ),
    )
    .unwrap();
    Command::new("chmod")
        .arg("+x")
        .arg(&script)
        .status()
        .unwrap();
    let mut runner = Nextest::new(
        dir.0.clone(),
        script,
        Some("1.91".to_owned()),
        Duration::from_secs(1),
    );
    runner.grace = Duration::from_secs(5);
    runner
}

/// A build that fails is reported from its first error, cut, a list counts the
/// matching tests, and every command runs with the toolchain and cargo's
/// colour off.
#[test]
fn the_nextest_runner_builds_and_lists() {
    let dir = Repo::new();
    let mut runner = fake_nextest(&dir);
    let selection = tests(&["voxasr-server"], Some("files"), "test(/a/)");
    assert_eq!(runner.list(&selection), Listed::Tests(3));
    fs::write(dir.0.join("broken"), "").unwrap();
    let notes: Vec<String> = (1..=18).map(|n| format!("  note {n}")).collect();
    assert_eq!(
        runner.list(&selection),
        Listed::BuildFailed(format!(
            "error[E0425]: cannot find value `x`\nerror: could not compile `voxasr-engine`\n{}",
            notes.join("\n")
        )),
        "the log from its first error, cut to 20 lines"
    );
    let calls = fs::read_to_string(dir.0.join("calls")).unwrap();
    let call = "never +1.91 nextest list --profile mutants --all-features --locked -p voxasr-server \
                --test files --filterset=test(/a/) --message-format json";
    assert_eq!(calls.lines().collect::<Vec<_>>(), vec![call, call]);
}

/// Each way a run ends: passed, failed with the tests named and their
/// messages, failed only by stops (a timeout), failed beside a stop, a JUnit
/// file naming no failure and no stop, no tests, a failure the JUnit file
/// does not name (an old file from an earlier run is not read), nextest
/// stopping, and a run past the limit, whose running tests are those
/// SIGTERM aborted.
#[test]
fn the_nextest_runner_reports_each_way_a_run_ends() {
    let dir = Repo::new();
    let mut runner = fake_nextest(&dir);
    let selection = tests(&[], None, "test(/a/)");
    assert_eq!(runner.list(&selection), Listed::Tests(3));
    let all = nextest::junit(JUNIT).unwrap();
    let stuck = "fixture tests::sleeps_past_the_slow_timeout".to_owned();
    let mut failed_only = all.messages.clone();
    let failed_beside = all.messages.clone();
    failed_only.retain(|test, _| *test != stuck);
    let mut five = all.failed.clone();
    five.push(stuck.clone());
    let expected = [
        ("pass", Ran::Passed),
        (
            "fail",
            Ran::Failed {
                failed: five,
                stopped: Vec::new(),
                messages: nextest::junit(&fs::read_to_string(dir.0.join("fail.xml")).unwrap())
                    .unwrap()
                    .messages,
                log: "FAIL lines\n".to_owned(),
            },
        ),
        (
            "stall",
            Ran::TimedOut {
                limit: None,
                running: vec![stuck.clone()],
                log: "TIMEOUT line\n".to_owned(),
            },
        ),
        (
            "fail-beside",
            Ran::Failed {
                failed: all.failed.clone(),
                stopped: vec![stuck.clone()],
                messages: failed_beside,
                log: "FAIL and TIMEOUT lines\n".to_owned(),
            },
        ),
        (
            "aborted",
            Ran::Error {
                message: "SIGTERM line".to_owned(),
                log: "SIGTERM line\n".to_owned(),
            },
        ),
        ("no-tests", Ran::NoTests),
        (
            "fail-quietly",
            Ran::Error {
                message: "a leak, say".to_owned(),
                log: "a leak, say\n".to_owned(),
            },
        ),
        (
            "stop",
            Ran::Error {
                message: "error: failed to parse filterset".to_owned(),
                log: "error: failed to parse filterset\n".to_owned(),
            },
        ),
        (
            "hang",
            Ran::TimedOut {
                limit: Some(1),
                running: vec![stuck],
                log: "       START [         ] (1/2) fixture tests::slow\n       START [         ] (1/2) \
                      fixture tests::quick\n        PASS [   0.003s] (1/2) fixture tests::quick\n\
                      SIGTERM line\n"
                    .to_owned(),
            },
        ),
    ];
    for (answer, ran) in expected {
        fs::write(dir.0.join("answer"), answer).unwrap();
        assert_eq!(runner.run(&selection), ran, "a run that should {answer}");
    }
    let calls = fs::read_to_string(dir.0.join("calls")).unwrap();
    let run = "never +1.91 nextest run --profile mutants --all-features --locked --workspace \
               --filterset=test(/a/) --no-tests=fail --no-fail-fast --status-level all --verbose";
    assert!(calls.lines().skip(1).all(|call| call == run), "{calls}");
}

/// A run past the limit whose nextest leaves no JUnit file it can read, or
/// one naming no test SIGTERM aborted, names the tests it reported started
/// and not ended before the SIGTERM.
#[test]
fn a_run_past_the_limit_without_a_sigterm_abort_names_its_started_tests() {
    let passed_only = r#"<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="nextest-run" tests="1" failures="0">
    <testsuite name="fixture" tests="1" failures="0">
        <testcase name="tests::quick" classname="fixture" time="0.003"/>
    </testsuite>
</testsuites>
"#;
    for junit in ["", passed_only] {
        let dir = Repo::new();
        let mut runner = fake_nextest(&dir);
        fs::write(dir.0.join("sigterm.xml"), junit).unwrap();
        let selection = tests(&[], None, "test(/a/)");
        assert_eq!(runner.list(&selection), Listed::Tests(3));
        fs::write(dir.0.join("answer"), "hang").unwrap();
        let Ran::TimedOut { limit, running, .. } = runner.run(&selection) else {
            panic!("not timed out, with {junit:?}");
        };
        assert_eq!(limit, Some(1), "{junit:?}");
        assert_eq!(running, vec!["fixture tests::slow"], "{junit:?}");
    }
}

/// A run that did not pass leaves its messages in the report and its whole
/// output in the shard's logs, named in the report; a run that passed, or
/// none, leaves neither.
#[test]
fn a_run_that_did_not_pass_keeps_its_messages_and_log_and_one_that_passed_keeps_neither() {
    let repo = Repo::new();
    let logs = repo.0.join("logs");
    fs::create_dir_all(&logs).unwrap();
    let entries = vec![
        mutant("killed", "all", "ok", "BUG"),
        mutant("survived", "all", "ok", "fine"),
        mutant("fails unmutated", "failing", "ok", "BUG"),
        plain("plain passes", "all"),
        plain("plain fails", "failing"),
        plain("plain hangs", "hangs"),
        mutant("selects nothing", "none", "ok", "BUG"),
        mutant("does not build", "all", "ok", "BROKEN"),
    ];
    let mut runner = Fake::new(&repo);
    let report = run_shard(&repo.0, &entries, (1, 1), &mut runner, Some(&logs)).unwrap();
    let logged: Vec<(String, Option<String>)> = report
        .reports
        .iter()
        .map(|r| (r.name.clone(), r.log.clone()))
        .collect();
    let file = |at: usize| Some(format!("entry-{at}.log"));
    assert_eq!(
        logged,
        vec![
            ("killed".to_owned(), file(0)),
            ("survived".to_owned(), None),
            ("fails unmutated".to_owned(), file(2)),
            ("plain passes".to_owned(), None),
            ("plain fails".to_owned(), file(4)),
            ("plain hangs".to_owned(), file(5)),
            ("selects nothing".to_owned(), None),
            ("does not build".to_owned(), None),
        ]
    );
    for (at, wanted) in [
        (0, format!("the whole output\n{CAUGHT}")),
        (2, format!("the whole output\n{ALREADY}")),
        (4, format!("the whole output\n{ALREADY}")),
        (5, HUNG.to_owned()),
    ] {
        assert_eq!(
            fs::read_to_string(logs.join(format!("entry-{at}.log"))).unwrap(),
            wanted,
            "entry {at}'s log"
        );
    }
    let mut written: Vec<String> = fs::read_dir(&logs)
        .unwrap()
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    written.sort();
    assert_eq!(
        written,
        vec!["entry-0.log", "entry-2.log", "entry-4.log", "entry-5.log"],
        "the logs written"
    );
    let report = run_shard(&repo.0, &entries[..1], (1, 1), &mut Fake::new(&repo), None).unwrap();
    assert_eq!(
        report.reports[0].log, None,
        "a log named with no logs to write to"
    );
}

/// A shard's report reads back as written, its messages and log among it,
/// and an entry with neither writes neither key.
#[test]
fn a_shard_report_reads_back_with_its_messages_and_log() {
    let killed = Report {
        log: Some("entry-0.log".to_owned()),
        ..report(0, killed(CATCHES_IT, CAUGHT))
    };
    let written = shard(1, 1, vec![killed, report(1, Outcome::Survived)]);
    let json = serde_json::to_string(&written).unwrap();
    assert_eq!(serde_json::from_str::<ShardReport>(&json).unwrap(), written);
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        value["reports"][0]["messages"][CATCHES_IT], CAUGHT,
        "{json}"
    );
    assert_eq!(value["reports"][0]["failed"][0], CATCHES_IT, "{json}");
    assert!(
        !value["reports"][0]
            .as_object()
            .unwrap()
            .contains_key("stopped"),
        "{json}"
    );
    let survived = value["reports"][1].as_object().unwrap();
    assert!(
        !survived.contains_key("messages") && !survived.contains_key("log"),
        "{json}"
    );
}

/// Every outcome, each with and without a log file, reads back as written,
/// and the shard merges back unchanged: a build failure's output and the
/// log file's name are keys of their own.
#[test]
fn a_shard_report_of_every_outcome_reads_back_and_merges_unchanged() {
    let failed = || vec![CATCHES_IT.to_owned()];
    let outcomes = vec![
        Outcome::Killed {
            failed: failed(),
            stopped: vec![STUCK.to_owned()],
            messages: messages(CATCHES_IT, CAUGHT),
        },
        Outcome::Survived,
        Outcome::NotApplied { found: 2 },
        Outcome::BuildFailed {
            output: "error[E0425]: cannot find value `BROKEN`".to_owned(),
        },
        Outcome::NoTests,
        Outcome::BaselineFailed {
            failed: failed(),
            stopped: Vec::new(),
            messages: messages(CATCHES_IT, ALREADY),
        },
        Outcome::Passed,
        Outcome::Failed {
            failed: failed(),
            stopped: Vec::new(),
            messages: messages(CATCHES_IT, CAUGHT),
        },
        Outcome::TimedOut {
            limit: Some(600),
            running: vec![SLOW.to_owned()],
        },
        Outcome::Error {
            message: "nextest stopped".to_owned(),
        },
    ];
    // A variant added later does not compile here until it is listed.
    let variant = |outcome: &Outcome| match outcome {
        Outcome::Killed { .. } => 0,
        Outcome::Survived => 1,
        Outcome::NotApplied { .. } => 2,
        Outcome::BuildFailed { .. } => 3,
        Outcome::NoTests => 4,
        Outcome::BaselineFailed { .. } => 5,
        Outcome::Passed => 6,
        Outcome::Failed { .. } => 7,
        Outcome::TimedOut { .. } => 8,
        Outcome::Error { .. } => 9,
    };
    assert_eq!(
        outcomes.iter().map(variant).collect::<BTreeSet<_>>(),
        (0..10).collect(),
        "the outcomes listed"
    );
    let mut outcomes = outcomes;
    outcomes.push(Outcome::TimedOut {
        limit: None,
        running: vec![STUCK.to_owned()],
    });
    let reports: Vec<Report> = outcomes
        .into_iter()
        .flat_map(|outcome| [(outcome.clone(), false), (outcome, true)])
        .enumerate()
        .map(|(at, (outcome, logged))| Report {
            log: logged.then(|| format!("entry-{at}.log")),
            ..report(at, outcome)
        })
        .collect();
    let written = shard(1, 1, reports);
    let json = serde_json::to_string(&written).unwrap();
    let read = serde_json::from_str::<ShardReport>(&json);
    assert!(
        read.as_ref().is_ok_and(|read| *read == written),
        "the shard report read back otherwise: {read:?}\n{json}"
    );
    let entries: Vec<Entry> = written
        .reports
        .iter()
        .map(|report| plain(&report.name, &report.filter))
        .collect();
    let merged = merge(&entries, &[read.unwrap()]).unwrap();
    assert_eq!(merged, written.reports, "the merged reports");
}
