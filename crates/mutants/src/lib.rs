//! Mutation runs and targeted runs at a pushed commit, for the `Mutants`
//! workflow (`.github/workflows/mutants.yml`): a spec lists the entries,
//! each runner takes its share, and the shards' reports merge into one.
//!
//! An entry with a change is a mutant: `old` replaced by `new` once in
//! `path`, which the tests its `filter` selects must catch. An entry
//! without one is a plain run of those tests. Each selection runs first on
//! the unmutated commit, so a mutant is killed only by tests that passed
//! without it.
//!
//! A run that did not pass keeps each failing test's message, capped, in its
//! entry's report, and its whole output in the shard's logs, so a reader can
//! tell the assertion that caught a mutant from a timeout or a setup failure.
//! A test nextest stops at its profile's slow timeout is a timeout, not a
//! catch: a mutant whose tests fail only by such stops is timed out.
//!
//! The tests run under `cargo nextest run --profile mutants`
//! ([`nextest::Nextest`]), whose filter is a nextest filterset.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub mod nextest;

/// One entry of a spec.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// What the reports call it.
    pub name: String,
    /// One nextest filterset expression selecting the tests that must catch
    /// it, as `--filterset` takes it: `test(/admits/) | package(voxasr-server)`.
    pub filter: String,
    /// The packages to build and run; the whole workspace when empty.
    #[serde(default)]
    pub packages: Vec<String>,
    /// The test target to run, as `--test` takes it; every target of the
    /// packages when absent.
    #[serde(default)]
    pub test: Option<String>,
    /// The file to change, from the repository's root and within it.
    #[serde(default)]
    pub path: Option<String>,
    /// The text to replace, which must be in the file exactly once.
    #[serde(default)]
    pub old: Option<String>,
    #[serde(default)]
    pub new: Option<String>,
}

/// An entry's change: none for a plain run.
pub struct Change<'a> {
    pub path: &'a str,
    pub old: &'a str,
    pub new: &'a str,
}

/// The tests an entry selects, which is what a baseline is run for.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tests {
    pub packages: Vec<String>,
    pub test: Option<String>,
    /// The filterset expression, whole.
    pub filter: String,
}

impl Entry {
    /// Its change, or none; an entry naming some of a change and not all of
    /// it is refused.
    pub fn change(&self) -> Result<Option<Change<'_>>, String> {
        match (&self.path, &self.old, &self.new) {
            (None, None, None) => Ok(None),
            (Some(path), Some(old), Some(new)) if !old.is_empty() => {
                Ok(Some(Change { path, old, new }))
            }
            _ => Err(format!(
                "{}: a change names its path, a non-empty old text and its new text, or none of them",
                self.name
            )),
        }
    }

    /// The tests it selects.
    pub fn tests(&self) -> Tests {
        Tests {
            packages: self.packages.clone(),
            test: self.test.clone(),
            filter: self.filter.clone(),
        }
    }
}

/// The entries of a spec, as the workflow's input carries them: a JSON list.
pub fn spec(json: &str) -> Result<Vec<Entry>, String> {
    let entries: Vec<Entry> =
        serde_json::from_str(json).map_err(|err| format!("the spec does not read: {err}"))?;
    if entries.is_empty() {
        return Err("the spec lists no entry".to_owned());
    }
    for entry in &entries {
        // A path outside the checkout would change a file no test builds,
        // and its mutant would read as survived.
        if let Some(change) = entry.change()? {
            let path = Path::new(change.path);
            if path.is_absolute()
                || path
                    .components()
                    .any(|part| part == std::path::Component::ParentDir)
            {
                return Err(format!(
                    "{}: {} is not a path within the repository",
                    entry.name, change.path
                ));
            }
        }
        if entry.filter.trim().is_empty() {
            return Err(format!("{}: an entry names its tests' filter", entry.name));
        }
        // A package or target cargo would read as an option could undo the
        // runner's own. The filter goes as `--filterset=<expr>`, one
        // argument, which no value turns into another option.
        let named = entry
            .packages
            .iter()
            .map(String::as_str)
            .chain(entry.test.as_deref());
        if let Some(option) = named.into_iter().find(|arg| arg.starts_with('-')) {
            return Err(format!(
                "{}: {option} reads as an option, not a package or target",
                entry.name
            ));
        }
    }
    Ok(entries)
}

/// Each failing test's message, capped, by the test's name in `failed` or
/// `stopped`: its binary id and its name, as nextest's JUnit names them.
pub type Messages = BTreeMap<String, String>;

/// What became of an entry.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Outcome {
    /// A mutant its tests caught: these failed with it and passed without.
    /// `stopped` are tests nextest stopped at its slow timeout beside them.
    Killed {
        failed: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        stopped: Vec<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        messages: Messages,
    },
    /// A mutant its tests passed with.
    Survived,
    /// A mutant whose old text is not in its file exactly once, so nothing
    /// was changed.
    NotApplied { found: usize },
    /// A mutant that does not compile: no test ran, so it was not caught.
    /// `output` is the compiler's, under a key of its own: a report's `log`
    /// names its log file.
    BuildFailed { output: String },
    /// A filter that selects no test, which can neither catch nor pass.
    NoTests,
    /// A mutant whose tests already fail on the unmutated commit, so their
    /// failing says nothing of it.
    BaselineFailed {
        failed: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        stopped: Vec<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        messages: Messages,
    },
    /// A plain run whose tests passed.
    Passed,
    /// A plain run whose tests failed.
    Failed {
        failed: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        stopped: Vec<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        messages: Messages,
    },
    /// A mutant or a plain run whose tests did not finish: within `limit`
    /// seconds, the runner's own limit, with the tests still running then;
    /// or, with no limit, stopped by nextest at its slow timeout, `running`
    /// naming the stopped tests.
    TimedOut {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit: Option<u64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        running: Vec<String>,
    },
    /// The run itself went wrong: the commit does not build, its baseline
    /// timed out, or nextest stopped for a reason of its own.
    Error { message: String },
}

impl Outcome {
    /// Its name in reports.
    pub fn label(&self) -> &'static str {
        match self {
            Outcome::Killed { .. } => "killed",
            Outcome::Survived => "survived",
            Outcome::NotApplied { .. } => "not applied",
            Outcome::BuildFailed { .. } => "build failed",
            Outcome::NoTests => "no tests",
            Outcome::BaselineFailed { .. } => "baseline failed",
            Outcome::Passed => "passed",
            Outcome::Failed { .. } => "failed",
            Outcome::TimedOut { .. } => "timed out",
            Outcome::Error { .. } => "error",
        }
    }
}

/// What became of one entry of a spec, by its place in the spec.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Report {
    pub entry: usize,
    pub name: String,
    pub filter: String,
    #[serde(flatten)]
    pub outcome: Outcome,
    /// The entry's whole time, its build's included.
    pub seconds: f64,
    /// The time its mutant took to build; none for a plain run.
    pub build_seconds: f64,
    /// The file in its shard's logs holding the whole output of the run its
    /// outcome comes of; none when that run passed or there was none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log: Option<String>,
}

/// One shard's reports, and the time its baselines took.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ShardReport {
    pub shard: usize,
    pub shards: usize,
    /// The shard's first build, of the unmutated commit.
    pub first_build_seconds: f64,
    /// Every baseline's build and run, the first build's included.
    pub baseline_seconds: f64,
    pub reports: Vec<Report>,
}

/// Building and counting the tests a selection holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Listed {
    Tests(usize),
    BuildFailed(String),
    Error(String),
}

/// Running the tests a selection holds. A run that did not pass carries its
/// whole output, `log`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ran {
    Passed,
    /// Some tests failed on their own; `stopped` were stopped by nextest at
    /// its slow timeout beside them.
    Failed {
        failed: Vec<String>,
        stopped: Vec<String>,
        messages: Messages,
        log: String,
    },
    NoTests,
    /// Stopped after `limit` seconds by the runner, with the tests still
    /// running then; or, with no limit, every failing test was one nextest
    /// stopped at its slow timeout, `running` naming them.
    TimedOut {
        limit: Option<u64>,
        running: Vec<String>,
        log: String,
    },
    Error {
        message: String,
        log: String,
    },
}

/// What runs the tests: `cargo nextest` in the workflow
/// ([`nextest::Nextest`]).
pub trait Runner {
    /// Build the tests `tests` holds, and count those that would run.
    fn list(&mut self, tests: &Tests) -> Listed;
    /// Run the tests `tests` holds.
    fn run(&mut self, tests: &Tests) -> Ran;
}

/// The entries shard `shard` of `shards` takes, by their place in the
/// spec: every `shards`th, from the `shard`th, so each is in one shard.
pub fn share(entries: usize, (shard, shards): (usize, usize)) -> Result<Vec<usize>, String> {
    if shards == 0 || shard == 0 || shard > shards {
        return Err(format!("shard {shard} of {shards} is not one of them"));
    }
    Ok((0..entries).filter(|at| at % shards == shard - 1).collect())
}

/// How a selection fares on the unmutated commit, with the output of a
/// run that did not pass.
#[derive(Clone)]
enum Baseline {
    Passed,
    Failed {
        failed: Vec<String>,
        stopped: Vec<String>,
        messages: Messages,
        log: String,
    },
    NoTests,
    TimedOut {
        limit: Option<u64>,
        running: Vec<String>,
        log: String,
    },
    Error {
        message: String,
        log: String,
    },
}

/// Run shard `shard` of `shards` of `entries` in the repository at `repo`,
/// whose tracked files are as the commit has them: each selection on the
/// unmutated commit first, then each entry, its file restored after it.
/// The output of each entry's run that did not pass is written to
/// `entry-<n>.log` in `logs`, when given.
pub fn run_shard(
    repo: &Path,
    entries: &[Entry],
    (shard, shards): (usize, usize),
    runner: &mut impl Runner,
    logs: Option<&Path>,
) -> Result<ShardReport, String> {
    let mine = share(entries.len(), (shard, shards))?;
    let mut baselines: BTreeMap<Tests, Baseline> = BTreeMap::new();
    let mut first_build_seconds = None;
    let baselines_began = Instant::now();
    for &at in &mine {
        let tests = entries[at].tests();
        if baselines.contains_key(&tests) {
            continue;
        }
        let build_began = Instant::now();
        let listed = runner.list(&tests);
        first_build_seconds.get_or_insert(build_began.elapsed().as_secs_f64());
        let baseline = match listed {
            Listed::Tests(0) => Baseline::NoTests,
            Listed::Tests(_) => match runner.run(&tests) {
                Ran::Passed => Baseline::Passed,
                Ran::Failed {
                    failed,
                    stopped,
                    messages,
                    log,
                } => Baseline::Failed {
                    failed,
                    stopped,
                    messages,
                    log,
                },
                Ran::NoTests => Baseline::NoTests,
                Ran::TimedOut {
                    limit,
                    running,
                    log,
                } => Baseline::TimedOut {
                    limit,
                    running,
                    log,
                },
                Ran::Error { message, log } => Baseline::Error { message, log },
            },
            Listed::BuildFailed(log) => Baseline::Error {
                message: format!("the unmutated commit does not build: {log}"),
                log: String::new(),
            },
            Listed::Error(message) => Baseline::Error {
                message,
                log: String::new(),
            },
        };
        baselines.insert(tests, baseline);
    }
    let baseline_seconds = baselines_began.elapsed().as_secs_f64();
    let mut reports = Vec::new();
    for at in mine {
        let entry = &entries[at];
        let began = Instant::now();
        let baseline = baselines
            .get(&entry.tests())
            .cloned()
            .unwrap_or(Baseline::Error {
                message: "no baseline was run".to_owned(),
                log: String::new(),
            });
        let change = entry.change()?;
        let (outcome, build_seconds, log) = match (baseline, change) {
            (Baseline::NoTests, _) => (Outcome::NoTests, 0.0, String::new()),
            (Baseline::Error { message, log }, _) => (Outcome::Error { message }, 0.0, log),
            (Baseline::TimedOut { limit, log, .. }, Some(_)) => (
                Outcome::Error {
                    message: match limit {
                        Some(limit) => {
                            format!("the unmutated commit's tests did not finish within {limit} s")
                        }
                        None => "nextest stopped the unmutated commit's tests at its slow timeout"
                            .to_owned(),
                    },
                },
                0.0,
                log,
            ),
            (
                Baseline::TimedOut {
                    limit,
                    running,
                    log,
                },
                None,
            ) => (Outcome::TimedOut { limit, running }, 0.0, log),
            (
                Baseline::Failed {
                    failed,
                    stopped,
                    messages,
                    log,
                },
                Some(_),
            ) => (
                Outcome::BaselineFailed {
                    failed,
                    stopped,
                    messages,
                },
                0.0,
                log,
            ),
            (
                Baseline::Failed {
                    failed,
                    stopped,
                    messages,
                    log,
                },
                None,
            ) => (
                Outcome::Failed {
                    failed,
                    stopped,
                    messages,
                },
                0.0,
                log,
            ),
            (Baseline::Passed, None) => (Outcome::Passed, 0.0, String::new()),
            (Baseline::Passed, Some(change)) => mutate(repo, entry, &change, runner)?,
        };
        let log = match logs {
            Some(dir) if !log.is_empty() => {
                let file = format!("entry-{at}.log");
                fs::write(dir.join(&file), &log)
                    .map_err(|err| format!("{}: {err}", dir.join(&file).display()))?;
                Some(file)
            }
            _ => None,
        };
        reports.push(Report {
            entry: at,
            name: entry.name.clone(),
            filter: entry.filter.clone(),
            outcome,
            seconds: began.elapsed().as_secs_f64(),
            build_seconds,
            log,
        });
    }
    Ok(ShardReport {
        shard,
        shards,
        first_build_seconds: first_build_seconds.unwrap_or_default(),
        baseline_seconds,
        reports,
    })
}

/// Apply `change`, run `entry`'s tests on it, and put the file back as it
/// was, whatever they did; the outcome, the mutant's build time, and the
/// output of a run that did not pass. A file that does not read back as it
/// was stops the shard, since every later entry would run on it.
fn mutate(
    repo: &Path,
    entry: &Entry,
    change: &Change<'_>,
    runner: &mut impl Runner,
) -> Result<(Outcome, f64, String), String> {
    let file = repo.join(change.path);
    let Ok(original) = fs::read_to_string(&file) else {
        return Ok((Outcome::NotApplied { found: 0 }, 0.0, String::new()));
    };
    let found = original.matches(change.old).count();
    if found != 1 {
        return Ok((Outcome::NotApplied { found }, 0.0, String::new()));
    }
    let failed = |err: std::io::Error| format!("{}: {err}", change.path);
    fs::write(&file, original.replacen(change.old, change.new, 1)).map_err(failed)?;
    let tests = entry.tests();
    let build_began = Instant::now();
    let listed = runner.list(&tests);
    let build_seconds = build_began.elapsed().as_secs_f64();
    let (outcome, log) = match listed {
        Listed::BuildFailed(output) => (Outcome::BuildFailed { output }, String::new()),
        Listed::Error(message) => (Outcome::Error { message }, String::new()),
        Listed::Tests(0) => (Outcome::NoTests, String::new()),
        Listed::Tests(_) => match runner.run(&tests) {
            Ran::Passed => (Outcome::Survived, String::new()),
            Ran::Failed {
                failed,
                stopped,
                messages,
                log,
            } => (
                Outcome::Killed {
                    failed,
                    stopped,
                    messages,
                },
                log,
            ),
            Ran::NoTests => (Outcome::NoTests, String::new()),
            Ran::TimedOut {
                limit,
                running,
                log,
            } => (Outcome::TimedOut { limit, running }, log),
            Ran::Error { message, log } => (Outcome::Error { message }, log),
        },
    };
    fs::write(&file, &original).map_err(failed)?;
    if fs::read_to_string(&file).map_err(failed)? != original {
        return Err(format!("{} did not read back as it was", change.path));
    }
    Ok((outcome, build_seconds, log))
}

/// The shards' reports as one, in the spec's order, each entry once: an
/// entry no shard reported, as when its shard's job failed, is an error.
pub fn merge(entries: &[Entry], shards: &[ShardReport]) -> Result<Vec<Report>, String> {
    let mut by_entry: BTreeMap<usize, Report> = BTreeMap::new();
    for shard in shards {
        for report in &shard.reports {
            if by_entry.insert(report.entry, report.clone()).is_some() {
                return Err(format!("entry {} is reported twice", report.entry));
            }
        }
    }
    Ok(entries
        .iter()
        .enumerate()
        .map(|(at, entry)| {
            by_entry.remove(&at).unwrap_or_else(|| Report {
                entry: at,
                name: entry.name.clone(),
                filter: entry.filter.clone(),
                outcome: Outcome::Error {
                    message: "no shard reported it".to_owned(),
                },
                seconds: 0.0,
                build_seconds: 0.0,
                log: None,
            })
        })
        .collect())
}

/// The merged reports as a job summary: a count of each outcome, each
/// shard's build and baseline times, then a row for each entry with its
/// times and the tests that failed, each with its message's first line.
pub fn summary(reports: &[Report], shards: &[ShardReport]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for report in reports {
        *counts.entry(report.outcome.label()).or_default() += 1;
    }
    let mut out = String::from("## Mutants\n\n");
    out.push_str(
        &counts
            .iter()
            .map(|(label, n)| format!("{n} {label}"))
            .collect::<Vec<_>>()
            .join(", "),
    );
    out.push_str("\n\n");
    let mut shards: Vec<&ShardReport> = shards.iter().collect();
    shards.sort_by_key(|shard| shard.shard);
    for shard in shards {
        out.push_str(&format!(
            "- shard {} of {}: first build {:.0} s, baselines {:.0} s, {} entries\n",
            shard.shard,
            shard.shards,
            shard.first_build_seconds,
            shard.baseline_seconds,
            shard.reports.len()
        ));
    }
    out.push_str(
        "\n| # | entry | outcome | seconds | build | tests that failed or why |\n\
         | --- | --- | --- | --- | --- | --- |\n",
    );
    for report in reports {
        let detail = match &report.outcome {
            Outcome::Killed {
                failed,
                stopped,
                messages,
            }
            | Outcome::BaselineFailed {
                failed,
                stopped,
                messages,
            }
            | Outcome::Failed {
                failed,
                stopped,
                messages,
            } => {
                let mut detail = failed
                    .iter()
                    .map(|test| match messages.get(test) {
                        Some(message) => format!("{test}: {}", first_line(message)),
                        None => test.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                if !stopped.is_empty() {
                    detail.push_str(&format!(
                        "; stopped at nextest's slow timeout: {}",
                        stopped.join(", ")
                    ));
                }
                detail
            }
            Outcome::NotApplied { found } => format!("found {found} times"),
            Outcome::BuildFailed { output } => first_error(output),
            Outcome::TimedOut { limit, running } => match (limit, running.is_empty()) {
                (Some(limit), true) => format!("did not finish within {limit} s"),
                (Some(limit), false) => format!(
                    "did not finish within {limit} s; still running: {}",
                    running.join(", ")
                ),
                (None, _) => format!("stopped at nextest's slow timeout: {}", running.join(", ")),
            },
            Outcome::Error { message } => last_line(message),
            Outcome::Survived | Outcome::NoTests | Outcome::Passed => String::new(),
        };
        out.push_str(&format!(
            "| {} | {} | {} | {:.0} | {:.0} | {} |\n",
            report.entry,
            cell(&report.name),
            report.outcome.label(),
            report.seconds,
            report.build_seconds,
            cell(&detail)
        ));
    }
    out
}

/// Whether `line` is libtest's line for a panic: `thread '<test>' (<id>)
/// panicked at <file>:<line>:<column>:`, its message on the lines after it.
pub(crate) fn is_panic(line: &str) -> bool {
    line.starts_with("thread '") && line.contains(" panicked at ")
}

/// A message's first line worth a summary: the first line of the last
/// panic's message, or the panic's own line when its message is empty, or
/// the message's first line when it holds no panic.
pub fn first_line(message: &str) -> String {
    let lines: Vec<&str> = message.lines().collect();
    let cut = |line: &str| line.starts_with('[') && line.ends_with(" lines cut]");
    let worth = |line: &&&str| {
        !(line.trim().is_empty()
            || line.starts_with("note: run with `RUST_BACKTRACE=")
            || cut(line))
    };
    match lines.iter().rposition(|line| is_panic(line)) {
        Some(panic) => lines[panic + 1..]
            .iter()
            .find(worth)
            .unwrap_or(&lines[panic]),
        None => lines.iter().find(worth).unwrap_or(&""),
    }
    .to_string()
}

/// The compiler's first error in a build's log, or its last line.
fn first_error(log: &str) -> String {
    log.lines()
        .find(|line| line.starts_with("error[") || line.starts_with("error:"))
        .map_or_else(|| last_line(log), str::to_owned)
}

fn last_line(text: &str) -> String {
    text.lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or_default()
        .to_owned()
}

/// Text for a table cell: one line, its pipes escaped.
fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

#[cfg(test)]
mod tests;
