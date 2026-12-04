//! The runner the workflow uses: `cargo nextest` under the `mutants` profile
//! (`.config/nextest.toml`), each command in a session of its own, so a
//! command that outlasts its limit is stopped with every test it started.
//!
//! Results come from nextest's documented outputs: the count from
//! `nextest list --message-format json`, failures and their messages from the
//! JUnit file the profile writes. The human output, under `--verbose` so it
//! says when each test starts, is read only when nextest died at the limit
//! without writing that file.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::{Listed, Messages, Ran, Runner, Tests, is_panic};

/// nextest's exit code for a run in which a test failed, as nextest-metadata's
/// `NextestExitCode::TEST_RUN_FAILED`.
pub const TEST_RUN_FAILED: i32 = 100;

/// nextest's exit code for a build that failed, as `BUILD_FAILED`.
pub const BUILD_FAILED: i32 = 101;

/// nextest's exit code for a run of no tests under `--no-tests=fail`, as
/// `NO_TESTS_RUN`.
pub const NO_TESTS_RUN: i32 = 4;

/// The profile every command runs under.
const PROFILE: &str = "mutants";

/// How many lines of a failure's output a report keeps.
const KEPT: usize = 20;

/// How many lines of a failing test's message a report keeps.
pub const MESSAGE_LINES: usize = 40;

/// How often a command is looked at.
const POLL: Duration = Duration::from_millis(200);

/// How long nextest is given after SIGTERM to stop its tests and write its
/// JUnit file.
pub const GRACE: Duration = Duration::from_secs(10);

/// How long killed processes are given to die.
const KILLED_WITHIN: Duration = Duration::from_secs(10);

/// What nextest prints when a signal makes it cancel the run; its status
/// lines after this name tests it ended itself.
const CANCELLING: &str = "Cancelling due to signal";

/// `cargo nextest` in the repository at `repo`.
pub struct Nextest {
    pub repo: PathBuf,
    /// The cargo to run: `cargo` but in this crate's tests.
    pub program: PathBuf,
    /// The toolchain, as `cargo +<toolchain>` takes it; rustup's default
    /// when none.
    pub toolchain: Option<String>,
    /// How long one nextest command may run.
    pub limit: Duration,
    /// How long nextest has after the limit's SIGTERM.
    pub grace: Duration,
}

impl Nextest {
    pub fn new(
        repo: PathBuf,
        program: PathBuf,
        toolchain: Option<String>,
        limit: Duration,
    ) -> Self {
        Nextest {
            repo,
            program,
            toolchain,
            limit,
            grace: GRACE,
        }
    }

    fn cargo(&self, args: &[String]) -> Result<Ended, String> {
        let mut command = Command::new(&self.program);
        command
            .current_dir(&self.repo)
            // Cargo's own lines are read for its first error, which a colour
            // setting the runner inherits would wrap in escape codes.
            .env("CARGO_TERM_COLOR", "never")
            .args(
                self.toolchain
                    .iter()
                    .map(|toolchain| format!("+{toolchain}")),
            )
            .args(args);
        supervised(command, self.limit, self.grace)
    }

    /// The JUnit file the profile writes. nextest 0.9.143 keeps it under the
    /// workspace's own `target/nextest`, not the target directory, so a
    /// `CARGO_TARGET_DIR` does not move it.
    fn junit_path(&self) -> PathBuf {
        self.repo
            .join("target")
            .join("nextest")
            .join(PROFILE)
            .join("junit.xml")
    }
}

/// nextest's arguments up to its verb's own options, for `tests`.
fn selection(verb: &str, tests: &Tests) -> Vec<String> {
    let mut args = [
        "nextest",
        verb,
        "--profile",
        PROFILE,
        "--all-features",
        "--locked",
    ]
    .map(str::to_owned)
    .to_vec();
    if tests.packages.is_empty() {
        args.push("--workspace".to_owned());
    }
    for package in &tests.packages {
        args.extend(["-p".to_owned(), package.clone()]);
    }
    if let Some(test) = &tests.test {
        args.extend(["--test".to_owned(), test.clone()]);
    }
    // One argument, so no expression can be read as another option.
    args.push(format!("--filterset={}", tests.filter));
    args
}

/// The arguments that build and list `tests`.
pub fn list_args(tests: &Tests) -> Vec<String> {
    let mut args = selection("list", tests);
    args.extend(["--message-format", "json"].map(str::to_owned));
    args
}

/// The arguments that run `tests`.
pub fn run_args(tests: &Tests) -> Vec<String> {
    let mut args = selection("run", tests);
    args.extend(
        [
            "--no-tests=fail",
            "--no-fail-fast",
            "--status-level",
            "all",
            "--verbose",
        ]
        .map(str::to_owned),
    );
    args
}

impl Runner for Nextest {
    fn list(&mut self, tests: &Tests) -> Listed {
        match self.cargo(&list_args(tests)) {
            Err(message) => Listed::Error(message),
            Ok(Ended::Exited {
                code: Some(0),
                output,
            }) => match listed(&output) {
                Ok(count) => Listed::Tests(count),
                Err(message) => Listed::Error(message),
            },
            Ok(Ended::Exited {
                code: Some(BUILD_FAILED),
                output,
            }) => Listed::BuildFailed(build_log(&output)),
            Ok(Ended::Exited { output, .. }) => Listed::Error(tail(&output)),
            Ok(Ended::TimedOut { .. }) => Listed::Error(format!(
                "the list did not finish within {} s",
                self.limit.as_secs()
            )),
        }
    }

    fn run(&mut self, tests: &Tests) -> Ran {
        let junit_path = self.junit_path();
        // A file an earlier run left would be read as this run's.
        if let Err(err) = fs::remove_file(&junit_path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Ran::Error {
                message: format!("{}: {err}", junit_path.display()),
                log: String::new(),
            };
        }
        let read_junit = || {
            fs::read_to_string(&junit_path)
                .map_err(|err| err.to_string())
                .and_then(|xml| junit(&xml))
        };
        match self.cargo(&run_args(tests)) {
            Err(message) => Ran::Error {
                message,
                log: String::new(),
            },
            Ok(Ended::Exited { code: Some(0), .. }) => Ran::Passed,
            Ok(Ended::Exited {
                code: Some(NO_TESTS_RUN),
                ..
            }) => Ran::NoTests,
            Ok(Ended::Exited {
                code: Some(TEST_RUN_FAILED),
                output,
            }) => match read_junit() {
                Ok(read) if !read.failed.is_empty() => Ran::Failed {
                    failed: read.failed,
                    stopped: read.stopped,
                    messages: read.messages,
                    log: output,
                },
                Ok(read) if !read.stopped.is_empty() => Ran::TimedOut {
                    limit: None,
                    running: read.stopped,
                    log: output,
                },
                _ => Ran::Error {
                    message: tail(&output),
                    log: output,
                },
            },
            Ok(Ended::Exited { output, .. }) => Ran::Error {
                message: tail(&output),
                log: output,
            },
            Ok(Ended::TimedOut { output }) => {
                let running = match read_junit() {
                    Ok(read) if !read.terminated.is_empty() => read.terminated,
                    _ => unended(&output),
                };
                Ran::TimedOut {
                    limit: Some(self.limit.as_secs()),
                    running,
                    log: output,
                }
            }
        }
    }
}

/// How a supervised command ended, with its output, stdout and stderr in
/// the order they were written.
#[derive(Debug, PartialEq, Eq)]
pub enum Ended {
    Exited { code: Option<i32>, output: String },
    TimedOut { output: String },
}

/// Run `command` in a session of its own. Past `limit` it gets SIGTERM, on
/// which nextest stops its tests and writes its JUnit file, and `grace`
/// later every process left in the session gets SIGKILL. nextest puts each
/// test in a process group of its own, so the session, not a group, is what
/// holds them all. A process the command left behind when it exited in
/// time is killed too.
pub fn supervised(mut command: Command, limit: Duration, grace: Duration) -> Result<Ended, String> {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let log = std::env::temp_dir().join(format!(
        "voxasr-mutants-{}-{}.log",
        std::process::id(),
        MADE.fetch_add(1, Ordering::SeqCst)
    ));
    let failed = |err: std::io::Error| format!("{}: {err}", log.display());
    let file = File::create(&log).map_err(failed)?;
    command
        .stdin(Stdio::null())
        .stdout(file.try_clone().map_err(failed)?)
        .stderr(file);
    new_session(&mut command);
    let mut child = command
        .spawn()
        .map_err(|err| format!("cargo did not start: {err}"))?;
    let session = child.id();
    let began = Instant::now();
    let code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status.code()),
            Ok(None) if began.elapsed() >= limit => break None,
            Ok(None) => std::thread::sleep(POLL),
            Err(err) => {
                kill_session(session);
                let _ = child.wait();
                let _ = fs::remove_file(&log);
                return Err(format!("cargo could not be waited on: {err}"));
            }
        }
    };
    if code.is_none() {
        signal(session, libc::SIGTERM);
        let termed = Instant::now();
        while termed.elapsed() < grace {
            if let Ok(Some(_)) = child.try_wait() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    kill_session(session);
    if code.is_none() {
        let _ = child.wait();
    }
    let output = String::from_utf8_lossy(&fs::read(&log).map_err(failed)?).into_owned();
    let _ = fs::remove_file(&log);
    Ok(match code {
        Some(code) => Ended::Exited { code, output },
        None => Ended::TimedOut { output },
    })
}

/// Makes `command` start a session of its own, whose id is its PID.
#[allow(unsafe_code)]
fn new_session(command: &mut Command) {
    // SAFETY: the closure runs in the forked child before exec and calls
    // only setsid, which is async-signal-safe; it fails only for a process
    // group leader, which a freshly forked child is not.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[allow(unsafe_code)]
fn signal(pid: u32, signal: libc::c_int) {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return;
    };
    // SAFETY: kill takes no pointer, and a failure (the process gone) is
    // reported through its return value, which is ignored.
    unsafe {
        libc::kill(pid, signal);
    }
}

/// SIGKILLs every live process in session `session` until none is left or
/// [`KILLED_WITHIN`] passes: a process may fork while it is being killed.
fn kill_session(session: u32) {
    let began = Instant::now();
    loop {
        let left = members(session);
        if left.is_empty() || began.elapsed() >= KILLED_WITHIN {
            return;
        }
        for pid in left {
            signal(pid, libc::SIGKILL);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The PIDs of the live processes in session `session`, from `/proc`. A
/// zombie is left out: in a container whose first process reaps nothing,
/// one is never reaped.
fn members(session: u32) -> BTreeSet<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return BTreeSet::new();
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        // Every PID this returns gets SIGKILL: a wrong filter here kills every
        // process the runner may signal, so run this crate's mutants in a PID
        // namespace (`unshare --pid --fork --mount-proc`).
        .filter(|pid| live_session(Path::new(&format!("/proc/{pid}/stat"))) == Some(session))
        .collect()
}

/// The session a `/proc/<pid>/stat` names, unless the process is a zombie:
/// the first and fourth fields after the command, which is in parentheses
/// and may hold either.
fn live_session(stat: &Path) -> Option<u32> {
    let text = fs::read_to_string(stat).ok()?;
    let (_, after) = text.rsplit_once(')')?;
    let mut fields = after.split_whitespace();
    if fields.next()? == "Z" {
        return None;
    }
    fields.nth(2)?.parse().ok()
}

/// How many tests a `nextest list --message-format json` line in `output`
/// selects: those whose filter matches, as its `test-count` counts every
/// test.
pub fn listed(output: &str) -> Result<usize, String> {
    let list = output
        .lines()
        .filter(|line| line.starts_with('{'))
        .find_map(|line| serde_json::from_str::<List>(line).ok())
        .ok_or_else(|| format!("nextest listed nothing readable: {}", tail(output)))?;
    let count = list
        .suites
        .values()
        .flat_map(|suite| suite.cases.values())
        .filter(|case| case.filter.status == "matches")
        .count();
    Ok(count)
}

#[derive(Deserialize)]
struct List {
    #[serde(rename = "rust-suites")]
    suites: std::collections::BTreeMap<String, Suite>,
}

#[derive(Deserialize)]
struct Suite {
    #[serde(rename = "testcases", default)]
    cases: std::collections::BTreeMap<String, ListedCase>,
}

#[derive(Deserialize)]
struct ListedCase {
    #[serde(rename = "filter-match")]
    filter: FilterMatch,
}

#[derive(Deserialize)]
struct FilterMatch {
    status: String,
}

/// What a JUnit file says of the tests that did not pass, each named
/// `<binary id> <test>`, its test suite and test case.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Junit {
    /// Tests that failed on their own: an assertion, a panic, a signal.
    pub failed: Vec<String>,
    /// Tests nextest stopped at the profile's slow timeout.
    pub stopped: Vec<String>,
    /// Tests aborted by SIGTERM: the runner's, at its limit.
    pub terminated: Vec<String>,
    /// Each failed or stopped test's message, capped.
    pub messages: Messages,
}

/// The tests a JUnit file nextest wrote says did not pass.
pub fn junit(xml: &str) -> Result<Junit, String> {
    let suites: Suites = quick_xml::de::from_str(xml)
        .map_err(|err| format!("the JUnit file does not read: {err}"))?;
    let mut read = Junit::default();
    for suite in suites.suites {
        for case in suite.cases {
            let Some(problem) = case.failure.or(case.error) else {
                continue;
            };
            let name = format!("{} {}", suite.name, case.name);
            if problem.kind == "test abort" && problem.message.contains("SIGTERM") {
                read.terminated.push(name);
                continue;
            }
            let message = [&problem.text, &problem.message, &case.system_err]
                .into_iter()
                .find(|text| !text.trim().is_empty());
            if let Some(message) = message {
                read.messages
                    .insert(name.clone(), capped(&message.lines().collect::<Vec<_>>()));
            }
            if problem.kind == "test timeout" {
                read.stopped.push(name);
            } else {
                read.failed.push(name);
            }
        }
    }
    Ok(read)
}

#[derive(Deserialize)]
struct Suites {
    #[serde(rename = "testsuite", default)]
    suites: Vec<JunitSuite>,
}

#[derive(Deserialize)]
struct JunitSuite {
    #[serde(rename = "@name")]
    name: String,
    #[serde(rename = "testcase", default)]
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    #[serde(rename = "@name")]
    name: String,
    #[serde(default)]
    failure: Option<Problem>,
    #[serde(default)]
    error: Option<Problem>,
    #[serde(rename = "system-err", default)]
    system_err: String,
}

#[derive(Deserialize)]
struct Problem {
    #[serde(rename = "@type", default)]
    kind: String,
    #[serde(rename = "@message", default)]
    message: String,
    #[serde(rename = "$text", default)]
    text: String,
}

/// The tests nextest's human output reported started (START, under
/// `--verbose`) or SLOW and has not reported ended, before it began
/// cancelling the run on a signal: the tests still running.
pub fn unended(output: &str) -> Vec<String> {
    let mut running: Vec<String> = Vec::new();
    for line in output.lines() {
        if line.contains(CANCELLING) {
            break;
        }
        let Some((status, test)) = status_line(line) else {
            continue;
        };
        match status {
            "START" | "SLOW" => {
                if !running.contains(&test) {
                    running.push(test);
                }
            }
            "TERMINATING" | "RETRY" => {}
            _ => running.retain(|slow| *slow != test),
        }
    }
    running
}

/// A status line's status and test, `<STATUS> [<time>] (<counter>) <binary
/// id> <test>`, the counter `(───)` on a SKIP, SLOW or TERMINATING line.
fn status_line(line: &str) -> Option<(&str, String)> {
    let line = line.trim_start();
    let (status, rest) = line.split_once(' ')?;
    if status.is_empty() || !status.chars().all(|c| c.is_ascii_uppercase() || c == '-') {
        return None;
    }
    let (_, rest) = rest.trim_start().strip_prefix('[')?.split_once(']')?;
    let rest = rest.trim_start();
    let rest = match rest.strip_prefix('(') {
        Some(counted) => counted.split_once(')')?.1.trim_start(),
        None => rest,
    };
    (!rest.is_empty()).then(|| (status, rest.trim_end().to_owned()))
}

/// A message's lines, its blank edges trimmed: whole up to
/// [`MESSAGE_LINES`], otherwise a line saying how many were cut and the rest
/// from the end, or from the panic where that would leave it out.
pub fn capped(lines: &[&str]) -> String {
    let start = lines
        .iter()
        .position(|line| !line.trim().is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|line| !line.trim().is_empty())
        .map_or(start, |last| last + 1);
    let lines = &lines[start..end];
    if lines.len() <= MESSAGE_LINES {
        return lines.join("\n");
    }
    let kept = MESSAGE_LINES - 1;
    let tail = lines.len() - kept;
    let from = match lines.iter().rposition(|line| is_panic(line)) {
        Some(panic) if panic < tail => panic,
        _ => tail,
    };
    format!(
        "[{} lines cut]\n{}",
        lines.len() - kept,
        lines[from..from + kept].join("\n")
    )
}

/// A failed build's log from its first error, or its last lines.
fn build_log(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    match lines
        .iter()
        .position(|line| line.starts_with("error[") || line.starts_with("error:"))
    {
        Some(first) => lines[first..lines.len().min(first + KEPT)].join("\n"),
        None => tail(output),
    }
}

/// The last lines of a command's output, for a report.
fn tail(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    lines[lines.len().saturating_sub(KEPT)..].join("\n")
}
