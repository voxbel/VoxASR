//! `voxasr-mutants shard --repo DIR --spec FILE --shard K --shards N --out FILE
//! [--logs DIR] [--timeout-minutes M] [--toolchain T]` runs one shard's
//! entries, writing the output of each run that did not pass to `--logs`;
//! `voxasr-mutants merge --spec FILE --out FILE SHARD...` merges the shards'
//! reports and prints a Markdown summary.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use voxasr_mutants::nextest::Nextest;
use voxasr_mutants::{ShardReport, merge, run_shard, spec, summary};

/// How long one nextest command may run when `--timeout-minutes` is not given.
const LIMIT_MINUTES: u64 = 30;

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("voxasr-mutants: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Each `--name` and the value after it.
type Named = Vec<(String, String)>;

/// The value after each `--name`, and the arguments left over.
fn options(args: Vec<String>) -> Result<(Named, Vec<String>), String> {
    let mut named = Vec::new();
    let mut rest = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if let Some(name) = arg.strip_prefix("--") {
            let value = args.next().ok_or(format!("--{name} needs a value"))?;
            named.push((name.to_owned(), value));
        } else {
            rest.push(arg);
        }
    }
    Ok((named, rest))
}

fn optional<'a>(named: &'a [(String, String)], name: &str) -> Option<&'a str> {
    named
        .iter()
        .find(|(given, _)| given == name)
        .map(|(_, value)| value.as_str())
}

fn option<'a>(named: &'a [(String, String)], name: &str) -> Result<&'a str, String> {
    optional(named, name).ok_or(format!("--{name} is required"))
}

fn number(value: &str, name: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("--{name} is a whole number"))
}

fn read(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|err| format!("{path}: {err}"))
}

fn write(path: &str, json: &impl serde::Serialize) -> Result<(), String> {
    let text = serde_json::to_string_pretty(json).map_err(|err| err.to_string())?;
    fs::write(path, text).map_err(|err| format!("{path}: {err}"))
}

fn run(args: Vec<String>) -> Result<(), String> {
    let (verb, args) = args
        .split_first()
        .map(|(verb, args)| (verb.clone(), args.to_vec()))
        .ok_or("usage: voxasr-mutants shard|merge ...")?;
    let (named, rest) = options(args)?;
    let entries = spec(&read(option(&named, "spec")?)?)?;
    match verb.as_str() {
        "shard" => {
            let repo = PathBuf::from(option(&named, "repo")?);
            let shard = (
                number(option(&named, "shard")?, "shard")?,
                number(option(&named, "shards")?, "shards")?,
            );
            let minutes = optional(&named, "timeout-minutes")
                .map(|minutes| number(minutes, "timeout-minutes"))
                .transpose()?
                .map_or(LIMIT_MINUTES, |minutes| minutes as u64);
            let mut runner = Nextest::new(
                repo.clone(),
                PathBuf::from("cargo"),
                optional(&named, "toolchain").map(str::to_owned),
                Duration::from_secs(minutes * 60),
            );
            let logs = optional(&named, "logs").map(PathBuf::from);
            if let Some(logs) = &logs {
                fs::create_dir_all(logs).map_err(|err| format!("{}: {err}", logs.display()))?;
            }
            let report = run_shard(&repo, &entries, shard, &mut runner, logs.as_deref())?;
            write(option(&named, "out")?, &report)
        }
        "merge" => {
            let shards = rest
                .iter()
                .map(|path| {
                    serde_json::from_str::<ShardReport>(&read(path)?)
                        .map_err(|err| format!("{path}: {err}"))
                })
                .collect::<Result<Vec<_>, String>>()?;
            let merged = merge(&entries, &shards)?;
            write(option(&named, "out")?, &merged)?;
            print!("{}", summary(&merged, &shards));
            Ok(())
        }
        other => Err(format!("{other} is not shard or merge")),
    }
}
