//! The commands written in the Markdown files that ship, for the guards that hold each to its binary's own
//! definition: its subcommand and each `--flag` name. Values are not read, so placeholders and a synopsis pass.
//!
//! A command is written in inline code or a code block: a binary named bare or by a path
//! (`target/release/voxasr-wer`), or the image run by `docker run`, whose arguments go to `voxasr serve` by its
//! entrypoint. A line ending in `\` goes on to the next.

use std::path::{Path, PathBuf};
use std::process::Command as Process;

/// One command as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    pub file: String,
    pub line: usize,
    pub binary: String,
    /// Run as the image, through its entrypoint `voxasr serve`.
    pub image: bool,
    pub args: Vec<String>,
}

/// The Markdown files that ship: `docs/`, `README.md` and `CONTRIBUTING.md`, as paths from `root`.
pub fn shipped(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![root.join("README.md"), root.join("CONTRIBUTING.md")];
    let mut dirs = vec![root.join("docs")];
    while let Some(dir) = dirs.pop() {
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "md") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// The code in `text` as (line, text) pieces: each inline code span, and each logical line of a code block.
fn code(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut fenced = false;
    let mut joined: Option<(usize, String)> = None;
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fenced = !fenced;
            if let Some(j) = joined.take() {
                out.push(j);
            }
            continue;
        }
        if fenced {
            let (start, mut text) = joined.take().unwrap_or((n, String::new()));
            match line.trim_end().strip_suffix('\\') {
                Some(head) => {
                    text.push_str(head);
                    text.push(' ');
                    joined = Some((start, text));
                }
                None => {
                    text.push_str(line);
                    out.push((start, text));
                }
            }
            continue;
        }
        let mut rest = line;
        while let Some(open) = rest.find('`') {
            let ticks = rest[open..].chars().take_while(|&c| c == '`').count();
            let after = &rest[open + ticks..];
            let fence = "`".repeat(ticks);
            let Some(close) = after.find(&fence) else {
                break;
            };
            out.push((n, after[..close].to_string()));
            rest = &after[close + ticks..];
        }
    }
    out.extend(joined);
    out
}

/// `piece`'s words, a placeholder with spaces in it (`<empty cache>`) as one.
fn words(piece: &str) -> Vec<String> {
    // A `<` opens a placeholder only before a letter and not after another `<`: `<`, `<<` and `<<EOF` redirect.
    let balance = |w: &str| {
        let b = w.as_bytes();
        let opens = (0..b.len().saturating_sub(1))
            .filter(|&i| {
                b[i] == b'<' && b[i + 1].is_ascii_alphabetic() && (i == 0 || b[i - 1] != b'<')
            })
            .count();
        opens as isize - w.matches('>').count() as isize
    };
    let split: Vec<&str> = piece.split_whitespace().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < split.len() {
        let mut open = balance(split[i]);
        let mut j = i;
        while open > 0 && j + 1 < split.len() {
            j += 1;
            open += balance(split[j]);
        }
        // A placeholder that does not close on its piece is not one: its words stay apart.
        if open > 0 || j == i {
            out.push(split[i].to_string());
            i += 1;
        } else {
            out.push(split[i..=j].join(" "));
            i = j + 1;
        }
    }
    out
}

/// A token that ends a command: a shell operator or a redirection. A placeholder (`<file>`, `<sets>/m.jsonl`,
/// `<release or package>`) is not one: input is redirected only by a `<` of its own or a heredoc's `<<`.
fn ends(token: &str) -> bool {
    matches!(token, "|" | "||" | "&&" | ";" | "&" | "\\" | "<")
        || ["#", "$(", ">", "1>", "2>", "&>", "<<"]
            .iter()
            .any(|p| token.starts_with(p))
}

/// A token after which the next starts a command.
fn starts(token: &str) -> bool {
    matches!(
        token,
        "|" | "||" | "&&" | ";" | "&" | "sudo" | "exec" | "time" | "env" | "then" | "do"
    ) || token.ends_with("$(")
        || token.ends_with('(')
}

/// A token with its quotes and synopsis brackets taken off.
fn clean(token: &str) -> &str {
    token.trim_matches(|c: char| matches!(c, '"' | '\'' | '[' | ']' | '(' | ')' | ',' | ';'))
}

/// The binary a `docker run` not of the voxasr image is recorded under.
pub const DOCKER_RUN: &str = "docker run";

/// `docker run`'s options that take no value.
const DOCKER_SWITCHES: [&str; 8] = [
    "-d",
    "--detach",
    "--rm",
    "-i",
    "-t",
    "-it",
    "--init",
    "--privileged",
];

/// The arguments from `tokens`, up to the first token that ends the command.
fn arguments(tokens: &[&str]) -> Vec<String> {
    tokens
        .iter()
        .take_while(|t| !ends(t))
        .map(|t| clean(t).to_string())
        .filter(|t| !t.is_empty())
        .collect()
}

/// The commands of `binaries` and of the image in `text`, the Markdown file at `file`.
pub fn commands(file: &str, text: &str, binaries: &[&str]) -> Vec<Written> {
    let mut out = Vec::new();
    for (line, piece) in code(text) {
        let words = words(&piece);
        let tokens: Vec<&str> = words.iter().map(String::as_str).collect();
        let (mut i, mut at_start) = (0, true);
        while i < tokens.len() {
            let raw = tokens[i];
            let t = clean(raw);
            let name = t.rsplit('/').next().unwrap_or(t);
            if raw.starts_with('#') {
                break;
            }
            if !at_start || t.contains('=') {
                at_start = starts(raw) || (at_start && t.contains('='));
                i += 1;
                continue;
            }
            at_start = false;
            if t == "docker" && tokens.get(i + 1).is_some_and(|n| clean(n) == "run") {
                let mut j = i + 2;
                let mut entry = None;
                while let Some(&o) = tokens.get(j) {
                    let o = clean(o);
                    if let Some(e) = o.strip_prefix("--entrypoint=") {
                        entry = Some(e.to_string());
                        j += 1;
                    } else if o == "--entrypoint" {
                        entry = tokens.get(j + 1).map(|e| clean(e).to_string());
                        j += 2;
                    } else if !o.starts_with('-') {
                        break;
                    } else if o.contains('=') || DOCKER_SWITCHES.contains(&o) {
                        j += 1;
                    } else {
                        j += 2;
                    }
                }
                let image = tokens.get(j).map(|t| clean(t)).unwrap_or("");
                let repo = image.split(':').next().unwrap_or(image);
                let after = (j + 1).min(tokens.len());
                let args = arguments(&tokens[after..]);
                let end = after + args.len();
                if repo.rsplit('/').next() != Some("voxasr") {
                    out.push(Written {
                        file: file.to_string(),
                        line,
                        binary: DOCKER_RUN.to_string(),
                        image: false,
                        args: arguments(&tokens[i + 2..]),
                    });
                } else {
                    let image = entry.is_none();
                    let (binary, args) = match entry {
                        Some(e) => (e.rsplit('/').next().unwrap_or(&e).to_string(), args),
                        None => (
                            "voxasr".to_string(),
                            std::iter::once("serve".to_string()).chain(args).collect(),
                        ),
                    };
                    out.push(Written {
                        file: file.to_string(),
                        line,
                        binary,
                        image,
                        args,
                    });
                }
                i = end.max(i + 1);
            } else if binaries.contains(&name) {
                let args = arguments(&tokens[i + 1..]);
                i += 1 + args.len();
                out.push(Written {
                    file: file.to_string(),
                    line,
                    binary: name.to_string(),
                    image: false,
                    args,
                });
            } else {
                i += 1;
            }
        }
    }
    out
}

/// What is wrong with `written`, by asking `exe`, the binary it names: its subcommand, when the binary has
/// subcommands, answers `--help`, no subcommand follows the image, and no `--flag` of it is one clap calls an
/// unexpected argument.
pub fn wrong(written: &Written, exe: &Path) -> Vec<String> {
    let at = format!(
        "{}:{}: `{} {}`",
        written.file,
        written.line,
        written.binary,
        written.args.join(" ")
    );
    let run = |args: &[&str]| Process::new(exe).args(args).output().unwrap();
    let help = String::from_utf8_lossy(&run(&["--help"]).stdout).into_owned();
    let subcommands: Vec<&str> = help
        .lines()
        .skip_while(|l| !l.starts_with("Commands:"))
        .skip(1)
        .take_while(|l| !l.trim().is_empty())
        .filter_map(|l| l.split_whitespace().next())
        .filter(|&c| c != "help")
        .collect();
    let has_subcommands = !subcommands.is_empty();
    let mut out = Vec::new();
    if written.image
        && let Some(sub) = written
            .args
            .get(1)
            .filter(|a| subcommands.contains(&a.as_str()))
    {
        out.push(format!(
            "{at}: the image runs `voxasr serve`, so {sub} after it is an argument; give --entrypoint voxasr"
        ));
        return out;
    }
    let mut path: Vec<&str> = Vec::new();
    if has_subcommands && let Some(sub) = written.args.first().filter(|a| !a.starts_with('-')) {
        let help = run(&[sub, "--help"]);
        if !help.status.success() {
            out.push(format!("{at}: {} has no subcommand {sub}", written.binary));
            return out;
        }
        path.push(sub);
    }
    for arg in &written.args {
        let Some(flag) = arg.strip_prefix("--") else {
            continue;
        };
        let name = flag.split('=').next().unwrap_or(flag);
        if name.is_empty() || name == "help" || name == "version" {
            continue;
        }
        let flag = format!("--{name}");
        let mut args = path.clone();
        args.extend([flag.as_str(), "--help"]);
        let probe = run(&args);
        if String::from_utf8_lossy(&probe.stderr).contains(&format!("unexpected argument '{flag}'"))
        {
            let of = match path.first() {
                Some(sub) => format!("{} {sub}", written.binary),
                None => written.binary.clone(),
            };
            out.push(format!("{at}: {of} takes no {flag}"));
        }
    }
    out
}

/// What is wrong with the commands of `binaries` in the Markdown files that ship under `root`, each binary
/// asked by its executable in `exes`. With `voxasr` among them, a `docker run` not of its image is wrong too.
pub fn guard(root: &Path, exes: &[(&str, &Path)]) -> (usize, Vec<String>) {
    let binaries: Vec<&str> = exes.iter().map(|(b, _)| *b).collect();
    let (mut seen, mut out) = (0, Vec::new());
    for path in shipped(root) {
        let text = std::fs::read_to_string(&path).unwrap();
        let file = path.strip_prefix(root).unwrap().display().to_string();
        for w in commands(&file, &text, &binaries) {
            if w.binary == DOCKER_RUN {
                if binaries.contains(&"voxasr") {
                    seen += 1;
                    out.push(format!(
                        "{file}:{}: `docker run {}`: not a run of the voxasr image: another image, or a switch \
                         the guard does not know took the image as its value",
                        w.line,
                        w.args.join(" ")
                    ));
                }
                continue;
            }
            let Some((_, exe)) = exes.iter().find(|(b, _)| *b == w.binary) else {
                continue;
            };
            seen += 1;
            out.extend(wrong(&w, exe));
        }
    }
    (seen, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(text: &str) -> Vec<(String, Vec<String>)> {
        commands("x.md", text, &["voxasr", "voxasr-wer"])
            .into_iter()
            .map(|w| (w.binary, w.args))
            .collect()
    }

    fn owned(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_command_is_found_inline_and_in_a_block_by_its_name_or_path() {
        let text = "Run `voxasr calibrate --model <r>` first.\n\n```sh\ntarget/release/voxasr-wer score \\\n  --manifest m.jsonl > out\n```\n";
        assert_eq!(
            of(text),
            [
                ("voxasr".into(), owned(&["calibrate", "--model", "<r>"])),
                (
                    "voxasr-wer".into(),
                    owned(&["score", "--manifest", "m.jsonl"])
                ),
            ]
        );
    }

    #[test]
    fn the_image_runs_voxasr_serve_with_its_arguments() {
        let text = "```\ndocker run -d --gpus all -v a:/cache --network host voxasr:abc --model /m --port 8000\n```\n";
        assert_eq!(
            of(text),
            [(
                "voxasr".into(),
                owned(&["serve", "--model", "/m", "--port", "8000"])
            )]
        );
        let other = "```\ndocker run --rm --entrypoint voxasr voxasr calibrate --model x\n```\n";
        assert_eq!(
            of(other),
            [("voxasr".into(), owned(&["calibrate", "--model", "x"]))]
        );
    }

    #[test]
    fn a_synopsis_and_other_names_pass_through() {
        let text = "`voxasr serve --model <m> [--lookahead 160] [--precision auto|fp8|fp16]` and `voxasr-server` and `voxasr:tag`";
        assert_eq!(
            of(text),
            [(
                "voxasr".into(),
                owned(&[
                    "serve",
                    "--model",
                    "<m>",
                    "--lookahead",
                    "160",
                    "--precision",
                    "auto|fp8|fp16"
                ])
            )]
        );
    }

    #[test]
    fn a_name_counts_only_where_a_command_starts() {
        let text = "```sh\ndocker build -t voxasr .\nVOXASR_BIN=target/debug/voxasr .venv/bin/python -m pytest\ncd x && RUST_LOG=info voxasr calibrate --model m # voxasr serve --nope\n```\n";
        assert_eq!(
            of(text),
            [("voxasr".into(), owned(&["calibrate", "--model", "m"]))]
        );
    }

    #[test]
    fn a_placeholder_inside_a_token_or_over_several_does_not_end_the_command() {
        let text = "```\nvoxasr-wer stream --manifest <sets>/manifest.jsonl --lookahead-ms 160\n```\n`voxasr serve --model <release or package> [--cuda-device 0]`";
        assert_eq!(
            of(text),
            [
                (
                    "voxasr-wer".into(),
                    owned(&[
                        "stream",
                        "--manifest",
                        "<sets>/manifest.jsonl",
                        "--lookahead-ms",
                        "160"
                    ])
                ),
                (
                    "voxasr".into(),
                    owned(&[
                        "serve",
                        "--model",
                        "<release or package>",
                        "--cuda-device",
                        "0"
                    ])
                ),
            ]
        );
    }

    #[test]
    fn a_redirection_ends_the_command() {
        let text = "```\nvoxasr serve --model m > out --port 1\nvoxasr serve --model m 2>&1 --port 1\nvoxasr serve --model m < in --port 1\nvoxasr serve --model m << EOF --port 1\nvoxasr serve --model m <<EOF --port 1\n```\n";
        let serve = ("voxasr".to_string(), owned(&["serve", "--model", "m"]));
        assert_eq!(of(text), vec![serve; 5]);
    }

    #[test]
    fn a_placeholder_that_does_not_close_on_its_line_stays_words() {
        let text =
            "```\nvoxasr serve --model <m --nope 1\nvoxasr-wer score <in.txt --nope 1\n```\n";
        assert_eq!(
            of(text),
            [
                (
                    "voxasr".into(),
                    owned(&["serve", "--model", "<m", "--nope", "1"])
                ),
                (
                    "voxasr-wer".into(),
                    owned(&["score", "<in.txt", "--nope", "1"])
                ),
            ]
        );
    }

    #[test]
    fn only_the_image_run_without_an_entrypoint_is_marked_as_the_image() {
        let text = "```\ndocker run voxasr --model m\ndocker run --entrypoint voxasr voxasr calibrate --model m\nvoxasr serve --model m\n```\n";
        let images: Vec<bool> = commands("x.md", text, &["voxasr"])
            .iter()
            .map(|w| w.image)
            .collect();
        assert_eq!(images, [true, false, false]);
    }
}
