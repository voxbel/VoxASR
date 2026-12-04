//! Each `voxasr` command written in a Markdown file that ships names a subcommand and `--flag`s the binary
//! has (crates/loadgen holds its own binaries the same way).

use std::path::Path;

#[path = "common/doc_commands.rs"]
mod doc_commands;

#[test]
fn guard_doc_commands_name_what_the_binary_takes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let exe = Path::new(env!("CARGO_BIN_EXE_voxasr"));
    let (seen, wrong) = doc_commands::guard(&root, &[("voxasr", exe)]);
    assert!(
        seen > 10,
        "only {seen} voxasr commands found in the docs: the reader has lost them"
    );
    assert!(
        wrong.is_empty(),
        "commands the binary does not take:\n{}",
        wrong.join("\n")
    );
}

fn written(image: bool, args: &[&str]) -> doc_commands::Written {
    doc_commands::Written {
        file: "x.md".into(),
        line: 1,
        binary: "voxasr".into(),
        image,
        args: args.iter().map(|a| a.to_string()).collect(),
    }
}

/// The guard's own question, asked of the binary: a made-up flag and a made-up subcommand are each reported,
/// and a command the binary takes is not. If clap's wording moves, this fails before the guard goes blind.
#[test]
fn guard_doc_commands_reports_a_flag_and_a_subcommand_the_binary_lacks() {
    let exe = Path::new(env!("CARGO_BIN_EXE_voxasr"));
    let taken = doc_commands::wrong(
        &written(false, &["serve", "--model", "m", "--port", "1"]),
        exe,
    );
    assert_eq!(taken, Vec::<String>::new());
    let flag = doc_commands::wrong(
        &written(false, &["serve", "--model", "m", "--nope", "1"]),
        exe,
    );
    assert_eq!(flag.len(), 1, "{flag:?}");
    assert!(
        flag[0].ends_with("voxasr serve takes no --nope"),
        "{flag:?}"
    );
    let sub = doc_commands::wrong(&written(false, &["nope", "--model", "m"]), exe);
    assert_eq!(sub.len(), 1, "{sub:?}");
    assert!(sub[0].ends_with("voxasr has no subcommand nope"), "{sub:?}");
}

/// The image's entrypoint is already `voxasr serve`, so a subcommand after the image is one too many.
#[test]
fn guard_doc_commands_reports_a_subcommand_after_the_image() {
    let exe = Path::new(env!("CARGO_BIN_EXE_voxasr"));
    let twice = doc_commands::wrong(&written(true, &["serve", "serve", "--model", "m"]), exe);
    assert_eq!(twice.len(), 1, "{twice:?}");
    assert!(
        twice[0].contains("the image runs `voxasr serve`"),
        "{twice:?}"
    );
    let once = doc_commands::wrong(&written(true, &["serve", "--model", "m"]), exe);
    assert_eq!(once, Vec::<String>::new());
}
/// What the guard reports over a tree whose only shipped doc is `docs/x.md`, holding `text`.
fn guarded(text: &str) -> Vec<String> {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("docs")).unwrap();
    std::fs::write(root.path().join("docs/x.md"), text).unwrap();
    std::fs::write(root.path().join("README.md"), "").unwrap();
    std::fs::write(root.path().join("CONTRIBUTING.md"), "").unwrap();
    let exe = Path::new(env!("CARGO_BIN_EXE_voxasr"));
    doc_commands::guard(root.path(), &[("voxasr", exe)]).1
}

/// A placeholder with a space in it is one token, as an option's value and as the image, so the flags after it
/// are read.
#[test]
fn guard_doc_commands_reads_a_spaced_placeholder_whole() {
    let wrong = guarded(
        "```sh\ndocker run -v <empty cache>:/cache voxasr --model m --nope 1\n\
         docker run --gpus all <your registry>/voxasr:t --model m --nopex 1\n```\n",
    );
    assert_eq!(wrong.len(), 2, "{wrong:#?}");
    assert!(
        wrong[0].starts_with("docs/x.md:2:") && wrong[0].ends_with("voxasr serve takes no --nope"),
        "{wrong:#?}"
    );
    assert!(
        wrong[1].starts_with("docs/x.md:3:") && wrong[1].ends_with("voxasr serve takes no --nopex"),
        "{wrong:#?}"
    );
}

/// A `docker run` that does not read as a run of the voxasr image is reported, not skipped: an unknown switch
/// that takes the image as its value, and another image.
#[test]
fn guard_doc_commands_reports_a_docker_run_not_of_the_image() {
    let wrong = guarded(
        "```sh\ndocker run --read-only voxasr --model m\n\
         docker run --rm rust:1.91-trixie cargo build\n```\n",
    );
    assert_eq!(wrong.len(), 2, "{wrong:#?}");
    assert!(
        wrong[0].starts_with("docs/x.md:2:") && wrong[0].contains("not a run of the voxasr image"),
        "{wrong:#?}"
    );
    assert!(
        wrong[1].starts_with("docs/x.md:3:") && wrong[1].contains("not a run of the voxasr image"),
        "{wrong:#?}"
    );
}

/// A `<` that does not close on its line is a typo or a redirection, not a placeholder: the flags after it are
/// still read.
#[test]
fn guard_doc_commands_reads_on_past_an_unclosed_placeholder() {
    let wrong = guarded("```sh\ndocker run voxasr --model <m --nope 1\n```\n");
    assert_eq!(wrong.len(), 1, "{wrong:#?}");
    assert!(
        wrong[0].starts_with("docs/x.md:2:") && wrong[0].ends_with("voxasr serve takes no --nope"),
        "{wrong:#?}"
    );
}
