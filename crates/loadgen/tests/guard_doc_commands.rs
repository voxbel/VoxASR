//! Each `voxasr-load` and `voxasr-wer` command written in a Markdown file that ships names a subcommand and
//! `--flag`s the binary has.

use std::path::Path;

#[path = "../../server/tests/common/doc_commands.rs"]
mod doc_commands;

#[test]
fn guard_doc_commands_name_what_the_binaries_take() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let load = Path::new(env!("CARGO_BIN_EXE_voxasr-load"));
    let wer = Path::new(env!("CARGO_BIN_EXE_voxasr-wer"));
    let (seen, wrong) = doc_commands::guard(&root, &[("voxasr-load", load), ("voxasr-wer", wer)]);
    assert!(
        seen > 5,
        "only {seen} commands found in the docs: the reader has lost them"
    );
    assert!(
        wrong.is_empty(),
        "commands the binaries do not take:\n{}",
        wrong.join("\n")
    );
}
