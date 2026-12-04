//! The name: Hugging Face's repo-id grammar (huggingface_hub's
//! `validate_repo_id`) with a revision, else a folder.

use super::*;
use crate::Source;

fn repo(owner: &str, name: &str, revision: Option<&str>) -> Source {
    Source::Release(Repo {
        owner: owner.into(),
        name: name.into(),
        revision: revision.map(str::to_owned),
    })
}

#[test]
fn a_name_in_hugging_faces_grammar_is_a_repository_and_anything_else_a_folder() {
    let sha = "ebe59e5a817142986528bbbee5dba8db7b38ed50";
    let cases = [
        (
            "nvidia/nemotron-speech-streaming-en-0.6b".to_owned(),
            repo("nvidia", "nemotron-speech-streaming-en-0.6b", None),
        ),
        (
            format!("nvidia/nemotron-speech-streaming-en-0.6b@{sha}"),
            repo("nvidia", "nemotron-speech-streaming-en-0.6b", Some(sha)),
        ),
        ("a_b/c.d@v1.0".into(), repo("a_b", "c.d", Some("v1.0"))),
        ("o/n@refs/pr/1".into(), repo("o", "n", Some("refs/pr/1"))),
        ("models/nemotron".into(), repo("models", "nemotron", None)),
        (
            "https://example.com/pkg".into(),
            Source::Url("https://example.com/pkg".into()),
        ),
    ];
    for (s, want) in cases {
        assert_eq!(Source::parse(&s), want, "{s}");
    }
    for folder in [
        "./models/nemotron",
        "../models/nemotron",
        "/srv/models/nemotron",
        "nemotron",
        "a/b/c",
        "-a/b",
        "a/b-",
        "a./b",
        "a--b/c",
        "a/b..c",
        "a/b.git",
        "a/b c",
        "a/b@",
        "a/b@../x",
        "a/b@x//y",
        "a/b@x y",
        "~/models",
        "",
    ] {
        assert_eq!(
            Source::parse(folder),
            Source::Dir(folder.into()),
            "{folder:?}"
        );
    }
    let long = format!("o/{}", "n".repeat(96));
    assert!(matches!(Source::parse(&long), Source::Release(_)));
    let longer = format!("o/{}", "n".repeat(97));
    assert_eq!(Source::parse(&longer), Source::Dir(longer.clone().into()));
}

#[test]
fn a_repository_shows_as_its_name_and_revision_main_by_default() {
    assert_eq!(Repo::parse("o/n").unwrap().to_string(), "o/n@main");
    assert_eq!(Repo::parse("o/n@v2").unwrap().to_string(), "o/n@v2");
}

#[test]
fn only_forty_lowercase_hex_digits_are_a_commit() {
    assert!(is_commit("ebe59e5a817142986528bbbee5dba8db7b38ed50"));
    assert!(!is_commit("EBE59E5A817142986528BBBEE5DBA8DB7B38ED50"));
    assert!(!is_commit("ebe59e5"));
    assert!(!is_commit("main"));
}

/// git's own: the empty blob, and `hello\n`.
#[test]
fn the_git_blob_hash_is_gits() {
    for (bytes, want) in [
        (&b""[..], "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
        (b"hello\n", "ce013625030ba8dba906f756967f9e9ca394464a"),
    ] {
        let mut h = Hashes::new(bytes.len() as u64);
        h.update(bytes);
        let listed = Listed {
            bytes: bytes.len() as u64,
            blob: want.into(),
            lfs: None,
        };
        assert_eq!(h.check(&listed), Ok(()));
    }
}
