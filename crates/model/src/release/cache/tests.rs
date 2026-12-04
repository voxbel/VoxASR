//! The runtime cache on the synthetic release.

use std::sync::{Arc, Barrier};

use sha2::{Digest, Sha256};

use super::*;
use crate::release::tests::BUILT;
use crate::release::weights::tests::full_release;

fn scales() -> ActivationScales {
    ActivationScales(BTreeMap::from([("r1.layers.0.ff1_in".into(), 0x2c00)]))
}

fn opened(dir: &Path) -> (Release, Hashes) {
    (
        Release::open(dir, &BUILT).unwrap(),
        hash_folder(dir).unwrap(),
    )
}

#[test]
fn a_folder_is_hashed_in_place_file_by_file() {
    let dir = full_release(|_| {}, |_| {});
    let got = hash_folder(dir.path()).unwrap();
    assert_eq!(got.0.len(), FILES.len());
    for file in FILES {
        let want: String = Sha256::digest(std::fs::read(dir.path().join(file)).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(got.0[file], want, "{file}");
    }
}

/// The first start converts and writes; the file opens with the reader and
/// holds every array the converter builds, bit for bit; the next start
/// finds it and converts nothing.
#[test]
fn the_runtime_file_is_written_once_and_found_after() {
    let dir = full_release(|_| {}, |_| {});
    let cache = tempfile::tempdir().unwrap();
    let (release, hashes) = opened(dir.path());
    for (p, s) in [(Precision::Fp16, None), (Precision::Fp8, Some(scales()))] {
        let (path, made) =
            runtime_file(cache.path(), dir.path(), &release, &hashes, p, s.as_ref()).unwrap();
        assert_eq!(made, Made::Converted);
        assert_eq!(
            path,
            cache.path().join("runtime").join(format!(
                "{}.{}.safetensors",
                key(&hashes, s.as_ref(), CONVERTER),
                p.name()
            ))
        );
        let want = weights::arrays(dir.path(), &release, p, s.as_ref()).unwrap();
        let rt = Runtime::open(&path).unwrap();
        assert_eq!(rt.names().count(), want.len());
        for (name, a) in &want {
            let (dtype, shape, bytes) = rt.array(name).unwrap();
            assert_eq!(
                (dtype, shape, bytes),
                (a.dtype, a.shape.as_slice(), a.bytes.as_slice()),
                "{name}"
            );
        }
        assert_eq!(rt.metadata()["precision"], p.name());
        let written = std::fs::metadata(&path).unwrap().modified().unwrap();
        let (again, made) =
            runtime_file(cache.path(), dir.path(), &release, &hashes, p, s.as_ref()).unwrap();
        assert_eq!((again, made), (path.clone(), Made::Found));
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            written
        );
    }
    let left: Vec<_> = std::fs::read_dir(cache.path().join("runtime"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".part"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

/// Each input moves the key: every file's hash, every scale, a scale
/// added, scales or none, and the converter's source.
#[test]
fn the_key_moves_with_each_of_its_inputs() {
    let dir = full_release(|_| {}, |_| {});
    let hashes = hash_folder(dir.path()).unwrap();
    let s = scales();
    let base = key(&hashes, Some(&s), CONVERTER);
    let mut keys = vec![base.clone(), key(&hashes, None, CONVERTER)];
    for file in FILES {
        let mut h = hashes.clone();
        h.0.insert(file.into(), "0".repeat(64));
        keys.push(key(&h, Some(&s), CONVERTER));
    }
    let mut other = s.clone();
    other.0.insert("r1.layers.0.ff1_in".into(), 0x2c01);
    keys.push(key(&hashes, Some(&other), CONVERTER));
    let mut more = s.clone();
    more.0.insert("r1.layers.0.ff2_in".into(), 0x2c00);
    keys.push(key(&hashes, Some(&more), CONVERTER));
    keys.push(key(
        &hashes,
        Some(&ActivationScales(BTreeMap::new())),
        CONVERTER,
    ));
    for (i, (path, _)) in CONVERTER.iter().enumerate() {
        let mut code: Vec<(&str, Vec<u8>)> =
            CONVERTER.iter().map(|&(p, b)| (p, b.to_vec())).collect();
        code[i].1.push(b'\n');
        let code: Vec<(&str, &[u8])> = code.iter().map(|(p, b)| (*p, b.as_slice())).collect();
        keys.push(key(&hashes, Some(&s), &code));
        assert_ne!(keys.last().unwrap(), &base, "{path}");
    }
    let n = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), n, "every input gives a key of its own");
    assert_eq!(
        key(&hashes, Some(&s), CONVERTER),
        base,
        "and the same inputs the same key"
    );
}

/// Two starts at once on one cache both get a whole file.
#[test]
fn two_starts_at_once_both_map_a_whole_file() {
    let dir = full_release(|_| {}, |_| {});
    let cache = tempfile::tempdir().unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let starts: Vec<_> = (0..2)
        .map(|_| {
            let (dir, cache, barrier) = (
                dir.path().to_owned(),
                cache.path().to_owned(),
                barrier.clone(),
            );
            std::thread::spawn(move || {
                let (release, hashes) = opened(&dir);
                barrier.wait();
                let (path, _) =
                    runtime_file(&cache, &dir, &release, &hashes, Precision::Fp16, None).unwrap();
                Runtime::open(&path).unwrap().names().count()
            })
        })
        .collect();
    let counts: Vec<_> = starts.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(counts[0], counts[1]);
    let names: Vec<_> = std::fs::read_dir(cache.path().join("runtime"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(names.len(), 1, "{names:?}");
}

/// A write that fails midway leaves no file under the name and no part;
/// while it writes, the name holds no file.
#[test]
fn a_file_is_published_whole_or_not_at_all() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.safetensors");
    let e = publish(&path, |f| {
        f.write_all(b"half")?;
        assert!(!path.exists(), "nothing under the name while it writes");
        Err(std::io::Error::other("disk full"))
    })
    .unwrap_err();
    assert_eq!(e.to_string(), "disk full");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    publish(&path, |f| f.write_all(b"whole")).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"whole");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn a_damaged_file_under_the_name_is_built_again() {
    let dir = full_release(|_| {}, |_| {});
    let cache = tempfile::tempdir().unwrap();
    let (release, hashes) = opened(dir.path());
    let (path, _) = runtime_file(
        cache.path(),
        dir.path(),
        &release,
        &hashes,
        Precision::Fp16,
        None,
    )
    .unwrap();
    let whole = std::fs::read(&path).unwrap();
    std::fs::write(&path, &whole[..whole.len() / 2]).unwrap();
    let (again, made) = runtime_file(
        cache.path(),
        dir.path(),
        &release,
        &hashes,
        Precision::Fp16,
        None,
    )
    .unwrap();
    assert_eq!((again.clone(), made), (path, Made::Converted));
    assert_eq!(std::fs::read(&again).unwrap(), whole);
}

/// Every file the runtime file is made by is in `CONVERTER`, as it is on
/// disk: each non-test file under src/release/, release.rs and runtime.rs.
#[test]
fn guard_the_runtime_key_takes_every_file_of_the_converters_source() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut want = vec!["release.rs".to_owned(), "runtime.rs".to_owned()];
    let mut stack = vec![src.join("release")];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_str().unwrap().to_owned();
            if p.is_dir() {
                if name != "tests" {
                    stack.push(p);
                }
            } else if name.ends_with(".rs") && name != "tests.rs" {
                want.push(p.strip_prefix(&src).unwrap().display().to_string());
            }
        }
    }
    want.sort();
    let got: Vec<_> = CONVERTER.iter().map(|(p, _)| p.to_string()).collect();
    assert_eq!(got, want);
    for (p, bytes) in CONVERTER {
        assert_eq!(
            *bytes,
            std::fs::read(src.join(p)).unwrap().as_slice(),
            "{p}"
        );
    }
}
