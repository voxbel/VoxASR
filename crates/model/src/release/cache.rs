//! The runtime file built from a release, written once to
//! `<cache>/runtime/<key>.<precision>.safetensors` and mapped by later starts. The key hashes the
//! release's files, the
//! activation scales and the converter's source, so a change to any of
//! them builds a new file.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::weights::{self, ActivationScales};
use super::{FILES, Release, ReleaseError};
use crate::Precision;
use crate::runtime::{self, Runtime};

/// The source the runtime file is made by, by its path under `src/`: a
/// change to any of it gives a new key.
pub const CONVERTER: &[(&str, &[u8])] = &[
    ("release.rs", include_bytes!("../release.rs")),
    ("release/cache.rs", include_bytes!("cache.rs")),
    ("release/weights.rs", include_bytes!("weights.rs")),
    ("runtime.rs", include_bytes!("../runtime.rs")),
];

/// Each of a release's files' SHA-256, by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hashes(pub BTreeMap<String, String>);

/// The release in `dir`, read in place: each file's SHA-256.
pub fn hash_folder(dir: &Path) -> Result<Hashes, ReleaseError> {
    let mut out = BTreeMap::new();
    for file in FILES {
        let path = dir.join(file);
        let io = |source| ReleaseError::Io {
            path: path.clone(),
            source,
        };
        let mut f = std::fs::File::open(&path).map_err(io)?;
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
        let mut buf = vec![0u8; 8 << 20];
        loop {
            let n = f.read(&mut buf).map_err(io)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        out.insert(file.to_owned(), hex(hash.finish().as_ref()));
    }
    Ok(Hashes(out))
}

/// The runtime file's key: SHA-256 of the release's file hashes, the
/// activation scales and `converter`'s bytes, in one text.
pub fn key(
    hashes: &Hashes,
    scales: Option<&ActivationScales>,
    converter: &[(&str, &[u8])],
) -> String {
    let mut code = ring::digest::Context::new(&ring::digest::SHA256);
    for (path, bytes) in converter {
        code.update(format!("{path} {}\n", bytes.len()).as_bytes());
        code.update(bytes);
    }
    let mut text = format!(
        "voxasr-runtime-key/1\nconverter {}\n",
        hex(code.finish().as_ref())
    );
    for (file, sha) in &hashes.0 {
        text.push_str(&format!("file {file} {sha}\n"));
    }
    match scales {
        None => text.push_str("scales none\n"),
        Some(s) => {
            text.push_str("scales\n");
            for (name, bits) in &s.0 {
                text.push_str(&format!("scale {name} {bits:04x}\n"));
            }
        }
    }
    hex(ring::digest::digest(&ring::digest::SHA256, text.as_bytes()).as_ref())
}

/// Whether the runtime file was built by this call or found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Made {
    Converted,
    Found,
}

/// `<cache>/runtime/<key>.<precision>.safetensors` for the release in
/// `dir`, which `release` read and `hashes` keys: converted and written
/// unless a file that opens is there already.
pub fn runtime_file(
    cache: &Path,
    dir: &Path,
    release: &Release,
    hashes: &Hashes,
    precision: Precision,
    scales: Option<&ActivationScales>,
) -> Result<(PathBuf, Made), ReleaseError> {
    let key = key(hashes, scales, CONVERTER);
    let folder = cache.join("runtime");
    let path = folder.join(format!("{key}.{}.safetensors", precision.name()));
    // A file under the name arrived whole by rename; one that does not open
    // was damaged since, and is built again.
    if path.is_file() && Runtime::open(&path).is_ok() {
        return Ok((path, Made::Found));
    }
    let arrays = weights::arrays(dir, release, precision, scales)?;
    let io = |source| ReleaseError::Io {
        path: path.clone(),
        source,
    };
    std::fs::create_dir_all(&folder).map_err(io)?;
    let metadata = BTreeMap::from([
        ("precision".to_owned(), precision.name().to_owned()),
        ("key".to_owned(), key),
        (
            "release".to_owned(),
            serde_json::to_string(&hashes.0).expect("a map of strings serialises"),
        ),
    ]);
    publish(&path, |f| {
        let mut out = std::io::BufWriter::with_capacity(8 << 20, f);
        runtime::write(
            &mut out,
            arrays
                .iter()
                .map(|(n, a)| (n.as_str(), a.dtype, a.shape.as_slice(), a.bytes.as_slice())),
            &metadata,
        )?;
        out.flush()
    })
    .map_err(io)?;
    Ok((path, Made::Converted))
}

/// `write` into a part of this call's own beside `path`, synced, then
/// renamed to `path`: a reader of `path` sees no file or a whole one.
pub(crate) fn publish(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let part = path.with_file_name(format!(
        ".{name}.{}.{}.part",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut f = std::fs::File::create(&part)?;
        write(&mut f)?;
        f.sync_all()?;
        std::fs::rename(&part, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    written
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests;
