//! The calibration windows' recordings:
//! LibriSpeech's dev sets from OpenSLR (CC BY 4.0) for the English release,
//! FLEURS's dev sets from Hugging Face (CC BY 4.0) for a release with the
//! language prompt. Each archive is checked against its SHA-256, and of it
//! only the recordings the windows name, each checked against its own, are
//! kept as `<dir>/<set>/<file>`. An archive streams through its hash
//! and its gzip and tar as it arrives, nothing of it stored; the files it
//! holds go under their names only once the whole archive's hash checks.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

use voxasr_model::calibration::Kind;

use crate::Error;
use crate::fetch::{Fetcher, Timeouts, hex};

/// A gzipped tar of recordings: one of LibriSpeech's dev sets or a FLEURS
/// configuration's dev set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Archive {
    pub set: &'static str,
    /// Tried in turn until one gives the archive the code gives.
    pub urls: &'static [&'static str],
    pub bytes: u64,
    pub sha256: &'static str,
}

/// The archives calibration's audio comes from.
/// A source that does not answer costs seconds: OpenSLR's EU mirror does not
/// from some networks.
pub const TIMEOUTS: Timeouts = Timeouts {
    connect: std::time::Duration::from_secs(5),
    read: std::time::Duration::from_secs(60),
};

/// OpenSLR's EU mirror first: from here it served the archives at about 6 MB/s,
/// and openslr.org itself at about 0.2 MB/s.
/// LibriSpeech's dev archives, which the English release's windows name.
pub const ARCHIVES: [Archive; 2] = [
    Archive {
        set: "dev-clean",
        urls: &[
            "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
            "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        ],
        bytes: 337_926_286,
        sha256: "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    },
    Archive {
        set: "dev-other",
        urls: &[
            "https://openslr.elda.org/resources/12/dev-other.tar.gz",
            "https://www.openslr.org/resources/12/dev-other.tar.gz",
        ],
        bytes: 314_305_928,
        sha256: "12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365",
    },
];

/// One FLEURS configuration's dev archive at google/fleurs
/// 70bb2e84b976b7e960aa89f1c648e09c59f894dd.
macro_rules! fleurs {
    ($set:literal, $bytes:literal, $sha256:literal) => {
        Archive {
            set: $set,
            urls: &[concat!(
                "https://huggingface.co/datasets/google/fleurs/resolve/",
                "70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/",
                $set,
                "/audio/dev.tar.gz"
            )],
            bytes: $bytes,
            sha256: $sha256,
        }
    };
}

/// FLEURS's dev archives, which a release with the language prompt's
/// windows name; sizes and SHA-256 as Hugging Face's tree gives them.
pub const FLEURS_ARCHIVES: [Archive; 6] = [
    fleurs!(
        "en_us",
        171_250_900,
        "2658fda72f199e12676ecac9415094667a4e14e149b146e568ea00b2a2f0954c"
    ),
    fleurs!(
        "de_de",
        227_694_463,
        "72cac13bbddbddf674d8102a9e7b90a3b1db5d777ed92e88eccc5ae69cb8fc9d"
    ),
    fleurs!(
        "es_419",
        255_285_841,
        "94f0f3d9fd89c0496385bf0991f2565410cc489a73dd18cafa0ee0177dc5c815"
    ),
    fleurs!(
        "fr_fr",
        142_638_560,
        "f2f065dec3b02212e27151c51162d2213df55d0a8efc6b88e36992673ddf66e6"
    ),
    fleurs!(
        "ja_jp",
        179_387_192,
        "2547f19203e1272aeba99c2235326fea525d6cfb9348bafbea2c3a7929e8e441"
    ),
    fleurs!(
        "cmn_hans_cn",
        217_347_747,
        "3bc33212d5974eef7feb04bc4792458d6cd7e14ff10a1a24772f3c45ea87a822"
    ),
];

/// The archives `kind`'s windows' recordings come from.
pub fn archives(kind: Kind) -> &'static [Archive] {
    match kind {
        Kind::LibriSpeech => &ARCHIVES,
        Kind::Fleurs => &FLEURS_ARCHIVES,
    }
}

/// The recordings `kind`'s windows name, each with its SHA-256.
pub fn wanted(kind: Kind) -> Vec<Wanted> {
    match kind {
        Kind::LibriSpeech => librispeech(),
        Kind::Fleurs => listed(FLEURS),
    }
}

/// Each recording a kind's windows name, as tools/fixtures/calibration_audio.sh
/// wrote its SHA-256 from the archives: `<sha256>  <set>/<file>` a line.
const LIBRISPEECH: &str = include_str!("datasets/librispeech.sha256");
const FLEURS: &str = include_str!("datasets/fleurs.sha256");

/// The recordings the English release's windows name.
pub fn librispeech() -> Vec<Wanted> {
    listed(LIBRISPEECH)
}

/// A hash list's recordings: `<sha256>  <set>/<file>` a line.
fn listed(list: &str) -> Vec<Wanted> {
    list.lines()
        .map(|line| {
            let (sha256, path) = line.split_once("  ").expect("<sha256>  <set>/<file>");
            let (set, file) = path.split_once('/').expect("<set>/<file>");
            Wanted {
                set: set.to_owned(),
                file: file.to_owned(),
                sha256: sha256.to_owned(),
            }
        })
        .collect()
}

/// A recording calibration reads, of a set, with its SHA-256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wanted {
    pub set: String,
    /// The recording's file name in its archive: LibriSpeech's `<id>.flac`,
    /// FLEURS's `<file>.wav`.
    pub file: String,
    pub sha256: String,
}

impl Wanted {
    pub fn path(&self, dir: &Path) -> PathBuf {
        dir.join(&self.set).join(&self.file)
    }
}

/// Whether every file of `wanted` is in `dir` with its hash.
pub fn present(dir: &Path, wanted: &[Wanted]) -> bool {
    wanted
        .iter()
        .all(|w| std::fs::read(w.path(dir)).is_ok_and(|b| hex(&Sha256::digest(&b)) == w.sha256))
}

/// Fetches into `dir` each of `archives` some file of `wanted` is missing
/// from, keeping only the wanted files. `stop` set ends it at its next read.
pub fn fetch(
    fetcher: &Fetcher,
    archives: &[Archive],
    wanted: &[Wanted],
    dir: &Path,
    stop: &AtomicBool,
) -> Result<(), Error> {
    for archive in archives {
        let of: Vec<&Wanted> = wanted.iter().filter(|w| w.set == archive.set).collect();
        let missing = of.iter().any(|w| !present(dir, std::slice::from_ref(*w)));
        if of.is_empty() || !missing {
            continue;
        }
        let mut failed = Vec::new();
        for url in archive.urls {
            if stop.load(Ordering::Relaxed) {
                return Err(fail("stopped: the server is shutting down"));
            }
            let t0 = std::time::Instant::now();
            tracing::info!(
                set = archive.set,
                url,
                files = of.len(),
                "fetching calibration audio"
            );
            match unpack(fetcher, archive, url, &of, dir, stop) {
                Ok(()) => {
                    tracing::info!(
                        set = archive.set,
                        url,
                        files = of.len(),
                        seconds = t0.elapsed().as_secs_f64(),
                        "calibration audio fetched"
                    );
                    failed.clear();
                    break;
                }
                Err(why) => {
                    tracing::warn!(
                        set = archive.set,
                        url,
                        error = why,
                        "calibration audio not fetched"
                    );
                    failed.push(format!("{url}: {why}"));
                }
            }
        }
        if !failed.is_empty() {
            return Err(fail(&format!(
                "{}: no URL gave it: {}",
                archive.set,
                failed.join("; ")
            )));
        }
    }
    match wanted
        .iter()
        .find(|w| !present(dir, std::slice::from_ref(*w)))
    {
        Some(w) => Err(fail(&format!(
            "{}: {} is not in its archive",
            w.set, w.file
        ))),
        None => Ok(()),
    }
}

fn fail(why: &str) -> Error {
    Error::Calibration(format!("calibration audio: {why}"))
}

/// A reader that hashes what it reads, and stops when told.
struct Hashing<'a, R> {
    inner: R,
    hash: Sha256,
    read: u64,
    /// The archive's size: a byte past it is refused.
    bytes: u64,
    stop: &'a AtomicBool,
}

impl<R: Read> Read for Hashing<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(std::io::Error::other(
                "stopped: the server is shutting down",
            ));
        }
        let n = self.inner.read(buf)?;
        self.hash.update(&buf[..n]);
        self.read += n as u64;
        if self.read > self.bytes {
            return Err(std::io::Error::other(format!(
                "more than the {} bytes the code gives",
                self.bytes
            )));
        }
        Ok(n)
    }
}

fn unpack(
    fetcher: &Fetcher,
    archive: &Archive,
    url: &str,
    of: &[&Wanted],
    dir: &Path,
    stop: &AtomicBool,
) -> Result<(), String> {
    let by_file: BTreeMap<&str, &Wanted> = of.iter().map(|w| (w.file.as_str(), *w)).collect();
    let mut response = fetcher.agent().get(url).call().map_err(|e| e.to_string())?;
    let mut body = Hashing {
        inner: response.body_mut().as_reader(),
        hash: Sha256::new(),
        read: 0,
        bytes: archive.bytes,
        stop,
    };
    let mut parts = Vec::new();
    let unpacked = (|| -> Result<(), String> {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(&mut body));
        for entry in tar.entries().map_err(|e| e.to_string())? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            let name = entry.path().map_err(|e| e.to_string())?.into_owned();
            let Some(file) = name.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(w) = by_file.get(file) else { continue };
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            let sha = hex(&Sha256::digest(&bytes));
            if sha != w.sha256 {
                return Err(format!(
                    "{file}: SHA-256 {sha}, and the list gives {}",
                    w.sha256
                ));
            }
            let path = w.path(dir);
            let part = path.with_file_name(format!("{file}.part"));
            if let Some(parent) = part.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            let mut f =
                std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
            f.write_all(&bytes)
                .map_err(|e| format!("{}: {e}", part.display()))?;
            parts.push((part, path));
        }
        Ok(())
    })();
    // What follows the tar's end is the archive's too.
    let drained = unpacked.and_then(|()| {
        std::io::copy(&mut body, &mut std::io::sink())
            .map(drop)
            .map_err(|e| e.to_string())
    });
    let read = body.read;
    let sha = hex(&body.hash.finalize());
    let checked = drained.and_then(|()| match (read == archive.bytes, sha == archive.sha256) {
        (false, _) => Err(format!(
            "{read} bytes, and the code gives {}",
            archive.bytes
        )),
        (true, false) => Err(format!(
            "SHA-256 {sha}, and the code gives {}",
            archive.sha256
        )),
        (true, true) => Ok(()),
    });
    if let Err(e) = checked {
        for (part, _) in &parts {
            let _ = std::fs::remove_file(part);
        }
        return Err(e);
    }
    for (part, path) in parts {
        std::fs::rename(&part, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
