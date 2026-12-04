//! The runtime file: every parameter our own runtime reads at one
//! precision, a file a precision, each standing alone so that a server checks
//! and maps only the one it runs; written by `tools/export/runtime.py`, mapped and handed
//! out by name. Its layout is safetensors': a little-endian u64 header
//! length, a JSON header giving each array's dtype, shape and byte range,
//! then the arrays back to back. Opening checks every range before any view
//! is handed out.

// The file is mapped, and its arrays viewed as f32 and u16 in place.
#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;

#[cfg(target_endian = "big")]
compile_error!("the runtime file is little-endian");

/// The `format` the file's metadata must name.
pub const FORMAT: &str = "voxasr-runtime/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// FP8 E4M3 (no infinities), as raw bytes.
    F8E4M3,
    /// IEEE half precision, as raw bits.
    F16,
    F32,
}

impl Dtype {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "F8_E4M3" => Some(Self::F8E4M3),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    /// Its name in a safetensors header.
    pub fn name(self) -> &'static str {
        match self {
            Self::F8E4M3 => "F8_E4M3",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F8E4M3 => 1,
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {why}")]
    Format { path: PathBuf, why: String },
    #[error("{0} is not in the runtime file")]
    Missing(String),
    #[error("{name} is {got:?}, not {want:?}")]
    Dtype {
        name: String,
        got: Dtype,
        want: Dtype,
    },
}

/// One array: its shape, and its elements in the file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View<'a, T> {
    pub shape: &'a [usize],
    pub data: &'a [T],
}

#[derive(Debug)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// An opened, checked runtime file.
#[derive(Debug)]
pub struct Runtime {
    map: Mmap,
    data: usize,
    entries: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
}

impl Runtime {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        let io = |source| RuntimeError::Io {
            path: path.to_path_buf(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        // SAFETY: nothing may write or truncate the file while it is mapped:
        // a write under a live view is undefined behaviour, and a truncation
        // faults (SIGBUS) on the next read through one. A GPU machine may mount
        // the package read-only; the fetch into the cache
        // volume must write a new directory, never an open one.
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        let bad = |why: String| RuntimeError::Format {
            path: path.to_path_buf(),
            why,
        };
        let n = map
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
            .ok_or_else(|| bad("shorter than its header length".into()))?;
        let data = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_add(8))
            .filter(|&d| d <= map.len())
            .ok_or_else(|| bad(format!("a header of {n} bytes runs past the end")))?;
        let mut header: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&map[8..data]).map_err(|e| bad(format!("header: {e}")))?;
        let metadata: BTreeMap<String, String> = match header.remove("__metadata__") {
            Some(m) => serde_json::from_value(m).map_err(|e| bad(format!("metadata: {e}")))?,
            None => BTreeMap::new(),
        };
        if metadata.get("format").map(String::as_str) != Some(FORMAT) {
            return Err(bad(format!(
                "format {:?}, and this reader reads {FORMAT}",
                metadata.get("format")
            )));
        }
        let mut entries = BTreeMap::new();
        for (name, value) in header {
            let raw: Raw =
                serde_json::from_value(value).map_err(|e| bad(format!("{name}: {e}")))?;
            let dtype = Dtype::parse(&raw.dtype)
                .ok_or_else(|| bad(format!("{name}: dtype {}", raw.dtype)))?;
            let [begin, end] = raw.data_offsets;
            raw.shape
                .iter()
                .try_fold(dtype.size(), |n, &d| n.checked_mul(d))
                .filter(|&b| begin.checked_add(b) == Some(end))
                .ok_or_else(|| {
                    bad(format!(
                        "{name}: shape {:?} of {dtype:?} does not fill its span {begin}..{end}",
                        raw.shape
                    ))
                })?;
            entries.insert(
                name,
                Entry {
                    dtype,
                    shape: raw.shape,
                    begin,
                    end,
                },
            );
        }
        // An empty array may share its start with the next, so ends order ties.
        let mut spans: Vec<_> = entries
            .iter()
            .map(|(name, e)| (e.begin, e.end, name))
            .collect();
        spans.sort();
        let mut at = 0;
        for &(begin, end, name) in &spans {
            if begin != at {
                return Err(bad(format!("{name} starts at {begin}, not {at}")));
            }
            at = end;
        }
        if at != map.len() - data {
            return Err(bad(format!(
                "the arrays end at {at} of {} bytes",
                map.len() - data
            )));
        }
        // Every span now lies in the map, so its place there cannot overflow.
        for (begin, _, name) in spans {
            let size = entries[name].dtype.size();
            if !(data + begin).is_multiple_of(size) {
                return Err(bad(format!("{name}: not aligned to {size} bytes")));
            }
        }
        Ok(Self {
            map,
            data,
            entries,
            metadata,
        })
    }

    /// The `__metadata__` strings: the format and the graphs it was built from.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Every array's name, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Array `name`'s dtype, shape and bytes, as the file holds them.
    pub fn array(&self, name: &str) -> Option<(Dtype, &[usize], &[u8])> {
        let e = self.entries.get(name)?;
        Some((
            e.dtype,
            &e.shape,
            &self.map[self.data + e.begin..self.data + e.end],
        ))
    }

    pub fn fp8(&self, name: &str) -> Result<View<'_, u8>, RuntimeError> {
        let (e, bytes) = self.entry(name, Dtype::F8E4M3)?;
        Ok(View {
            shape: &e.shape,
            data: bytes,
        })
    }

    /// Half precision as raw bits.
    pub fn f16(&self, name: &str) -> Result<View<'_, u16>, RuntimeError> {
        let (e, bytes) = self.entry(name, Dtype::F16)?;
        // SAFETY: open() checked the span is whole elements and aligned to
        // 2 bytes in a page-aligned map; every bit pattern is a u16.
        let data =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2) };
        Ok(View {
            shape: &e.shape,
            data,
        })
    }

    pub fn f32(&self, name: &str) -> Result<View<'_, f32>, RuntimeError> {
        let (e, bytes) = self.entry(name, Dtype::F32)?;
        // SAFETY: open() checked the span is whole elements and aligned to
        // 4 bytes in a page-aligned map; every bit pattern is an f32.
        let data =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) };
        Ok(View {
            shape: &e.shape,
            data,
        })
    }

    fn entry(&self, name: &str, want: Dtype) -> Result<(&Entry, &[u8]), RuntimeError> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| RuntimeError::Missing(name.to_owned()))?;
        if e.dtype != want {
            return Err(RuntimeError::Dtype {
                name: name.to_owned(),
                got: e.dtype,
                want,
            });
        }
        Ok((e, &self.map[self.data + e.begin..self.data + e.end]))
    }
}

/// `arrays` and `metadata` as a runtime file, as tools/export/runtime.py
/// lays one out: the arrays by element size, largest first, then by name,
/// each aligned to its element size; the header padded with spaces to 8
/// bytes. `metadata` gains `format`.
pub fn write<'a>(
    out: &mut impl std::io::Write,
    arrays: impl IntoIterator<Item = (&'a str, Dtype, &'a [usize], &'a [u8])>,
    metadata: &BTreeMap<String, String>,
) -> std::io::Result<()> {
    let mut arrays: Vec<_> = arrays.into_iter().collect();
    arrays.sort_by(|a, b| b.1.size().cmp(&a.1.size()).then(a.0.cmp(b.0)));
    let mut header = serde_json::Map::new();
    let mut at = 0;
    for &(name, dtype, shape, bytes) in &arrays {
        let want = shape.iter().product::<usize>() * dtype.size();
        if bytes.len() != want {
            return Err(std::io::Error::other(format!(
                "{name}: {} bytes for shape {shape:?} of {dtype:?}",
                bytes.len()
            )));
        }
        header.insert(
            name.to_owned(),
            serde_json::json!({"dtype": dtype.name(), "shape": shape, "data_offsets": [at, at + bytes.len()]}),
        );
        at += bytes.len();
    }
    let mut metadata = metadata.clone();
    metadata.insert("format".into(), FORMAT.into());
    header.insert("__metadata__".into(), serde_json::json!(metadata));
    let mut text = serde_json::to_vec(&header).map_err(std::io::Error::other)?;
    text.resize(text.len().next_multiple_of(8), b' ');
    out.write_all(&(text.len() as u64).to_le_bytes())?;
    out.write_all(&text)?;
    for (_, _, _, bytes) in arrays {
        out.write_all(bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
