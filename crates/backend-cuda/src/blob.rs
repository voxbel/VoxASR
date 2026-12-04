//! tools/blob.py's directories: raw little-endian arrays named by index.json.

use std::error::Error;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

pub type Res<T> = Result<T, Box<dyn Error>>;

pub struct Blob {
    dir: PathBuf,
    index: Value,
}

impl Blob {
    pub fn open(dir: &Path) -> Res<Self> {
        let index = serde_json::from_slice(&std::fs::read(dir.join("index.json"))?)?;
        Ok(Self {
            dir: dir.to_owned(),
            index,
        })
    }

    fn raw(&self, key: &str, dtype: &str, width: usize) -> Res<(Vec<u8>, Vec<usize>)> {
        let a = &self.index["arrays"][key];
        if a.is_null() {
            return Err(format!("{}: no array {key}", self.dir.display()).into());
        }
        if a["dtype"] != dtype {
            return Err(format!("{key}: {} where {dtype} was wanted", a["dtype"]).into());
        }
        let shape: Vec<usize> = serde_json::from_value(a["shape"].clone())?;
        let bytes = std::fs::read(self.dir.join(a["file"].as_str().ok_or("file")?))?;
        if bytes.len() != shape.iter().product::<usize>() * width {
            return Err(format!("{key}: {} bytes for shape {shape:?}", bytes.len()).into());
        }
        Ok((bytes, shape))
    }

    pub fn u8s(&self, key: &str) -> Res<(Vec<u8>, Vec<usize>)> {
        self.raw(key, "u8", 1)
    }

    /// fp16 values as their bits.
    pub fn f16s(&self, key: &str) -> Res<(Vec<u16>, Vec<usize>)> {
        let (b, s) = self.raw(key, "f16", 2)?;
        Ok((
            b.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            s,
        ))
    }

    pub fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        let (b, s) = self.raw(key, "f32", 4)?;
        Ok((
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            s,
        ))
    }

    pub fn i32s(&self, key: &str) -> Res<(Vec<i32>, Vec<usize>)> {
        let (b, s) = self.raw(key, "i32", 4)?;
        Ok((
            b.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            s,
        ))
    }

    /// The keys of the attribute object at `path`.
    pub fn attr_keys(&self, path: &[&str]) -> Res<Vec<String>> {
        let mut v = &self.index["attrs"];
        for p in path {
            v = &v[*p];
        }
        Ok(v.as_object()
            .ok_or_else(|| format!("no attribute object {}", path.join(".")))?
            .keys()
            .cloned()
            .collect())
    }

    /// The text attribute at `path`, if there is one.
    pub fn attr_text(&self, path: &[&str]) -> Option<String> {
        let mut v = &self.index["attrs"];
        for p in path {
            v = &v[*p];
        }
        v.as_str().map(str::to_owned)
    }

    pub fn attr(&self, path: &[&str]) -> Res<f64> {
        let mut v = &self.index["attrs"];
        for p in path {
            v = &v[*p];
        }
        v.as_f64()
            .ok_or_else(|| format!("no attribute {}", path.join(".")).into())
    }
}

/// An array to write: its key, tools/blob.py's dtype name, its shape and
/// its little-endian bytes.
pub struct Out<'a> {
    pub key: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Little-endian bytes of fp16 bits, f32 or i32 values.
pub fn le<T: Copy, const N: usize>(v: &[T], to: fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|x| to(*x)).collect()
}

/// Writes `arrays` and `attrs` the way tools/blob.py's `save` does.
pub fn save(dir: &Path, arrays: &[Out], attrs: Value) -> Res<()> {
    std::fs::create_dir_all(dir)?;
    let mut index = json!({"arrays": {}, "attrs": attrs});
    for a in arrays {
        let width = match a.dtype {
            "u8" => 1,
            "f16" => 2,
            "f32" | "i32" => 4,
            d => return Err(format!("{}: no dtype {d}", a.key).into()),
        };
        if a.bytes.len() != a.shape.iter().product::<usize>() * width {
            return Err(format!("{}: {} bytes for {:?}", a.key, a.bytes.len(), a.shape).into());
        }
        std::fs::write(dir.join(format!("{}.bin", a.key)), &a.bytes)?;
        index["arrays"][a.key] =
            json!({"dtype": a.dtype, "shape": a.shape, "file": format!("{}.bin", a.key)});
    }
    std::fs::write(
        dir.join("index.json"),
        serde_json::to_string_pretty(&index)? + "\n",
    )?;
    Ok(())
}
