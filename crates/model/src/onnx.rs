//! An ONNX graph file read from the protobuf by hand: the files its tensors
//! keep their data in (onnx.proto's TensorProto.external_data), which ONNX
//! Runtime opens by these names, so a start checks them with the graph
//! (`Package::check`'s rule); and the tensors it holds, by name.

use std::collections::{BTreeMap, BTreeSet};

/// The protobuf is not one this reader can walk.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not an ONNX model this reader walks: {0}")]
pub struct Malformed(pub String);

fn bad(why: impl Into<String>) -> Malformed {
    Malformed(why.into())
}

/// A tensor's values in its own type.
#[derive(Debug, Clone, PartialEq)]
pub enum Values {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
}

/// A tensor the graph holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub values: Values,
}

impl Tensor {
    /// Its TensorProto.DataType.
    pub fn data_type(&self) -> i32 {
        match self.values {
            Values::F32(_) => 1,
            Values::U8(_) => 2,
            Values::I8(_) => 3,
            Values::I32(_) => 6,
            Values::I64(_) => 7,
            Values::F64(_) => 11,
        }
    }
}

/// The tensors `model` holds, by the names its nodes read them by: every
/// initializer by its own name and every Constant node's `value` by the
/// node's output, in the main graph and in the graphs inside its nodes (If,
/// Loop and Scan bodies), at any depth.
pub fn tensors(model: &[u8]) -> Result<BTreeMap<String, Tensor>, Malformed> {
    let mut out = BTreeMap::new();
    for g in fields(model, 7)? {
        graph_tensors(g, 0, &mut out)?;
    }
    Ok(out)
}

/// GraphProto: node = 1, initializer = 5. NodeProto: output = 2, op_type =
/// 4, attribute = 5. AttributeProto: name = 1, t = 5, g = 6, graphs = 11.
fn graph_tensors(
    msg: &[u8],
    depth: usize,
    out: &mut BTreeMap<String, Tensor>,
) -> Result<(), Malformed> {
    if depth > DEPTH {
        return Err(bad("graphs nested past 64"));
    }
    for t in fields(msg, 5)? {
        let name = text(t, 8)?;
        let tensor = decode(t).map_err(|e| bad(format!("tensor {name}: {}", e.0)))?;
        put(out, name, tensor)?;
    }
    for n in fields(msg, 1)? {
        let constant = text(n, 4)? == "Constant";
        let output = fields(n, 2)?
            .first()
            .map_or(Ok(String::new()), |o| utf8(o))?;
        for a in fields(n, 5)? {
            if constant && text(a, 1)? == "value" {
                for t in fields(a, 5)? {
                    let tensor = decode(t).map_err(|e| bad(format!("tensor {output}: {}", e.0)))?;
                    put(out, output.clone(), tensor)?;
                }
            }
            for g in fields(a, 6)?.into_iter().chain(fields(a, 11)?) {
                graph_tensors(g, depth + 1, out)?;
            }
        }
    }
    Ok(())
}

fn put(out: &mut BTreeMap<String, Tensor>, name: String, t: Tensor) -> Result<(), Malformed> {
    match out.entry(name) {
        std::collections::btree_map::Entry::Occupied(e) => {
            Err(bad(format!("tensor {} held twice", e.key())))
        }
        std::collections::btree_map::Entry::Vacant(e) => {
            e.insert(t);
            Ok(())
        }
    }
}

/// A TensorProto's dims and values: dims = 1, data_type = 2, float_data = 4,
/// int32_data = 5, int64_data = 7, raw_data = 9, double_data = 10,
/// external_data = 13, data_location = 14. The typed fields are read packed
/// or one element a field (proto2 takes both); raw_data is little-endian.
fn decode(msg: &[u8]) -> Result<Tensor, Malformed> {
    let all = each(msg)?;
    let ints = |number: u64| -> Result<Vec<u64>, Malformed> {
        let mut v = Vec::new();
        for (n, w) in &all {
            match (*n == number, w) {
                (true, Wire::Varint(x)) => v.push(*x),
                (true, Wire::Bytes(b)) => {
                    let mut at = 0;
                    while at < b.len() {
                        v.push(varint(b, &mut at)?);
                    }
                }
                (true, _) => return Err(bad("an integer field of another wire type")),
                _ => {}
            }
        }
        Ok(v)
    };
    let fixed = |number: u64, width: usize| -> Result<Vec<u64>, Malformed> {
        let mut v = Vec::new();
        for (n, w) in &all {
            match (*n == number, w) {
                (true, Wire::Fixed32(x)) if width == 4 => v.push(u64::from(*x)),
                (true, Wire::Fixed64(x)) if width == 8 => v.push(*x),
                (true, Wire::Bytes(b)) if b.len() % width == 0 => v.extend(
                    b.chunks_exact(width)
                        .map(|c| c.iter().rev().fold(0u64, |a, &x| a << 8 | u64::from(x))),
                ),
                (true, _) => return Err(bad("a fixed-width field of another wire type")),
                _ => {}
            }
        }
        Ok(v)
    };
    if !fields(msg, 13)?.is_empty() || ints(14)?.iter().any(|&l| l != 0) {
        return Err(bad("its data is in another file"));
    }
    let dims = ints(1)?
        .into_iter()
        .map(|d| usize::try_from(d).map_err(|_| bad("a dimension past memory")))
        .collect::<Result<Vec<usize>, _>>()?;
    let count = dims
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(bad("a size past memory"))?;
    let raw = fields(msg, 9)?.pop();
    let data_type = ints(2)?.pop().unwrap_or(0);
    let width = match data_type {
        2 | 3 => 1,
        1 | 6 => 4,
        7 | 11 => 8,
        t => {
            return Err(bad(format!(
                "data type {t}, which this reader does not decode"
            )));
        }
    };
    let words: Vec<u64> = match raw {
        Some(r) => {
            if r.len() != count * width {
                return Err(bad(format!(
                    "{} raw bytes for {count} values of {width}",
                    r.len()
                )));
            }
            r.chunks_exact(width)
                .map(|c| c.iter().rev().fold(0u64, |a, &x| a << 8 | u64::from(x)))
                .collect()
        }
        None => match data_type {
            1 => fixed(4, 4)?,
            11 => fixed(10, 8)?,
            7 => ints(7)?,
            _ => ints(5)?,
        },
    };
    if words.len() != count {
        return Err(bad(format!("{} values for dims {dims:?}", words.len())));
    }
    let small = |w: u64, lo: i64, hi: i64| -> Result<i64, Malformed> {
        // int32_data holds each value as a varint of its sign-extended 64 bits;
        // raw bytes hold it in its own width.
        let v = if raw.is_some() && width == 1 {
            if lo < 0 {
                i64::from(w as u8 as i8)
            } else {
                i64::from(w as u8)
            }
        } else if raw.is_some() && width == 4 {
            i64::from(w as u32 as i32)
        } else {
            w as i64
        };
        if (lo..=hi).contains(&v) {
            Ok(v)
        } else {
            Err(bad(format!("{v} out of its type's range")))
        }
    };
    let values = match data_type {
        1 => Values::F32(words.iter().map(|&w| f32::from_bits(w as u32)).collect()),
        11 => Values::F64(words.iter().map(|&w| f64::from_bits(w)).collect()),
        7 => Values::I64(words.iter().map(|&w| w as i64).collect()),
        6 => Values::I32(
            words
                .iter()
                .map(|&w| small(w, i32::MIN.into(), i32::MAX.into()).map(|v| v as i32))
                .collect::<Result<_, _>>()?,
        ),
        3 => Values::I8(
            words
                .iter()
                .map(|&w| small(w, i8::MIN.into(), i8::MAX.into()).map(|v| v as i8))
                .collect::<Result<_, _>>()?,
        ),
        _ => Values::U8(
            words
                .iter()
                .map(|&w| small(w, 0, u8::MAX.into()).map(|v| v as u8))
                .collect::<Result<_, _>>()?,
        ),
    };
    Ok(Tensor { dims, values })
}

/// The last of string field `number`, empty when absent.
fn text(msg: &[u8], number: u64) -> Result<String, Malformed> {
    fields(msg, number)?.pop().map_or(Ok(String::new()), utf8)
}

fn utf8(b: &[u8]) -> Result<String, Malformed> {
    std::str::from_utf8(b)
        .map(str::to_owned)
        .map_err(|_| bad("a name that is not UTF-8"))
}

/// Graphs nested inside graphs (If, Loop and Scan bodies) past this are
/// refused rather than walked.
const DEPTH: usize = 64;

/// The files `model`'s tensors keep their data in, by the names the graph
/// gives them (TensorProto.external_data's "location"): every tensor ONNX
/// Runtime loads, the graph's initializers and sparse initializers, its
/// nodes' attribute tensors, and those of the graphs inside them, of the
/// model's functions and of its training graphs.
pub fn external_data(model: &[u8]) -> Result<BTreeSet<String>, Malformed> {
    let mut files = BTreeSet::new();
    // ModelProto: graph = 7, training_info = 20 (TrainingInfoProto:
    // initialization = 1, algorithm = 2), functions = 25 (FunctionProto: node = 7).
    for g in fields(model, 7)? {
        graph(g, 0, &mut files)?;
    }
    for t in fields(model, 20)? {
        for g in fields(t, 1)?.into_iter().chain(fields(t, 2)?) {
            graph(g, 0, &mut files)?;
        }
    }
    for f in fields(model, 25)? {
        for n in fields(f, 7)? {
            node(n, 0, &mut files)?;
        }
    }
    Ok(files)
}

/// GraphProto: node = 1, initializer = 5, sparse_initializer = 15.
fn graph(msg: &[u8], depth: usize, files: &mut BTreeSet<String>) -> Result<(), Malformed> {
    if depth > DEPTH {
        return Err(bad("graphs nested past 64"));
    }
    for n in fields(msg, 1)? {
        node(n, depth, files)?;
    }
    for t in fields(msg, 5)? {
        tensor(t, files)?;
    }
    for s in fields(msg, 15)? {
        sparse(s, files)?;
    }
    Ok(())
}

/// NodeProto: attribute = 5. AttributeProto: t = 5, g = 6, tensors = 10,
/// graphs = 11, sparse_tensor = 22, sparse_tensors = 23.
fn node(msg: &[u8], depth: usize, files: &mut BTreeSet<String>) -> Result<(), Malformed> {
    for a in fields(msg, 5)? {
        for t in fields(a, 5)?.into_iter().chain(fields(a, 10)?) {
            tensor(t, files)?;
        }
        for g in fields(a, 6)?.into_iter().chain(fields(a, 11)?) {
            graph(g, depth + 1, files)?;
        }
        for s in fields(a, 22)?.into_iter().chain(fields(a, 23)?) {
            sparse(s, files)?;
        }
    }
    Ok(())
}

/// SparseTensorProto: values = 1, indices = 2, each a TensorProto.
fn sparse(msg: &[u8], files: &mut BTreeSet<String>) -> Result<(), Malformed> {
    for t in fields(msg, 1)?.into_iter().chain(fields(msg, 2)?) {
        tensor(t, files)?;
    }
    Ok(())
}

/// TensorProto: external_data = 13, each a StringStringEntryProto (key = 1,
/// value = 2).
fn tensor(msg: &[u8], files: &mut BTreeSet<String>) -> Result<(), Malformed> {
    for entry in fields(msg, 13)? {
        let key = fields(entry, 1)?.pop();
        let value = fields(entry, 2)?.pop();
        if key == Some(b"location".as_slice()) {
            let value = value.ok_or(bad("a location with no value"))?;
            let name =
                std::str::from_utf8(value).map_err(|_| bad("a location that is not UTF-8"))?;
            files.insert(name.to_owned());
        }
    }
    Ok(())
}

/// One field's value, by its wire type.
enum Wire<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// Every field of message `msg`, in order, by number.
fn each(msg: &[u8]) -> Result<Vec<(u64, Wire<'_>)>, Malformed> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < msg.len() {
        let tag = varint(msg, &mut at)?;
        let len = match tag & 7 {
            0 => 0,
            1 => 8,
            2 => usize::try_from(varint(msg, &mut at)?).map_err(|_| bad("a length past memory"))?,
            5 => 4,
            _ => return Err(bad("a wire type onnx.proto does not use")),
        };
        if tag & 7 == 0 {
            out.push((tag >> 3, Wire::Varint(varint(msg, &mut at)?)));
            continue;
        }
        let end = at
            .checked_add(len)
            .filter(|&e| e <= msg.len())
            .ok_or(bad("a field past the end"))?;
        let b = &msg[at..end];
        let w = match tag & 7 {
            1 => Wire::Fixed64(u64::from_le_bytes(b.try_into().expect("8 bytes"))),
            5 => Wire::Fixed32(u32::from_le_bytes(b.try_into().expect("4 bytes"))),
            _ => Wire::Bytes(b),
        };
        out.push((tag >> 3, w));
        at = end;
    }
    Ok(out)
}

/// The payloads of message `msg`'s length-delimited field `number`, in order;
/// the other fields are walked over.
fn fields(msg: &[u8], number: u64) -> Result<Vec<&[u8]>, Malformed> {
    Ok(each(msg)?
        .into_iter()
        .filter_map(|(n, w)| match w {
            Wire::Bytes(b) if n == number => Some(b),
            _ => None,
        })
        .collect())
}

fn varint(msg: &[u8], at: &mut usize) -> Result<u64, Malformed> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *msg.get(*at).ok_or(bad("a varint past the end"))?;
        *at += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(bad("a varint of more than ten bytes"))
}

#[cfg(test)]
mod tests;
