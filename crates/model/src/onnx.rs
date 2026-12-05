//! What an ONNX graph file opens beside itself: the files its tensors keep
//! their data in (onnx.proto's TensorProto.external_data), read from the
//! protobuf by hand. ONNX Runtime opens them by these names, so a start
//! checks them with the graph (`Package::check`'s rule).

use std::collections::BTreeSet;

/// The protobuf is not one this reader can walk.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not an ONNX model this reader walks: {0}")]
pub struct Malformed(pub &'static str);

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
        return Err(Malformed("graphs nested past 64"));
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
            let value = value.ok_or(Malformed("a location with no value"))?;
            let name = std::str::from_utf8(value)
                .map_err(|_| Malformed("a location that is not UTF-8"))?;
            files.insert(name.to_owned());
        }
    }
    Ok(())
}

/// The payloads of message `msg`'s length-delimited field `number`, in order;
/// the other fields are walked over.
fn fields(msg: &[u8], number: u64) -> Result<Vec<&[u8]>, Malformed> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < msg.len() {
        let tag = varint(msg, &mut at)?;
        let len = match tag & 7 {
            0 => {
                varint(msg, &mut at)?;
                0
            }
            1 => 8,
            2 => usize::try_from(varint(msg, &mut at)?)
                .map_err(|_| Malformed("a length past memory"))?,
            5 => 4,
            _ => return Err(Malformed("a wire type onnx.proto does not use")),
        };
        let end = at
            .checked_add(len)
            .filter(|&e| e <= msg.len())
            .ok_or(Malformed("a field past the end"))?;
        if tag & 7 == 2 && tag >> 3 == number {
            out.push(&msg[at..end]);
        }
        at = end;
    }
    Ok(out)
}

fn varint(msg: &[u8], at: &mut usize) -> Result<u64, Malformed> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *msg.get(*at).ok_or(Malformed("a varint past the end"))?;
        *at += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(Malformed("a varint of more than ten bytes"))
}

#[cfg(test)]
mod tests;
