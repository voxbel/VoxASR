use super::*;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// Field `n` of wire type 2, holding `payload`.
fn bytes(n: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(n) << 3 | 2, &mut out);
    varint(payload.len() as u64, &mut out);
    out.extend_from_slice(payload);
    out
}

/// Field `n` of wire type 1, 64 bits.
fn fixed64(n: u32, v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(n) << 3 | 1, &mut out);
    out.extend_from_slice(&v.to_le_bytes());
    out
}

/// Field `n` of wire type 5, 32 bits.
fn fixed32(n: u32, v: u32) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(n) << 3 | 5, &mut out);
    out.extend_from_slice(&v.to_le_bytes());
    out
}

/// Field `n` of wire type 0.
fn number(n: u32, v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(n) << 3, &mut out);
    varint(v, &mut out);
    out
}

/// A StringStringEntryProto.
fn entry(key: &str, value: &str) -> Vec<u8> {
    [bytes(1, key.as_bytes()), bytes(2, value.as_bytes())].concat()
}

/// A TensorProto named `name` whose data is in `location`, as onnx's
/// save_model with save_as_external_data writes one, with a 32-bit and a
/// 64-bit field walked over before its entries: a reader that skips either
/// by the wrong width loses the location.
fn external(name: &str, location: &str) -> Vec<u8> {
    [
        number(1, 3),
        number(2, 1),
        bytes(8, name.as_bytes()),
        fixed32(4, 2.0f32.to_bits()),
        fixed64(10, 2.0f64.to_bits()),
        bytes(13, &entry("location", location)),
        bytes(13, &entry("offset", "0")),
        bytes(13, &entry("length", "12")),
        number(14, 1),
    ]
    .concat()
}

/// A TensorProto with its data inside, as raw bytes, an unpacked float and
/// an unpacked double: every wire type a reader must walk over.
fn internal(name: &str) -> Vec<u8> {
    [
        number(2, 1),
        bytes(8, name.as_bytes()),
        bytes(9, &[0, 0, 128, 63]),
        fixed32(4, 1.0f32.to_bits()),
        fixed64(10, 1.0f64.to_bits()),
        bytes(99, b"a field onnx.proto does not have"),
    ]
    .concat()
}

/// A ModelProto of graph `graph`, with an opset and a producer around it.
fn model(graph: &[u8]) -> Vec<u8> {
    [
        number(1, 8),
        bytes(2, b"a hand"),
        bytes(7, graph),
        bytes(8, &[bytes(1, b""), number(2, 17)].concat()),
    ]
    .concat()
}

fn fixture(name: &str) -> Vec<u8> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../backend-ort/tests/fixtures/"
    )
    .to_owned()
        + name;
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn initializers_with_their_data_outside_name_the_files_once_each() {
    let graph = [
        bytes(1, &bytes(4, b"Add")),
        bytes(2, b"g"),
        bytes(5, &external("w1", "encoder-r1.data")),
        bytes(5, &internal("b")),
        bytes(5, &external("w2", "encoder-r1.data")),
        bytes(5, &external("w3", "more.data")),
    ]
    .concat();
    let want: BTreeSet<String> = ["encoder-r1.data", "more.data"].map(String::from).into();
    assert_eq!(external_data(&model(&graph)), Ok(want));
}

/// ONNX Runtime loads external data for every tensor a model holds, not
/// only the main graph's initializers: a Constant node's attribute tensor,
/// an attribute's list of tensors, a subgraph's initializers (If, Loop and
/// Scan carry theirs in an attribute), a sparse initializer's values and
/// indices, a model function's nodes and a training graph's.
#[test]
fn tensors_outside_the_initializers_name_their_files_too() {
    let attribute =
        |field: u32, payload: Vec<u8>| bytes(5, &[bytes(1, b"a"), bytes(field, &payload)].concat());
    let node = |attrs: Vec<Vec<u8>>| [bytes(4, b"Op"), attrs.concat()].concat();
    let subgraph = [
        bytes(5, &external("s", "subgraph.data")),
        bytes(1, &node(vec![attribute(5, external("deep", "deep.data"))])),
    ]
    .concat();
    let sparse = [
        bytes(1, &external("v", "values.data")),
        bytes(2, &external("i", "indices.data")),
    ]
    .concat();
    let graph = [
        bytes(1, &node(vec![attribute(5, external("c", "constant.data"))])),
        bytes(1, &node(vec![attribute(10, external("l", "list.data"))])),
        bytes(1, &node(vec![attribute(6, subgraph.clone())])),
        bytes(1, &node(vec![attribute(11, subgraph)])),
        bytes(1, &node(vec![attribute(22, sparse.clone())])),
        bytes(15, &sparse),
        bytes(5, &external("w", "initializer.data")),
    ]
    .concat();
    let function = bytes(7, &node(vec![attribute(5, external("f", "function.data"))]));
    let training = [
        bytes(1, &bytes(5, &external("t", "training.data"))),
        bytes(2, &bytes(5, &external("a", "algorithm.data"))),
    ]
    .concat();
    let m = [model(&graph), bytes(25, &function), bytes(20, &training)].concat();
    let want: BTreeSet<String> = [
        "algorithm.data",
        "constant.data",
        "deep.data",
        "function.data",
        "indices.data",
        "initializer.data",
        "list.data",
        "subgraph.data",
        "training.data",
        "values.data",
    ]
    .map(String::from)
    .into();
    assert_eq!(external_data(&m), Ok(want));
}

/// Graphs nested inside graphs past any real model's depth are refused, not
/// walked until the stack runs out.
#[test]
fn graphs_nested_past_a_bound_are_refused() {
    let mut g = bytes(5, &external("w", "w.data"));
    for _ in 0..100 {
        g = bytes(1, &bytes(5, &[bytes(1, b"g"), bytes(6, &g)].concat()));
    }
    assert!(external_data(&model(&g)).is_err());
}

#[test]
fn a_graph_with_its_data_inside_names_no_file() {
    let graph = [bytes(2, b"g"), bytes(5, &internal("b"))].concat();
    assert_eq!(external_data(&model(&graph)), Ok(BTreeSet::new()));
    assert_eq!(
        external_data(&fixture("tiny_encoder.onnx")),
        Ok(BTreeSet::new())
    );
}

/// Written by onnx 1.22's save_model with save_as_external_data from
/// tiny_encoder.onnx, every initializer in tiny_encoder_ext.data.
#[test]
fn the_fixture_onnx_wrote_names_its_weights_file() {
    let want: BTreeSet<String> = ["tiny_encoder_ext.data".to_owned()].into();
    assert_eq!(external_data(&fixture("tiny_encoder_ext.onnx")), Ok(want));
}

#[test]
fn a_cut_or_unknown_protobuf_is_refused() {
    let whole = model(&bytes(5, &external("w", "w.data")));
    for cut in [1, 5, whole.len() - 3] {
        assert!(external_data(&whole[..cut]).is_err(), "cut at {cut}");
    }
    // Wire type 3, a group start, is not one onnx.proto uses.
    assert!(external_data(&[0x0b]).is_err());
}
