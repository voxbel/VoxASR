use super::*;

/// One array as the file holds it: its dtype's name, shape and bytes.
struct Array {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn array(name: &'static str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) -> Array {
    Array {
        name,
        dtype,
        shape: shape.to_vec(),
        bytes,
    }
}

fn f32s(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16s(xs: &[u16]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A file in safetensors' layout: the arrays in the order given, back to
/// back, `offsets` overriding their byte ranges where a test needs a
/// malformed one. The header is padded to a multiple of 8 bytes.
fn file(arrays: &[Array], metadata: serde_json::Value, offsets: &[(usize, [usize; 2])]) -> Vec<u8> {
    padded(arrays, metadata, offsets, 0)
}

/// `file`, its header padded to `residue` past a multiple of 8 bytes, which
/// moves where in the map the arrays start.
fn padded(
    arrays: &[Array],
    metadata: serde_json::Value,
    offsets: &[(usize, [usize; 2])],
    residue: usize,
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut at = 0;
    for (i, a) in arrays.iter().enumerate() {
        let span = offsets
            .iter()
            .find(|(k, _)| *k == i)
            .map_or([at, at + a.bytes.len()], |(_, s)| *s);
        header.insert(
            a.name.to_owned(),
            serde_json::json!({"dtype": a.dtype, "shape": a.shape, "data_offsets": span}),
        );
        at += a.bytes.len();
    }
    header.insert("__metadata__".to_owned(), metadata);
    let mut text = serde_json::to_vec(&header).unwrap();
    while text.len() % 8 != residue {
        text.push(b' ');
    }
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend(text);
    for a in arrays {
        out.extend(&a.bytes);
    }
    out
}

fn arrays() -> Vec<Array> {
    vec![
        array("f", "F32", &[2, 2], f32s(&[1.0, -2.0, 0.5, 7.0])),
        array("h", "F16", &[3], u16s(&[0x3c00, 0xc100, 0x7bff])),
        array("s", "F16", &[], u16s(&[0x49a8])),
        array(
            "w",
            "F8_E4M3",
            &[2, 3],
            vec![0x38, 0xc0, 0x30, 0x7e, 0x80, 0x44],
        ),
    ]
}

fn format() -> serde_json::Value {
    serde_json::json!({"format": FORMAT})
}

fn opened(bytes: &[u8]) -> (tempfile::TempDir, Result<Runtime, RuntimeError>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("runtime.safetensors");
    std::fs::write(&path, bytes).unwrap();
    let r = Runtime::open(&path);
    (dir, r)
}

fn refused(bytes: &[u8], why: &str) {
    let (_dir, r) = opened(bytes);
    match r {
        Err(RuntimeError::Format { why: got, .. }) => {
            assert!(got.contains(why), "{got:?} lacks {why:?}")
        }
        other => panic!(
            "not refused for {why:?}: {:?}",
            other.map(|r| r.names().count())
        ),
    }
}

#[test]
fn views_by_name_hold_each_arrays_shape_and_values() {
    let (_dir, r) = opened(&file(&arrays(), format(), &[]));
    let r = r.unwrap();
    let f = r.f32("f").unwrap();
    assert_eq!((f.shape, f.data), (&[2, 2][..], &[1.0, -2.0, 0.5, 7.0][..]));
    let h = r.f16("h").unwrap();
    assert_eq!((h.shape, h.data), (&[3][..], &[0x3c00, 0xc100, 0x7bff][..]));
    let s = r.f16("s").unwrap();
    assert_eq!((s.shape, s.data), (&[][..], &[0x49a8][..]));
    let w = r.fp8("w").unwrap();
    assert_eq!(w.shape, [2, 3]);
    assert_eq!(w.data, [0x38, 0xc0, 0x30, 0x7e, 0x80, 0x44]);
    assert_eq!(r.names().collect::<Vec<_>>(), ["f", "h", "s", "w"]);
    assert_eq!(r.metadata()["format"], FORMAT);
}

#[test]
fn a_view_of_another_dtype_or_a_missing_name_is_an_error() {
    let (_dir, r) = opened(&file(&arrays(), format(), &[]));
    let r = r.unwrap();
    assert!(
        matches!(r.f32("h"), Err(RuntimeError::Dtype { ref name, got: Dtype::F16, want: Dtype::F32 }) if name == "h")
    );
    assert!(matches!(r.fp8("f"), Err(RuntimeError::Dtype { .. })));
    assert!(matches!(r.f16("nope"), Err(RuntimeError::Missing(ref name)) if name == "nope"));
}

#[test]
fn the_python_writers_fixture_reads_as_written() {
    // tools/export/test_runtime.py writes the same file and checks it is this one.
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runtime-small.safetensors");
    let r = Runtime::open(&path).unwrap();
    let w8 = r.fp8("w8").unwrap();
    assert_eq!(
        (w8.shape, w8.data),
        (&[3, 2][..], &[0x38, 0xc0, 0x30, 0x7e, 0x80, 0x44][..])
    );
    let h = r.f16("h").unwrap();
    assert_eq!((h.shape, h.data), (&[3][..], &[0x3c00, 0xc100, 0x7bff][..]));
    let s = r.f16("scalar").unwrap();
    assert_eq!((s.shape, s.data), (&[][..], &[0x49a8][..]));
    let f = r.f32("f").unwrap();
    assert_eq!(
        (f.shape, f.data),
        (&[2, 3][..], &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25][..])
    );
    assert_eq!(r.f32("one").unwrap().data, [7.0]);
    assert_eq!(r.metadata()["note"], "crates/model's reader fixture");
}

#[test]
fn a_malformed_file_is_refused_at_open() {
    let good = file(&arrays(), format(), &[]);
    refused(&good[..6], "shorter than its header length");
    let mut long = good.clone();
    long[..8].copy_from_slice(&(good.len() as u64).to_le_bytes());
    refused(&long, "past the end");
    let mut text = good.clone();
    text[8] = b'[';
    refused(&text, "header");
    let mut odd = arrays();
    odd[0].dtype = "BF16";
    refused(&file(&odd, format(), &[]), "BF16");
    let mut short = arrays();
    short[1].shape = vec![4];
    refused(&file(&short, format(), &[]), "h:");
    // s laid over the start of h: two arrays overlap, and s's own bytes are a hole.
    refused(&file(&arrays(), format(), &[(2, [16, 18])]), "starts at");
    let mut tail = file(&arrays(), format(), &[]);
    tail.push(0);
    refused(&tail, "end at");
    refused(
        &file(
            &arrays(),
            serde_json::json!({"format": "voxasr-runtime/0"}),
            &[],
        ),
        "format",
    );
    refused(&file(&arrays(), serde_json::json!({}), &[]), "format");
}

#[test]
fn an_array_not_aligned_to_its_element_size_is_refused() {
    let unaligned = vec![
        array("w", "F8_E4M3", &[1], vec![0x38]),
        array("f", "F32", &[1], f32s(&[1.0])),
    ];
    refused(&file(&unaligned, format(), &[]), "f: not aligned");
}

#[test]
fn spans_past_the_end_of_memory_are_refused_not_overflowed() {
    let one = vec![array("f", "F32", &[1], f32s(&[1.0]))];
    refused(
        &file(&one, format(), &[(0, [usize::MAX - 7, usize::MAX - 3])]),
        "starts at",
    );
    let huge = vec![
        array("a", "F8_E4M3", &[1 << 63], vec![]),
        array("b", "F8_E4M3", &[(1 << 63) - 1], vec![]),
    ];
    refused(
        &file(
            &huge,
            format(),
            &[(0, [0, 1 << 63]), (1, [1 << 63, usize::MAX])],
        ),
        "end at",
    );
}

#[test]
fn alignment_is_decided_where_the_array_lands_in_the_map() {
    // An F32 one byte into the data is aligned when the 8-byte length and the
    // header put the data 3 past a multiple of 4, and not when they put it 1 past.
    let both = || {
        vec![
            array("a", "F8_E4M3", &[1], vec![0x38]),
            array("f", "F32", &[1], f32s(&[2.5])),
        ]
    };
    let (_dir, r) = opened(&padded(&both(), format(), &[], 3));
    assert_eq!(r.unwrap().f32("f").unwrap().data, [2.5]);
    refused(&padded(&both(), format(), &[], 1), "f: not aligned");
}

#[test]
fn an_empty_array_may_share_its_start_with_the_next() {
    // runtime.py's save() orders by element size, then name: z [0, 0], then a [0, 2].
    let arrays = vec![
        array("z", "F32", &[0], vec![]),
        array("a", "F16", &[1], u16s(&[0x3c00])),
    ];
    let (_dir, r) = opened(&file(&arrays, format(), &[]));
    let r = r.unwrap();
    let z = r.f32("z").unwrap();
    assert_eq!((z.shape, z.data.len()), (&[0][..], 0));
    assert_eq!(r.f16("a").unwrap().data, [0x3c00]);
}
