use super::*;

/// [`TENSORS`] as a file would hold them, each value its index, under the branch's names.
fn tensors() -> BTreeMap<String, Tensor> {
    TENSORS
        .iter()
        .map(|(name, dims)| {
            let n = dims.iter().product::<usize>();
            (
                format!("{BRANCH}{name}"),
                Tensor {
                    dims: dims.to_vec(),
                    values: Values::F32((0..n).map(|i| i as f32).collect()),
                },
            )
        })
        .collect()
}

#[test]
fn the_branchs_tensors_are_read_by_name_in_the_tables_order() {
    let w = Weights::from_tensors(&tensors()).unwrap();
    for (name, dims) in TENSORS {
        let n = dims.iter().product::<usize>();
        assert_eq!(w.get(name).len(), n, "{name}");
        assert_eq!(w.get(name)[n - 1], (n - 1) as f32, "{name}");
    }
}

/// The other branch's tensors carry the same names under another prefix, and are not read in place of
/// this one's.
#[test]
fn a_missing_misshapen_or_mistyped_tensor_is_refused_by_name() {
    let name = "decoder.rnn.weight_hh";
    let key = format!("{BRANCH}{name}");
    let mut missing = tensors();
    let t = missing.remove(&key).unwrap();
    missing.insert(format!("If_0_else_branch__Inline_0__{name}"), t);
    let mut misshapen = tensors();
    misshapen.get_mut(&key).unwrap().dims = vec![128, 512];
    let mut mistyped = tensors();
    mistyped.get_mut(&key).unwrap().values = Values::F64(vec![0.0; 512 * 128]);
    for (case, ts) in [
        ("missing", missing),
        ("misshapen", misshapen),
        ("mistyped", mistyped),
    ] {
        let e = Weights::from_tensors(&ts).unwrap_err();
        assert!(e.contains(name), "{case}: {e}");
    }
}

/// A file with another hash is refused before it is read, naming the hash the kernel wants.
#[test]
fn a_file_with_another_hash_is_refused_naming_the_one_wanted() {
    let e = Weights::read(b"not silero").unwrap_err();
    assert!(e.contains(SHA256), "{e}");
}

/// The image's file is the one the kernel takes.
#[test]
fn the_pinned_hash_is_the_dockerfiles() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Dockerfile");
    let dockerfile = std::fs::read_to_string(path).unwrap();
    let pins: Vec<&str> = dockerfile
        .lines()
        .filter_map(|l| l.trim().strip_prefix("ARG SILERO_VAD_SHA256="))
        .collect();
    assert_eq!(pins, [SHA256]);
}
