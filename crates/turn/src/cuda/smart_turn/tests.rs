use super::*;

/// [`tensors`] as the file would hold them, each value its index.
fn held() -> BTreeMap<String, Tensor> {
    tensors()
        .into_iter()
        .map(|(name, dims)| {
            let n = dims.iter().product::<usize>();
            (
                name,
                Tensor {
                    dims,
                    values: Values::F32((0..n).map(|i| i as f32).collect()),
                },
            )
        })
        .collect()
}

/// The classifier, encoder, pooling and every layer's exporter-named MatMul weights: 8,000,386 values: the
/// released graph's initializers less its one-value constants.
#[test]
fn the_initializers_are_read_by_name() {
    let w = Weights::from_tensors(&held()).unwrap();
    for (name, dims) in tensors() {
        let n = dims.iter().product::<usize>();
        assert_eq!(w.get(&name).len(), n, "{name}");
        assert_eq!(w.get(&name)[n - 1], (n - 1) as f32, "{name}");
    }
    let total: usize = tensors()
        .iter()
        .map(|(_, d)| d.iter().product::<usize>())
        .sum();
    assert_eq!(total, 8_000_386);
}

#[test]
fn a_missing_misshapen_or_mistyped_tensor_is_refused_by_name() {
    let name = layer_matmuls(2)[1];
    let mut missing = held();
    missing.remove(name);
    let mut misshapen = held();
    misshapen.get_mut(name).unwrap().dims = vec![D / 2, 2 * D];
    let mut mistyped = held();
    mistyped.get_mut(name).unwrap().values = Values::F64(vec![0.0; D * D]);
    for (case, ts) in [
        ("missing", missing),
        ("misshapen", misshapen),
        ("mistyped", mistyped),
    ] {
        let e = Weights::from_tensors(&ts).unwrap_err();
        assert!(e.contains(name), "{case}: {e}");
    }
}

/// A file with another hash is refused before it is read, naming the hash the kernels want.
#[test]
fn a_file_with_another_hash_is_refused_naming_the_one_wanted() {
    let e = Weights::read(b"not smart turn").unwrap_err();
    assert!(e.contains(SHA256), "{e}");
}

/// The image's file is the one the kernels take.
#[test]
fn the_pinned_hash_is_the_dockerfiles() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Dockerfile");
    let dockerfile = std::fs::read_to_string(path).unwrap();
    let pins: Vec<&str> = dockerfile
        .lines()
        .filter_map(|l| l.trim().strip_prefix("ARG SMART_TURN_SHA256="))
        .collect();
    assert_eq!(pins, [SHA256]);
}
