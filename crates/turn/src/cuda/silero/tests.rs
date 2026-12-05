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

fn frames(streams: &[u64]) -> Vec<Frame> {
    streams
        .iter()
        .map(|&stream| Frame {
            stream,
            audio: vec![0.0; FRAME],
        })
        .collect()
}

/// A call's frames run stream by stream, each stream's in its order, the streams in the order their first
/// frames came; `order` maps each frame of the launch back to its place in the call.
#[test]
fn a_calls_frames_run_stream_by_stream_in_their_order() {
    let mut slots = Slots::new(4);
    let call = Call::plan(&mut slots, &frames(&[2, 1, 2, 3, 1]));
    assert_eq!(call.lanes, [[0, 0, 2], [1, 2, 2], [2, 4, 1]]);
    assert_eq!(call.order, [0, 2, 1, 4, 3]);
    assert!(call.refused.is_empty());
}

/// A stream with no slot left is heard as silence and takes no other stream's; the streams holding slots
/// keep theirs.
#[test]
fn a_stream_past_the_slots_is_refused_and_takes_none() {
    let mut slots = Slots::new(1);
    let call = Call::plan(&mut slots, &frames(&[7, 8, 7]));
    assert_eq!(call.lanes, [[0, 0, 2]]);
    assert_eq!(call.order, [0, 2]);
    assert_eq!(call.refused, [8]);
    let call = Call::plan(&mut slots, &frames(&[8, 7]));
    assert_eq!(call.lanes, [[0, 0, 1]]);
    assert_eq!(call.order, [1]);
    assert_eq!(call.refused, [8]);
}

/// Before the detector warms it has no slots: every stream is refused.
#[test]
fn before_a_warm_every_stream_is_refused() {
    let call = Call::plan(&mut Slots::default(), &frames(&[1, 2, 1]));
    assert!(call.lanes.is_empty() && call.order.is_empty());
    assert_eq!(call.refused, [1, 2]);
}

/// `forget` frees a stream's slot for the next stream; a stream id seen again takes a slot afresh.
#[test]
fn forget_frees_the_slot() {
    let mut slots = Slots::new(1);
    assert_eq!(slots.get(7), Some(0));
    assert_eq!(slots.get(8), None);
    assert_eq!(slots.forget(7), Some(0));
    assert_eq!(slots.forget(7), None);
    assert_eq!(slots.get(8), Some(0));
    assert_eq!(slots.forget(8), Some(0));
    assert_eq!(slots.get(7), Some(0));
}
