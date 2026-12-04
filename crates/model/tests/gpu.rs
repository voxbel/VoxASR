//! The runtime file's views against the kernel trial's own extraction of the
//! same graphs (tools/cuda's layer_weights.py and greedy_weights.py), whose
//! parameters the trial's kernels were verified with. Behind the `gpu`
//! feature and run on a GPU machine after the package is built; the default
//! nextest profile filters this binary out, so CI builds it and never runs
//! it:
//!
//!     VOXASR_RUNTIME_FILE=<package>/runtime.safetensors VOXASR_TRIAL_PARAMS=<dir> \
//!         cargo nextest run -p voxasr-model --features gpu --profile gpu
//!
//! The trial's directory holds layer0/ and layer13/ (layer_weights.py
//! --layer L on the package's encoder-r1.fp8.s16.onnx) and greedy/
//! (greedy_weights.py on greedy-r1.onnx).
#![cfg(feature = "gpu")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use voxasr_model::runtime::Runtime;

fn env(name: &str) -> PathBuf {
    std::env::var_os(name)
        .unwrap_or_else(|| panic!("{name} is not set: the gpu feature's tests need it"))
        .into()
}

/// The trial's tools/blob.py directory.
struct Blob {
    dir: PathBuf,
    index: serde_json::Value,
}

impl Blob {
    fn open(dir: &Path) -> Self {
        let index =
            serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap();
        Self {
            dir: dir.to_path_buf(),
            index,
        }
    }

    fn keys(&self) -> Vec<String> {
        self.index["arrays"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect()
    }

    fn raw(&self, key: &str, dtype: &str) -> (Vec<usize>, Vec<u8>) {
        let a = &self.index["arrays"][key];
        assert_eq!(a["dtype"], dtype, "{key}");
        let shape = a["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        (
            shape,
            std::fs::read(self.dir.join(a["file"].as_str().unwrap())).unwrap(),
        )
    }

    fn f32(&self, key: &str) -> (Vec<usize>, Vec<f32>) {
        let (shape, b) = self.raw(key, "f32");
        (
            shape,
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }

    fn attr(&self, path: &[&str]) -> f64 {
        path.iter()
            .fold(&self.index["attrs"], |v, k| &v[*k])
            .as_f64()
            .unwrap()
    }
}

/// An IEEE half's value.
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    sign * match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn halves(r: &Runtime, name: &str) -> (Vec<usize>, Vec<f32>) {
    let v = r.f16(name).unwrap();
    (v.shape.to_vec(), v.data.iter().map(|&b| half(b)).collect())
}

fn joined_fp8(r: &Runtime, names: &[String]) -> (Vec<usize>, Vec<u8>) {
    let views: Vec<_> = names.iter().map(|n| r.fp8(n).unwrap()).collect();
    let rows = views.iter().map(|v| v.shape[0]).sum();
    (
        vec![rows, views[0].shape[1]],
        views.iter().flat_map(|v| v.data.iter().copied()).collect(),
    )
}

fn joined_halves(r: &Runtime, names: &[String]) -> (Vec<usize>, Vec<f32>) {
    let parts: Vec<_> = names.iter().map(|n| halves(r, n)).collect();
    let data: Vec<f32> = parts.into_iter().flat_map(|(_, d)| d).collect();
    (vec![data.len()], data)
}

/// Equal shapes and elements, or a failure naming `what`, how many elements
/// differ and the first.
fn same<T: PartialEq + std::fmt::Debug>(
    what: &str,
    got: (Vec<usize>, Vec<T>),
    want: (Vec<usize>, Vec<T>),
) {
    assert_eq!(got.0, want.0, "{what}: shape");
    let differ: Vec<usize> = (0..got.1.len())
        .filter(|&i| got.1[i] != want.1[i])
        .collect();
    if let Some(&i) = differ.first() {
        panic!(
            "{what}: {} of {} elements differ, the first at {i}: {:?} against the trial's {:?}",
            differ.len(),
            got.1.len(),
            got.1[i],
            want.1[i]
        );
    }
}

const PRODUCTS: &[(&str, &[&str])] = &[
    ("q", &["self_attn.linear_q"]),
    ("kv", &["self_attn.linear_k", "self_attn.linear_v"]),
    ("out", &["self_attn.linear_out"]),
    ("pos", &["self_attn.linear_pos"]),
    ("ff1a", &["feed_forward1.linear1"]),
    ("ff1b", &["feed_forward1.linear2"]),
    ("pw1", &["conv.pointwise_conv1"]),
    ("pw2", &["conv.pointwise_conv2"]),
    ("ff2a", &["feed_forward2.linear1"]),
    ("ff2b", &["feed_forward2.linear2"]),
];
const NORMS: &[&str] = &[
    "norm_feed_forward1",
    "norm_self_att",
    "norm_conv",
    "conv_batch_norm",
    "norm_feed_forward2",
    "norm_out",
];

/// Layer `layer` of the trial's parameters against the file's, every
/// array and attribute the trial wrote.
fn layer(r: &Runtime, trial: &Blob, layer: usize) {
    let at = |s: &str| format!("layers.{layer}.{s}");
    let mut seen = Vec::new();
    for (key, parts) in PRODUCTS {
        let names: Vec<String> = parts.iter().map(|p| at(&format!("{p}.weight"))).collect();
        same(
            &format!("layer {layer} w{key}"),
            joined_fp8(r, &names),
            trial.raw(&format!("w{key}"), "u8"),
        );
        let scales: Vec<String> = parts.iter().map(|p| at(&format!("{p}.scale"))).collect();
        same(
            &format!("layer {layer} s{key}"),
            joined_halves(r, &scales),
            trial.f32(&format!("s{key}")),
        );
        seen.extend([format!("w{key}"), format!("s{key}")]);
    }
    for norm in NORMS {
        let name = norm.replace("conv_", "conv.");
        same(
            &format!("layer {layer} g_{norm}"),
            halves(r, &at(&format!("{name}.weight"))),
            trial.f32(&format!("g_{norm}")),
        );
        same(
            &format!("layer {layer} b_{norm}"),
            halves(r, &at(&format!("{name}.bias"))),
            trial.f32(&format!("b_{norm}")),
        );
        let eps = r.f32(&at(&format!("{name}.eps"))).unwrap();
        assert_eq!(
            f64::from(eps.data[0]),
            trial.attr(&["eps", norm]),
            "layer {layer} eps {norm}"
        );
        seen.extend([format!("g_{norm}"), format!("b_{norm}")]);
    }
    same(
        &format!("layer {layer} wdw"),
        halves(r, &at("conv.depthwise_conv.weight")),
        trial.f32("wdw"),
    );
    same(
        &format!("layer {layer} bias_u"),
        halves(r, &at("self_attn.pos_bias_u")),
        trial.f32("bias_u"),
    );
    same(
        &format!("layer {layer} bias_v"),
        halves(r, &at("self_attn.pos_bias_v")),
        trial.f32("bias_v"),
    );
    seen.extend(["wdw", "bias_u", "bias_v"].map(String::from));
    let mut left = trial.keys();
    left.retain(|k| !seen.contains(k));
    assert!(
        left.is_empty(),
        "layer {layer}: trial arrays not compared: {left:?}"
    );

    let scalar = |name: &str| f64::from(halves(r, name).1[0]);
    for (attr, name) in [
        ("div", "self_attn.div"),
        ("fill", "self_attn.fill"),
        ("fill_after", "self_attn.fill_after"),
        ("conv_fill", "conv.fill"),
        ("half_ff1", "feed_forward1.half"),
        ("half_ff2", "feed_forward2.half"),
    ] {
        assert_eq!(
            scalar(&at(name)),
            trial.attr(&[attr]),
            "layer {layer} {attr}"
        );
    }
    let roles = trial.index["attrs"]["scales"].as_object().unwrap();
    let renamed: BTreeMap<&str, String> = [
        (
            "x_in",
            if layer == 0 {
                "pre_out".to_owned()
            } else {
                format!("layers.{}.out", layer - 1)
            },
        ),
        ("x", at("att_in")),
        ("concat", at("kv_in")),
        ("pos_in", "pos".to_owned()),
    ]
    .into();
    for (role, value) in roles {
        let name = renamed
            .get(role.as_str())
            .cloned()
            .unwrap_or_else(|| at(role));
        assert_eq!(
            scalar(&format!("r1.{name}")),
            value.as_f64().unwrap(),
            "layer {layer} scale {role} as r1.{name}"
        );
    }
    assert_eq!(
        roles.len(),
        if layer == 23 { 24 } else { 25 },
        "layer {layer}: the trial's scales"
    );
}

#[test]
fn layers_0_and_13_equal_the_trials_parameters() {
    let r = Runtime::open(env("VOXASR_RUNTIME_FILE")).unwrap();
    let trial = env("VOXASR_TRIAL_PARAMS");
    for l in [0, 13] {
        layer(&r, &Blob::open(&trial.join(format!("layer{l}"))), l);
    }
}

#[test]
fn greedy_search_equals_the_trials_parameters() {
    let r = Runtime::open(env("VOXASR_RUNTIME_FILE")).unwrap();
    let trial = Blob::open(&env("VOXASR_TRIAL_PARAMS").join("greedy"));
    let f32s = |name: &str| {
        let v = r.f32(name).unwrap();
        (v.shape.to_vec(), v.data.to_vec())
    };
    for (key, name) in [
        ("enc_w", "joint.enc.weight"),
        ("enc_b", "joint.enc.bias"),
        ("pred_w", "joint.pred.weight"),
        ("pred_b", "joint.pred.bias"),
        ("out_w", "joint.out.weight"),
        ("out_b", "joint.out.bias"),
        ("embed", "decoder.embed.weight"),
        ("lstm1_w", "decoder.lstm.0.w"),
        ("lstm1_r", "decoder.lstm.0.r"),
        ("lstm2_w", "decoder.lstm.1.w"),
        ("lstm2_r", "decoder.lstm.1.r"),
    ] {
        same(&format!("{key} as {name}"), f32s(name), trial.f32(key));
    }
    // The trial summed each LSTM's two biases at extraction; the file keeps both.
    for (key, name) in [
        ("lstm1_b", "decoder.lstm.0.b"),
        ("lstm2_b", "decoder.lstm.1.b"),
    ] {
        let (_, b) = f32s(name);
        let (half, rest) = b.split_at(b.len() / 2);
        let summed: Vec<f32> = half.iter().zip(rest).map(|(a, c)| a + c).collect();
        same(
            &format!("{key} as {name}"),
            (vec![summed.len()], summed),
            trial.f32(key),
        );
    }
    assert_eq!(trial.keys().len(), 13);
}

/// Whether `name` is a lookahead's activation scale, `r<R>.<role>`.
fn is_scale(name: &str) -> bool {
    name.split_once('.').is_some_and(|(r, _)| {
        r.len() > 1 && r.starts_with('r') && r[1..].bytes().all(|b| b.is_ascii_digit())
    })
}

fn json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The rule's check (`calibration::scales`). On the package's fp32
/// graphs and the package's windows, ModelOpt 0.47.0's max calibration on the CPU
/// provider gives scales that calibration's rule on the fp32 graphs'
/// maxima, from the same provider, reproduces bit for bit, and its concat
/// elimination forms calibration's groups. The package's file, of ModelOpt's
/// entropy calibration, has one scale for each group; how far each of its
/// scales sits from max's is printed. tools/cuda/rule_check.sh makes RULE;
/// what it holds stays on the GPU machine:
///
///     VOXASR_RUNTIME_FILE=<package>/runtime.fp8.safetensors VOXASR_RULE=<dir> \
///         cargo nextest run -p voxasr-model --features gpu --profile gpu --run-ignored only \
///         -E 'test(probe_the_rule_)'
#[test]
#[ignore = "a probe: run it by name"]
fn probe_the_rule_on_the_fp32_graphs_maxima_gives_modelopts_max_scales() {
    let rule = env("VOXASR_RULE");
    let bits: BTreeMap<String, u32> = json(&rule.join("maxima.json"));
    let modelopt: BTreeMap<String, u16> = json(&rule.join("scales.json"));
    let groups: BTreeMap<String, Vec<Vec<String>>> = json(&rule.join("groups.json"));
    let maxima = bits
        .into_iter()
        .map(|(k, b)| (k, f32::from_bits(b)))
        .collect();
    let ours = voxasr_model::calibration::scales(&maxima).unwrap().0;
    assert_eq!(
        ours.keys().collect::<Vec<_>>(),
        modelopt.keys().collect::<Vec<_>>(),
        "the roles"
    );
    let differ: Vec<String> = modelopt
        .iter()
        .filter(|(k, v)| ours[*k] != **v)
        .map(|(k, &v)| format!("{k}: ModelOpt's {v:#06x}, the rule's {:#06x}", ours[k]))
        .collect();
    println!(
        "{} roles, {} equal to ModelOpt's max scales bit for bit",
        modelopt.len(),
        modelopt.len() - differ.len()
    );
    // ModelOpt's groups against calibration's, in every layer of every lookahead.
    let mut want: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    for name in ours.keys() {
        let (r, rest) = name.split_once('.').unwrap();
        let Some((layer, role)) = rest.rsplit_once('.') else {
            continue;
        };
        for g in voxasr_model::calibration::GROUPS
            .iter()
            .filter(|g| g[0] == role)
        {
            let mut members: Vec<String> = g.iter().map(|m| format!("{layer}.{m}")).collect();
            members.sort();
            want.entry(r[1..].to_owned()).or_default().push(members);
        }
    }
    for g in want.values_mut() {
        g.sort();
    }
    println!(
        "groups: {} in ModelOpt's graphs, {} in calibration's",
        groups.values().map(Vec::len).sum::<usize>(),
        want.values().map(Vec::len).sum::<usize>()
    );
    // The package's file: the same roles, one scale a group, and how far each
    // entropy scale sits from max's.
    let r = Runtime::open(env("VOXASR_RUNTIME_FILE")).unwrap();
    let today: BTreeMap<String, u16> = r
        .names()
        .filter(|n| is_scale(n))
        .map(|n| {
            let v = r.f16(n).unwrap();
            assert!(v.shape.is_empty(), "{n}: shape {:?}", v.shape);
            (n.to_owned(), v.data[0])
        })
        .collect();
    assert_eq!(
        today.keys().collect::<Vec<_>>(),
        ours.keys().collect::<Vec<_>>(),
        "the package's roles"
    );
    let split: Vec<String> = want
        .iter()
        .flat_map(|(right, gs)| gs.iter().map(move |g| (right, g)))
        .filter(|(right, g)| {
            g.iter()
                .map(|m| today[&format!("r{right}.{m}")])
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != 1
        })
        .map(|(right, g)| format!("r{right}: {g:?}"))
        .collect();
    let mut ratios: Vec<(f64, &String)> = today
        .iter()
        .map(|(k, &v)| (f64::from(half(v)) / f64::from(half(ours[k])), k))
        .collect();
    ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (q, k) in &ratios {
        println!("{k}: the package's entropy scale is {q:.4} of max's");
    }
    let below = ratios.iter().filter(|(q, _)| *q < 1.0).count();
    let above = ratios.iter().filter(|(q, _)| *q > 1.0).count();
    println!(
        "the package's against max's: {below} below, {} equal, {above} above; least {:.4}, median {:.4}",
        ratios.len() - below - above,
        ratios[0].0,
        ratios[ratios.len() / 2].0
    );
    assert!(differ.is_empty(), "{}", differ.join("\n"));
    assert_eq!(groups, want, "ModelOpt's groups by role, and calibration's");
    assert!(
        split.is_empty(),
        "groups the package's file scales apart: {split:?}"
    );
}
