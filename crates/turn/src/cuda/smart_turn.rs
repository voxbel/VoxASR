//! Smart Turn v3.2 on our own kernels and cuBLASLt's fp32 products: Whisper
//! Tiny's encoder, attention pooling and the classifier, as the released
//! graph runs them, on a CUDA stream of its own. Each ask's window and
//! Whisper's features are made on the CPU, as `crate::smart_turn` makes them.

#![allow(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use voxasr_backend_cuda::lt;
use voxasr_engine::scorer::{Ask, Scorer};
use voxasr_model::onnx::{self, Tensor, Values};

use super::Kernels;
use crate::Error;
use crate::features::{FRAMES, N_MELS, Whisper};
use crate::smart_turn::{BATCH, batched, warm_batches, window};

const SMART_TURN_CU: &str = include_str!("../../kernels/smart_turn.cu");
/// The attention kernel's queries a block and threads a query (QT and SPLIT).
const ATT_QUERIES: usize = 32;
const ATT_SPLIT: usize = 4;
/// 64^-0.25, as the graph scales queries and keys (its `val_63`).
const SCALE: f32 = 0.353_553_38;

/// The released file's SHA-256, as the Dockerfile pins it: the kernels
/// implement this graph alone, whose MatMul weights carry exporter-made names.
pub(crate) const SHA256: &str = "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be";

/// Width of the encoder.
pub const D: usize = 384;
pub const HEADS: usize = 6;
pub const HEAD: usize = 64;
pub const FF: usize = 1536;
pub(crate) const LAYERS: usize = 4;
/// The encoder's frames after the second convolution.
pub const T: usize = 400;
pub const POOL: usize = 256;

/// Each layer's MatMul weights, stored [in][out] by the graph: query, key,
/// value, output projection, fc1, fc2.
const LAYER_MATMULS: [[&str; 6]; LAYERS] = [
    ["val_17", "val_25", "val_32", "val_75", "val_79", "val_88"],
    [
        "val_92", "val_100", "val_107", "val_148", "val_152", "val_161",
    ],
    [
        "val_165", "val_173", "val_180", "val_221", "val_225", "val_234",
    ],
    [
        "val_238", "val_246", "val_253", "val_294", "val_298", "val_307",
    ],
];

/// A layer's six MatMul weights, as [`LAYER_MATMULS`] orders them.
pub fn layer_matmuls(layer: usize) -> [&'static str; 6] {
    LAYER_MATMULS[layer]
}

/// The initializers the kernels read, by name, with their shapes.
pub(crate) fn tensors() -> Vec<(String, Vec<usize>)> {
    let mut t: Vec<(String, Vec<usize>)> = vec![
        ("inner.encoder.conv1.weight".into(), vec![D, 80, 3]),
        ("inner.encoder.conv1.bias".into(), vec![D]),
        ("inner.encoder.conv2.weight".into(), vec![D, D, 3]),
        ("inner.encoder.conv2.bias".into(), vec![D]),
        ("inner.encoder.embed_positions.weight".into(), vec![T, D]),
    ];
    for (l, names) in LAYER_MATMULS.iter().enumerate() {
        let p = format!("inner.encoder.layers.{l}");
        for (name, shape) in names
            .iter()
            .zip([[D, D], [D, D], [D, D], [D, D], [D, FF], [FF, D]])
        {
            t.push(((*name).into(), shape.to_vec()));
        }
        for (part, n) in [
            ("self_attn.q_proj.bias", D),
            ("self_attn.v_proj.bias", D),
            ("self_attn.out_proj.bias", D),
            ("self_attn_layer_norm.weight", D),
            ("self_attn_layer_norm.bias", D),
            ("fc1.bias", FF),
            ("fc2.bias", D),
            ("final_layer_norm.weight", D),
            ("final_layer_norm.bias", D),
        ] {
            t.push((format!("{p}.{part}"), vec![n]));
        }
    }
    t.extend([
        ("inner.encoder.layer_norm.weight".into(), vec![D]),
        ("inner.encoder.layer_norm.bias".into(), vec![D]),
        ("val_311".into(), vec![D, POOL]),
        ("inner.pool_attention.0.bias".into(), vec![POOL]),
        ("val_313".into(), vec![POOL, 1]),
        ("inner.pool_attention.2.bias".into(), vec![1]),
        ("inner.classifier.0.weight".into(), vec![256, D]),
        ("inner.classifier.0.bias".into(), vec![256]),
        ("inner.classifier.1.weight".into(), vec![256]),
        ("inner.classifier.1.bias".into(), vec![256]),
        ("inner.classifier.4.weight".into(), vec![64, 256]),
        ("inner.classifier.4.bias".into(), vec![64]),
        ("inner.classifier.6.weight".into(), vec![1, 64]),
        ("inner.classifier.6.bias".into(), vec![1]),
    ]);
    t
}

/// The graph's initializers the kernels read, by name, as the file holds them.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights(BTreeMap<String, Vec<f32>>);

impl Weights {
    /// The weights of the released file whose bytes are `file`: its hash
    /// first, then each initializer by name, shape and type.
    pub fn read(file: &[u8]) -> Result<Self, String> {
        let got: String = Sha256::digest(file)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if got != SHA256 {
            return Err(format!(
                "SHA-256 {got}, not {SHA256}: the kernels run Smart Turn v3.2's released file alone"
            ));
        }
        Self::from_tensors(&onnx::tensors(file).map_err(|e| e.to_string())?)
    }

    /// The weights out of a file's tensors, each checked against [`tensors`].
    pub(crate) fn from_tensors(held: &BTreeMap<String, Tensor>) -> Result<Self, String> {
        tensors()
            .into_iter()
            .map(|(name, dims)| {
                let t = held
                    .get(&name)
                    .ok_or_else(|| format!("no initializer {name}"))?;
                if t.dims != dims {
                    return Err(format!("initializer {name} is {:?}, not {dims:?}", t.dims));
                }
                match &t.values {
                    Values::F32(v) => Ok((name, v.clone())),
                    _ => Err(format!(
                        "initializer {name} is of ONNX type {}, not float",
                        t.data_type()
                    )),
                }
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    /// Tensor `name` of [`tensors`].
    pub fn get(&self, name: &str) -> &[f32] {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("{name} is not one of Smart Turn's tensors"))
    }
}

/// A product of the model, by its weights' shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Which {
    Conv1,
    Conv2,
    Qkv,
    Out,
    Fc1,
    Fc2,
    Pool,
}

impl Which {
    /// m and k: the product's outputs and inputs a row.
    fn shape(self) -> (u64, u64) {
        let (m, k) = match self {
            Which::Conv1 => (D, N_MELS * 3),
            Which::Conv2 => (D, D * 3),
            Which::Qkv => (3 * D, D),
            Which::Out => (D, D),
            Which::Fc1 => (FF, D),
            Which::Fc2 => (D, FF),
            Which::Pool => (POOL, D),
        };
        (m as u64, k as u64)
    }

    /// Its rows for `n` windows.
    fn rows(self, n: usize) -> u64 {
        (n * if self == Which::Conv1 { FRAMES } else { T }) as u64
    }
}

/// One encoder layer's weights on the card, each product's [out][in].
struct Layer {
    qkv: CudaSlice<f32>,
    /// The query's bias, zeros for the key (it has none), the value's.
    qkv_b: CudaSlice<f32>,
    out: CudaSlice<f32>,
    out_b: CudaSlice<f32>,
    ln1: (CudaSlice<f32>, CudaSlice<f32>),
    fc1: CudaSlice<f32>,
    fc1_b: CudaSlice<f32>,
    fc2: CudaSlice<f32>,
    fc2_b: CudaSlice<f32>,
    ln2: (CudaSlice<f32>, CudaSlice<f32>),
}

struct Model {
    conv1: CudaSlice<f32>,
    conv1_b: CudaSlice<f32>,
    conv2: CudaSlice<f32>,
    conv2_b: CudaSlice<f32>,
    pos: CudaSlice<f32>,
    layers: Vec<Layer>,
    ln: (CudaSlice<f32>, CudaSlice<f32>),
    pool: CudaSlice<f32>,
    pool_b: CudaSlice<f32>,
    pool2: CudaSlice<f32>,
    pool2_b: f32,
    cls0: CudaSlice<f32>,
    cls0_b: CudaSlice<f32>,
    cls_ln: (CudaSlice<f32>, CudaSlice<f32>),
    cls4: CudaSlice<f32>,
    cls4_b: CudaSlice<f32>,
    cls6: CudaSlice<f32>,
    cls6_b: f32,
}

/// `m`, `rows` rows of `cols` row-major, as [cols][rows].
fn transposed(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| m[r * cols + c]))
        .collect()
}

impl Model {
    fn upload(w: &Weights, s: &Arc<CudaStream>) -> Result<Self, Error> {
        let up = |v: &[f32]| s.clone_htod(v).map_err(cuda);
        let get = |name: &str| up(w.get(name));
        let layers = (0..LAYERS)
            .map(|l| {
                let p = |part: &str| format!("inner.encoder.layers.{l}.{part}");
                let [q, k, v, o, f1, f2] = layer_matmuls(l);
                let mut qkv = transposed(w.get(q), D, D);
                qkv.extend(transposed(w.get(k), D, D));
                qkv.extend(transposed(w.get(v), D, D));
                let mut qkv_b = w.get(&p("self_attn.q_proj.bias")).to_vec();
                qkv_b.extend(std::iter::repeat_n(0.0, D));
                qkv_b.extend_from_slice(w.get(&p("self_attn.v_proj.bias")));
                Ok(Layer {
                    qkv: up(&qkv)?,
                    qkv_b: up(&qkv_b)?,
                    out: up(&transposed(w.get(o), D, D))?,
                    out_b: get(&p("self_attn.out_proj.bias"))?,
                    ln1: (
                        get(&p("self_attn_layer_norm.weight"))?,
                        get(&p("self_attn_layer_norm.bias"))?,
                    ),
                    fc1: up(&transposed(w.get(f1), D, FF))?,
                    fc1_b: get(&p("fc1.bias"))?,
                    fc2: up(&transposed(w.get(f2), FF, D))?,
                    fc2_b: get(&p("fc2.bias"))?,
                    ln2: (
                        get(&p("final_layer_norm.weight"))?,
                        get(&p("final_layer_norm.bias"))?,
                    ),
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            conv1: get("inner.encoder.conv1.weight")?,
            conv1_b: get("inner.encoder.conv1.bias")?,
            conv2: get("inner.encoder.conv2.weight")?,
            conv2_b: get("inner.encoder.conv2.bias")?,
            pos: get("inner.encoder.embed_positions.weight")?,
            layers,
            ln: (
                get("inner.encoder.layer_norm.weight")?,
                get("inner.encoder.layer_norm.bias")?,
            ),
            pool: up(&transposed(w.get("val_311"), D, POOL))?,
            pool_b: get("inner.pool_attention.0.bias")?,
            pool2: get("val_313")?,
            pool2_b: w.get("inner.pool_attention.2.bias")[0],
            cls0: get("inner.classifier.0.weight")?,
            cls0_b: get("inner.classifier.0.bias")?,
            cls_ln: (
                get("inner.classifier.1.weight")?,
                get("inner.classifier.1.bias")?,
            ),
            cls4: get("inner.classifier.4.weight")?,
            cls4_b: get("inner.classifier.4.bias")?,
            cls6: get("inner.classifier.6.weight")?,
            cls6_b: w.get("inner.classifier.6.bias")[0],
        })
    }
}

/// The device memory one batch of [`BATCH`] windows runs in, made at open.
struct Buffers {
    /// The windows' features, [window][mel][frame].
    feat: CudaSlice<f32>,
    /// The convolutions' columns, the query, key and value, fc1's output and
    /// the pooling's first product.
    big: CudaSlice<f32>,
    /// The first convolution's output; past it, `t` then `u`, each [window][T][D].
    tu: CudaSlice<f32>,
    /// The residual stream, [window][T][D].
    h: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    probs: CudaSlice<f32>,
    ws: CudaSlice<u8>,
}

/// Where a stage reads and writes, each [window][width].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Buf {
    Feat,
    Big,
    /// The first convolution's output, from `tu`'s start.
    G1,
    T,
    H,
    Pooled,
    Probs,
}

/// One stage of the model alone, for its check against float64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Features [80][800] to the first convolution with its GELU, [800][384].
    Conv1,
    /// [800][384] to the second convolution with its GELU, [400][384].
    Conv2,
    /// [400][384] plus the stored positions.
    Positions,
    /// Layer l's first norm, [400][384] to [400][384].
    Norm1(usize),
    /// Layer l's query, key and value with their biases, [400][384] to [400][1152].
    Qkv(usize),
    /// [400][1152] to the heads' outputs, [400][384].
    Attention(usize),
    /// The heads' outputs and the residual, [400][384] each, to the residual
    /// plus the output projection and its bias.
    Out(usize),
    Norm2(usize),
    /// [400][384] to fc1 with its bias and GELU, [400][1536].
    Fc1(usize),
    /// fc1's output and the residual to the residual plus fc2 and its bias.
    Fc2(usize),
    FinalNorm,
    /// The final norm's output, [400][384], to the pooled [384].
    Pool,
    /// The pooled [384] to the probability.
    Classifier,
}

impl Stage {
    /// Every stage, in the order the model runs them.
    pub fn all() -> Vec<Stage> {
        let mut out = vec![Stage::Conv1, Stage::Conv2, Stage::Positions];
        for l in 0..LAYERS {
            out.extend([
                Stage::Norm1(l),
                Stage::Qkv(l),
                Stage::Attention(l),
                Stage::Out(l),
                Stage::Norm2(l),
                Stage::Fc1(l),
                Stage::Fc2(l),
            ]);
        }
        out.extend([Stage::FinalNorm, Stage::Pool, Stage::Classifier]);
        out
    }

    /// What it reads and writes, a window's width of each.
    fn bufs(self) -> (Vec<(Buf, usize)>, (Buf, usize)) {
        let td = T * D;
        match self {
            Stage::Conv1 => (vec![(Buf::Feat, N_MELS * FRAMES)], (Buf::G1, FRAMES * D)),
            Stage::Conv2 => (vec![(Buf::G1, FRAMES * D)], (Buf::H, td)),
            Stage::Positions => (vec![(Buf::H, td)], (Buf::H, td)),
            Stage::Norm1(_) | Stage::Norm2(_) | Stage::FinalNorm => {
                (vec![(Buf::H, td)], (Buf::T, td))
            }
            Stage::Qkv(_) => (vec![(Buf::T, td)], (Buf::Big, 3 * td)),
            Stage::Attention(_) => (vec![(Buf::Big, 3 * td)], (Buf::T, td)),
            Stage::Out(_) => (vec![(Buf::T, td), (Buf::H, td)], (Buf::H, td)),
            Stage::Fc1(_) => (vec![(Buf::T, td)], (Buf::Big, T * FF)),
            Stage::Fc2(_) => (vec![(Buf::Big, T * FF), (Buf::H, td)], (Buf::H, td)),
            Stage::Pool => (vec![(Buf::T, td)], (Buf::Pooled, D)),
            Stage::Classifier => (vec![(Buf::Pooled, D)], (Buf::Probs, 1)),
        }
    }

    /// Its input's width, a window: its inputs one after another.
    pub fn input_width(self) -> usize {
        self.bufs().0.iter().map(|(_, w)| w).sum()
    }

    pub fn output_width(self) -> usize {
        self.bufs().1.1
    }
}

struct Functions {
    im2col1: CudaFunction,
    im2col2: CudaFunction,
    bias_gelu: CudaFunction,
    add_bias: CudaFunction,
    add_positions: CudaFunction,
    residual: CudaFunction,
    layer_norm: CudaFunction,
    attention: CudaFunction,
    pool: CudaFunction,
    classify: CudaFunction,
}

fn cuda<E: std::fmt::Display>(e: E) -> Error {
    Error::Cuda(e.to_string())
}

/// Blocks of 256 threads over `total` elements, a grid-stride loop past 64K blocks.
fn flat(total: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (total.div_ceil(256).clamp(1, 65_535) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn blocks(x: usize, y: usize, z: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, z as u32),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub struct SmartTurn {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    handle: lt::Handle,
    k: Functions,
    m: Model,
    b: Buffers,
    /// Each product's algorithm for each batch size, picked at its first run there.
    products: HashMap<(Which, usize), lt::Product>,
    whisper: Whisper,
}

impl SmartTurn {
    /// The released `smart-turn-v3.2-gpu.onnx` at `path`, its weights and one
    /// batch's memory on `ctx`'s card, on a stream of its own, its kernels
    /// compiled from and kept as `kernels` says.
    pub fn open(path: &Path, ctx: Arc<CudaContext>, kernels: &Kernels) -> Result<Self, Error> {
        let file = std::fs::read(path)
            .map_err(|e| Error::Model(path.display().to_string(), e.to_string()))?;
        let w = Weights::read(&file).map_err(|e| Error::Model(path.display().to_string(), e))?;
        ctx.bind_to_thread().map_err(cuda)?;
        let stream = ctx.new_stream().map_err(cuda)?;
        let m = Model::upload(&w, &stream)?;
        let f32s = |n: usize| stream.alloc_zeros::<f32>(n).map_err(cuda);
        let b = Buffers {
            feat: f32s(BATCH * N_MELS * FRAMES)?,
            big: f32s(BATCH * T * FF)?,
            tu: f32s(BATCH * FRAMES * D)?,
            h: f32s(BATCH * T * D)?,
            pooled: f32s(BATCH * D)?,
            probs: f32s(BATCH)?,
            ws: stream
                .alloc_zeros::<u8>(voxasr_backend_cuda::WORKSPACE)
                .map_err(cuda)?,
        };
        let module = voxasr_backend_cuda::module_in(
            &ctx,
            "smart_turn.cu",
            SMART_TURN_CU,
            &kernels.include,
            &kernels.cache,
        )
        .map_err(cuda)?;
        let f = |name: &str| module.load_function(name).map_err(cuda);
        let k = Functions {
            im2col1: f("im2col1")?,
            im2col2: f("im2col2")?,
            bias_gelu: f("bias_gelu")?,
            add_bias: f("add_bias")?,
            add_positions: f("add_positions")?,
            residual: f("residual")?,
            layer_norm: f("layer_norm")?,
            attention: f("attention")?,
            pool: f("pool")?,
            classify: f("classify")?,
        };
        Ok(Self {
            ctx,
            stream,
            handle: lt::Handle::new().map_err(cuda)?,
            k,
            m,
            b,
            products: HashMap::new(),
            whisper: Whisper::new(),
        })
    }

    /// The bytes of device memory it holds: the weights and one batch's buffers.
    pub fn device_bytes(&self) -> usize {
        let m = &self.m;
        let mut floats = [
            &m.conv1,
            &m.conv1_b,
            &m.conv2,
            &m.conv2_b,
            &m.pos,
            &m.ln.0,
            &m.ln.1,
            &m.pool,
            &m.pool_b,
            &m.pool2,
            &m.cls0,
            &m.cls0_b,
            &m.cls_ln.0,
            &m.cls_ln.1,
            &m.cls4,
            &m.cls4_b,
            &m.cls6,
        ]
        .iter()
        .map(|s| s.len())
        .sum::<usize>();
        for l in &m.layers {
            floats += [
                &l.qkv, &l.qkv_b, &l.out, &l.out_b, &l.ln1.0, &l.ln1.1, &l.fc1, &l.fc1_b, &l.fc2,
                &l.fc2_b, &l.ln2.0, &l.ln2.1,
            ]
            .iter()
            .map(|s| s.len())
            .sum::<usize>();
        }
        let b = &self.b;
        floats +=
            b.feat.len() + b.big.len() + b.tu.len() + b.h.len() + b.pooled.len() + b.probs.len();
        4 * floats + b.ws.len()
    }

    /// The probability for each turn's audio, in order, in batches of at most [`BATCH`].
    pub fn probabilities(&mut self, turns: &[&[f32]]) -> Result<Vec<f32>, Error> {
        batched(turns, |batch| self.run(batch))
    }

    fn run(&mut self, turns: &[&[f32]]) -> Result<Vec<f32>, Error> {
        let n = turns.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let per = N_MELS * FRAMES;
        let mut input = vec![0.0f32; n * per];
        input
            .par_chunks_mut(per)
            .zip(turns.par_iter())
            .for_each(|(dst, audio)| dst.copy_from_slice(&self.whisper.log_mel(&window(audio))));
        self.features_run(&input)
    }

    /// One run over a batch's Whisper features, `[n][N_MELS][FRAMES]` with n at most
    /// [`BATCH`]: copied up, run, each window's probability down.
    pub fn features_run(&mut self, input: &[f32]) -> Result<Vec<f32>, Error> {
        let per = N_MELS * FRAMES;
        let n = input.len() / per;
        if input.len() != n * per || n > BATCH {
            return Err(Error::Model(
                "smart turn features".into(),
                format!(
                    "{} values, not whole windows of {N_MELS} x {FRAMES} at most {BATCH} of them",
                    input.len()
                ),
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ctx.bind_to_thread().map_err(cuda)?;
        let s = self.stream.clone();
        s.memcpy_htod(input, &mut self.b.feat.slice_mut(..n * per))
            .map_err(cuda)?;
        for stage in Stage::all() {
            self.stage_on(stage, n)?;
        }
        let mut p = vec![0.0f32; n];
        s.memcpy_dtoh(&self.b.probs.slice(..n), &mut p[..])
            .map_err(cuda)?;
        s.synchronize().map_err(cuda)?;
        Ok(p.into_iter().map(|v| v.clamp(0.0, 1.0)).collect())
    }

    /// `n` inputs of `stage`'s width through it alone, each its outputs.
    pub fn stage(&mut self, stage: Stage, inputs: &[f32]) -> Result<Vec<f32>, Error> {
        let width = stage.input_width();
        assert_eq!(inputs.len() % width, 0, "inputs of {width} each");
        let n = inputs.len() / width;
        assert!(n <= BATCH, "at most {BATCH} windows");
        self.ctx.bind_to_thread().map_err(cuda)?;
        let (ins, (out_buf, out_w)) = stage.bufs();
        let s = self.stream.clone();
        let mut at = 0;
        for (buf, w) in ins {
            let part: Vec<f32> = inputs
                .chunks_exact(width)
                .flat_map(|x| x[at..at + w].iter().copied())
                .collect();
            let (slice, off) = self.buf(buf);
            s.memcpy_htod(&part, &mut slice.slice_mut(off..off + n * w))
                .map_err(cuda)?;
            at += w;
        }
        self.stage_on(stage, n)?;
        let (slice, off) = self.buf(out_buf);
        let out = s
            .clone_dtoh(&slice.slice(off..off + n * out_w))
            .map_err(cuda)?;
        s.synchronize().map_err(cuda)?;
        Ok(out)
    }

    fn buf(&mut self, b: Buf) -> (&mut CudaSlice<f32>, usize) {
        let x = &mut self.b;
        match b {
            Buf::Feat => (&mut x.feat, 0),
            Buf::Big => (&mut x.big, 0),
            Buf::G1 | Buf::T => (&mut x.tu, 0),
            Buf::H => (&mut x.h, 0),
            Buf::Pooled => (&mut x.pooled, 0),
            Buf::Probs => (&mut x.probs, 0),
        }
    }

    /// D = X W for `which` at `n` windows, X and D device addresses: its algorithm picked at the size's first run.
    fn product(&mut self, which: Which, n: usize, w: u64, x: u64, d: u64) -> Result<(), Error> {
        let rows = which.rows(n);
        if !self.products.contains_key(&(which, n)) {
            let (m, k) = which.shape();
            let p = lt::Product::f32(
                &self.handle,
                &format!("smart-turn {which:?}"),
                m,
                k,
                rows,
                voxasr_backend_cuda::WORKSPACE,
            )
            .map_err(cuda)?;
            self.products.insert((which, n), p);
        }
        let p = &self.products[&(which, n)];
        let s = &self.stream;
        // SAFETY: w is the product's m x k weights, x holds `rows` rows of k and
        // d `rows` rows of m, all within buffers sized for BATCH windows, and the
        // workspace is WORKSPACE bytes, all alive as long as `self`.
        unsafe {
            p.run(
                &self.handle,
                rows,
                w,
                x,
                d,
                voxasr_backend_cuda::ptr(&self.b.ws, s),
                s.cu_stream() as _,
            )
            .map_err(cuda)
        }
    }

    /// Runs `stage` on the buffers as the model leaves them, for `n` windows.
    fn stage_on(&mut self, stage: Stage, n: usize) -> Result<(), Error> {
        let s = self.stream.clone();
        let p = |x: &CudaSlice<f32>| voxasr_backend_cuda::ptr(x, &s);
        let td = n * T * D;
        let u_at = (BATCH * T * D * 4) as u64;
        let (feat, big, tu, h) = (p(&self.b.feat), p(&self.b.big), p(&self.b.tu), p(&self.b.h));
        let (t_ptr, u_ptr) = (tu, tu + u_at);
        // SAFETY (every launch below): each kernel reads and writes within the
        // buffers made for BATCH windows, at n windows' sizes, and the weights its
        // arguments name, all alive as long as `self`.
        macro_rules! go {
            ($f:expr, $cfg:expr, $($a:expr),*) => {{
                let f = $f.clone();
                let mut l = s.launch_builder(&f);
                $(l.arg($a);)*
                unsafe { l.launch($cfg) }.map_err(cuda)?;
            }};
        }
        let ni = n as i32;
        match stage {
            Stage::Conv1 => {
                go!(
                    self.k.im2col1,
                    flat(n * FRAMES * N_MELS * 3),
                    &feat,
                    &big,
                    &ni
                );
                let w = p(&self.m.conv1);
                self.product(Which::Conv1, n, w, big, tu)?;
                let (rows, cols) = ((n * FRAMES) as u64, D as i32);
                go!(
                    self.k.bias_gelu,
                    flat(n * FRAMES * D),
                    &tu,
                    &self.m.conv1_b,
                    &rows,
                    &cols
                );
            }
            Stage::Conv2 => {
                go!(self.k.im2col2, flat(n * T * D * 3), &tu, &big, &ni);
                let w = p(&self.m.conv2);
                self.product(Which::Conv2, n, w, big, h)?;
                let (rows, cols) = ((n * T) as u64, D as i32);
                go!(
                    self.k.bias_gelu,
                    flat(td),
                    &h,
                    &self.m.conv2_b,
                    &rows,
                    &cols
                );
            }
            Stage::Positions => go!(self.k.add_positions, flat(td), &h, &self.m.pos, &ni),
            Stage::Norm1(l) | Stage::Norm2(l) => {
                let (w, b) = if matches!(stage, Stage::Norm1(_)) {
                    &self.m.layers[l].ln1
                } else {
                    &self.m.layers[l].ln2
                };
                let cols = D as i32;
                go!(
                    self.k.layer_norm,
                    blocks(n * T, 1, 1, 128),
                    &h,
                    &t_ptr,
                    w,
                    b,
                    &cols
                );
            }
            Stage::FinalNorm => {
                let (w, b) = &self.m.ln;
                let cols = D as i32;
                go!(
                    self.k.layer_norm,
                    blocks(n * T, 1, 1, 128),
                    &h,
                    &t_ptr,
                    w,
                    b,
                    &cols
                );
            }
            Stage::Qkv(l) => {
                let w = p(&self.m.layers[l].qkv);
                self.product(Which::Qkv, n, w, t_ptr, big)?;
                let (rows, cols) = ((n * T) as u64, (3 * D) as i32);
                go!(
                    self.k.add_bias,
                    flat(3 * td),
                    &big,
                    &self.m.layers[l].qkv_b,
                    &rows,
                    &cols
                );
            }
            Stage::Attention(_) => {
                let cfg = blocks(T.div_ceil(ATT_QUERIES), HEADS, n, ATT_QUERIES * ATT_SPLIT);
                go!(self.k.attention, cfg, &big, &t_ptr, &SCALE);
            }
            Stage::Out(l) => {
                let w = p(&self.m.layers[l].out);
                self.product(Which::Out, n, w, t_ptr, u_ptr)?;
                go!(
                    self.k.residual,
                    flat(td),
                    &h,
                    &u_ptr,
                    &self.m.layers[l].out_b,
                    &ni
                );
            }
            Stage::Fc1(l) => {
                let w = p(&self.m.layers[l].fc1);
                self.product(Which::Fc1, n, w, t_ptr, big)?;
                let (rows, cols) = ((n * T) as u64, FF as i32);
                go!(
                    self.k.bias_gelu,
                    flat(n * T * FF),
                    &big,
                    &self.m.layers[l].fc1_b,
                    &rows,
                    &cols
                );
            }
            Stage::Fc2(l) => {
                let w = p(&self.m.layers[l].fc2);
                self.product(Which::Fc2, n, w, big, u_ptr)?;
                go!(
                    self.k.residual,
                    flat(td),
                    &h,
                    &u_ptr,
                    &self.m.layers[l].fc2_b,
                    &ni
                );
            }
            Stage::Pool => {
                let w = p(&self.m.pool);
                self.product(Which::Pool, n, w, t_ptr, big)?;
                go!(
                    self.k.pool,
                    blocks(n, 1, 1, 512),
                    &t_ptr,
                    &big,
                    &self.m.pool_b,
                    &self.m.pool2,
                    &self.m.pool2_b,
                    &self.b.pooled
                );
            }
            Stage::Classifier => {
                let m = &self.m;
                go!(
                    self.k.classify,
                    blocks(n, 1, 1, 256),
                    &self.b.pooled,
                    &m.cls0,
                    &m.cls0_b,
                    &m.cls_ln.0,
                    &m.cls_ln.1,
                    &m.cls4,
                    &m.cls4_b,
                    &m.cls6,
                    &m.cls6_b,
                    &self.b.probs
                );
            }
        }
        Ok(())
    }
}

// SAFETY: the scorer moves to the engine's thread and is never shared (it is
// not Sync). Its cuBLASLt handle and descriptors are host objects any one
// thread may use, and its buffers belong to its context, which each call
// binds to the calling thread before any work.
unsafe impl Send for SmartTurn {}

impl Scorer for SmartTurn {
    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        for b in warm_batches(sizes) {
            let silence = vec![0.0f32; 16_000];
            let turns: Vec<&[f32]> = (0..b).map(|_| &silence[..]).collect();
            self.run(&turns)
                .map_err(|e| format!("smart-turn at {b}: {e}"))?;
        }
        Ok(())
    }

    fn score(&mut self, asked: &[Ask]) -> Vec<f32> {
        let turns: Vec<&[f32]> = asked.iter().map(|a| a.audio.as_slice()).collect();
        self.probabilities(&turns).unwrap_or_else(|e| {
            // No turn ends on a failed run: each still ends at its timeout.
            tracing::error!(error = %e, asks = asked.len(), "smart-turn scoring failed");
            vec![0.0; asked.len()]
        })
    }
}

#[cfg(test)]
mod tests;
