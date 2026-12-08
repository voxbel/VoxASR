// Ports inworld-voice-isolation 1.0.0's model.py and streaming.py: see src/isolator/NOTICE.
//! The whole isolator over many streams in one batch: the analysis, the band encoders, the seven blocks over
//! every stream's main lane and, for those in a crossfade, its second lane, the decoder, the blend, the
//! read-ahead, the correction and the overlap-add, each stream released as the package's `streaming.Stream`
//! releases it, 2 frames a tick. A stream's state is a row of the slabs, from its join to its leave.

use std::collections::HashMap;

use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaGraph, CudaSlice, DeviceRepr, ValidAsZeroBits};

use super::batch::{Member, Rows, bucket, keys, plan, tables};
use super::fir;
use super::run::{
    Attention, Band, Blend, Dev, Fp8Slab, Hist, Hist8, History, LaneRef, MambaBlock, Scratch,
    StreamRef,
};
use super::stream::{
    COMPONENTS, DEC_OUT, ENC_IN, FADE_SLOTS, FRAMES, LOOKAHEAD, MAIN_SLOTS, MOST_FRAMES, Phases,
    band_components, computable, dft_matrix, hann, idft_matrix, released, step_blocks,
};
use super::weights::{Weights, bf16, bf16_to_f32};
use super::{
    BANDS, BINS, BLOCKS, CONV, HEAD, HEADS, HOP, INNER, N_FFT, STATE, WIDTH, is_attention,
};
use crate::{Res, WORKSPACE, lt, ptr};

type B16 = CudaSlice<u16>;
type F32 = CudaSlice<f32>;

/// The rings, a row each: input samples, and the overlap-add and its envelope (powers of two).
const AUDIO_RING: usize = 8192;
const OLA_RING: usize = 8192;
/// Spectra and decoder outputs kept a row: the read-ahead's frames and the step's.
const RING_FRAMES: usize = 4;

/// A stream's spectrum and decoder-output rings, in frames: a step's frames and the LOOKAHEAD before them.
fn ring_frames(frames: usize) -> usize {
    if frames > FRAMES {
        2 * RING_FRAMES
    } else {
        RING_FRAMES
    }
}
/// The decoder's raw output per frame: 4 values a bin.
const RAW: usize = 4 * BINS;
/// A tick's samples: FRAMES hops.
pub const TICK: usize = FRAMES * HOP;

/// The most 48 kHz samples a stream releases in one tick: a step's frames' hops.
fn release_per(frames: usize) -> usize {
    frames * HOP
}
/// The same at 16 kHz, and the most 16 kHz outputs a tick hands back.
pub const TICK16: usize = TICK / fir::FACTOR;
const OUT16: usize = TICK16 + 1;

/// The most 16 kHz outputs a stream hands back in one tick: a step's release over the FIR's factor, and one.
fn out16(frames: usize) -> usize {
    (frames / FRAMES) * (OUT16 - 1) + 1
}
/// A stream's 16 kHz input and released 48 kHz output, each a ring the FIRs read their tails from.
const IN16_RING: usize = 4096;
const REL_RING: usize = 4096;

/// How a stream runs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// The package's windows (600 frames, a 200-frame crossfade); without them, a plain stream of at most
    /// MAIN_SLOTS frames.
    pub windows: bool,
    /// The convolutions' taps and bias in fp32, not the package's bf16 cast (Mamba.forward casts them to the
    /// history's dtype): for the comparison only.
    pub conv_fp32: bool,
    /// The decoder's condition exact (float64, then fp32), not the package's autocast in bf16: for the
    /// comparison only.
    pub condition_exact: bool,
    /// The attention history's precision: FP8 unless a run asks for bf16.
    pub history: Precision,
    /// Frames a step: 4 every second tick unless a run asks for 2 every tick.
    pub frames: Frames,
}

/// Frames a step: 2 on every 20 ms tick, or 4 on every second tick, each stream on the ticks of its phase (its
/// first tick's parity, within stream::PHASE_MARGIN of even), as the package's block_frames = 4.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Frames {
    Two,
    #[default]
    Four,
}

impl Frames {
    pub fn count(self) -> usize {
        match self {
            Self::Two => FRAMES,
            Self::Four => MOST_FRAMES,
        }
    }
}

impl std::str::FromStr for Frames {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "2" => Ok(Self::Two),
            "4" => Ok(Self::Four),
            _ => Err(format!("frames a step are 2 or 4, not {s}")),
        }
    }
}

/// The attention history's precision: bf16, or FP8 E4M3 with a scale a head and frame as
/// src/isolator/fp8.rs stores it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    #[default]
    Fp8,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }
}

impl std::str::FromStr for Precision {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            _ => Err(format!("a history is bf16 or fp8, not {s}")),
        }
    }
}

pub enum Block {
    Attention(Box<Attention>),
    Mamba(Box<MambaBlock>),
}

/// The checkpoint on the device, every product pinned.
pub struct Model {
    pub dev: Dev,
    pub options: Options,
    /// The most streams a batch of this model holds.
    pub streams: usize,
    bands: CudaSlice<Band>,
    dft: F32,
    idft: F32,
    w2: F32,
    dft_p: lt::Product,
    idft_p: lt::Product,
    enc_g: F32,
    enc_b: F32,
    enc_w: B16,
    /// Read by its product, through the descriptor's bias pointer.
    _enc_bias: B16,
    enc_p: lt::Product,
    band_emb: F32,
    look: F32,
    pub blocks: Vec<Block>,
    scale1: F32,
    shift: F32,
    head_g: F32,
    head_b: F32,
    h1_w: B16,
    /// Read by its product, through the descriptor's bias pointer.
    _h1_bias: B16,
    h1_p: lt::Product,
    h2_w: B16,
    /// Read by its product, through the descriptor's bias pointer.
    _h2_bias: B16,
    h2_p: lt::Product,
    /// The resampling prototype in fp32 (fir.rs).
    fir: F32,
}

fn f32s<'a>(w: &'a Weights, name: &str) -> Res<&'a [f32]> {
    Ok(&w
        .f32
        .get(name)
        .ok_or_else(|| format!("no fp32 tensor {name}"))?
        .1)
}

fn b16s<'a>(w: &'a Weights, name: &str) -> Res<(&'a [usize], &'a [u16])> {
    let (s, v) = w
        .bf16
        .get(name)
        .ok_or_else(|| format!("no bf16 tensor {name}"))?;
    Ok((s, v))
}

/// `rows` rows of `cols` values each, every row padded with zeros to `to`.
fn pad<T: Copy + Default>(v: &[T], rows: usize, cols: usize, to: usize) -> Vec<T> {
    let mut out = vec![T::default(); rows * to];
    for r in 0..rows {
        out[r * to..][..cols].copy_from_slice(&v[r * cols..][..cols]);
    }
    out
}

/// Every row count `per` rows a unit runs at, for 1 to `most` units and the frames a step at `frames` (1 or 2; or 1
/// to 4).
pub fn counts(per: usize, most: usize, frames: usize) -> Vec<u64> {
    let each: Vec<usize> = if frames > FRAMES {
        (1..=frames).collect()
    } else {
        vec![1, FRAMES]
    };
    let mut c: Vec<u64> = (1..=most)
        .flat_map(|n| each.iter().map(move |&k| n * per * k))
        .map(|r| r as u64)
        .collect();
    c.sort_unstable();
    c.dedup();
    c
}

impl Model {
    /// The checkpoint on the device for batches of at most `streams` streams, every product pinned to one
    /// algorithm at every row count such a batch runs.
    pub fn new(dev: Dev, w: &Weights, options: Options, streams: usize) -> Res<Self> {
        let comps = band_components();
        let bands: Vec<Band> = comps
            .iter()
            .map(|&(first, count)| Band {
                first: first as i32,
                count: count as i32,
            })
            .collect();
        let (mut enc_g, mut enc_b, mut enc_w, mut enc_bias) = (vec![], vec![], vec![], vec![]);
        let (mut head_g, mut head_b, mut h1_w, mut h1_bias, mut h2_w, mut h2_bias) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for (b, &(_, count)) in comps.iter().enumerate() {
            let e = format!("encoders.{b}");
            enc_g.extend(pad(f32s(w, &format!("{e}.0.weight"))?, 1, count, ENC_IN));
            enc_b.extend(pad(f32s(w, &format!("{e}.0.bias"))?, 1, count, ENC_IN));
            let (shape, v) = b16s(w, &format!("{e}.1.weight"))?;
            if shape != [WIDTH, count] {
                return Err(format!("{e}.1.weight is {shape:?}").into());
            }
            enc_w.extend(pad(v, WIDTH, count, ENC_IN));
            enc_bias.extend(f32s(w, &format!("{e}.1.bias"))?.iter().map(|&x| bf16(x)));
            let h = format!("denoise_decoder.heads.{b}");
            head_g.extend_from_slice(f32s(w, &format!("{h}.0.weight"))?);
            head_b.extend_from_slice(f32s(w, &format!("{h}.0.bias"))?);
            h1_w.extend_from_slice(b16s(w, &format!("{h}.1.weight"))?.1);
            h1_bias.extend(f32s(w, &format!("{h}.1.bias"))?.iter().map(|&x| bf16(x)));
            let (shape, v) = b16s(w, &format!("{h}.3.weight"))?;
            let outs = 2 * count;
            if shape != [outs, WIDTH] {
                return Err(format!("{h}.3.weight is {shape:?}").into());
            }
            let mut padded = v.to_vec();
            padded.resize(DEC_OUT * WIDTH, 0);
            h2_w.extend(padded);
            let mut bias: Vec<u16> = f32s(w, &format!("{h}.3.bias"))?
                .iter()
                .map(|&x| bf16(x))
                .collect();
            bias.resize(DEC_OUT, 0);
            h2_bias.extend(bias);
        }
        let (scale1, shift) = condition(w, !options.condition_exact)?;
        // Token rows: every lane's 46 bands, up to both lanes of every stream; stream rows likewise.
        let frames = options.frames.count();
        let lanes_tokens = counts(BANDS, 2 * streams, frames);
        let look = f32s(w, "lookahead_embedding.weight")?[WIDTH..2 * WIDTH].to_vec();
        let mut blocks = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            blocks.push(if is_attention(i) {
                Block::Attention(Box::new(Attention::new(&dev, w, i, &lanes_tokens)?))
            } else {
                let mut b = MambaBlock::new(&dev, w, i, &lanes_tokens)?;
                if !options.conv_fp32 {
                    let at = format!("blocks.{i}");
                    for (m, name) in [
                        (&mut b.time, "time_mamba.forward_blocks"),
                        (&mut b.fwd, "freq_mamba.forward_blocks"),
                        (&mut b.bwd, "freq_mamba.backward_blocks"),
                    ] {
                        let rounded = |n: &str| -> Res<Vec<f32>> {
                            Ok(f32s(w, &format!("{at}.{name}.conv1d.{n}"))?
                                .iter()
                                .map(|&x| bf16_to_f32(bf16(x)))
                                .collect())
                        };
                        m.conv_w = dev.up(&rounded("weight")?)?;
                        m.conv_b = dev.up(&rounded("bias")?)?;
                    }
                }
                Block::Mamba(Box::new(b))
            });
        }
        let h = &dev.handle;
        let stream_rows = counts(1, streams, frames);
        let lane_rows = counts(1, 2 * streams, frames);
        let top = |c: &[u64]| *c.last().expect("a row count");
        let dft_p = lt::pin_every(h, &stream_rows, |choice| {
            lt::Product::f32_candidate(
                h,
                "dft",
                COMPONENTS as u64,
                N_FFT as u64,
                top(&stream_rows),
                WORKSPACE,
                choice,
                lt::SERVED,
            )
        })?;
        let idft_p = lt::pin_every(h, &stream_rows, |choice| {
            lt::Product::f32_candidate(
                h,
                "inverse dft",
                N_FFT as u64,
                COMPONENTS as u64,
                top(&stream_rows),
                WORKSPACE,
                choice,
                lt::SERVED,
            )
        })?;
        let up16 = |v: &[u16]| dev.up(v);
        let (enc_bias, h1_bias, h2_bias) = (up16(&enc_bias)?, up16(&h1_bias)?, up16(&h2_bias)?);
        let batched = |what: &'static str, m: usize, k: usize, rows: &[u64], bias: &B16| {
            let b = lt::Bias::Bf16(ptr(bias, &dev.stream));
            lt::pin_every(h, rows, |choice| {
                lt::Product::bf16_candidate(
                    h,
                    what,
                    m as u64,
                    k as u64,
                    top(rows),
                    b,
                    lt::Out::Bf16,
                    BANDS as u32,
                    WORKSPACE,
                    choice,
                    lt::SERVED,
                )
            })
        };
        let enc_p = batched("encoder", WIDTH, ENC_IN, &stream_rows, &enc_bias)?;
        let h1_p = batched("decoder head", WIDTH, WIDTH, &lane_rows, &h1_bias)?;
        let h2_p = batched("decoder out", DEC_OUT, WIDTH, &lane_rows, &h2_bias)?;
        let w2: Vec<f32> = hann()
            .iter()
            .map(|&v| {
                let v = v as f32;
                v * v
            })
            .collect();
        Ok(Self {
            bands: dev.up(&bands)?,
            dft: dev.up(&dft_matrix())?,
            idft: dev.up(&idft_matrix())?,
            w2: dev.up(&w2)?,
            dft_p,
            idft_p,
            enc_g: dev.up(&enc_g)?,
            enc_b: dev.up(&enc_b)?,
            enc_w: up16(&enc_w)?,
            _enc_bias: enc_bias,
            enc_p,
            band_emb: dev.up(f32s(w, "band_embedding")?)?,
            look: dev.up(&look)?,
            blocks,
            scale1: dev.up(&scale1)?,
            shift: dev.up(&shift)?,
            head_g: dev.up(&head_g)?,
            head_b: dev.up(&head_b)?,
            h1_w: up16(&h1_w)?,
            _h1_bias: h1_bias,
            h1_p,
            h2_w: up16(&h2_w)?,
            _h2_bias: h2_bias,
            fir: dev.up(&fir::taps_f32())?,
            h2_p,
            options,
            streams,
            dev,
        })
    }

    /// D = X W at `rows` rows, by the product's pinned algorithm.
    fn product<A, B, C>(
        &self,
        p: &lt::Product,
        w: &CudaSlice<A>,
        x: &CudaSlice<B>,
        d: &mut CudaSlice<C>,
        rows: usize,
    ) -> Res<()> {
        let s = &self.dev.stream;
        // SAFETY: w, x and d hold the product's operands at `rows` rows, all on this stream; ws is WORKSPACE bytes.
        unsafe {
            p.run(
                &self.dev.handle,
                rows as u64,
                ptr(w, s),
                ptr(x, s),
                ptr(d, s),
                ptr(&self.dev.ws, s),
                s.cu_stream() as _,
            )?
        };
        Ok(())
    }
}

/// The decoder's fixed scale and shift, its condition layer at the controls [1, 0]: 1 + scale and the shift, exact
/// (float64, then fp32), or (`as_package`) as the package's autocast computes them, the layer in bf16 and 1 +
/// scale rounded to bf16.
fn condition(w: &Weights, as_package: bool) -> Res<(Vec<f32>, Vec<f32>)> {
    let (cw, cb) = (
        f32s(w, "denoise_decoder.condition.weight")?,
        f32s(w, "denoise_decoder.condition.bias")?,
    );
    let r = |x: f32| bf16_to_f32(bf16(x));
    let v: Vec<f64> = (0..2 * WIDTH)
        .map(|j| {
            if as_package {
                f64::from(r(r(cw[2 * j]) + r(cb[j])))
            } else {
                f64::from(cw[2 * j]) + f64::from(cb[j])
            }
        })
        .collect();
    let scale1 = v[..WIDTH]
        .iter()
        .map(|&s| {
            if as_package {
                r((1.0 + s) as f32)
            } else {
                (1.0 + s) as f32
            }
        })
        .collect();
    let shift = v[WIDTH..].iter().map(|&s| s as f32).collect();
    Ok((scale1, shift))
}

/// What a one-stream batch records at the steps that start at `at`: each stage's tensors, for the checks.
#[derive(Default)]
pub struct Record {
    pub at: Vec<u64>,
    pub tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

/// A stream's counts: samples pushed, frames computed and synthesized, samples released.
#[derive(Clone, Copy, Debug, Default)]
struct Meta {
    total: u64,
    frames: u64,
    emitted: u64,
    released: u64,
    /// At 16 kHz: the samples pushed, and the outputs handed back.
    total16: u64,
    emitted16: u64,
    /// The ticks it steps on at 4 frames a step: those of this parity.
    phase: u64,
    /// The frames its last synthesis took.
    synthesized: usize,
    /// The blocks it has stepped: a block reads its history once.
    blocks: u64,
}

/// Each row's size in a slab of `rows` rows.
fn slab<T: DeviceRepr + ValidAsZeroBits>(d: &Dev, rows: usize, per: usize) -> Res<CudaSlice<T>> {
    d.zeros(rows * per)
}

const MAIN: usize = BANDS * HEADS * MAIN_SLOTS * HEAD;
const FADE: usize = BANDS * HEADS * FADE_SLOTS * HEAD;
const TAIL: usize = BANDS * INNER * (CONV - 1);
const MSTATE: usize = BANDS * INNER * STATE;

/// Many streams' state in slabs of `capacity` rows and one more, a scratch row.
pub struct Batch {
    pub capacity: usize,
    rows: Rows,
    meta: Vec<Option<Meta>>,
    /// Ticks so far, the streams on each phase, and whether the next join takes the phase its tick does not give.
    ticks: u64,
    phases: Phases,
    shift_next: bool,
    /// The frames a step, and the spectrum and decoder-output rings' frames.
    frames: usize,
    ring: usize,
    /// The members' blocks stepped so far, by their frames.
    pub blocks: [u64; MOST_FRAMES + 1],
    /// Per attention block: the main lanes' keys and values, then the crossfade lanes'.
    hist: Vec<Slabs>,
    /// Per Mamba block, both lanes' tails and states, lane row 2 r + 1 the second lane of row r.
    tails: Vec<B16>,
    states: Vec<F32>,
    audio: F32,
    ola: F32,
    env: F32,
    spec: F32,
    raw: F32,
    /// A one-stream batch: the decoder's raw output for each frame [frame][BINS][4], given; the network does not run.
    pub external: Option<Vec<f32>>,
    /// A one-stream batch's records.
    pub record: Record,
    /// Each row's decoder output for every frame, kept when Some.
    pub raws: Option<Vec<Vec<f32>>>,
    /// A step's tables and its blended decoder output, at fixed addresses for the graphs.
    step: Option<Step>,
    /// Each step (frames, members' bucket, lanes' bucket) captured once and launched after, when Some.
    graphs: Option<HashMap<(usize, usize, usize), CudaGraph>>,
    /// 16 kHz in and out through the FIRs, when Some.
    sixteen: Option<Sixteen>,
}

/// An attention block's history slabs, in the model's precision: the main lanes' keys and values, then the
/// crossfade lanes'.
enum Slabs {
    Bf16(Box<[B16; 4]>),
    Fp8(Box<[Fp8Slab; 4]>),
}

/// A 16 kHz batch's rings, a row each, and its outputs [stream][out16].
struct Sixteen {
    in16: F32,
    rel: F32,
    out: F32,
}

/// A step's buffers, at fixed addresses so its graphs hold no allocation: the tables of at most `capacity` members
/// and twice as many lanes, each member's blended decoder output [member][frame][BINS][4], and the intermediates.
struct Step {
    frames: CudaSlice<StreamRef>,
    ring: CudaSlice<StreamRef>,
    lanes: CudaSlice<LaneRef>,
    blends: CudaSlice<Blend>,
    out: F32,
    work: Work,
}

/// A step's intermediates for at most `capacity` members, twice as many lanes and a step's frames: each is written
/// before it is read, so none is cleared between steps.
struct Work {
    fr: F32,
    spec: F32,
    ein: B16,
    eo: B16,
    x: F32,
    di: B16,
    h1: B16,
    g: B16,
    h2: B16,
    rawl: F32,
    blocks: Scratch,
}

impl Work {
    fn new(d: &Dev, capacity: usize, frames: usize) -> Res<Self> {
        let (rows, lane_rows) = (capacity * frames, 2 * capacity * frames);
        Ok(Self {
            fr: d.zeros(rows * N_FFT)?,
            spec: d.zeros(rows * COMPONENTS)?,
            ein: d.zeros(BANDS * rows * ENC_IN)?,
            eo: d.zeros(BANDS * rows * WIDTH)?,
            x: d.zeros(BANDS * lane_rows * WIDTH)?,
            di: d.zeros(BANDS * lane_rows * WIDTH)?,
            h1: d.zeros(BANDS * lane_rows * WIDTH)?,
            g: d.zeros(BANDS * lane_rows * WIDTH)?,
            h2: d.zeros(BANDS * lane_rows * DEC_OUT)?,
            rawl: d.zeros(lane_rows * RAW)?,
            blocks: Scratch::new(d, BANDS * lane_rows)?,
        })
    }
}

impl Batch {
    pub fn new(m: &Model, capacity: usize) -> Res<Self> {
        if capacity > m.streams {
            return Err(format!(
                "a batch of {capacity} streams on a model pinned for {}",
                m.streams
            )
            .into());
        }
        let d = &m.dev;
        let n = capacity + 1;
        let (frames, ring) = (
            m.options.frames.count(),
            ring_frames(m.options.frames.count()),
        );
        let (mut hist, mut tails, mut states) = (vec![], vec![], vec![]);
        for b in &m.blocks {
            match b {
                Block::Attention(_) => hist.push(match m.options.history {
                    Precision::Bf16 => Slabs::Bf16(Box::new([
                        slab(d, n, MAIN)?,
                        slab(d, n, MAIN)?,
                        slab(d, n, FADE)?,
                        slab(d, n, FADE)?,
                    ])),
                    Precision::Fp8 => Slabs::Fp8(Box::new([
                        Fp8Slab::zeros(d, n, MAIN_SLOTS)?,
                        Fp8Slab::zeros(d, n, MAIN_SLOTS)?,
                        Fp8Slab::zeros(d, n, FADE_SLOTS)?,
                        Fp8Slab::zeros(d, n, FADE_SLOTS)?,
                    ])),
                }),
                Block::Mamba(_) => {
                    tails.push(slab(d, 2 * n, TAIL)?);
                    states.push(slab(d, 2 * n, MSTATE)?);
                }
            }
        }
        Ok(Self {
            capacity,
            rows: Rows::new(capacity),
            meta: vec![None; capacity],
            ticks: 0,
            phases: Phases::default(),
            shift_next: false,
            frames,
            ring,
            blocks: [0; MOST_FRAMES + 1],
            hist,
            tails,
            states,
            audio: slab(d, n, AUDIO_RING)?,
            ola: slab(d, n, OLA_RING)?,
            env: slab(d, n, OLA_RING)?,
            spec: slab(d, n, ring * COMPONENTS)?,
            raw: slab(d, n, ring * RAW)?,
            external: None,
            record: Record::default(),
            raws: None,
            step: Some(Step {
                frames: d.up(&vec![StreamRef::default(); capacity])?,
                ring: d.up(&vec![StreamRef::default(); capacity])?,
                lanes: d.up(&vec![LaneRef::default(); 2 * capacity])?,
                blends: d.up(&vec![Blend::default(); capacity])?,
                out: d.zeros(capacity * frames * RAW)?,
                work: Work::new(d, capacity, frames)?,
            }),
            graphs: None,
            sixteen: None,
        })
    }

    /// Pushes and outputs at 16 kHz: each push through the 16 to 48 kHz FIR before the analysis, each release through
    /// the 48 to 16 kHz FIR after it, the FIRs' tails in the stream's rings. Set before the first join.
    pub fn sixteen(&mut self, m: &Model) -> Res<()> {
        if self.rows.held() > 0 {
            return Err("a batch turns 16 kHz before its first join".into());
        }
        let n = self.capacity + 1;
        self.sixteen = Some(Sixteen {
            in16: slab(&m.dev, n, IN16_RING)?,
            rel: slab(&m.dev, n, REL_RING)?,
            out: m.dev.zeros(self.capacity * out16(self.frames))?,
        });
        Ok(())
    }

    /// Steps run from CUDA graphs, one a step size (its frames, and its members and lanes each padded to a
    /// bucket), captured at its first use. A batch keeping records or given the decoder's output runs eagerly.
    pub fn graphed(&mut self) {
        self.graphs = Some(HashMap::new());
    }

    /// The step sizes captured as graphs so far: (frames, members' bucket, lanes' bucket).
    pub fn captured(&self) -> Vec<(usize, usize, usize)> {
        let mut keys: Vec<_> = self.graphs.iter().flat_map(|g| g.keys().copied()).collect();
        keys.sort_unstable();
        keys
    }

    /// `batch::keys` for this batch.
    pub fn keys(&self, windows: bool, members: usize) -> Vec<(usize, usize, usize)> {
        keys(self.capacity, self.frames, windows, members)
    }

    /// The step size `key` (frames, members' bucket, lanes' bucket) captured as a graph unless it is: its
    /// kernels recorded on the stream, not run.
    pub fn capture(&mut self, m: &Model, key: (usize, usize, usize)) -> Res<()> {
        if self.external.is_some() || !self.record.at.is_empty() {
            return Err(
                "a batch keeping records or given the decoder's output runs eagerly".into(),
            );
        }
        let graphs = self.graphs.as_ref().ok_or("the batch is not graphed")?;
        if graphs.contains_key(&key) {
            return Ok(());
        }
        let (count, bm, bl) = key;
        let s = &m.dev.stream;
        s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        // `first` names a step only for its records, which a graphed batch keeps none of.
        let r = self.enqueue(m, count, bm, bl, 0);
        let g = s.end_capture(
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )?;
        r?;
        let g = g.ok_or("an empty capture")?;
        g.upload()?;
        self.graphs.as_mut().expect("graphed").insert(key, g);
        Ok(())
    }

    /// A new stream: a free row, its state cleared to zero as a new package stream starts.
    pub fn join(&mut self, m: &Model) -> Res<usize> {
        let row = self.rows.take().ok_or("the batch is full")?;
        let s = &m.dev.stream;
        for h in &mut self.hist {
            match h {
                Slabs::Bf16(slabs) => {
                    let [mk, mv, fk, fv] = &mut **slabs;
                    s.memset_zeros(&mut mk.slice_mut(row * MAIN..(row + 1) * MAIN))?;
                    s.memset_zeros(&mut mv.slice_mut(row * MAIN..(row + 1) * MAIN))?;
                    s.memset_zeros(&mut fk.slice_mut(row * FADE..(row + 1) * FADE))?;
                    s.memset_zeros(&mut fv.slice_mut(row * FADE..(row + 1) * FADE))?;
                }
                Slabs::Fp8(slabs) => {
                    for (i, sl) in slabs.iter_mut().enumerate() {
                        let per = if i < 2 { MAIN } else { FADE };
                        s.memset_zeros(&mut sl.codes.slice_mut(row * per..(row + 1) * per))?;
                        let per = per / HEAD;
                        s.memset_zeros(&mut sl.scales.slice_mut(row * per..(row + 1) * per))?;
                    }
                }
            }
        }
        for (t, st) in self.tails.iter_mut().zip(&mut self.states) {
            s.memset_zeros(&mut t.slice_mut(2 * row * TAIL..(2 * row + 2) * TAIL))?;
            s.memset_zeros(&mut st.slice_mut(2 * row * MSTATE..(2 * row + 2) * MSTATE))?;
        }
        for (buf, per) in [
            (&mut self.audio, AUDIO_RING),
            (&mut self.ola, OLA_RING),
            (&mut self.env, OLA_RING),
            (&mut self.spec, self.ring * COMPONENTS),
            (&mut self.raw, self.ring * RAW),
        ] {
            s.memset_zeros(&mut buf.slice_mut(row * per..(row + 1) * per))?;
        }
        if let Some(x) = &mut self.sixteen {
            s.memset_zeros(&mut x.in16.slice_mut(row * IN16_RING..(row + 1) * IN16_RING))?;
            s.memset_zeros(&mut x.rel.slice_mut(row * REL_RING..(row + 1) * REL_RING))?;
        }
        let phase = if std::mem::take(&mut self.shift_next) {
            self.phases.join_on(1 - self.ticks % 2)
        } else {
            self.phases.join(self.ticks)
        };
        self.meta[row] = Some(Meta {
            phase,
            ..Meta::default()
        });
        if let Some(r) = &mut self.raws {
            if r.len() < self.capacity {
                r.resize(self.capacity, Vec::new());
            }
            r[row].clear();
        }
        Ok(row)
    }

    /// Ticks so far: the next tick's number.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// The stream's phase, and the blocks it has stepped.
    pub fn phase_and_blocks(&self, row: usize) -> (u64, u64) {
        self.meta[row].map_or((0, 0), |m| (m.phase, m.blocks))
    }

    /// The streams on each phase.
    pub fn phases(&self) -> [usize; 2] {
        self.phases.counts()
    }

    /// The next join takes the phase its first tick does not give it, whatever the counts: a stream shifted on
    /// purpose.
    pub fn shift_next_join(&mut self) {
        self.shift_next = true;
    }

    /// A stream's end: its row freed for the next join.
    pub fn leave(&mut self, row: usize) -> Res<()> {
        if !self.rows.free(row) {
            return Err(format!("row {row} is not held").into());
        }
        if let Some(m) = self.meta[row].take() {
            self.phases.leave(m.phase);
        }
        Ok(())
    }

    /// Frames computed so far by the stream at `row`.
    pub fn frames(&self, row: usize) -> u64 {
        self.meta[row].map_or(0, |m| m.frames)
    }

    fn meta(&mut self, row: usize) -> Res<&mut Meta> {
        self.meta
            .get_mut(row)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("row {row} is not held").into())
    }

    fn keep<T: DeviceRepr + Copy>(
        &mut self,
        m: &Model,
        first: u64,
        key: &str,
        buf: &CudaSlice<T>,
        shape: Vec<usize>,
        to: fn(T) -> f32,
    ) -> Res<()> {
        if self.capacity == 1 && self.record.at.contains(&first) {
            let v = m
                .dev
                .stream
                .clone_dtoh(&buf.slice(0..shape.iter().product::<usize>()))?;
            self.record.tensors.push((
                format!("f{first}.{key}"),
                shape,
                v.into_iter().map(to).collect(),
            ));
        }
        Ok(())
    }

    /// A tick: each stream's new samples (at most TICK each), one step over every stream with new frames, its
    /// synthesis and its release (Stream.push). Returns each push's released samples, in order.
    pub fn tick(&mut self, m: &Model, pushes: &[(usize, &[f32])]) -> Res<Vec<Vec<f32>>> {
        let s = &m.dev.stream;
        let at48 = if self.sixteen.is_some() {
            self.push16(m, pushes)?;
            &[][..]
        } else {
            pushes
        };
        for &(row, samples) in at48 {
            if samples.len() > TICK {
                return Err(
                    format!("{} samples in a tick, more than {TICK}", samples.len()).into(),
                );
            }
            let total = self.meta(row)?.total;
            let mut done = 0;
            while done < samples.len() {
                let p = (total as usize + done) % AUDIO_RING;
                let n = (samples.len() - done).min(AUDIO_RING - p);
                let at = row * AUDIO_RING + p;
                s.memcpy_htod(
                    &samples[done..done + n],
                    &mut self.audio.slice_mut(at..at + n),
                )?;
                done += n;
            }
            self.meta(row)?.total += samples.len() as u64;
        }
        // Each stream's blocks this tick (stream::step_blocks), run in order: every stream's first block, then any
        // second, each round grouped by the blocks' frames.
        let tick = self.ticks;
        self.ticks += 1;
        let mut blocks = Vec::with_capacity(pushes.len());
        for &(row, _) in pushes {
            let me = *self.meta(row)?;
            let upto = computable(me.total);
            let b = step_blocks(
                tick,
                me.phase,
                me.frames,
                upto,
                self.frames,
                m.options.windows,
            );
            let new = b.iter().map(|&(_, c)| c).sum::<usize>();
            if new > self.frames {
                return Err(format!("row {row}: {new} frames in one step").into());
            }
            blocks.push((row, b));
        }
        for round in 0.. {
            let mut any = false;
            for count in (1..=self.frames).rev() {
                let members: Vec<Member> = blocks
                    .iter()
                    .filter_map(|(row, b)| {
                        b.get(round)
                            .filter(|&&(_, c)| c == count)
                            .map(|&(first, _)| Member { row: *row, first })
                    })
                    .collect();
                if !members.is_empty() {
                    any = true;
                    self.step(m, &members, count)?;
                    self.blocks[count] += members.len() as u64;
                    for me in &members {
                        self.meta(me.row)?.blocks += 1;
                    }
                }
            }
            if !any {
                break;
            }
        }
        for count in (1..=self.frames).rev() {
            let mut group = Vec::new();
            for &(row, _) in pushes {
                let me = *self.meta(row)?;
                let ready = me.frames.saturating_sub(LOOKAHEAD as u64 + me.emitted) as usize;
                if ready.min(self.frames) == count {
                    group.push((row, me.emitted));
                }
            }
            if !group.is_empty() {
                self.synthesize(m, &group, count)?;
                for &(row, _) in &group {
                    self.meta(row)?.synthesized = count;
                }
            }
        }
        let mut refs = Vec::with_capacity(pushes.len());
        for &(row, _) in pushes {
            let me = *self.meta(row)?;
            let upto = released(me.emitted);
            refs.push(StreamRef {
                row: row as i32,
                count: upto.saturating_sub(me.released) as i32,
                first: me.released as i64,
                total: 0,
            });
        }
        let mut outs = vec![Vec::new(); pushes.len()];
        if refs.iter().any(|r| r.count > 0) {
            let d = &m.dev;
            let table = d.up(&refs)?;
            let per = release_per(self.frames);
            let mut out = d.zeros::<f32>(refs.len() * per)?;
            d.release(
                &self.audio,
                AUDIO_RING,
                &mut self.ola,
                &mut self.env,
                OLA_RING,
                &table,
                &mut out,
                per,
                refs.len(),
            )?;
            if self.sixteen.is_some() {
                outs = self.release16(m, &out, &table, &refs)?;
            } else {
                let all = s.clone_dtoh(&out)?;
                for (i, r) in refs.iter().enumerate() {
                    outs[i] = all[i * per..i * per + r.count as usize].to_vec();
                }
            }
            for r in &refs {
                self.meta(r.row as usize)?.released += r.count as u64;
            }
            if self.capacity == 1 {
                let me = *self.meta(refs[0].row as usize)?;
                let first = me.emitted.saturating_sub(me.synthesized as u64);
                if self.record.at.contains(&first) && refs[0].count > 0 {
                    let o = d.up(&outs[0])?;
                    self.keep(m, first, "out", &o, vec![outs[0].len()], |v| v)?;
                    let from = d.up(&[refs[0].first as f32])?;
                    self.keep(m, first, "released_from", &from, vec![1], |v| v)?;
                }
            }
        }
        Ok(outs)
    }

    /// A 16 kHz tick's pushes (at most TICK16 each) into their rings, then through the 16 to 48 kHz FIR into the
    /// 48 kHz rings the analysis reads.
    fn push16(&mut self, m: &Model, pushes: &[(usize, &[f32])]) -> Res<()> {
        let d = &m.dev;
        let mut refs = Vec::with_capacity(pushes.len());
        for &(row, samples) in pushes {
            if samples.len() > TICK16 {
                return Err(format!(
                    "{} samples in a 16 kHz tick, more than {TICK16}",
                    samples.len()
                )
                .into());
            }
            let total16 = self.meta(row)?.total16;
            let x = self.sixteen.as_mut().expect("a 16 kHz batch");
            let mut done = 0;
            while done < samples.len() {
                let p = (total16 as usize + done) % IN16_RING;
                let n = (samples.len() - done).min(IN16_RING - p);
                let at = row * IN16_RING + p;
                d.stream
                    .memcpy_htod(&samples[done..done + n], &mut x.in16.slice_mut(at..at + n))?;
                done += n;
            }
            refs.push(StreamRef {
                row: row as i32,
                count: samples.len() as i32,
                first: total16 as i64,
                total: 0,
            });
            let me = self.meta(row)?;
            me.total16 += samples.len() as u64;
            me.total += (fir::FACTOR * samples.len()) as u64;
        }
        if !refs.is_empty() {
            let table = d.up(&refs)?;
            let x = self.sixteen.as_ref().expect("a 16 kHz batch");
            d.fir_up(
                &x.in16,
                IN16_RING,
                &mut self.audio,
                AUDIO_RING,
                &m.fir,
                &table,
                TICK16,
                refs.len(),
            )?;
        }
        Ok(())
    }

    /// A 16 kHz tick's releases (`out`, [stream][release_per], each `refs`' count from its first) into the streams' rings,
    /// then each stream's new 16 kHz outputs through the 48 to 16 kHz FIR.
    fn release16(
        &mut self,
        m: &Model,
        out: &F32,
        table: &CudaSlice<StreamRef>,
        refs: &[StreamRef],
    ) -> Res<Vec<Vec<f32>>> {
        let d = &m.dev;
        let mut down = Vec::with_capacity(refs.len());
        for r in refs {
            let me = *self.meta(r.row as usize)?;
            let ready = (me.released + r.count as u64).div_ceil(fir::FACTOR as u64);
            down.push(StreamRef {
                row: r.row,
                count: (ready - me.emitted16) as i32,
                first: me.emitted16 as i64,
                total: 0,
            });
            self.meta(r.row as usize)?.emitted16 = ready;
        }
        let down_t = d.up(&down)?;
        let x = self.sixteen.as_mut().expect("a 16 kHz batch");
        let (per, per16) = (release_per(self.frames), out16(self.frames));
        d.samples_put(out, per, &mut x.rel, REL_RING, table, per, refs.len())?;
        d.fir_down(
            &x.rel,
            REL_RING,
            &m.fir,
            &down_t,
            &mut x.out,
            per16,
            per16,
            refs.len(),
        )?;
        let all = d.stream.clone_dtoh(&x.out.slice(0..refs.len() * per16))?;
        Ok(down
            .iter()
            .enumerate()
            .map(|(i, r)| all[i * per16..i * per16 + r.count as usize].to_vec())
            .collect())
    }

    /// Lane row `from`'s half of a two-lane slab over lane row `to`'s, `per` values each.
    fn lane_copy<T: DeviceRepr + ValidAsZeroBits>(
        m: &Model,
        buf: &mut CudaSlice<T>,
        from: usize,
        to: usize,
        per: usize,
    ) -> Res<()> {
        let mut tmp = m.dev.zeros::<T>(per)?;
        m.dev
            .stream
            .memcpy_dtod(&buf.slice(from * per..(from + 1) * per), &mut tmp)?;
        m.dev
            .stream
            .memcpy_dtod(&tmp, &mut buf.slice_mut(to * per..(to + 1) * per))?;
        Ok(())
    }

    fn step(&mut self, m: &Model, members: &[Member], count: usize) -> Res<()> {
        let d = &m.dev;
        let windows = m.options.windows;
        if !windows
            && let Some(me) = members
                .iter()
                .find(|me| me.first as usize + count > MAIN_SLOTS)
        {
            return Err(format!(
                "row {}: a plain stream holds {MAIN_SLOTS} frames of history",
                me.row
            )
            .into());
        }
        let p = plan(members, count, windows);
        for &row in &p.starts {
            for b in 0..self.tails.len() {
                Self::lane_copy(m, &mut self.tails[b], 2 * row, 2 * row + 1, TAIL)?;
                Self::lane_copy(m, &mut self.states[b], 2 * row, 2 * row + 1, MSTATE)?;
            }
        }
        let n = members.len();
        let nl = p.lanes.len();
        let graphed = self.graphs.is_some() && self.external.is_none() && self.record.at.is_empty();
        let (bm, bl) = if graphed {
            (bucket(n, self.capacity), bucket(nl, 2 * self.capacity))
        } else {
            (n, nl)
        };
        let totals: Vec<u64> = members
            .iter()
            .map(|me| self.meta[me.row].map_or(0, |x| x.total))
            .collect();
        let t = tables(members, &totals, &p, count, self.capacity, bm, bl);
        {
            let st = self.step.as_mut().expect("the step's buffers");
            d.stream
                .memcpy_htod(&t.frames, &mut st.frames.slice_mut(0..bm))?;
            d.stream
                .memcpy_htod(&t.ring, &mut st.ring.slice_mut(0..bm))?;
            d.stream
                .memcpy_htod(&t.lanes, &mut st.lanes.slice_mut(0..bl))?;
            d.stream
                .memcpy_htod(&t.blends, &mut st.blends.slice_mut(0..bm))?;
        }
        let first = members[0].first;
        if graphed {
            let key = (count, bm, bl);
            self.capture(m, key)?;
            self.graphs.as_ref().expect("graphed")[&key].launch()?;
        } else {
            self.enqueue(m, count, bm, bl, first)?;
        }
        if self.raws.is_some() {
            let out = &self.step.as_ref().expect("the step's buffers").out;
            let all = d.stream.clone_dtoh(&out.slice(0..n * count * RAW))?;
            let kept = self.raws.as_mut().expect("checked");
            if kept.len() < self.capacity {
                kept.resize(self.capacity, Vec::new());
            }
            for (i, me) in members.iter().enumerate() {
                kept[me.row].extend_from_slice(&all[i * count * RAW..(i + 1) * count * RAW]);
            }
        }
        for me in members {
            self.meta(me.row)?.frames += count as u64;
        }
        for &row in &p.swaps {
            for h in &mut self.hist {
                match h {
                    Slabs::Bf16(slabs) => {
                        let [mk, mv, fk, fv] = &mut **slabs;
                        d.history_copy(fk, FADE_SLOTS, mk, MAIN_SLOTS, FADE_SLOTS, row)?;
                        d.history_copy(fv, FADE_SLOTS, mv, MAIN_SLOTS, FADE_SLOTS, row)?;
                    }
                    Slabs::Fp8(slabs) => {
                        let [mk, mv, fk, fv] = &mut **slabs;
                        d.history_copy_fp8(fk, FADE_SLOTS, mk, MAIN_SLOTS, FADE_SLOTS, row)?;
                        d.history_copy_fp8(fv, FADE_SLOTS, mv, MAIN_SLOTS, FADE_SLOTS, row)?;
                    }
                }
            }
            for b in 0..self.tails.len() {
                Self::lane_copy(m, &mut self.tails[b], 2 * row + 1, 2 * row, TAIL)?;
                Self::lane_copy(m, &mut self.states[b], 2 * row + 1, 2 * row, MSTATE)?;
            }
        }
        if self.capacity == 1 && self.record.at.contains(&first) && !p.swaps.is_empty() {
            self.record_swap(m, first, p.swaps[0])?;
        }
        Ok(())
    }

    /// The first attention block's history at a swap, for the records' check: the main lanes' first FADE_SLOTS
    /// slots after the copy and the crossfade lane's, keys and values ([band][head][slot][HEAD]), in FP8 as their
    /// codes with each slot's scale ([band][head][slot]).
    fn record_swap(&mut self, m: &Model, first: u64, row: usize) -> Res<()> {
        let d = &m.dev;
        let rows = BANDS * HEADS;
        // The first FADE_SLOTS slots of each (band, head) of a row `slots` long, `per` values a slot.
        let head_of = |all: Vec<f32>, slots: usize, per: usize| -> Vec<f32> {
            (0..rows)
                .flat_map(|bh| all[bh * slots * per..][..FADE_SLOTS * per].to_vec())
                .collect()
        };
        let mut kept = Vec::new();
        match &self.hist[0] {
            Slabs::Bf16(slabs) => {
                let [mk, mv, fk, fv] = &**slabs;
                for (kv, main, fade) in [("k", mk, fk), ("v", mv, fv)] {
                    let all = d
                        .stream
                        .clone_dtoh(&main.slice(row * MAIN..(row + 1) * MAIN))?;
                    let all = all.into_iter().map(bf16_to_f32).collect();
                    let fade = d
                        .stream
                        .clone_dtoh(&fade.slice(row * FADE..(row + 1) * FADE))?;
                    kept.push((
                        format!("swap.main_{kv}"),
                        head_of(all, MAIN_SLOTS, HEAD),
                        HEAD,
                    ));
                    kept.push((
                        format!("swap.fade_{kv}"),
                        fade.into_iter().map(bf16_to_f32).collect(),
                        HEAD,
                    ));
                }
            }
            Slabs::Fp8(slabs) => {
                let [mk, mv, fk, fv] = &**slabs;
                for (kv, main, fade) in [("k", mk, fk), ("v", mv, fv)] {
                    let codes = |sl: &Fp8Slab, per: usize| -> Res<Vec<f32>> {
                        let v = d
                            .stream
                            .clone_dtoh(&sl.codes.slice(row * per..(row + 1) * per))?;
                        Ok(v.into_iter().map(f32::from).collect())
                    };
                    let scales = |sl: &Fp8Slab, per: usize| -> Res<Vec<f32>> {
                        Ok(d.stream
                            .clone_dtoh(&sl.scales.slice(row * per..(row + 1) * per))?)
                    };
                    let (mc, ms) = (codes(main, MAIN)?, scales(main, MAIN / HEAD)?);
                    kept.push((
                        format!("swap.main_{kv}"),
                        head_of(mc, MAIN_SLOTS, HEAD),
                        HEAD,
                    ));
                    kept.push((
                        format!("swap.main_{kv}_scale"),
                        head_of(ms, MAIN_SLOTS, 1),
                        1,
                    ));
                    kept.push((format!("swap.fade_{kv}"), codes(fade, FADE)?, HEAD));
                    kept.push((
                        format!("swap.fade_{kv}_scale"),
                        scales(fade, FADE / HEAD)?,
                        1,
                    ));
                }
            }
        }
        for (key, v, per) in kept {
            let shape = if per == HEAD {
                vec![BANDS, HEADS, FADE_SLOTS, HEAD]
            } else {
                vec![BANDS, HEADS, FADE_SLOTS]
            };
            self.record
                .tensors
                .push((format!("f{first}.{key}"), shape, v));
        }
        Ok(())
    }

    /// A step's work on the stream from its tables, `n` members (the first's first frame `first`) and `nl` lanes:
    /// the analysis frames, their transform, the network or the given decoder output, both into the rings. It
    /// copies nothing to or from the host but a one-stream batch's records and given output, so a graph captures it.
    fn enqueue(&mut self, m: &Model, count: usize, n: usize, nl: usize, first: u64) -> Res<()> {
        let mut st = self.step.take().expect("the step's buffers");
        let r = self.enqueue_with(m, &mut st, count, n, nl, first);
        self.step = Some(st);
        r
    }

    fn enqueue_with(
        &mut self,
        m: &Model,
        st: &mut Step,
        count: usize,
        n: usize,
        nl: usize,
        first: u64,
    ) -> Res<()> {
        let d = &m.dev;
        let Step {
            frames,
            ring,
            lanes,
            blends,
            out,
            work,
        } = st;
        d.frames(&self.audio, AUDIO_RING, frames, count, n, &mut work.fr)?;
        m.product(&m.dft_p, &m.dft, &work.fr, &mut work.spec, n * count)?;
        self.keep(m, first, "frames", &work.fr, vec![count, N_FFT], |v| v)?;
        self.keep(m, first, "spec", &work.spec, vec![count, COMPONENTS], |v| v)?;
        match &self.external {
            Some(all) if self.capacity == 1 => {
                let lo = first as usize * RAW;
                let given = all
                    .get(lo..lo + count * RAW)
                    .ok_or("the given raw output ends before the stream")?;
                d.stream
                    .memcpy_htod(given, &mut out.slice_mut(0..count * RAW))?;
            }
            _ => self.network(m, lanes, blends, n, nl, count, first, work, out)?,
        }
        d.ring(
            true,
            &work.spec,
            &mut self.spec,
            ring,
            count,
            COMPONENTS,
            self.ring,
            n,
        )?;
        d.ring(true, out, &mut self.raw, ring, count, RAW, self.ring, n)?;
        Ok(())
    }

    /// The encoder, the blocks and the decoder over the tables' lanes: each member's raw [member][count][BINS][4],
    /// blended in a crossfade, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn network(
        &mut self,
        m: &Model,
        lanes_t: &CudaSlice<LaneRef>,
        blends: &CudaSlice<Blend>,
        n: usize,
        nl: usize,
        count: usize,
        first: u64,
        work: &mut Work,
        out: &mut F32,
    ) -> Res<()> {
        let d = &m.dev;
        let Work {
            spec,
            ein,
            eo,
            x,
            di,
            h1,
            g,
            h2,
            rawl,
            blocks,
            ..
        } = work;
        d.enc_in(spec, &m.bands, &m.enc_g, &m.enc_b, ein, n * count)?;
        m.product(&m.enc_p, &m.enc_w, ein, eo, n * count)?;
        d.enc_out(eo, &m.band_emb, &m.look, x, lanes_t, count, n, nl)?;
        let b16 = bf16_to_f32;
        self.keep(m, first, "ein", ein, vec![BANDS, n * count, ENC_IN], b16)?;
        self.keep(m, first, "eo", eo, vec![BANDS, n * count, WIDTH], b16)?;
        self.keep(m, first, "x", x, vec![nl, BANDS, count, WIDTH], |v| v)?;
        let (mut ai, mut mi) = (0, 0);
        for (i, block) in m.blocks.iter().enumerate() {
            match block {
                Block::Attention(blk) => {
                    match &self.hist[ai] {
                        Slabs::Bf16(slabs) => {
                            let [mk, mv, fk, fv] = &**slabs;
                            let h = Hist {
                                main_k: mk,
                                main_v: mv,
                                fade_k: fk,
                                fade_v: fv,
                            };
                            blk.run(d, x, History::Bf16(&h), lanes_t, nl, count, blocks)?;
                        }
                        Slabs::Fp8(slabs) => {
                            let [mk, mv, fk, fv] = &**slabs;
                            let h = Hist8 {
                                main_k: mk,
                                main_v: mv,
                                fade_k: fk,
                                fade_v: fv,
                            };
                            blk.run(d, x, History::Fp8(&h), lanes_t, nl, count, blocks)?;
                        }
                    }
                    ai += 1;
                }
                Block::Mamba(blk) => {
                    blk.run(
                        d,
                        x,
                        &mut self.tails[mi],
                        &mut self.states[mi],
                        lanes_t,
                        count,
                        nl,
                        blocks,
                    )?;
                    mi += 1;
                }
            }
            self.keep(
                m,
                first,
                &format!("x{i}"),
                x,
                vec![nl, BANDS, count, WIDTH],
                |v| v,
            )?;
        }
        let rows = nl * count;
        d.dec_in(x, &m.scale1, &m.shift, &m.head_g, &m.head_b, di, count, nl)?;
        m.product(&m.h1_p, &m.h1_w, di, h1, rows)?;
        d.gelu(h1, g, BANDS * rows * WIDTH)?;
        m.product(&m.h2_p, &m.h2_w, g, h2, rows)?;
        d.dec_out(h2, &m.bands, rawl, rows)?;
        self.keep(m, first, "di", di, vec![BANDS, rows, WIDTH], b16)?;
        self.keep(m, first, "h1", h1, vec![BANDS, rows, WIDTH], b16)?;
        self.keep(m, first, "g", g, vec![BANDS, rows, WIDTH], b16)?;
        self.keep(m, first, "h2", h2, vec![BANDS, rows, DEC_OUT], b16)?;
        self.keep(m, first, "raw_lanes", rawl, vec![nl, count, BINS, 4], |v| v)?;
        d.blend(rawl, blends, out, count, n)?;
        if self.capacity == 1 && self.record.at.contains(&first) {
            let b = d.stream.clone_dtoh(&blends.slice(0..1))?[0];
            if b.second >= 0 {
                let wd = d.up(&b.w[..count])?;
                self.keep(m, first, "weights", &wd, vec![count], |v| v)?;
                let o = d.up(&d.stream.clone_dtoh(&out.slice(0..count * RAW))?)?;
                self.keep(m, first, "raw", &o, vec![count, BINS, 4], |v| v)?;
            }
        }
        Ok(())
    }

    /// Each group stream's next `count` frames synthesized from its rings: each frame's spectrum corrected by the
    /// decoder's output LOOKAHEAD frames later, the inverse transform, the overlap-add (Stream._synthesize_ready).
    fn synthesize(&mut self, m: &Model, group: &[(usize, u64)], count: usize) -> Res<()> {
        let d = &m.dev;
        let n = group.len();
        let at = |off: u64| -> Vec<StreamRef> {
            group
                .iter()
                .map(|&(row, t)| StreamRef {
                    row: row as i32,
                    count: count as i32,
                    first: (t + off) as i64,
                    total: 0,
                })
                .collect()
        };
        let (spec_t, raw_t) = (d.up(&at(0))?, d.up(&at(LOOKAHEAD as u64))?);
        let mut spec = d.zeros::<f32>(n * count * COMPONENTS)?;
        let mut raw = d.zeros::<f32>(n * count * RAW)?;
        d.ring(
            false, &self.spec, &mut spec, &spec_t, count, COMPONENTS, self.ring, n,
        )?;
        d.ring(false, &self.raw, &mut raw, &raw_t, count, RAW, self.ring, n)?;
        let mut delta = d.zeros::<f32>(n * count * COMPONENTS)?;
        d.correction(&spec, &raw, &mut delta, n * count)?;
        let mut syn = d.zeros::<f32>(n * count * N_FFT)?;
        m.product(&m.idft_p, &m.idft, &delta, &mut syn, n * count)?;
        let ola: Vec<StreamRef> = group
            .iter()
            .map(|&(row, t)| StreamRef {
                row: row as i32,
                count: count as i32,
                first: (t as usize * HOP) as i64,
                total: 0,
            })
            .collect();
        let ola_t = d.up(&ola)?;
        d.ola_add(
            &syn,
            &m.w2,
            &mut self.ola,
            &mut self.env,
            OLA_RING,
            &ola_t,
            count,
            n,
        )?;
        let first = group[0].1;
        self.keep(m, first, "syn_spec", &spec, vec![count, COMPONENTS], |v| v)?;
        self.keep(m, first, "syn_raw", &raw, vec![count, BINS, 4], |v| v)?;
        self.keep(m, first, "delta", &delta, vec![count, COMPONENTS], |v| v)?;
        self.keep(m, first, "syn", &syn, vec![count, N_FFT], |v| v)?;
        for &(row, _) in group {
            self.meta(row)?.emitted += count as u64;
        }
        Ok(())
    }
}

/// One stream: a batch of one, its row joined.
pub struct Stream {
    pub batch: Batch,
    row: usize,
}

impl Stream {
    pub fn new(m: &Model) -> Res<Self> {
        let mut batch = Batch::new(m, 1)?;
        let row = batch.join(m)?;
        Ok(Self { batch, row })
    }

    /// A stream on the phase its first tick does not give it: at 4 frames a step its blocks shift by 2.
    pub fn shifted(m: &Model) -> Res<Self> {
        let mut batch = Batch::new(m, 1)?;
        batch.shift_next_join();
        let row = batch.join(m)?;
        Ok(Self { batch, row })
    }

    /// Frames computed so far.
    pub fn frames(&self) -> u64 {
        self.batch.frames(self.row)
    }

    /// Feeds new samples; returns the output samples that became final (Stream.push). The samples go in a tick
    /// at a time: a step makes at most a step's frames, which the rings hold until synthesis reads them, so any push
    /// is the same work as its ticks pushed one by one.
    pub fn push(&mut self, m: &Model, samples: &[f32]) -> Res<Vec<f32>> {
        let mut out = Vec::new();
        for tick in samples.chunks(TICK) {
            out.extend(self.batch.tick(m, &[(self.row, tick)])?.remove(0));
        }
        Ok(out)
    }

    /// The decoder output kept for every frame, if `raws` was set.
    pub fn raws(&self) -> Option<&Vec<f32>> {
        self.batch.raws.as_ref().and_then(|r| r.get(self.row))
    }
}

#[cfg(test)]
mod tests;
