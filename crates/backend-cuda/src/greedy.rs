//! Greedy search (kernels/greedy.cu) around cuBLASLt's TF32 products, its
//! parameters from a package's runtime file or the trial's directory
//! (params.rs), on capture.py's --greedy-feed as a tools/cuda/blob.py
//! directory (tools/cuda/greedy_ref.py's `blob`).
//!
//!   voxasr-cuda-check greedy-run    COMMON --out DIR
//!   voxasr-cuda-check greedy-stages COMMON --out DIR
//!   voxasr-cuda-check greedy-time   COMMON [--iters N]
//!
//! COMMON is the parameters (--package DIR --right R, or --params DIR),
//! --refs FEED, and [--greedy-kernel greedy.cu] in place of the crate's.
//! `greedy-run` writes one step's outputs as the greedy graph names them.
//! `greedy-stages` runs each kernel alone on tools/greedy_ref.py `stages`'s
//! inputs (FEED is that directory) and writes what `stages-check` compares.
//! `greedy-time` times the step launched kernel by kernel and as one CUDA
//! graph; the state it starts from moves on every step, as a server's does.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg};
use serde_json::json;

use crate::held::Held;
use crate::params::Params;
use crate::ranges::{Kind, Ranges};
use crate::{
    Args, Blob, ParamsFrom, Res, WORKSPACE, blob, grid, loaded_libraries, lt, median, ptr,
};

pub const H: usize = 640;
const ENC: usize = 1024;
pub const LAYERS: usize = 2;
const NT: usize = 256;

/// The `#define` greedy.cu takes the vocabulary from, the blank its last
/// id, then a `#line` so NVRTC's line numbers are the file's.
pub fn header(vocab: usize) -> String {
    format!("#define VOCAB {vocab}\n#line 1\n")
}

/// Every lookahead's: held once on the device.
struct Weights {
    enc_w: Arc<CudaSlice<f32>>,
    pred_w: Arc<CudaSlice<f32>>,
    out_w: Arc<CudaSlice<f32>>,
    embed: Arc<CudaSlice<f32>>,
    lstm_w: [Arc<CudaSlice<f32>>; LAYERS],
    lstm_r: [Arc<CudaSlice<f32>>; LAYERS],
    lstm_b: [Arc<CudaSlice<f32>>; LAYERS],
    // Read by the plans' bias epilogues at every run.
    enc_b: Arc<CudaSlice<f32>>,
    pred_b: Arc<CudaSlice<f32>>,
    out_b: Arc<CudaSlice<f32>>,
    prompt: Option<Projector>,
}

/// The prompt projector, where the model has
/// it: linear_1's encoder columns [width][ENC] and prompts' columns
/// [width][prompts], its bias, then linear_2 [ENC][width] and its bias.
struct Projector {
    x_w: Arc<CudaSlice<f32>>,
    p_w: Arc<CudaSlice<f32>>,
    b1: Arc<CudaSlice<f32>>,
    w2: Arc<CudaSlice<f32>>,
    // Read by linear_2's bias epilogue at every run.
    b2: Arc<CudaSlice<f32>>,
    width: usize,
    prompts: usize,
    /// Each step row's prompt id, `rows` u32s: the backend's, or `own`.
    ids: u64,
    own: Option<CudaSlice<u32>>,
}

/// Greedy search's products, pinned for one row range.
pub struct Plans {
    /// The projector's two, where the model has it.
    prompt: Option<(lt::Product, lt::Product)>,
    enc: lt::Product,
    pred: lt::Product,
    out: lt::Product,
    x: lt::Product,
    h: lt::Product,
}

pub struct Greedy {
    stream: Arc<CudaStream>,
    handle: lt::Handle,
    k: Kernels,
    w: Weights,
    plans: Plans,
    pub rows: usize,
    frames: usize,
    symbols: usize,
    vocab: usize,
    blank: i32,
    b: Arc<GreedyBufs>,
    /// Each decision's best non-blank logit less the blank's, when asked for.
    margins: Option<CudaSlice<f32>>,
}

/// A step's greedy search buffers and cuBLASLt's workspace, which several
/// groups' searches may share, each buffer the largest any asks for.
pub struct GreedyBufs {
    ws: CudaSlice<u8>,
    enc: CudaSlice<f32>,
    enc_t: CudaSlice<f32>,
    f: CudaSlice<f32>,
    p: CudaSlice<f32>,
    z: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    /// The projector's hidden layer [frame][row][width].
    hidden: CudaSlice<f32>,
    x: CudaSlice<f32>,
    gates: CudaSlice<f32>,
    h_new: [CudaSlice<f32>; LAYERS],
    active: CudaSlice<u8>,
    emitted: CudaSlice<u8>,
    tokens: CudaSlice<i32>,
    saturated: CudaSlice<u8>,
    g: CudaSlice<f32>,
    h: [CudaSlice<f32>; LAYERS],
    c: [CudaSlice<f32>; LAYERS],
}

impl GreedyBufs {
    /// For `rows` rows of `frames` frames and `symbols` symbols a frame over
    /// a vocabulary of `vocab`, through a prompt projector `width` wide (0
    /// for none): the rows, the rows' frames, their decisions, their logits
    /// and the projector's hidden layer.
    pub fn sizes(
        rows: usize,
        frames: usize,
        symbols: usize,
        vocab: usize,
        width: usize,
    ) -> [usize; 5] {
        [
            rows,
            rows * frames,
            rows * frames * symbols,
            rows * vocab,
            rows * frames * width,
        ]
    }

    pub fn new(
        stream: &Arc<CudaStream>,
        [rows, frames, decisions, logits, hidden]: [usize; 5],
    ) -> Res<Self> {
        let f32s = |n: usize| stream.alloc_zeros::<f32>(n);
        let u8s = |n: usize| stream.alloc_zeros::<u8>(n);
        Ok(Self {
            ws: u8s(WORKSPACE)?,
            enc: f32s(frames * ENC)?,
            enc_t: f32s(frames * ENC)?,
            f: f32s(frames * H)?,
            p: f32s(rows * H)?,
            z: f32s(rows * H)?,
            logits: f32s(logits)?,
            hidden: f32s(hidden.max(1))?,
            x: f32s(rows * H)?,
            gates: f32s(rows * 4 * H)?,
            h_new: [f32s(rows * H)?, f32s(rows * H)?],
            active: u8s(rows)?,
            emitted: u8s(rows)?,
            tokens: stream.alloc_zeros::<i32>(decisions)?,
            saturated: u8s(rows)?,
            g: f32s(rows * H)?,
            h: [f32s(rows * H)?, f32s(rows * H)?],
            c: [f32s(rows * H)?, f32s(rows * H)?],
        })
    }

    fn lens(&self) -> [usize; 5] {
        [
            self.p.len() / H,
            self.f.len() / H,
            self.tokens.len(),
            self.logits.len(),
            self.hidden.len(),
        ]
    }
}

struct Kernels {
    enc_frames: CudaFunction,
    enc_frames16: CudaFunction,
    joint: CudaFunction,
    decide: CudaFunction,
    lstm_cell: CudaFunction,
    frame_start: CudaFunction,
    margin: CudaFunction,
    prompt_relu: CudaFunction,
}

/// The products pinned for the range that holds `streams` rows, each
/// checked at its rows: the encoder projection's `frames` a row, the rest's
/// one.
fn plans(
    handle: &lt::Handle,
    stream: &Arc<CudaStream>,
    w: &Weights,
    ranges: &Ranges,
    streams: usize,
    frames: usize,
    vocab: usize,
) -> Res<Plans> {
    let plan = |what: &str, kind: Kind, m: usize, k: usize, per: usize, bias: u64| {
        let acc = kind == Kind::Tf32Accumulate;
        ranges
            .product(what, kind, m, k, per, streams, |rows, choice| {
                lt::Product::tf32_candidate(
                    handle,
                    what,
                    m as u64,
                    k as u64,
                    rows,
                    bias,
                    acc,
                    WORKSPACE,
                    choice,
                    lt::SERVED,
                )
            })?
            .running_at(handle, (streams * per) as u64)
    };
    // The projector's products take the heuristic's picks: no range table has them.
    let prompt = match &w.prompt {
        None => None,
        Some(p) => Some((
            plan("prompt.linear_1", Kind::Tf32, p.width, ENC, frames, 0)?,
            plan(
                "prompt.linear_2",
                Kind::Tf32,
                ENC,
                p.width,
                frames,
                ptr(&p.b2, stream),
            )?,
        )),
    };
    Ok(Plans {
        prompt,
        enc: plan(
            "joint.enc",
            Kind::Tf32,
            H,
            ENC,
            frames,
            ptr(&w.enc_b, stream),
        )?,
        pred: plan("joint.pred", Kind::Tf32, H, H, 1, ptr(&w.pred_b, stream))?,
        out: plan("joint.out", Kind::Tf32, vocab, H, 1, ptr(&w.out_b, stream))?,
        x: plan("lstm input", Kind::Tf32, 4 * H, H, 1, 0)?,
        h: plan("lstm recurrent", Kind::Tf32Accumulate, 4 * H, H, 1, 0)?,
    })
}

/// [row][layer][H] to [layer][row][H].
fn by_layer(v: &[f32], rows: usize) -> [Vec<f32>; LAYERS] {
    std::array::from_fn(|l| {
        (0..rows)
            .flat_map(|r| {
                v[(r * LAYERS + l) * H..(r * LAYERS + l + 1) * H]
                    .iter()
                    .copied()
            })
            .collect()
    })
}

/// [layer][row][H] back to [row][layer][H].
fn by_row(v: &[Vec<f32>; LAYERS], rows: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| (0..LAYERS).flat_map(move |l| v[l][r * H..(r + 1) * H].iter().copied()))
        .collect()
}

impl Greedy {
    pub fn new(
        ctx: &Arc<CudaContext>,
        a: &Args,
        params: &dyn Params,
        ranges: &Ranges,
    ) -> Res<Self> {
        Self::with(
            ctx,
            params,
            &a.refs,
            a.greedy_kernel.as_deref(),
            ctx.new_stream()?,
            ranges,
        )
    }

    /// Greedy search on `params` from `refs`'s state, its kernels from
    /// `kernel`, on `stream`, which the encoder's layers may share.
    pub fn with(
        ctx: &Arc<CudaContext>,
        params: &dyn Params,
        refs: &Path,
        kernel: Option<&Path>,
        stream: Arc<CudaStream>,
        ranges: &Ranges,
    ) -> Res<Self> {
        let r = Blob::open(refs)?;
        let frames = params.attr(&["frames"])? as usize;
        let (enc, es) = r.f32s("enc")?;
        if es[1..] != [ENC, frames] {
            return Err(format!("enc is {es:?}, not [rows, {ENC}, {frames}]").into());
        }
        let rows = es[0];
        let mut gr = Self::bare(ctx, params, kernel, stream, ranges, rows)?;
        let (g, _) = r.f32s("g")?;
        let (h, _) = r.f32s("h")?;
        let (c, _) = r.f32s("c")?;
        let [h0, h1] = by_layer(&h, rows);
        let [c0, c1] = by_layer(&c, rows);
        let s = gr.stream.clone();
        let b = gr.own_bufs()?;
        b.enc = s.clone_htod(&enc)?;
        b.g = s.clone_htod(&g)?;
        b.h = [s.clone_htod(&h0)?, s.clone_htod(&h1)?];
        b.c = [s.clone_htod(&c0)?, s.clone_htod(&c1)?];
        s.synchronize()?;
        Ok(gr)
    }

    /// Greedy search on `params` for up to `rows` rows, its state and input
    /// zero, its kernels from `kernel`, on `stream`.
    pub fn bare(
        ctx: &Arc<CudaContext>,
        params: &dyn Params,
        kernel: Option<&Path>,
        stream: Arc<CudaStream>,
        ranges: &Ranges,
        rows: usize,
    ) -> Res<Self> {
        let vocab = params.attr(&["vocab"])? as usize;
        let kernels = crate::module(ctx, "greedy.cu", &header(vocab), crate::GREEDY_CU, kernel)?;
        let mut held = Held::new(stream.clone());
        Self::with_module(&kernels, params, stream, ranges, rows, &mut held, None)
    }

    /// `bare` with the crate's greedy.cu compiled against the CUDA headers in
    /// `include`, kept in the cubin cache `cache`, its weights from `held`
    /// and its buffers in `bufs`.
    #[allow(clippy::too_many_arguments)]
    pub fn bare_in(
        ctx: &Arc<CudaContext>,
        params: &dyn Params,
        include: &Path,
        cache: &Path,
        stream: Arc<CudaStream>,
        ranges: &Ranges,
        rows: usize,
        held: &mut Held,
        bufs: Arc<GreedyBufs>,
    ) -> Res<Self> {
        let vocab = params.attr(&["vocab"])? as usize;
        let src = format!("{}{}", header(vocab), crate::GREEDY_CU);
        let kernels = crate::module_in(ctx, "greedy.cu", &src, include, cache)?;
        Self::with_module(&kernels, params, stream, ranges, rows, held, Some(bufs))
    }

    /// Its buffers `bufs`, or its own if none.
    fn with_module(
        kernels: &Arc<CudaModule>,
        params: &dyn Params,
        stream: Arc<CudaStream>,
        ranges: &Ranges,
        rows: usize,
        held: &mut Held,
        bufs: Option<Arc<GreedyBufs>>,
    ) -> Res<Self> {
        let k = Kernels {
            enc_frames: kernels.load_function("enc_frames")?,
            enc_frames16: kernels.load_function("enc_frames16")?,
            joint: kernels.load_function("joint")?,
            decide: kernels.load_function("decide")?,
            lstm_cell: kernels.load_function("lstm_cell")?,
            frame_start: kernels.load_function("frame_start")?,
            margin: kernels.load_function("margin")?,
            prompt_relu: kernels.load_function("prompt_relu")?,
        };
        let p = params;
        let attr = |k: &str| -> Res<usize> { Ok(p.attr(&[k])? as usize) };
        let (frames, symbols, blank) = (attr("frames")?, attr("symbols")?, attr("blank")? as i32);
        let vocab = attr("vocab")?;
        if attr("hidden")? != H {
            return Err("the greedy graph's width is not greedy.cu's H".into());
        }
        let mut load = |key: &str, shape: &[usize]| -> Res<Arc<CudaSlice<f32>>> {
            held.get(&format!("greedy.{key}"), || {
                let (v, s) = p.f32s(key)?;
                if s != shape {
                    return Err(format!("{key} is {s:?}, not {shape:?}").into());
                }
                Ok(v)
            })
        };
        let (enc_b, pred_b, out_b) = (
            load("enc_b", &[H])?,
            load("pred_b", &[H])?,
            load("out_b", &[vocab])?,
        );
        // A trial's directory without the attribute is a model without the projector.
        let (prompts, width) = match p.attr(&["prompts"]) {
            Ok(n) if n > 0.0 => (n as usize, attr("prompt_width")?),
            _ => (0, 0),
        };
        let prompt = match prompts {
            0 => None,
            _ => {
                let own = stream.alloc_zeros::<u32>(rows.max(1))?;
                Some(Projector {
                    x_w: load("prompt1_x", &[width, ENC])?,
                    p_w: load("prompt1_p", &[width, prompts])?,
                    b1: load("prompt1_b", &[width])?,
                    w2: load("prompt2_w", &[ENC, width])?,
                    b2: load("prompt2_b", &[ENC])?,
                    width,
                    prompts,
                    ids: ptr(&own, &stream),
                    own: Some(own),
                })
            }
        };
        let w = Weights {
            enc_w: load("enc_w", &[H, ENC])?,
            pred_w: load("pred_w", &[H, H])?,
            out_w: load("out_w", &[vocab, H])?,
            embed: load("embed", &[vocab, H])?,
            lstm_w: [load("lstm1_w", &[4 * H, H])?, load("lstm2_w", &[4 * H, H])?],
            lstm_r: [load("lstm1_r", &[4 * H, H])?, load("lstm2_r", &[4 * H, H])?],
            lstm_b: [load("lstm1_b", &[4 * H])?, load("lstm2_b", &[4 * H])?],
            enc_b,
            pred_b,
            out_b,
            prompt,
        };
        let handle = lt::Handle::new()?;
        let plans = plans(&handle, &stream, &w, ranges, rows, frames, vocab)?;
        let want = GreedyBufs::sizes(
            rows,
            frames,
            symbols,
            vocab,
            w.prompt.as_ref().map_or(0, |p| p.width),
        );
        let bufs = match bufs {
            Some(b) => b,
            None => Arc::new(GreedyBufs::new(&stream, want)?),
        };
        if bufs
            .lens()
            .iter()
            .zip(want)
            .any(|(&have, want)| have < want)
        {
            return Err(format!(
                "the shared buffers hold {:?}, short of {want:?}",
                bufs.lens()
            )
            .into());
        }
        Ok(Self {
            b: bufs,
            margins: None,
            stream,
            handle,
            k,
            w,
            plans,
            rows,
            frames,
            symbols,
            vocab,
            blank,
        })
    }

    /// The model's language prompts, 0 without the projector.
    pub(crate) fn prompts(&self) -> usize {
        self.w.prompt.as_ref().map_or(0, |p| p.prompts)
    }

    /// Read each step row's prompt id from `ids`, `rows` u32s on the device,
    /// in place of this search's own (all 0). A step's graph captures the
    /// pointer, so it must outlive them.
    pub(crate) fn take_prompts_from(&mut self, ids: &CudaSlice<u32>) -> Res<()> {
        let p = self
            .w
            .prompt
            .as_mut()
            .ok_or("greedy search has no prompt projector")?;
        if ids.len() < self.rows {
            return Err(format!("{} prompt ids for {} rows", ids.len(), self.rows).into());
        }
        p.ids = ptr(ids, &self.stream);
        p.own = None;
        Ok(())
    }

    /// The buffers, for a harness whose search shares them with none.
    fn own_bufs(&mut self) -> Res<&mut GreedyBufs> {
        Arc::get_mut(&mut self.b).ok_or_else(|| "greedy search's buffers are shared".into())
    }

    /// Where a step's state is, by step row: g, then each LSTM layer's h,
    /// then each's c, `H` f32s a row each.
    pub fn state(&self) -> [u64; 1 + 2 * LAYERS] {
        let s = &self.stream;
        [
            ptr(&self.b.g, s),
            ptr(&self.b.h[0], s),
            ptr(&self.b.h[1], s),
            ptr(&self.b.c[0], s),
            ptr(&self.b.c[1], s),
        ]
    }

    /// Keep each decision's best non-blank logit less the blank's, [rows][frames][symbols].
    pub fn keep_margins(&mut self) -> Res<()> {
        self.margins = Some(
            self.stream
                .alloc_zeros(self.rows * self.frames * self.symbols)?,
        );
        Ok(())
    }

    pub fn margins(&self) -> Option<&CudaSlice<f32>> {
        self.margins.as_ref()
    }

    /// The step's tokens [rows][frames][symbols] and whether each row
    /// emitted at its last symbol.
    pub fn out(&self) -> (&CudaSlice<i32>, &CudaSlice<u8>) {
        (&self.b.tokens, &self.b.saturated)
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn symbols(&self) -> usize {
        self.symbols
    }

    /// The products pinned for the row range that holds `streams` rows.
    pub fn plans(&self, ranges: &Ranges, streams: usize) -> Res<Plans> {
        plans(
            &self.handle,
            &self.stream,
            &self.w,
            ranges,
            streams,
            self.frames,
            self.vocab,
        )
    }

    /// `plan` at `n` product rows.
    fn mm(&self, plan: &lt::Product, n: usize, w: &CudaSlice<f32>, x: u64, d: u64) -> Res<()> {
        let s = &self.stream;
        // SAFETY: the plan's shapes are the buffers' (Greedy::bare), sized for at least n rows; every
        // buffer lives as long as `self`.
        unsafe {
            plan.run(
                &self.handle,
                n as u64,
                ptr(w, s),
                x,
                d,
                ptr(&self.b.ws, s),
                s.cu_stream() as _,
            )?
        };
        Ok(())
    }

    /// One step: greedy search over the step's frames for every row, on the
    /// feed's encoder output.
    pub fn step(&self) -> Res<()> {
        self.frames_in(self.rows, &self.k.enc_frames, &self.b.enc)?;
        self.search(self.rows, &self.plans)
    }

    /// One step on our encoder's output, [row][frame][ENC] fp16.
    pub fn step_from16(&self, enc: &CudaSlice<u16>) -> Res<()> {
        self.step16_at(self.rows, &self.plans, enc)
    }

    /// One step of the first `rows` rows on our encoder's output with
    /// `plans`, pinned for the range that holds `rows`.
    pub fn step16_at(&self, rows: usize, plans: &Plans, enc: &CudaSlice<u16>) -> Res<()> {
        if rows > self.rows {
            return Err(format!("{rows} rows, past greedy search's {}", self.rows).into());
        }
        self.frames_in(rows, &self.k.enc_frames16, enc)?;
        self.search(rows, plans)
    }

    fn frames_in<T>(&self, rows: usize, f: &CudaFunction, enc: &CudaSlice<T>) -> Res<()> {
        let s = &self.stream;
        unsafe {
            s.launch_builder(f)
                .arg(enc)
                .arg(&self.b.enc_t)
                .arg(&(rows as i32))
                .arg(&(self.frames as i32))
                .launch(grid(rows, self.frames, NT))?
        };
        Ok(())
    }

    /// The prompt projector over `enc_t` in place: linear_1's product with
    /// the encoder's columns, each row's prompt column, the bias and ReLU,
    /// then linear_2 with its bias.
    fn project(&self, rows: usize, plans: &Plans) -> Res<()> {
        let (Some(p), Some((l1, l2))) = (&self.w.prompt, &plans.prompt) else {
            return Ok(());
        };
        let s = &self.stream;
        let m = rows * self.frames;
        self.mm(l1, m, &p.x_w, ptr(&self.b.enc_t, s), ptr(&self.b.hidden, s))?;
        let n = m * p.width;
        unsafe {
            s.launch_builder(&self.k.prompt_relu)
                .arg(&self.b.hidden)
                .arg(&*p.p_w)
                .arg(&*p.b1)
                .arg(&p.ids)
                .arg(&(rows as i32))
                .arg(&(p.width as i32))
                .arg(&(p.prompts as i32))
                .arg(&(n as i32))
                .launch(grid(n.div_ceil(NT), 1, NT))?
        };
        self.mm(l2, m, &p.w2, ptr(&self.b.hidden, s), ptr(&self.b.enc_t, s))
    }

    fn search(&self, rows: usize, plans: &Plans) -> Res<()> {
        self.project(rows, plans)?;
        let s = &self.stream;
        let frames = self.frames;
        let (n, ri) = (rows * H, rows as i32);
        self.mm(
            &plans.enc,
            rows * frames,
            &self.w.enc_w,
            ptr(&self.b.enc_t, s),
            ptr(&self.b.f, s),
        )?;
        // SAFETY: the flags are a byte a row, at least `rows` of them, and live as long as `self`.
        unsafe {
            cudarc::driver::result::memset_d8_async(
                ptr(&self.b.saturated, s),
                0,
                rows,
                s.cu_stream(),
            )?
        };
        for t in 0..frames {
            unsafe {
                s.launch_builder(&self.k.frame_start)
                    .arg(&self.b.active)
                    .arg(&ri)
                    .launch(grid(rows.div_ceil(NT), 1, NT))?
            };
            let f_t = ptr(&self.b.f, s) + (t * n * 4) as u64;
            for sym in 0..self.symbols {
                self.mm(
                    &plans.pred,
                    rows,
                    &self.w.pred_w,
                    ptr(&self.b.g, s),
                    ptr(&self.b.p, s),
                )?;
                unsafe {
                    s.launch_builder(&self.k.joint)
                        .arg(&f_t)
                        .arg(&self.b.p)
                        .arg(&self.b.z)
                        .arg(&(n as i32))
                        .launch(grid(n.div_ceil(NT), 1, NT))?
                };
                self.mm(
                    &plans.out,
                    rows,
                    &self.w.out_w,
                    ptr(&self.b.z, s),
                    ptr(&self.b.logits, s),
                )?;
                unsafe {
                    s.launch_builder(&self.k.decide)
                        .arg(&self.b.logits)
                        .arg(&*self.w.embed)
                        .arg(&self.b.active)
                        .arg(&self.b.emitted)
                        .arg(&self.b.tokens)
                        .arg(&self.b.saturated)
                        .arg(&self.b.x)
                        .arg(&(frames as i32))
                        .arg(&(self.symbols as i32))
                        .arg(&(t as i32))
                        .arg(&(sym as i32))
                        .arg(&self.blank)
                        .launch(grid(rows, 1, NT))?
                };
                if let Some(m) = &self.margins {
                    unsafe {
                        s.launch_builder(&self.k.margin)
                            .arg(&self.b.logits)
                            .arg(m)
                            .arg(&(frames as i32))
                            .arg(&(self.symbols as i32))
                            .arg(&(t as i32))
                            .arg(&(sym as i32))
                            .arg(&self.blank)
                            .launch(grid(rows, 1, NT))?
                    };
                }
                for l in 0..LAYERS {
                    let input = if l == 0 {
                        ptr(&self.b.x, s)
                    } else {
                        ptr(&self.b.h_new[0], s)
                    };
                    self.mm(
                        &plans.x,
                        rows,
                        &self.w.lstm_w[l],
                        input,
                        ptr(&self.b.gates, s),
                    )?;
                    self.mm(
                        &plans.h,
                        rows,
                        &self.w.lstm_r[l],
                        ptr(&self.b.h[l], s),
                        ptr(&self.b.gates, s),
                    )?;
                    let g = if l == LAYERS - 1 {
                        ptr(&self.b.g, s)
                    } else {
                        0u64
                    };
                    unsafe {
                        s.launch_builder(&self.k.lstm_cell)
                            .arg(&self.b.gates)
                            .arg(&*self.w.lstm_b[l])
                            .arg(&self.b.emitted)
                            .arg(&self.b.h[l])
                            .arg(&self.b.c[l])
                            .arg(&self.b.h_new[l])
                            .arg(&g)
                            .arg(&ri)
                            .launch(grid(n.div_ceil(NT), 1, NT))?
                    };
                }
            }
        }
        Ok(())
    }

    pub fn write(&self, dir: &Path) -> Res<()> {
        let s = &self.stream;
        let rows = self.rows;
        let tokens = s.clone_dtoh(&self.b.tokens)?;
        let sat = s.clone_dtoh(&self.b.saturated)?;
        let g = s.clone_dtoh(&self.b.g)?;
        let h = by_row(
            &[s.clone_dtoh(&self.b.h[0])?, s.clone_dtoh(&self.b.h[1])?],
            rows,
        );
        let c = by_row(
            &[s.clone_dtoh(&self.b.c[0])?, s.clone_dtoh(&self.b.c[1])?],
            rows,
        );
        let f32_out = |key: &'static str, v: &[f32], shape: Vec<usize>| blob::Out {
            key,
            dtype: "f32",
            shape,
            bytes: blob::le(v, f32::to_le_bytes),
        };
        blob::save(
            dir,
            &[
                blob::Out {
                    key: "tokens",
                    dtype: "i32",
                    shape: vec![rows, self.frames, self.symbols],
                    bytes: blob::le(&tokens, i32::to_le_bytes),
                },
                blob::Out {
                    key: "saturated",
                    dtype: "u8",
                    shape: vec![rows],
                    bytes: sat,
                },
                f32_out("g", &g, vec![rows, H]),
                f32_out("h", &h, vec![rows, LAYERS, H]),
                f32_out("c", &c, vec![rows, LAYERS, H]),
            ],
            json!({}),
        )
    }
}

fn stages(gr: &mut Greedy, refs: &Path, dir: &Path) -> Res<()> {
    let r = Blob::open(refs)?;
    let rows = gr.rows;
    let (n, ri) = (rows * H, rows as i32);
    let s = gr.stream.clone();
    let mut out: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let f32_bytes = |v: &[f32]| blob::le(v, f32::to_le_bytes);

    unsafe {
        s.launch_builder(&gr.k.enc_frames)
            .arg(&gr.b.enc)
            .arg(&gr.b.enc_t)
            .arg(&ri)
            .arg(&(gr.frames as i32))
            .launch(grid(rows, gr.frames, NT))?
    };
    out.push((
        "enc_frames.out".into(),
        "f32",
        vec![gr.frames, rows, ENC],
        f32_bytes(&s.clone_dtoh(&gr.b.enc_t)?),
    ));

    let enc16 = s.clone_htod(&r.f16s("enc_frames16.in")?.0)?;
    s.memset_zeros(&mut gr.own_bufs()?.enc_t)?;
    unsafe {
        s.launch_builder(&gr.k.enc_frames16)
            .arg(&enc16)
            .arg(&gr.b.enc_t)
            .arg(&ri)
            .arg(&(gr.frames as i32))
            .launch(grid(rows, gr.frames, NT))?
    };
    out.push((
        "enc_frames16.out".into(),
        "f32",
        vec![gr.frames, rows, ENC],
        f32_bytes(&s.clone_dtoh(&gr.b.enc_t)?),
    ));

    let f = s.clone_htod(&r.f32s("joint.f")?.0)?;
    s.memcpy_htod(&r.f32s("joint.p")?.0, &mut gr.own_bufs()?.p)?;
    unsafe {
        s.launch_builder(&gr.k.joint)
            .arg(&f)
            .arg(&gr.b.p)
            .arg(&gr.b.z)
            .arg(&(n as i32))
            .launch(grid(n.div_ceil(NT), 1, NT))?
    };
    out.push((
        "joint.z".into(),
        "f32",
        vec![rows, H],
        f32_bytes(&s.clone_dtoh(&gr.b.z)?),
    ));

    for d in 0..2 {
        let key = |k: &str| format!("decide{d}.{k}");
        let (t, sym) = (
            r.attr(&[&format!("decide{d}"), "t"])? as usize,
            r.attr(&[&format!("decide{d}"), "s"])? as usize,
        );
        s.memcpy_htod(&r.f32s(&key("logits"))?.0, &mut gr.own_bufs()?.logits)?;
        s.memcpy_htod(&r.u8s(&key("active"))?.0, &mut gr.own_bufs()?.active)?;
        s.memset_zeros(&mut gr.own_bufs()?.tokens)?;
        s.memset_zeros(&mut gr.own_bufs()?.saturated)?;
        unsafe {
            s.launch_builder(&gr.k.decide)
                .arg(&gr.b.logits)
                .arg(&*gr.w.embed)
                .arg(&gr.b.active)
                .arg(&gr.b.emitted)
                .arg(&gr.b.tokens)
                .arg(&gr.b.saturated)
                .arg(&gr.b.x)
                .arg(&(gr.frames as i32))
                .arg(&(gr.symbols as i32))
                .arg(&(t as i32))
                .arg(&(sym as i32))
                .arg(&gr.blank)
                .launch(grid(rows, 1, NT))?
        };
        let tokens = s.clone_dtoh(&gr.b.tokens)?;
        let token: Vec<i32> = (0..rows)
            .map(|row| tokens[(row * gr.frames + t) * gr.symbols + sym])
            .collect();
        out.push((
            key("token"),
            "i32",
            vec![rows],
            blob::le(&token, i32::to_le_bytes),
        ));
        out.push((
            key("emitted"),
            "u8",
            vec![rows],
            s.clone_dtoh(&gr.b.emitted)?,
        ));
        out.push((key("active"), "u8", vec![rows], s.clone_dtoh(&gr.b.active)?));
        out.push((
            key("saturated"),
            "u8",
            vec![rows],
            s.clone_dtoh(&gr.b.saturated)?,
        ));
        out.push((
            key("x"),
            "f32",
            vec![rows, H],
            f32_bytes(&s.clone_dtoh(&gr.b.x)?),
        ));
    }

    for layer in 1..=LAYERS {
        let key = |k: &str| format!("cell{layer}.{k}");
        let l = layer - 1;
        s.memcpy_htod(&r.f32s(&key("gates"))?.0, &mut gr.own_bufs()?.gates)?;
        s.memcpy_htod(&r.u8s(&key("emitted"))?.0, &mut gr.own_bufs()?.emitted)?;
        s.memcpy_htod(&r.f32s(&key("h"))?.0, &mut gr.own_bufs()?.h[l])?;
        s.memcpy_htod(&r.f32s(&key("c"))?.0, &mut gr.own_bufs()?.c[l])?;
        s.memcpy_htod(&r.f32s(&key("g"))?.0, &mut gr.own_bufs()?.g)?;
        let g = if layer == LAYERS {
            ptr(&gr.b.g, &s)
        } else {
            0u64
        };
        unsafe {
            s.launch_builder(&gr.k.lstm_cell)
                .arg(&gr.b.gates)
                .arg(&*gr.w.lstm_b[l])
                .arg(&gr.b.emitted)
                .arg(&gr.b.h[l])
                .arg(&gr.b.c[l])
                .arg(&gr.b.h_new[l])
                .arg(&g)
                .arg(&ri)
                .launch(grid(n.div_ceil(NT), 1, NT))?
        };
        for (k, v) in [
            ("h_new", s.clone_dtoh(&gr.b.h_new[l])?),
            ("h_out", s.clone_dtoh(&gr.b.h[l])?),
            ("c_out", s.clone_dtoh(&gr.b.c[l])?),
            ("g_out", s.clone_dtoh(&gr.b.g)?),
        ] {
            out.push((key(k), "f32", vec![rows, H], f32_bytes(&v)));
        }
    }
    let arrays: Vec<blob::Out> = out
        .iter()
        .map(|(k, dtype, shape, bytes)| blob::Out {
            key: k,
            dtype,
            shape: shape.clone(),
            bytes: bytes.clone(),
        })
        .collect();
    blob::save(dir, &arrays, json!({}))
}

fn time(gr: &Greedy, iters: usize) -> Res<()> {
    let s = &gr.stream;
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let fmt = |v: &[f64]| {
        format!(
            "{:.4} ms (min {:.4}, max {:.4})",
            median(v.to_vec()),
            v.iter().cloned().fold(f64::MAX, f64::min),
            v.iter().cloned().fold(0.0, f64::max)
        )
    };
    let each = |run: &dyn Fn() -> Res<()>| -> Res<Vec<f64>> {
        for _ in 0..20 {
            run()?;
        }
        let mut out = Vec::new();
        for _ in 0..5 {
            let e0 = s.record_event(timing)?;
            for _ in 0..iters {
                run()?;
            }
            let e1 = s.record_event(timing)?;
            e1.synchronize()?;
            out.push(e0.elapsed_ms(&e1)? as f64 / iters as f64);
        }
        Ok(out)
    };
    let launched = each(&|| gr.step())?;
    s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    gr.step()?;
    let graph = s
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
        .ok_or("empty capture")?;
    graph.upload()?;
    let graphed = each(&|| Ok(graph.launch()?))?;
    println!(
        "greedy step, launched: {} per step, median of 5 x {iters}",
        fmt(&launched)
    );
    println!(
        "greedy step, CUDA graph: {} per step, median of 5 x {iters}",
        fmt(&graphed)
    );
    Ok(())
}

/// Greedy search's parameters as `a` names them: the trial's directory, or
/// the runtime file of the package with the meta.json `opened` holds.
pub fn params_of<'a>(
    a: &Args,
    blob: &'a mut Option<Blob>,
    opened: &'a mut Option<crate::Opened>,
) -> Res<Box<dyn Params + 'a>> {
    Ok(match &a.params {
        ParamsFrom::Trial(dir) => {
            *blob = Some(Blob::open(dir)?);
            Box::new(blob.as_ref().unwrap())
        }
        ParamsFrom::Package { dir, right } => {
            let o = opened.insert(crate::Opened::open(dir)?);
            let look = o
                .meta
                .lookaheads
                .iter()
                .find(|l| l.right == *right)
                .ok_or_else(|| format!("no lookahead at R={right}"))?;
            Box::new(crate::params::Greedy {
                rt: &o.runtime,
                blank: o.meta.decoder.blank,
                symbols: o.meta.decoder.symbols,
                frames: look.framing.frames,
            })
        }
    })
}

pub fn main(ctx: &Arc<CudaContext>, a: &Args) -> Res<()> {
    let (mut blob, mut opened) = (None, None);
    let p = params_of(a, &mut blob, &mut opened)?;
    let ranges = Ranges::of(ctx, a.shape().ms(), voxasr_model::Precision::Fp8)?;
    let mut gr = Greedy::new(ctx, a, p.as_ref(), &ranges)?;
    let (major, minor) = crate::nvrtc_version()?;
    eprintln!(
        "{} rows, greedy search; NVRTC {major}.{minor}; {}; {}",
        gr.rows,
        loaded_libraries(),
        ranges
    );
    ranges.require_picks()?;
    match a.cmd.as_str() {
        "greedy-run" => {
            gr.step()?;
            gr.write(a.out.as_deref().ok_or("--out")?)
        }
        "greedy-stages" => stages(&mut gr, &a.refs, a.out.as_deref().ok_or("--out")?),
        "greedy-time" => time(&gr, a.iters),
        c => Err(format!("unknown command {c}").into()),
    }
}

#[cfg(test)]
mod tests;
