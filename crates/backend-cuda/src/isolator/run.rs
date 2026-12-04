//! The isolator's kernels (kernels/isolator.cu) and products on one lane, and one attention block and one Mamba
//! block from them. Tokens are [band][frame] rows of
//! the lane, as the kernels lay them out.

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, PushKernelArg};

use super::stream::{COMPONENTS, CORRECTION_BOUND, MOST_FRAMES};
use super::weights::Weights;
use super::{BANDS, BINS, DT_RANK, FFN, HEAD, HEADS, HOP, INNER, N_FFT, STATE, WIDTH};
use crate::{Res, WORKSPACE, grid, lt, ptr};

/// The threads of the kernels that take a block a token.
const NT: usize = 128;
/// The elementwise kernels' block.
const EACH: usize = 256;
/// The trained attention window (the checkpoint's attention_window_frames).
pub const WINDOW: i32 = 1200;

/// A sequence of tokens: along time, or across the bands in either direction (kernels/isolator.cu's Seq).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Seq {
    pub frames: i32,
    pub across: i32,
    pub backward: i32,
}

// SAFETY: a plain #[repr(C)] struct of i32, laid out as isolator.cu's `Seq`.
unsafe impl DeviceRepr for Seq {}

impl Seq {
    pub fn time(frames: usize) -> Self {
        Self {
            frames: frames as i32,
            across: 0,
            backward: 0,
        }
    }
    pub fn bands(frames: usize, backward: bool) -> Self {
        Self {
            frames: frames as i32,
            across: 1,
            backward: i32::from(backward),
        }
    }
    /// How many sequences one lane's tokens make.
    pub fn count(&self) -> usize {
        if self.across == 1 {
            self.frames as usize
        } else {
            BANDS
        }
    }
}

/// A lane of a step (kernels/isolator.cu's LaneRef): its row in a block's history slab, which slab (0 main, 1
/// crossfade), that slab's slots, its age at the step's first frame, its row in the Mamba slabs, its stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneRef {
    pub hist: i32,
    pub fade: i32,
    pub slots: i32,
    pub first: i32,
    pub state: i32,
    pub stream: i32,
}

// SAFETY: a plain #[repr(C)] struct of i32, laid out as isolator.cu's `LaneRef`.
unsafe impl DeviceRepr for LaneRef {}

/// A stream of a step (kernels/isolator.cu's StreamRef): its slab row, its count of samples, and its first
/// sample or ring position and its total samples, as each kernel reads them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamRef {
    pub row: i32,
    pub count: i32,
    pub first: i64,
    pub total: i64,
}

// SAFETY: #[repr(C)] of i32, i32, i64, i64 (no padding), laid out as isolator.cu's `StreamRef`.
unsafe impl DeviceRepr for StreamRef {}

/// A stream's blend (kernels/isolator.cu's Blend): its main lane, its second lane or -1, the second's weights.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Blend {
    pub main: i32,
    pub second: i32,
    pub w: [f32; MOST_FRAMES],
}

// SAFETY: #[repr(C)] of i32, i32, [f32; 4], laid out as isolator.cu's `Blend`.
unsafe impl DeviceRepr for Blend {}

/// A band's components in a spectrum: the first and the count (kernels/isolator.cu's Band).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Band {
    pub first: i32,
    pub count: i32,
}

// SAFETY: a plain #[repr(C)] struct of i32, laid out as isolator.cu's `Band`.
unsafe impl DeviceRepr for Band {}

pub struct Kernels {
    ln_bf16: CudaFunction,
    ln_add: CudaFunction,
    add_bf16: CudaFunction,
    gelu: CudaFunction,
    to_bf16: CudaFunction,
    rope_write: CudaFunction,
    rope_write_fp8: CudaFunction,
    rope_table: CudaFunction,
    time_attention: CudaFunction,
    time_attention_fp8: CudaFunction,
    time_attention4: CudaFunction,
    time_attention_fp8_4: CudaFunction,
    exclusive: CudaFunction,
    band_attention: CudaFunction,
    conv_silu: CudaFunction,
    softplus_dt: CudaFunction,
    scan: CudaFunction,
    add_cast: CudaFunction,
    cat_cast: CudaFunction,
    frames: CudaFunction,
    enc_in: CudaFunction,
    enc_out: CudaFunction,
    dec_in: CudaFunction,
    dec_out: CudaFunction,
    blend: CudaFunction,
    correction: CudaFunction,
    ola_add: CudaFunction,
    release: CudaFunction,
    history_copy: CudaFunction,
    history_copy_fp8: CudaFunction,
    fir_up: CudaFunction,
    samples_put: CudaFunction,
    fir_down: CudaFunction,
    ring_put: CudaFunction,
    ring_get: CudaFunction,
}

impl Kernels {
    pub fn load(m: &Arc<CudaModule>) -> Res<Self> {
        Ok(Self {
            ln_bf16: m.load_function("ln_bf16")?,
            ln_add: m.load_function("ln_add")?,
            add_bf16: m.load_function("add_bf16")?,
            gelu: m.load_function("gelu")?,
            to_bf16: m.load_function("to_bf16")?,
            rope_write: m.load_function("rope_write")?,
            rope_write_fp8: m.load_function("rope_write_fp8")?,
            rope_table: m.load_function("rope_table")?,
            time_attention: m.load_function("time_attention")?,
            time_attention_fp8: m.load_function("time_attention_fp8")?,
            time_attention4: m.load_function("time_attention4")?,
            time_attention_fp8_4: m.load_function("time_attention_fp8_4")?,
            exclusive: m.load_function("exclusive")?,
            band_attention: m.load_function("band_attention")?,
            conv_silu: m.load_function("conv_silu")?,
            softplus_dt: m.load_function("softplus_dt")?,
            scan: m.load_function("scan")?,
            add_cast: m.load_function("add_cast")?,
            cat_cast: m.load_function("cat_cast")?,
            frames: m.load_function("frames")?,
            enc_in: m.load_function("enc_in")?,
            enc_out: m.load_function("enc_out")?,
            dec_in: m.load_function("dec_in")?,
            dec_out: m.load_function("dec_out")?,
            blend: m.load_function("blend")?,
            correction: m.load_function("correction")?,
            ola_add: m.load_function("ola_add")?,
            release: m.load_function("release")?,
            history_copy: m.load_function("history_copy")?,
            history_copy_fp8: m.load_function("history_copy_fp8")?,
            fir_up: m.load_function("fir_up")?,
            samples_put: m.load_function("samples_put")?,
            fir_down: m.load_function("fir_down")?,
            ring_put: m.load_function("ring_put")?,
            ring_get: m.load_function("ring_get")?,
        })
    }
}

/// The device, the kernels and cuBLASLt for the isolator's work on one stream.
pub struct Dev {
    pub stream: Arc<CudaStream>,
    pub k: Kernels,
    pub handle: lt::Handle,
    pub ws: CudaSlice<u8>,
    /// The rotary angles' cos and sin rope_write reads (kernels/isolator.cu's rope_table).
    pub rope: CudaSlice<f32>,
}

/// kernels/isolator.cu's ROPE_POSITIONS.
const ROPE_POSITIONS: usize = 1024;

type B16 = CudaSlice<u16>;
type F32 = CudaSlice<f32>;

fn each(count: usize) -> cudarc::driver::LaunchConfig {
    grid(count.div_ceil(EACH), 1, EACH)
}

impl Dev {
    pub fn new(stream: Arc<CudaStream>, module: &Arc<CudaModule>) -> Res<Self> {
        let k = Kernels::load(module)?;
        let mut rope = stream.alloc_zeros::<f32>(ROPE_POSITIONS * HEAD)?;
        let mut l = stream.launch_builder(&k.rope_table);
        l.arg(&mut rope);
        unsafe { l.launch(each(ROPE_POSITIONS * HEAD / 2))? };
        Ok(Self {
            k,
            handle: lt::Handle::new()?,
            ws: stream.alloc_zeros::<u8>(WORKSPACE)?,
            rope,
            stream,
        })
    }

    pub fn up<T: DeviceRepr + Clone>(&self, v: &[T]) -> Res<CudaSlice<T>> {
        Ok(self.stream.clone_htod(v)?)
    }

    pub fn zeros<T: DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        n: usize,
    ) -> Res<CudaSlice<T>> {
        Ok(self.stream.alloc_zeros::<T>(n)?)
    }

    pub fn ln_bf16(&self, x: &F32, out: &mut B16, g: &F32, b: &F32, tokens: usize) -> Res<()> {
        let mut l = self.stream.launch_builder(&self.k.ln_bf16);
        l.arg(x).arg(out).arg(g).arg(b);
        unsafe { l.launch(grid(tokens, 1, NT))? };
        Ok(())
    }

    pub fn ln_add(&self, x: &B16, residual: &mut F32, g: &F32, b: &F32, tokens: usize) -> Res<()> {
        let mut l = self.stream.launch_builder(&self.k.ln_add);
        l.arg(x).arg(residual).arg(g).arg(b);
        unsafe { l.launch(grid(tokens, 1, NT))? };
        Ok(())
    }

    pub fn add_bf16(&self, residual: &mut F32, d: &B16, count: usize) -> Res<()> {
        let n = count as i64;
        let mut l = self.stream.launch_builder(&self.k.add_bf16);
        l.arg(residual).arg(d).arg(&n);
        unsafe { l.launch(each(count))? };
        Ok(())
    }

    pub fn gelu(&self, x: &B16, y: &mut B16, count: usize) -> Res<()> {
        let n = count as i64;
        let mut l = self.stream.launch_builder(&self.k.gelu);
        l.arg(x).arg(y).arg(&n);
        unsafe { l.launch(each(count))? };
        Ok(())
    }

    pub fn to_bf16(&self, x: &F32, y: &mut B16, count: usize) -> Res<()> {
        let n = count as i64;
        let mut l = self.stream.launch_builder(&self.k.to_bf16);
        l.arg(x).arg(y).arg(&n);
        unsafe { l.launch(each(count))? };
        Ok(())
    }

    /// The step's rotated queries to `q`, each lane's rotated keys and values to slots first.. of its history.
    pub fn rope_write(
        &self,
        qkv: &B16,
        q: &mut B16,
        h: &Hist,
        lanes: &CudaSlice<LaneRef>,
        frames: usize,
        n: usize,
    ) -> Res<()> {
        let f = frames as i32;
        let mut l = self.stream.launch_builder(&self.k.rope_write);
        l.arg(qkv)
            .arg(q)
            .arg(h.main_k)
            .arg(h.main_v)
            .arg(h.fade_k)
            .arg(h.fade_v)
            .arg(lanes)
            .arg(&f)
            .arg(&self.rope);
        unsafe { l.launch(grid(n * BANDS * frames, 1, HEADS * HEAD / 2))? };
        Ok(())
    }

    /// rope_write with the history in FP8: each head's rotated key and value at a frame as E4M3 codes and a scale.
    pub fn rope_write_fp8(
        &self,
        qkv: &B16,
        q: &mut B16,
        h: &Hist8,
        lanes: &CudaSlice<LaneRef>,
        frames: usize,
        n: usize,
    ) -> Res<()> {
        let f = frames as i32;
        let mut l = self.stream.launch_builder(&self.k.rope_write_fp8);
        l.arg(qkv).arg(q);
        for slab in [h.main_k, h.main_v, h.fade_k, h.fade_v] {
            l.arg(&slab.codes).arg(&slab.scales);
        }
        l.arg(lanes).arg(&f).arg(&self.rope);
        unsafe { l.launch(grid(n * BANDS * frames, 1, HEADS * HEAD / 2))? };
        Ok(())
    }

    /// time_attention over an FP8 history, each key and value read back as its code times its scale in bf16.
    pub fn time_attention_fp8(
        &self,
        q: &B16,
        h: &Hist8,
        lanes: &CudaSlice<LaneRef>,
        out: &mut B16,
        frames: usize,
        n: usize,
    ) -> Res<()> {
        let kernel = match frames {
            1 | 2 => &self.k.time_attention_fp8,
            3 | 4 => &self.k.time_attention_fp8_4,
            _ => {
                return Err(
                    format!("time attention takes 1 to 4 frames a step, not {frames}").into(),
                );
            }
        };
        let f = frames as i32;
        let mut l = self.stream.launch_builder(kernel);
        l.arg(q);
        for slab in [h.main_k, h.main_v, h.fade_k, h.fade_v] {
            l.arg(&slab.codes).arg(&slab.scales);
        }
        l.arg(lanes).arg(out).arg(&f).arg(&WINDOW);
        unsafe { l.launch(grid(n * BANDS * HEADS, 1, NT))? };
        Ok(())
    }

    /// At most 4 frames a step over `n` lanes: 1 or 2 by kernels/isolator.cu's TA_FRAMES kernel, 3 or 4 by its
    /// 4-frame one.
    pub fn time_attention(
        &self,
        q: &B16,
        h: &Hist,
        lanes: &CudaSlice<LaneRef>,
        out: &mut B16,
        frames: usize,
        n: usize,
    ) -> Res<()> {
        // Each kernel holds its most query frames in registers and drops any beyond.
        let kernel = match frames {
            1 | 2 => &self.k.time_attention,
            3 | 4 => &self.k.time_attention4,
            _ => {
                return Err(
                    format!("time attention takes 1 to 4 frames a step, not {frames}").into(),
                );
            }
        };
        let f = frames as i32;
        let mut l = self.stream.launch_builder(kernel);
        l.arg(q)
            .arg(h.main_k)
            .arg(h.main_v)
            .arg(h.fade_k)
            .arg(h.fade_v)
            .arg(lanes)
            .arg(out)
            .arg(&f)
            .arg(&WINDOW);
        unsafe { l.launch(grid(n * BANDS * HEADS, 1, NT))? };
        Ok(())
    }

    pub fn exclusive(&self, out: &mut B16, qkv: &B16, tokens: usize) -> Res<()> {
        let mut l = self.stream.launch_builder(&self.k.exclusive);
        l.arg(out).arg(qkv);
        unsafe { l.launch(grid(tokens, 1, HEADS * 32))? };
        Ok(())
    }

    /// Over `lanes` lanes' tokens, [lane][band][frame].
    pub fn band_attention(&self, qkv: &B16, out: &mut B16, frames: usize, lanes: usize) -> Res<()> {
        let f = frames as i32;
        let mut l = self.stream.launch_builder(&self.k.band_attention);
        l.arg(qkv).arg(out).arg(&f);
        unsafe { l.launch(grid(lanes * frames * HEADS, 1, 64))? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_silu(
        &self,
        xz: &B16,
        tail: &mut B16,
        u: &mut B16,
        w: &F32,
        bias: &F32,
        seq: Seq,
        lanes: &CudaSlice<LaneRef>,
        nlanes: usize,
    ) -> Res<()> {
        let n = (seq.count() * nlanes) as i64;
        let mut l = self.stream.launch_builder(&self.k.conv_silu);
        l.arg(xz)
            .arg(tail)
            .arg(u)
            .arg(w)
            .arg(bias)
            .arg(&seq)
            .arg(&n)
            .arg(lanes);
        unsafe { l.launch(each(n as usize * INNER))? };
        Ok(())
    }

    pub fn softplus_dt(&self, dtp: &B16, bias: &F32, delta: &mut F32, tokens: usize) -> Res<()> {
        let n = tokens as i64;
        let mut l = self.stream.launch_builder(&self.k.softplus_dt);
        l.arg(dtp).arg(bias).arg(delta).arg(&n);
        unsafe { l.launch(each(tokens * INNER))? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan(
        &self,
        u: &B16,
        delta: &F32,
        bc: &B16,
        xz: &B16,
        a_log: &F32,
        d: &F32,
        state: &mut F32,
        y: &mut B16,
        seq: Seq,
        lanes: &CudaSlice<LaneRef>,
        nlanes: usize,
    ) -> Res<()> {
        let n = (seq.count() * nlanes) as i64;
        let mut l = self.stream.launch_builder(&self.k.scan);
        l.arg(u)
            .arg(delta)
            .arg(bc)
            .arg(xz)
            .arg(a_log)
            .arg(d)
            .arg(state)
            .arg(y)
            .arg(&seq)
            .arg(&n)
            .arg(lanes);
        unsafe { l.launch(each(n as usize * INNER))? };
        Ok(())
    }

    /// `count` analysis frames of each of `n` streams from its sample ring (out [stream][frame][N_FFT]).
    pub fn frames(
        &self,
        audio: &F32,
        ring: usize,
        streams: &CudaSlice<StreamRef>,
        count: usize,
        n: usize,
        out: &mut F32,
    ) -> Res<()> {
        let (r, c) = (ring as i64, count as i32);
        let mut l = self.stream.launch_builder(&self.k.frames);
        l.arg(audio).arg(&r).arg(streams).arg(&c).arg(out);
        unsafe { l.launch(grid((count * N_FFT).div_ceil(EACH), n, EACH))? };
        Ok(())
    }

    /// The band encoders' normed, padded input [band][frame][ENC_IN] from spectra [frame][COMPONENTS].
    pub fn enc_in(
        &self,
        spec: &F32,
        bands: &CudaSlice<Band>,
        g: &F32,
        b: &F32,
        out: &mut B16,
        count: usize,
    ) -> Res<()> {
        let c = count as i32;
        let mut l = self.stream.launch_builder(&self.k.enc_in);
        l.arg(spec).arg(bands).arg(g).arg(b).arg(out).arg(&c);
        unsafe { l.launch(grid(BANDS * count, 1, NT))? };
        Ok(())
    }

    /// The encoder's output and embeddings into x, [lane][band][frame][WIDTH], each of `nlanes` lanes its stream's.
    #[allow(clippy::too_many_arguments)]
    pub fn enc_out(
        &self,
        enc: &B16,
        band_emb: &F32,
        look: &F32,
        x: &mut F32,
        lanes: &CudaSlice<LaneRef>,
        count: usize,
        streams: usize,
        nlanes: usize,
    ) -> Res<()> {
        let (c, s) = (count as i32, streams as i32);
        let mut l = self.stream.launch_builder(&self.k.enc_out);
        l.arg(enc)
            .arg(band_emb)
            .arg(look)
            .arg(x)
            .arg(lanes)
            .arg(&c)
            .arg(&s);
        unsafe { l.launch(grid((BANDS * count * WIDTH).div_ceil(EACH), nlanes, EACH))? };
        Ok(())
    }

    /// The decoder heads' input [band][lane x count + frame][WIDTH] from x [lane][band][frame][WIDTH].
    #[allow(clippy::too_many_arguments)]
    pub fn dec_in(
        &self,
        x: &F32,
        scale1: &F32,
        shift: &F32,
        g: &F32,
        b: &F32,
        out: &mut B16,
        count: usize,
        lanes: usize,
    ) -> Res<()> {
        let (c, n) = (count as i32, lanes as i32);
        let mut l = self.stream.launch_builder(&self.k.dec_in);
        l.arg(x)
            .arg(scale1)
            .arg(shift)
            .arg(g)
            .arg(b)
            .arg(out)
            .arg(&c)
            .arg(&n);
        unsafe { l.launch(grid(lanes * BANDS * count, 1, NT))? };
        Ok(())
    }

    /// The decoder's band rows [band][row][DEC_OUT] gathered to raw [row][BINS][4].
    pub fn dec_out(&self, y: &B16, bands: &CudaSlice<Band>, raw: &mut F32, rows: usize) -> Res<()> {
        let r = rows as i32;
        let mut l = self.stream.launch_builder(&self.k.dec_out);
        l.arg(y).arg(bands).arg(raw).arg(&r);
        unsafe { l.launch(each(rows * COMPONENTS * 2))? };
        Ok(())
    }

    /// Each of `n` streams' decoder output from its lanes' (raw [lane][frame][BINS x 4]), blended in a crossfade.
    pub fn blend(
        &self,
        raw: &F32,
        blends: &CudaSlice<Blend>,
        out: &mut F32,
        count: usize,
        n: usize,
    ) -> Res<()> {
        let c = count as i32;
        let mut l = self.stream.launch_builder(&self.k.blend);
        l.arg(raw).arg(blends).arg(out).arg(&c);
        unsafe { l.launch(grid((count * COMPONENTS * 2).div_ceil(EACH), n, EACH))? };
        Ok(())
    }

    /// Each of `n` streams' `count` frames of `width` values into (`put`) or out of its ring of `kept` frames.
    #[allow(clippy::too_many_arguments)]
    pub fn ring(
        &self,
        put: bool,
        src: &F32,
        ring: &mut F32,
        streams: &CudaSlice<StreamRef>,
        count: usize,
        width: usize,
        kept: usize,
        n: usize,
    ) -> Res<()> {
        let (c, w, k) = (count as i32, width as i32, kept as i32);
        let f = if put {
            &self.k.ring_put
        } else {
            &self.k.ring_get
        };
        let mut l = self.stream.launch_builder(f);
        l.arg(src).arg(ring).arg(streams).arg(&c).arg(&w).arg(&k);
        unsafe { l.launch(grid((count * width).div_ceil(EACH), n, EACH))? };
        Ok(())
    }

    /// The correction of `count` frames' spectra by their raw decoder outputs.
    pub fn correction(&self, spec: &F32, raw: &F32, delta: &mut F32, count: usize) -> Res<()> {
        let c = count as i32;
        let mut l = self.stream.launch_builder(&self.k.correction);
        l.arg(spec)
            .arg(raw)
            .arg(delta)
            .arg(&c)
            .arg(&CORRECTION_BOUND);
        unsafe { l.launch(each(count * BINS))? };
        Ok(())
    }

    /// Each of `n` streams' `count` synthesized frames overlap-added into its rings.
    #[allow(clippy::too_many_arguments)]
    pub fn ola_add(
        &self,
        frames: &F32,
        w2: &F32,
        ola: &mut F32,
        env: &mut F32,
        ring: usize,
        streams: &CudaSlice<StreamRef>,
        count: usize,
        n: usize,
    ) -> Res<()> {
        let (r, c) = (ring as i64, count as i32);
        let mut l = self.stream.launch_builder(&self.k.ola_add);
        l.arg(frames)
            .arg(w2)
            .arg(ola)
            .arg(env)
            .arg(&r)
            .arg(streams)
            .arg(&c);
        unsafe { l.launch(grid((N_FFT + (count - 1) * HOP).div_ceil(EACH), n, EACH))? };
        Ok(())
    }

    /// Each of `n` streams' released samples into out ([stream][TICK]).
    #[allow(clippy::too_many_arguments)]
    pub fn release(
        &self,
        audio: &F32,
        aring: usize,
        ola: &mut F32,
        env: &mut F32,
        oring: usize,
        streams: &CudaSlice<StreamRef>,
        out: &mut F32,
        per: usize,
        n: usize,
    ) -> Res<()> {
        let (a, o, p) = (aring as i64, oring as i64, per as i32);
        let mut l = self.stream.launch_builder(&self.k.release);
        l.arg(audio)
            .arg(&a)
            .arg(ola)
            .arg(env)
            .arg(&o)
            .arg(streams)
            .arg(out)
            .arg(&p);
        unsafe { l.launch(grid(per.div_ceil(EACH), n, EACH))? };
        Ok(())
    }

    /// The 16 to 48 kHz FIR over `n` streams' new 16 kHz samples (at most `most` a stream), from rings of `iring`
    /// into the 48 kHz rings of `aring` (kernels/isolator.cu's fir_up).
    #[allow(clippy::too_many_arguments)]
    pub fn fir_up(
        &self,
        in16: &F32,
        iring: usize,
        audio: &mut F32,
        aring: usize,
        taps: &F32,
        streams: &CudaSlice<StreamRef>,
        most: usize,
        n: usize,
    ) -> Res<()> {
        let (i, a, k) = (iring as i64, aring as i64, taps.len() as i32);
        let mut l = self.stream.launch_builder(&self.k.fir_up);
        l.arg(in16)
            .arg(&i)
            .arg(audio)
            .arg(&a)
            .arg(taps)
            .arg(&k)
            .arg(streams);
        unsafe { l.launch(grid((3 * most).div_ceil(EACH).max(1), n, EACH))? };
        Ok(())
    }

    /// `n` streams' samples of `src` ([stream][per], at most `most` each) into their rings of `rsize`.
    #[allow(clippy::too_many_arguments)]
    pub fn samples_put(
        &self,
        src: &F32,
        per: usize,
        ring: &mut F32,
        rsize: usize,
        streams: &CudaSlice<StreamRef>,
        most: usize,
        n: usize,
    ) -> Res<()> {
        let (p, r) = (per as i32, rsize as i64);
        let mut l = self.stream.launch_builder(&self.k.samples_put);
        l.arg(src).arg(&p).arg(ring).arg(&r).arg(streams);
        unsafe { l.launch(grid(most.div_ceil(EACH).max(1), n, EACH))? };
        Ok(())
    }

    /// The 48 to 16 kHz FIR: `n` streams' next 16 kHz outputs (at most `most` a stream) from their released 48 kHz
    /// rings of `rsize` into `out` ([stream][per]).
    #[allow(clippy::too_many_arguments)]
    pub fn fir_down(
        &self,
        r48: &F32,
        rsize: usize,
        taps: &F32,
        streams: &CudaSlice<StreamRef>,
        out: &mut F32,
        per: usize,
        most: usize,
        n: usize,
    ) -> Res<()> {
        let (r, k, p) = (rsize as i64, taps.len() as i32, per as i32);
        let mut l = self.stream.launch_builder(&self.k.fir_down);
        l.arg(r48)
            .arg(&r)
            .arg(taps)
            .arg(&k)
            .arg(streams)
            .arg(out)
            .arg(&p);
        unsafe { l.launch(grid(most.div_ceil(EACH).max(1), n, EACH))? };
        Ok(())
    }

    /// Slab row `row`'s first `copy` slots of a history `from_slots` long into one `to_slots` long.
    pub fn history_copy(
        &self,
        from: &B16,
        from_slots: usize,
        to: &mut B16,
        to_slots: usize,
        copy: usize,
        row: usize,
    ) -> Res<()> {
        let (f, t, c, r) = (from_slots as i32, to_slots as i32, copy as i32, row as i32);
        let mut l = self.stream.launch_builder(&self.k.history_copy);
        l.arg(from).arg(&f).arg(to).arg(&t).arg(&c).arg(&r);
        unsafe { l.launch(each(BANDS * HEADS * copy * HEAD))? };
        Ok(())
    }

    /// history_copy for an FP8 history: the codes and each copied slot's scale.
    pub fn history_copy_fp8(
        &self,
        from: &Fp8Slab,
        from_slots: usize,
        to: &mut Fp8Slab,
        to_slots: usize,
        copy: usize,
        row: usize,
    ) -> Res<()> {
        let (f, t, c, r) = (from_slots as i32, to_slots as i32, copy as i32, row as i32);
        let mut l = self.stream.launch_builder(&self.k.history_copy_fp8);
        l.arg(&from.codes)
            .arg(&from.scales)
            .arg(&f)
            .arg(&mut to.codes)
            .arg(&mut to.scales)
            .arg(&t)
            .arg(&c)
            .arg(&r);
        unsafe { l.launch(each(BANDS * HEADS * copy * HEAD))? };
        Ok(())
    }

    pub fn add_cast(&self, a: &B16, x: &F32, out: &mut B16, count: usize) -> Res<()> {
        let n = count as i64;
        let mut l = self.stream.launch_builder(&self.k.add_cast);
        l.arg(a).arg(x).arg(out).arg(&n);
        unsafe { l.launch(each(count))? };
        Ok(())
    }

    pub fn cat_cast(&self, fwd: &B16, bwd: &B16, x: &F32, out: &mut B16, tokens: usize) -> Res<()> {
        let n = tokens as i64;
        let mut l = self.stream.launch_builder(&self.k.cat_cast);
        l.arg(fwd).arg(bwd).arg(x).arg(out).arg(&n);
        unsafe { l.launch(each(tokens * WIDTH))? };
        Ok(())
    }
}

/// A linear layer as a bf16 product: its weight [m][k] and its bias in bf16 (cuBLASLt plans no bf16 output with an
/// fp32 bias on sm_120), accumulated in fp32 and rounded once.
pub struct Linear {
    pub product: lt::Product,
    pub w: B16,
    pub bias: Option<B16>,
    pub m: usize,
    pub k: usize,
}

/// A Mamba's intermediates (Mamba::run's), for at most the tokens they were made for.
pub struct MambaScratch {
    xz: B16,
    u: B16,
    dt: B16,
    bc: B16,
    dtp: B16,
    delta: F32,
    y: B16,
}

/// The blocks' intermediates at fixed addresses, for at most `tokens` tokens a step: one set reused block after
/// block, so a step's CUDA graph holds no allocation. Each is written before it is read within a block.
pub struct Scratch {
    a: B16,
    qkv: B16,
    q: B16,
    att: B16,
    p: B16,
    f0: B16,
    g: B16,
    xb: B16,
    m: B16,
    o: B16,
    f: B16,
    b: B16,
    cat: B16,
    no_tail: B16,
    no_state: F32,
    mamba: MambaScratch,
}

impl Scratch {
    pub fn new(dev: &Dev, tokens: usize) -> Res<Self> {
        let n = tokens;
        let b16 = |len: usize| dev.zeros::<u16>(len);
        Ok(Self {
            a: b16(n * WIDTH)?,
            qkv: b16(n * 3 * WIDTH)?,
            q: b16(n * WIDTH)?,
            att: b16(n * WIDTH)?,
            p: b16(n * WIDTH)?,
            f0: b16(n * FFN)?,
            g: b16(n * FFN)?,
            xb: b16(n * WIDTH)?,
            m: b16(n * WIDTH)?,
            o: b16(n * WIDTH)?,
            f: b16(n * WIDTH)?,
            b: b16(n * WIDTH)?,
            cat: b16(n * 2 * WIDTH)?,
            no_tail: b16(1)?,
            no_state: dev.zeros::<f32>(1)?,
            mamba: MambaScratch {
                xz: b16(n * 2 * INNER)?,
                u: b16(n * INNER)?,
                dt: b16(n * DT_RANK)?,
                bc: b16(n * 2 * STATE)?,
                dtp: b16(n * INNER)?,
                delta: dev.zeros::<f32>(n * INNER)?,
                y: b16(n * INNER)?,
            },
        })
    }
}

impl Linear {
    /// Rows `rows0..rows0 + m` of the weight `name` (all of it with `rows` None), with bias `bias` if named,
    /// pinned to one algorithm that runs at every token count in `tokens` (lt::pin_every).
    pub fn new(
        dev: &Dev,
        weights: &Weights,
        name: &str,
        bias: Option<&str>,
        rows: Option<(usize, usize)>,
        tokens: &[u64],
    ) -> Res<Self> {
        let (shape, w) = weights
            .bf16
            .get(name)
            .ok_or_else(|| format!("no bf16 weight {name}"))?;
        let (m_all, k) = (shape[0], shape[1]);
        let (lo, m) = rows.unwrap_or((0, m_all));
        let w = dev.up(&w[lo * k..(lo + m) * k])?;
        let bias = match bias {
            Some(b) => {
                let (_, v) = weights
                    .f32
                    .get(b)
                    .ok_or_else(|| format!("no fp32 bias {b}"))?;
                Some(
                    dev.up(&v[lo..lo + m]
                        .iter()
                        .map(|&x| super::weights::bf16(x))
                        .collect::<Vec<u16>>())?,
                )
            }
            None => None,
        };
        let b = bias
            .as_ref()
            .map_or(lt::Bias::None, |b| lt::Bias::Bf16(ptr(b, &dev.stream)));
        let most = tokens.iter().copied().max().ok_or("no token counts")?;
        let product = lt::pin_every(&dev.handle, tokens, |choice| {
            lt::Product::bf16_candidate(
                &dev.handle,
                name,
                m as u64,
                k as u64,
                most,
                b,
                lt::Out::Bf16,
                1,
                WORKSPACE,
                choice,
                lt::SERVED,
            )
        })?;
        Ok(Self {
            product,
            w,
            bias,
            m,
            k,
        })
    }

    pub fn run(&self, dev: &Dev, x: &B16, d: &mut B16, tokens: usize) -> Res<()> {
        let s = &dev.stream;
        // SAFETY: x holds tokens rows of k, d tokens rows of m, both on this stream; the weight and bias live in self.
        unsafe {
            self.product.run(
                &dev.handle,
                tokens as u64,
                ptr(&self.w, s),
                ptr(x, s),
                ptr(d, s),
                ptr(&dev.ws, s),
                s.cu_stream() as _,
            )?
        };
        Ok(())
    }
}

/// An fp32 vector of the weights on the device.
pub fn vector(dev: &Dev, weights: &Weights, name: &str) -> Res<F32> {
    let (_, v) = weights
        .f32
        .get(name)
        .ok_or_else(|| format!("no fp32 tensor {name}"))?;
    dev.up(v)
}

/// A block's history slabs, the main lanes' and the crossfade lanes', keys and values ([row][band][head][slot][HEAD]),
/// which a step's lanes index (LaneRef).
pub struct Hist<'a> {
    pub main_k: &'a B16,
    pub main_v: &'a B16,
    pub fade_k: &'a B16,
    pub fade_v: &'a B16,
}

/// A slab of keys or values in FP8 E4M3 ([row][band][head][slot][HEAD]), and a scale a slot ([row][band][head][slot]).
pub struct Fp8Slab {
    pub codes: CudaSlice<u8>,
    pub scales: F32,
}

impl Fp8Slab {
    /// A slab of `slots` slots of every band and head a row, zero.
    pub fn zeros(d: &Dev, rows: usize, slots: usize) -> Res<Self> {
        Ok(Self {
            codes: d.zeros(rows * BANDS * HEADS * slots * HEAD)?,
            scales: d.zeros(rows * BANDS * HEADS * slots)?,
        })
    }
}

/// Hist with the history in FP8.
pub struct Hist8<'a> {
    pub main_k: &'a Fp8Slab,
    pub main_v: &'a Fp8Slab,
    pub fade_k: &'a Fp8Slab,
    pub fade_v: &'a Fp8Slab,
}

/// A block's history, in bf16 or in FP8.
#[derive(Clone, Copy)]
pub enum History<'a> {
    Bf16(&'a Hist<'a>),
    Fp8(&'a Hist8<'a>),
}

/// One attention block's products and parameters (DualPathAttention).
pub struct Attention {
    pub qkv: Linear,
    pub proj: Linear,
    pub ffn0: Linear,
    pub ffn3: Linear,
    pub norm1: (F32, F32),
    pub norm2: (F32, F32),
    pub band_qkv: Linear,
    pub band_out: Linear,
    pub linear1: Linear,
    pub linear2: Linear,
    pub band_norm1: (F32, F32),
    pub band_norm2: (F32, F32),
}

fn norm(dev: &Dev, w: &Weights, at: &str) -> Res<(F32, F32)> {
    Ok((
        vector(dev, w, &format!("{at}.weight"))?,
        vector(dev, w, &format!("{at}.bias"))?,
    ))
}

impl Attention {
    pub fn new(dev: &Dev, w: &Weights, block: usize, tokens: &[u64]) -> Res<Self> {
        let tt = format!("blocks.{block}.time_transformer");
        let bt = format!("blocks.{block}.band_transformer");
        let lin = |at: &str| {
            Linear::new(
                dev,
                w,
                &format!("{at}.weight"),
                Some(&format!("{at}.bias")),
                None,
                tokens,
            )
        };
        Ok(Self {
            qkv: lin(&format!("{tt}.attn.qkv"))?,
            proj: lin(&format!("{tt}.attn.proj"))?,
            ffn0: lin(&format!("{tt}.ffn.0"))?,
            ffn3: lin(&format!("{tt}.ffn.3"))?,
            norm1: norm(dev, w, &format!("{tt}.norm1"))?,
            norm2: norm(dev, w, &format!("{tt}.norm2"))?,
            band_qkv: Linear::new(
                dev,
                w,
                &format!("{bt}.self_attn.in_proj_weight"),
                Some(&format!("{bt}.self_attn.in_proj_bias")),
                None,
                tokens,
            )?,
            band_out: lin(&format!("{bt}.self_attn.out_proj"))?,
            linear1: lin(&format!("{bt}.linear1"))?,
            linear2: lin(&format!("{bt}.linear2"))?,
            band_norm1: norm(dev, w, &format!("{bt}.norm1"))?,
            band_norm2: norm(dev, w, &format!("{bt}.norm2"))?,
        })
    }

    /// The block on each of `nlanes` lanes of x ([lane][band][frame][WIDTH], fp32), in place, the products over
    /// every lane's rows at once; each lane's history (`lanes`, in `h`) takes its step's keys and values.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        dev: &Dev,
        x: &mut F32,
        h: History,
        lanes: &CudaSlice<LaneRef>,
        nlanes: usize,
        frames: usize,
        s: &mut Scratch,
    ) -> Res<()> {
        let n = nlanes * BANDS * frames;
        let (a, qkv, q, att) = (&mut s.a, &mut s.qkv, &mut s.q, &mut s.att);
        let (p, f0, g) = (&mut s.p, &mut s.f0, &mut s.g);
        dev.ln_bf16(x, a, &self.norm1.0, &self.norm1.1, n)?;
        self.qkv.run(dev, a, qkv, n)?;
        match h {
            History::Bf16(h) => {
                dev.rope_write(qkv, q, h, lanes, frames, nlanes)?;
                dev.time_attention(q, h, lanes, att, frames, nlanes)?;
            }
            History::Fp8(h) => {
                dev.rope_write_fp8(qkv, q, h, lanes, frames, nlanes)?;
                dev.time_attention_fp8(q, h, lanes, att, frames, nlanes)?;
            }
        }
        dev.exclusive(att, qkv, n)?;
        self.proj.run(dev, att, p, n)?;
        dev.add_bf16(x, p, n * WIDTH)?;
        dev.ln_bf16(x, a, &self.norm2.0, &self.norm2.1, n)?;
        self.ffn0.run(dev, a, f0, n)?;
        dev.gelu(f0, g, n * FFN)?;
        self.ffn3.run(dev, g, p, n)?;
        dev.add_bf16(x, p, n * WIDTH)?;
        dev.ln_bf16(x, a, &self.band_norm1.0, &self.band_norm1.1, n)?;
        self.band_qkv.run(dev, a, qkv, n)?;
        dev.band_attention(qkv, att, frames, nlanes)?;
        self.band_out.run(dev, att, p, n)?;
        dev.add_bf16(x, p, n * WIDTH)?;
        dev.ln_bf16(x, a, &self.band_norm2.0, &self.band_norm2.1, n)?;
        self.linear1.run(dev, a, f0, n)?;
        dev.gelu(f0, g, n * FFN)?;
        self.linear2.run(dev, g, p, n)?;
        dev.add_bf16(x, p, n * WIDTH)?;
        Ok(())
    }
}

/// One Mamba's products and parameters (model.Mamba): in_proj, the x product split into dt and (b, c), dt_proj
/// and out_proj, and its convolution, step-size bias, A_log and D in fp32.
pub struct Mamba {
    pub in_proj: Linear,
    pub x_dt: Linear,
    pub x_bc: Linear,
    pub dt_proj: Linear,
    pub out_proj: Linear,
    pub conv_w: F32,
    pub conv_b: F32,
    pub dt_bias: F32,
    pub a_log: F32,
    pub d: F32,
}

impl Mamba {
    pub fn new(dev: &Dev, w: &Weights, at: &str, tokens: &[u64]) -> Res<Self> {
        let lin = |name: &str, rows| {
            Linear::new(dev, w, &format!("{at}.{name}.weight"), None, rows, tokens)
        };
        Ok(Self {
            in_proj: lin("in_proj", None)?,
            x_dt: lin("x_proj", Some((0, DT_RANK)))?,
            x_bc: lin("x_proj", Some((DT_RANK, 2 * STATE)))?,
            dt_proj: lin("dt_proj", None)?,
            out_proj: lin("out_proj", None)?,
            conv_w: vector(dev, w, &format!("{at}.conv1d.weight"))?,
            conv_b: vector(dev, w, &format!("{at}.conv1d.bias"))?,
            dt_bias: vector(dev, w, &format!("{at}.dt_proj.bias"))?,
            a_log: vector(dev, w, &format!("{at}.A_log"))?,
            d: vector(dev, w, &format!("{at}.D"))?,
        })
    }

    /// The Mamba on `lanes` lanes' tokens x (bf16, [lane][band][frame][WIDTH]) into out (bf16); along time from
    /// and back to each lane's tail and state ([lane][band]...).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        dev: &Dev,
        x: &B16,
        out: &mut B16,
        tail: &mut B16,
        state: &mut F32,
        seq: Seq,
        lanes: &CudaSlice<LaneRef>,
        nlanes: usize,
        s: &mut MambaScratch,
    ) -> Res<()> {
        let n = nlanes * BANDS * seq.frames as usize;
        let (xz, u, dt, bc) = (&mut s.xz, &mut s.u, &mut s.dt, &mut s.bc);
        let (dtp, delta, y) = (&mut s.dtp, &mut s.delta, &mut s.y);
        self.in_proj.run(dev, x, xz, n)?;
        dev.conv_silu(xz, tail, u, &self.conv_w, &self.conv_b, seq, lanes, nlanes)?;
        self.x_dt.run(dev, u, dt, n)?;
        self.x_bc.run(dev, u, bc, n)?;
        self.dt_proj.run(dev, dt, dtp, n)?;
        dev.softplus_dt(dtp, &self.dt_bias, delta, n)?;
        dev.scan(
            u,
            delta,
            bc,
            xz,
            &self.a_log,
            &self.d,
            state,
            y,
            seq,
            lanes,
            nlanes,
        )?;
        self.out_proj.run(dev, y, out, n)?;
        Ok(())
    }
}

/// One Mamba block (DualPathMamba): the time Mamba with its output_proj and norm, then both band Mambas, their
/// output_proj and norm.
pub struct MambaBlock {
    pub time: Mamba,
    pub time_out: Linear,
    pub time_norm: (F32, F32),
    pub fwd: Mamba,
    pub bwd: Mamba,
    pub band_out: Linear,
    pub band_norm: (F32, F32),
}

impl MambaBlock {
    pub fn new(dev: &Dev, w: &Weights, block: usize, tokens: &[u64]) -> Res<Self> {
        let at = format!("blocks.{block}");
        Ok(Self {
            time: Mamba::new(dev, w, &format!("{at}.time_mamba.forward_blocks"), tokens)?,
            time_out: Linear::new(
                dev,
                w,
                &format!("{at}.time_mamba.output_proj.weight"),
                Some(&format!("{at}.time_mamba.output_proj.bias")),
                None,
                tokens,
            )?,
            time_norm: norm(dev, w, &format!("{at}.time_mamba.norm"))?,
            fwd: Mamba::new(dev, w, &format!("{at}.freq_mamba.forward_blocks"), tokens)?,
            bwd: Mamba::new(dev, w, &format!("{at}.freq_mamba.backward_blocks"), tokens)?,
            band_out: Linear::new(
                dev,
                w,
                &format!("{at}.freq_mamba.output_proj.weight"),
                Some(&format!("{at}.freq_mamba.output_proj.bias")),
                None,
                tokens,
            )?,
            band_norm: norm(dev, w, &format!("{at}.freq_mamba.norm"))?,
        })
    }

    /// The block on `nlanes` lanes, in place on x ([lane][band][frame][WIDTH], fp32), from and back to the time
    /// Mamba's tails ([row][band][INNER][3], bf16) and states ([row][band][INNER][STATE], fp32), each lane's row
    /// its `state` in `lanes`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        dev: &Dev,
        x: &mut F32,
        tail: &mut B16,
        state: &mut F32,
        lanes: &CudaSlice<LaneRef>,
        frames: usize,
        nlanes: usize,
        s: &mut Scratch,
    ) -> Res<()> {
        let n = nlanes * BANDS * frames;
        let Scratch {
            xb,
            m,
            o,
            f,
            b,
            cat,
            no_tail,
            no_state,
            mamba,
            ..
        } = s;
        dev.to_bf16(x, xb, n * WIDTH)?;
        self.time.run(
            dev,
            xb,
            m,
            tail,
            state,
            Seq::time(frames),
            lanes,
            nlanes,
            mamba,
        )?;
        dev.add_cast(m, x, xb, n * WIDTH)?;
        self.time_out.run(dev, xb, o, n)?;
        dev.ln_add(o, x, &self.time_norm.0, &self.time_norm.1, n)?;
        dev.to_bf16(x, xb, n * WIDTH)?;
        self.fwd.run(
            dev,
            xb,
            f,
            no_tail,
            no_state,
            Seq::bands(frames, false),
            lanes,
            nlanes,
            mamba,
        )?;
        self.bwd.run(
            dev,
            xb,
            b,
            no_tail,
            no_state,
            Seq::bands(frames, true),
            lanes,
            nlanes,
            mamba,
        )?;
        dev.cat_cast(f, b, x, cat, n)?;
        self.band_out.run(dev, cat, o, n)?;
        dev.ln_add(o, x, &self.band_norm.0, &self.band_norm.1, n)?;
        Ok(())
    }
}
