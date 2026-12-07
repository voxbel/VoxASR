//! Silero VAD v6.2.3's 16 kHz branch as one kernel, as Silero's `OnnxWrapper`
//! runs it: each 512-sample frame with its stream's last 64 samples in front
//! and its recurrent state carried. A call's frames run in one launch, each
//! stream's in its order; a stream's state lives in a slot on the card.

#![allow(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use sha2::{Digest, Sha256};
use voxasr_engine::voice::{FRAME, Frame, Vad};
use voxasr_model::onnx::{self, Tensor, Values};

use super::Kernels;
use crate::Error;

const SILERO_CU: &str = include_str!("../../kernels/silero.cu");

/// Streams a block runs side by side, each weight read once for all of them.
const LANES: usize = 4;
const THREADS: usize = 256;
/// A slot's floats: h and c of 128 each, then the stream's last 64 samples.
const SLOT: usize = 2 * 128 + CONTEXT;
/// Samples of the stream's last frame in front of each.
const CONTEXT: usize = 64;

/// The released file's SHA-256, as the Dockerfile pins it: the kernel
/// implements this graph alone.
pub(crate) const SHA256: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";

/// What the 16 kHz branch (the If on `sr == 16000`, its `then_branch`)
/// prefixes its Constants' outputs with.
const BRANCH: &str = "If_0_then_branch__Inline_0__";

/// The branch's weights the kernel reads, by the names the graph gives
/// them inside the branch, with their shapes.
pub(crate) const TENSORS: [(&str, &[usize]); 15] = [
    ("stft.forward_basis_buffer", &[258, 1, 256]),
    ("encoder.0.reparam_conv.weight", &[128, 129, 3]),
    ("encoder.0.reparam_conv.bias", &[128]),
    ("encoder.1.reparam_conv.weight", &[64, 128, 3]),
    ("encoder.1.reparam_conv.bias", &[64]),
    ("encoder.2.reparam_conv.weight", &[64, 64, 3]),
    ("encoder.2.reparam_conv.bias", &[64]),
    ("encoder.3.reparam_conv.weight", &[128, 64, 3]),
    ("encoder.3.reparam_conv.bias", &[128]),
    ("decoder.rnn.weight_ih", &[512, 128]),
    ("decoder.rnn.weight_hh", &[512, 128]),
    ("decoder.rnn.bias_ih", &[512]),
    ("decoder.rnn.bias_hh", &[512]),
    ("decoder.decoder.2.weight", &[1, 128, 1]),
    ("decoder.decoder.2.bias", &[1]),
];

/// The branch's weights, each in [`TENSORS`]'s order as the file holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights(Vec<Vec<f32>>);

impl Weights {
    /// The weights of the released file whose bytes are `file`: its hash
    /// first, then each tensor by name, shape and type.
    pub fn read(file: &[u8]) -> Result<Self, String> {
        let got: String = Sha256::digest(file)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if got != SHA256 {
            return Err(format!(
                "SHA-256 {got}, not {SHA256}: the kernel runs Silero VAD v6.2.3's released file alone"
            ));
        }
        Self::from_tensors(&onnx::tensors(file).map_err(|e| e.to_string())?)
    }

    /// The weights out of a file's tensors, each checked against [`TENSORS`].
    pub(crate) fn from_tensors(tensors: &BTreeMap<String, Tensor>) -> Result<Self, String> {
        TENSORS
            .iter()
            .map(|(name, dims)| {
                let t = tensors
                    .get(&format!("{BRANCH}{name}"))
                    .ok_or_else(|| format!("no tensor {name} in the 16 kHz branch"))?;
                if t.dims != *dims {
                    return Err(format!("tensor {name} is {:?}, not {dims:?}", t.dims));
                }
                match &t.values {
                    Values::F32(v) => Ok(v.clone()),
                    _ => Err(format!(
                        "tensor {name} is of ONNX type {}, not float",
                        t.data_type()
                    )),
                }
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    /// Tensor `name` of [`TENSORS`].
    pub fn get(&self, name: &str) -> &[f32] {
        let i = TENSORS
            .iter()
            .position(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("{name} is not one of Silero's tensors"));
        &self.0[i]
    }
}

/// The weights as the kernel reads them, each matrix input-major, and each
/// tensor's offset by its `W_*` name.
fn pack(w: &Weights) -> (Vec<f32>, Vec<(&'static str, usize)>) {
    let mut out = Vec::with_capacity(309_633);
    let mut at = Vec::new();
    // `m` of `rows` rows of `cols`, stored column by column.
    let mut put = |name: &'static str, m: &[f32], rows: usize, cols: usize| {
        at.push((name, out.len()));
        for c in 0..cols {
            out.extend((0..rows).map(|r| m[r * cols + c]));
        }
    };
    put("W_BASIS", w.get("stft.forward_basis_buffer"), 258, 256);
    for (k, cin, cout) in [(0, 129, 128), (1, 128, 64), (2, 64, 64), (3, 64, 128)] {
        let name = |part: &str| format!("encoder.{k}.reparam_conv.{part}");
        let (wn, bn) = [
            ("W_C0", "W_B0"),
            ("W_C1", "W_B1"),
            ("W_C2", "W_B2"),
            ("W_C3", "W_B3"),
        ][k];
        put(wn, w.get(&name("weight")), cout, cin * 3);
        put(bn, w.get(&name("bias")), 1, cout);
    }
    put("W_IH", w.get("decoder.rnn.weight_ih"), 512, 128);
    put("W_HH", w.get("decoder.rnn.weight_hh"), 512, 128);
    put("W_BIH", w.get("decoder.rnn.bias_ih"), 1, 512);
    put("W_BHH", w.get("decoder.rnn.bias_hh"), 1, 512);
    put("W_D", w.get("decoder.decoder.2.weight"), 1, 128);
    put("W_BD", w.get("decoder.decoder.2.bias"), 1, 1);
    (out, at)
}

/// Which stream holds which slot. Empty until the detector warms.
#[derive(Debug, Default)]
pub(crate) struct Slots {
    held: HashMap<u64, u32>,
    free: Vec<u32>,
}

impl Slots {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            held: HashMap::new(),
            free: (0..n as u32).rev().collect(),
        }
    }

    /// `stream`'s slot, a free one taken on its first frame; `None` when none is free.
    pub(crate) fn get(&mut self, stream: u64) -> Option<u32> {
        if let Some(&s) = self.held.get(&stream) {
            return Some(s);
        }
        let s = self.free.pop()?;
        self.held.insert(stream, s);
        Some(s)
    }

    /// Frees `stream`'s slot, returning it for zeroing.
    pub(crate) fn forget(&mut self, stream: u64) -> Option<u32> {
        let s = self.held.remove(&stream)?;
        self.free.push(s);
        Some(s)
    }
}

/// A call's frames as the kernel takes them.
#[derive(Debug, PartialEq)]
pub(crate) struct Call {
    /// Each stream with a slot, in the order its first frame came: its slot,
    /// its first frame in `order`, its frame count.
    pub(crate) lanes: Vec<[u32; 3]>,
    /// The call's frames the kernel runs, each lane's in its order: frame `k`
    /// of the launch is the call's frame `order[k]`.
    pub(crate) order: Vec<usize>,
    /// Streams with frames in the call and no slot, in the order they came:
    /// their frames are heard as silence.
    pub(crate) refused: Vec<u64>,
}

impl Call {
    pub(crate) fn plan(slots: &mut Slots, frames: &[Frame]) -> Self {
        let mut lane_of: HashMap<u64, Option<usize>> = HashMap::new();
        let mut members: Vec<(u32, Vec<usize>)> = Vec::new();
        let mut refused = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            let lane = *lane_of
                .entry(f.stream)
                .or_insert_with(|| match slots.get(f.stream) {
                    Some(slot) => {
                        members.push((slot, Vec::new()));
                        Some(members.len() - 1)
                    }
                    None => {
                        refused.push(f.stream);
                        None
                    }
                });
            if let Some(l) = lane {
                members[l].1.push(i);
            }
        }
        let mut lanes = Vec::with_capacity(members.len());
        let mut order = Vec::with_capacity(frames.len());
        for (slot, idx) in members {
            lanes.push([slot, order.len() as u32, idx.len() as u32]);
            order.extend(idx);
        }
        Self {
            lanes,
            order,
            refused,
        }
    }
}

/// One stage of the model alone, for its check against float64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The padding and STFT: 576 samples in, 258 x 4 out.
    Stft = 0,
    /// 258 x 4 in, 129 x 4 out.
    Magnitude = 1,
    Conv0 = 2,
    Conv1 = 3,
    Conv2 = 4,
    Conv3 = 5,
    /// x, h and c of 128 each in; h and c out.
    Cell = 6,
    /// h in; the probability out.
    Decoder = 7,
}

impl Stage {
    pub const ALL: [Stage; 8] = [
        Stage::Stft,
        Stage::Magnitude,
        Stage::Conv0,
        Stage::Conv1,
        Stage::Conv2,
        Stage::Conv3,
        Stage::Cell,
        Stage::Decoder,
    ];

    /// Its input's and output's widths, a stream.
    pub fn widths(self) -> (usize, usize) {
        [
            (576, 258 * 4),
            (258 * 4, 129 * 4),
            (129 * 4, 128 * 4),
            (128 * 4, 64 * 2),
            (64 * 2, 64),
            (64, 128),
            (3 * 128, 2 * 128),
            (128, 1),
        ][self as usize]
    }
}

struct Functions {
    silero: CudaFunction,
    stage: CudaFunction,
}

pub struct Silero {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    weights: CudaSlice<f32>,
    offsets: Vec<(&'static str, usize)>,
    /// Where its kernel compiles from and is kept.
    compile: Kernels,
    kernels: Option<Functions>,
    slots: Slots,
    /// The slots, made at `warm`.
    state: Option<CudaSlice<f32>>,
    /// A call's lanes and frames going up, its probabilities coming down.
    up: Vec<u32>,
    up_dev: Option<CudaSlice<u32>>,
    down: Vec<f32>,
    down_dev: Option<CudaSlice<f32>>,
    /// Streams told of having no slot, so each is logged once.
    refused: HashSet<u64>,
}

fn cuda<E: std::fmt::Display>(e: E) -> Error {
    Error::Cuda(e.to_string())
}

impl Silero {
    /// The released `silero_vad.onnx` at `path`, its weights on `ctx`'s card,
    /// on a stream of its own, its kernel compiled from and kept as `kernels`
    /// says at its first warm.
    pub fn open(path: &Path, ctx: Arc<CudaContext>, kernels: &Kernels) -> Result<Self, Error> {
        let file = std::fs::read(path)
            .map_err(|e| Error::Model(path.display().to_string(), e.to_string()))?;
        let w = Weights::read(&file).map_err(|e| Error::Model(path.display().to_string(), e))?;
        let (packed, offsets) = pack(&w);
        let stream = ctx.new_stream().map_err(cuda)?;
        let weights = stream.clone_htod(&packed).map_err(cuda)?;
        Ok(Self {
            ctx,
            stream,
            weights,
            offsets,
            compile: kernels.clone(),
            kernels: None,
            slots: Slots::default(),
            state: None,
            up: Vec::new(),
            up_dev: None,
            down: Vec::new(),
            down_dev: None,
            refused: HashSet::new(),
        })
    }

    fn kernels(&mut self) -> Result<&Functions, Error> {
        if self.kernels.is_none() {
            let mut header = format!("#define LANES {LANES}\n#define THREADS {THREADS}\n");
            for (name, at) in &self.offsets {
                header.push_str(&format!("#define {name} {at}\n"));
            }
            let m = voxasr_backend_cuda::module_in(
                &self.ctx,
                "silero.cu",
                &format!("{header}{SILERO_CU}"),
                &self.compile.include,
                &self.compile.cache,
            )
            .map_err(cuda)?;
            self.kernels = Some(Functions {
                silero: m.load_function("silero").map_err(cuda)?,
                stage: m.load_function("silero_stage").map_err(cuda)?,
            });
        }
        Ok(self.kernels.as_ref().expect("built above"))
    }

    /// `n` inputs of `stage`'s width through it alone, each its outputs.
    pub fn stage(&mut self, stage: Stage, inputs: &[f32]) -> Result<Vec<f32>, Error> {
        let (wi, wo) = stage.widths();
        assert_eq!(inputs.len() % wi, 0, "inputs of {wi} each");
        let n = inputs.len() / wi;
        let f = self.kernels()?.stage.clone();
        let s = self.stream.clone();
        let input = s.clone_htod(inputs).map_err(cuda)?;
        let mut out = s.alloc_zeros::<f32>(n * wo).map_err(cuda)?;
        // SAFETY: silero_stage reads n inputs of the stage's width from `input`
        // and writes n outputs of its width to `out`, both that large, and reads
        // the packed weights the module's offsets were made for.
        unsafe {
            s.launch_builder(&f)
                .arg(&(stage as i32))
                .arg(&input)
                .arg(&mut out)
                .arg(&(n as i32))
                .arg(&self.weights)
                .launch(blocks(n))
                .map_err(cuda)?;
        }
        let v = s.clone_dtoh(&out).map_err(cuda)?;
        s.synchronize().map_err(cuda)?;
        Ok(v)
    }

    /// Each frame's probability of speech, a stream's frames in its order; a
    /// stream with no slot hears silence.
    pub fn probabilities(&mut self, frames: &[Frame]) -> Result<Vec<f32>, Error> {
        if let Some(f) = frames.iter().find(|f| f.audio.len() != FRAME) {
            return Err(Error::Cuda(format!(
                "a frame of {} samples, not {FRAME}",
                f.audio.len()
            )));
        }
        let call = Call::plan(&mut self.slots, frames);
        for s in &call.refused {
            if self.refused.insert(*s) {
                if self.state.is_none() {
                    tracing::warn!(
                        stream = s,
                        "the voice detector has not warmed: heard as silence"
                    );
                } else {
                    tracing::warn!(stream = s, "no voice detector slot left: heard as silence");
                }
            }
        }
        let mut out = vec![0.0; frames.len()];
        if call.lanes.is_empty() {
            return Ok(out);
        }
        let probs = self.launch(
            &call.lanes,
            call.order.iter().map(|&i| &frames[i].audio[..]),
            false,
        )?;
        for (&i, p) in call.order.iter().zip(probs) {
            out[i] = p;
        }
        Ok(out)
    }

    /// One launch of `lanes` over `audio`, its frames in lane order: their
    /// probabilities in that order. `scratch` runs on a state of its own, not
    /// the slots.
    fn launch<'a>(
        &mut self,
        lanes: &[[u32; 3]],
        audio: impl ExactSizeIterator<Item = &'a [f32]>,
        scratch: bool,
    ) -> Result<Vec<f32>, Error> {
        let frames = audio.len();
        let head = (3 * lanes.len()).next_multiple_of(4);
        self.up.clear();
        self.up.extend(lanes.iter().flatten());
        self.up.resize(head, 0);
        for a in audio {
            self.up.extend(a.iter().map(|x| x.to_bits()));
        }
        let f = self.kernels()?.silero.clone();
        let s = self.stream.clone();
        let need = |d: &Option<CudaSlice<u32>>, n: usize| d.as_ref().is_none_or(|d| d.len() < n);
        if need(&self.up_dev, self.up.len()) {
            self.up_dev = Some(s.alloc_zeros::<u32>(self.up.len()).map_err(cuda)?);
        }
        if self.down_dev.as_ref().is_none_or(|d| d.len() < frames) {
            self.down_dev = Some(s.alloc_zeros::<f32>(frames).map_err(cuda)?);
        }
        let mut scratch_state = None;
        if scratch {
            scratch_state = Some(s.alloc_zeros::<f32>(lanes.len() * SLOT).map_err(cuda)?);
        }
        let up = self.up_dev.as_mut().expect("made above");
        s.memcpy_htod(&self.up, &mut up.slice_mut(..self.up.len()))
            .map_err(cuda)?;
        let state = match (&mut scratch_state, &mut self.state) {
            (Some(st), _) => st,
            (None, Some(st)) => st,
            (None, None) => return Err(Error::Cuda("no slots before warm".into())),
        };
        let up = self.up_dev.as_ref().expect("made above");
        let down = self.down_dev.as_mut().expect("made above");
        let audio_at = up.slice(head..);
        // SAFETY: `up` holds the lanes table (3 words a lane) and, from word
        // `head`, `frames` frames of FRAME samples, which the lanes' first frames
        // and counts stay within (Call::plan); every lane's slot is below the
        // state's slot count; `down` holds `frames` probabilities; the weights
        // are packed as the module's offsets say.
        unsafe {
            s.launch_builder(&f)
                .arg(up)
                .arg(&(lanes.len() as i32))
                .arg(&audio_at)
                .arg(&mut *state)
                .arg(&mut *down)
                .arg(&self.weights)
                .launch(blocks(lanes.len()))
                .map_err(cuda)?;
        }
        self.down.resize(frames, 0.0);
        s.memcpy_dtoh(&down.slice(..frames), &mut self.down[..])
            .map_err(cuda)?;
        s.synchronize().map_err(cuda)?;
        Ok(self.down.clone())
    }
}

fn blocks(lanes: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (lanes.div_ceil(LANES).max(1) as u32, 1, 1),
        block_dim: (THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Vad for Silero {
    /// Builds the kernel, makes as many slots as the largest size, and runs
    /// each size once on a state of its own, touching no stream.
    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        let most = sizes.iter().copied().max().unwrap_or(0);
        self.kernels().map_err(|e| e.to_string())?;
        if self.state.is_none() {
            let state = self
                .stream
                .alloc_zeros::<f32>(most.max(1) * SLOT)
                .map_err(|e| format!("the voice detector's {most} slots: {e}"))?;
            self.state = Some(state);
            self.slots = Slots::new(most);
        }
        let silence = vec![0.0f32; FRAME];
        for &b in sizes {
            let lanes: Vec<[u32; 3]> = (0..b as u32).map(|j| [j, j, 1]).collect();
            self.launch(&lanes, (0..b).map(|_| &silence[..]), true)
                .map_err(|e| format!("the voice detector at {b}: {e}"))?;
        }
        Ok(())
    }

    fn speech(&mut self, frames: &[Frame]) -> Vec<f32> {
        self.probabilities(frames).unwrap_or_else(|e| {
            // Heard as silence: a pause is then the token gap alone.
            tracing::error!(error = %e, frames = frames.len(), "the voice detector failed");
            vec![0.0; frames.len()]
        })
    }

    fn forget(&mut self, ended: &[u64]) {
        for s in ended {
            self.refused.remove(s);
            let Some(slot) = self.slots.forget(*s) else {
                continue;
            };
            let (Some(state), stream) = (&mut self.state, &self.stream) else {
                continue;
            };
            let at = slot as usize * SLOT;
            if let Err(e) = stream.memset_zeros(&mut state.slice_mut(at..at + SLOT)) {
                tracing::error!(error = %e, stream = s, "zeroing a voice detector slot failed");
            }
        }
    }
}

#[cfg(test)]
mod tests;
