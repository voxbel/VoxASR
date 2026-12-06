//! The engine's `Backend` on our own kernels: any of the lookaheads the
//! model lists, in FP8 or in fp16, each a group with its shape
//! (src/shape.rs) as its kernels' constants. The groups
//! share one slab of state rows updated in place (src/state.rs), every row
//! the largest group's size; the weights, held once; and one set of a
//! step's buffers, sized for the largest group's step. A step's runs become
//! its members' rows (src/plan.rs), padded to a bucket with its group's
//! scratch row, and run by that group's CUDA graph for the bucket, captured
//! at start over the shared buffers. The groups step in turn on one stream.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, PushKernelArg};
use voxasr_engine::backend::{
    Backend, BackendError, BackendSpec, GroupSpec, Instrumented, Readings,
};
use voxasr_engine::layout::Run;
use voxasr_model::runtime::Runtime;
use voxasr_model::{Framed, Model, Package, Precision};

use crate::greedy::{self, Greedy, GreedyBufs};
use crate::held::Held;
use crate::layer::{self, Acts, Rows};
use crate::layer16::{self, Acts16};
use crate::pre::{self, MEL, PreBufs, PreEncoder, SKIP, conv_len};
use crate::ranges::{self, Ranges};
use crate::state::{Layout, Slab};
use crate::{Core, D, Res, Shape, grid, lt, ptr};

/// What this backend's kernels are built for: a release whose files say
/// otherwise is refused at start by `voxasr_model::release`'s reader.
pub const BUILT_FOR: voxasr_model::release::Built = voxasr_model::release::Built {
    architectures: &[
        voxasr_model::release::ENGLISH,
        voxasr_model::release::PROMPTED,
    ],
    heads: crate::HEADS,
    head_width: crate::DK,
    intermediate: crate::layer::FF,
    conv_kernel: crate::CONV_CACHE + 1,
    mels: crate::pre::MEL,
    // pre.cu's stride-2 kernel-3 convolutions, three of them.
    subsampling_factor: 8,
    subsampling_kernel: 3,
    subsampling_stride: 2,
    subsampling_channels: crate::pre::CH,
    decoder_hidden: greedy::H,
    decoder_layers: greedy::LAYERS,
    sampling_rate: 16_000,
    hop_length: 160,
    fits: crate::shape::fits,
};
const NT: usize = 128;

pub struct Options {
    /// The engine's state rows; none sizes them from the card, as [`sized`]
    /// says, at `tick`.
    pub rows: Option<usize>,
    /// The engine's tick, which sizes the rows where none are asked.
    pub tick: Duration,
    /// The most rows one run spans: a step's members are at most this, and
    /// at most the rows.
    pub max_span: usize,
    /// The lookaheads to load, in the order to load them, the default
    /// first; empty is the 160 ms one.
    pub lookaheads: Vec<u32>,
    /// The encoder's, FP8 or fp16, at every lookahead.
    pub precision: Precision,
    pub device: usize,
    /// The CUDA headers NVRTC compiles the kernels with.
    pub cuda_include: PathBuf,
    /// Where compiled kernels are kept between starts.
    pub cubin_cache: PathBuf,
    /// The most rows a step runs, asked; at most each range table's last
    /// top, which is also the default.
    pub max_step_rows: Option<usize>,
    /// Each lookahead's step sizes, in rows, its graphs are captured for,
    /// where given; `buckets` to the most rows its step runs otherwise.
    pub buckets: Vec<(u32, Vec<usize>)>,
    /// Keep each decision's best non-blank logit less the blank's, for the
    /// tests; the server's graphs leave it out.
    pub margins: bool,
    /// FP8 calibration's readings at every step, on the fp16 encoder from a
    /// CALIB16 build, which a server never runs.
    pub instrument: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the model runs the {runs:?} ms lookaheads, not {asked:?}")]
    Lookahead { asked: Vec<u32>, runs: Vec<u32> },
    #[error(
        "{name} is compute capability {}.{}: {}",
        capability.0,
        capability.1,
        needs(*precision)
    )]
    Card {
        name: String,
        capability: (i32, i32),
        precision: Precision,
    },
    #[error(
        "the {ms} ms framing takes windows of {window} feature frames, first {first}, \
         to {frames} encoder frames; the kernels take whole windows that give {want}"
    )]
    Framing {
        ms: u32,
        first: usize,
        window: usize,
        frames: usize,
        want: usize,
    },
    #[error("the package has no {0} runtime file")]
    NoRuntime(Precision),
    #[error(
        "{rows} state rows and {} of the lookahead groups' own, each of {row} bytes, the \
         {widest} ms group's in {precision}, need {need} bytes and the card has {free} free: \
         at most {fit} state rows fit, as the driver allocates now",
        .need / *.row as u64 - *.rows as u64
    )]
    Rows {
        rows: usize,
        /// One row, the largest loaded group's.
        row: usize,
        widest: u32,
        need: u64,
        free: u64,
        /// The most rows whose slab the driver allocated at the refusal.
        fit: usize,
        precision: Precision,
    },
    /// A group ran out of GPU memory while its kernels, weights, products
    /// or graphs were made: `loaded` came before it, `rest` is it and those
    /// after it.
    #[error(
        "the {failed} ms lookahead does not fit in GPU memory ({cause}). Loaded before it: {}; {} free{}",
        loaded_list(loaded),
        gib(*free),
        to_drop(loaded, rest)
    )]
    NoRoom {
        failed: u32,
        cause: String,
        loaded: Vec<(u32, u64)>,
        free: u64,
        rest: Vec<u32>,
    },
    #[error(
        "a step of {asked} rows passes the range table's last range, which ends at {most} rows"
    )]
    StepRows { asked: usize, most: usize },
    #[error("{0}")]
    Start(String),
}

const GIB: f64 = (1u64 << 30) as f64;

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB)
}

fn loaded_list(loaded: &[(u32, u64)]) -> String {
    if loaded.is_empty() {
        return "none".into();
    }
    let each: Vec<String> = loaded
        .iter()
        .map(|(ms, bytes)| format!("{ms} ms ({})", gib(*bytes)))
        .collect();
    each.join(", ")
}

fn to_drop(loaded: &[(u32, u64)], rest: &[u32]) -> String {
    if loaded.is_empty() {
        return ". Ask for fewer rows".into();
    }
    let ms: Vec<String> = rest.iter().map(u32::to_string).collect();
    let named = match ms.split_last() {
        Some((last, [])) => format!("the {last} ms lookahead"),
        Some((last, first)) => format!("the {} and {last} ms lookaheads", first.join(", ")),
        None => "nothing".into(),
    };
    format!(". Drop {named}, or ask for fewer rows")
}

/// Whether a failure is the card running out of memory, as the driver
/// (CUDA_ERROR_OUT_OF_MEMORY) and cuBLASLt (CUBLAS_STATUS_ALLOC_FAILED) word it.
pub fn out_of_memory(cause: &str) -> bool {
    let cause = cause.to_ascii_lowercase();
    ["out_of_memory", "out of memory", "alloc_failed"]
        .iter()
        .any(|s| cause.contains(s))
}

/// The most of `most` state rows `fits` allocates the slab for, by
/// halving: `fits` takes a row count and answers whether its slab
/// allocates. 0 where none does.
pub fn most_that_allocate(most: usize, mut fits: impl FnMut(usize) -> bool) -> usize {
    if fits(most) {
        return most;
    }
    let (mut lo, mut hi) = (0, most);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The state slab's allocation, the driver's error as a string where it
/// failed: out of memory is `refusal`, the start-up check's own, since free
/// memory can move between the check and the allocation; any other failure
/// as the driver words it.
pub fn slab_allocated<T>(
    alloc: Result<T, String>,
    refusal: impl FnOnce() -> Error,
) -> Result<T, Error> {
    alloc.map_err(|cause| match out_of_memory(&cause) {
        true => refusal(),
        false => Error::Start(cause),
    })
}

/// An error from the crate's own code, at start.
fn start<T>(r: Res<T>) -> Result<T, Error> {
    r.map_err(|e| Error::Start(e.to_string()))
}

/// The lookaheads `asked` names, each once, in the order asked, each with
/// its shape behind `cached` frames of attention cache, in either
/// precision; refused if none is asked, if one is not a lookahead the model
/// lists, if a framing is not the whole windows the kernels take
/// (no masks, every window whole), or if the
/// kernels do not fit it.
pub fn lookaheads<'a>(
    framed: &'a [Framed],
    cached: usize,
    asked: &[u32],
) -> Result<Vec<(&'a Framed, Shape)>, Error> {
    let listed = |ms: &u32| framed.iter().any(|l| l.lookahead_ms == *ms);
    if asked.is_empty() || !asked.iter().all(listed) {
        let mut runs: Vec<u32> = framed.iter().map(|l| l.lookahead_ms).collect();
        runs.sort_unstable();
        return Err(Error::Lookahead {
            asked: asked.to_vec(),
            runs,
        });
    }
    let mut order: Vec<u32> = Vec::new();
    for &ms in asked {
        if !order.contains(&ms) {
            order.push(ms);
        }
    }
    order
        .into_iter()
        .map(|ms| {
            let l = framed
                .iter()
                .find(|l| l.lookahead_ms == ms)
                .expect("listed");
            let shape = Shape::of_right(l.right, cached);
            let f = l.framing;
            let out = conv_len(conv_len(conv_len(f.window)));
            if f.frames != shape.t || out != shape.t + SKIP || f.first > f.window {
                return Err(Error::Framing {
                    ms,
                    first: f.first,
                    window: f.window,
                    frames: f.frames,
                    want: shape.t,
                });
            }
            crate::shape::fits(cached, shape.t)
                .map_err(|e| Error::Start(format!("the {ms} ms lookahead: {e}")))?;
            Ok((l, shape))
        })
        .collect()
}

/// A group's attention core in `precision`: in FP8, FP8 where the
/// lookahead's graph quantises it and fp16 where it does not (80 ms), by
/// whether its layers have the scales (`has`); in fp16, fp16.
fn core_of(
    precision: Precision,
    layers: usize,
    has: impl Fn(usize, &str) -> bool,
) -> Result<Core, String> {
    match precision {
        Precision::Fp8 => Core::of(layers, has),
        Precision::Fp16 => Ok(Core::Fp16),
    }
}

/// Rows between buckets. The range table's search, its 5% check and the
/// position test run on the same grid (tests/gpu.rs), so every bucket a
/// backend captures up to the table's last range has its pick checked there.
pub const SPACING: usize = 8;

/// The step sizes a graph is captured for, up to `most` rows: one row,
/// every [`SPACING`] rows, and `most`.
pub fn buckets(most: usize) -> Vec<usize> {
    let mut b: Vec<usize> = std::iter::once(1)
        .chain((SPACING..most).step_by(SPACING))
        .filter(|&n| n < most)
        .collect();
    b.push(most);
    b
}

/// The most rows a step runs: the most a run spans, the most asked, and
/// the range table's last top `top`, past which no pick is checked. Asking
/// for more than `top` is refused.
pub fn most_step_rows(top: usize, max_span: usize, asked: Option<usize>) -> Result<usize, Error> {
    match asked {
        Some(asked) if asked > top => Err(Error::StepRows { asked, most: top }),
        _ => Ok(max_span.min(asked.unwrap_or(top)).min(top)),
    }
}

/// What set a slab's rows where none were asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The most streams the groups' tops let a tick step.
    Tops,
    /// The rows that fit in the card's free memory less [`RESERVE`].
    Memory,
}

/// The free card memory a slab sized from the card leaves for the weights,
/// step buffers and graphs that come after it.
pub const RESERVE: u64 = 6 << 30;

/// The engine's rows beyond one a stream.
pub const ENGINE_ROWS: usize = 2;

/// The engine rows of a slab with none asked, and what set them: for each
/// group's last top and lookahead, the streams its top lets a tick of
/// `tick` step, top x lookahead / tick, summed, with the engine's own rows;
/// or `memory_rows` where that is fewer.
pub fn sized(groups: &[(usize, u32)], tick: Duration, memory_rows: usize) -> (usize, Bound) {
    let tick = tick.as_nanos().max(1);
    let streams: u128 = groups
        .iter()
        .map(|&(top, ms)| top as u128 * u128::from(ms) * 1_000_000 / tick)
        .sum();
    let tops = usize::try_from(streams)
        .unwrap_or(usize::MAX)
        .saturating_add(ENGINE_ROWS);
    if memory_rows < tops {
        (memory_rows, Bound::Memory)
    } else {
        (tops, Bound::Tops)
    }
}

/// The engine rows a slab of `slab`'s row fits in `free` bytes less
/// [`RESERVE`].
pub fn memory_rows(slab: &Slab, free: u64) -> usize {
    slab.rows_that_fit(free.saturating_sub(RESERVE))
}

/// The smallest bucket that holds `members` rows.
pub fn bucket(buckets: &[usize], members: usize) -> Option<usize> {
    buckets.iter().position(|&b| b >= members)
}

struct Fns {
    step_in: CudaFunction,
    gather: CudaFunction,
    scatter: CudaFunction,
    step_out: CudaFunction,
}

/// A group's layers, in the precision the backend runs.
enum Layers {
    Fp8(Vec<layer::Weights>),
    Fp16(Vec<layer16::Weights16>),
}

/// Its layers' products, pinned for one range.
enum LayerGemms {
    Fp8(Vec<layer::Gemms>),
    Fp16(Vec<layer16::Gemms16>),
}

impl LayerGemms {
    fn check(&self, handle: &lt::Handle, rows: usize) -> Res<()> {
        match self {
            Self::Fp8(gs) => gs.iter().try_for_each(|g| g.check(handle, rows)),
            Self::Fp16(gs) => gs.iter().try_for_each(|g| g.check(handle, rows)),
        }
    }
}

/// A step's activations, shared by the groups, in the backend's precision.
enum StepActs {
    Fp8(Acts),
    Fp16(Acts16),
}

impl StepActs {
    fn ws(&self) -> &CudaSlice<u8> {
        match self {
            Self::Fp8(a) => a.ws(),
            Self::Fp16(a) => a.ws(),
        }
    }
}

/// A range's products: each layer's, the pre-encoder's and greedy search's.
struct Products {
    layers: LayerGemms,
    pre: pre::PreGemms,
    greedy: greedy::Plans,
}

/// A group before anything of it is on the card: its lookahead, shape,
/// framing and layout, its range table, the most rows its step runs and
/// the buckets its graphs take.
struct Planned<'a> {
    l: &'a Framed,
    shape: Shape,
    framing: voxasr_engine::framing::Framing,
    layout: Layout,
    ranges: Ranges,
    /// Its range table's last top.
    top: usize,
    most_rows: usize,
    buckets: Vec<usize>,
}

impl Planned<'_> {
    fn largest(&self) -> usize {
        *self.buckets.last().expect("a bucket")
    }
}

/// One lookahead group: its kernels, its layers' scales and position table,
/// its pre-encoder and greedy search, its products pinned from its own
/// table, and its CUDA graph for each bucket, over the backend's buffers.
struct Group {
    ms: u32,
    shape: Shape,
    /// Its layout, in the slab's rows.
    layout: Layout,
    window: usize,
    f: Fns,
    layers: Layers,
    pre: PreEncoder,
    greedy: Greedy,
    buckets: Vec<usize>,
    products: Vec<Products>,
    range_of: Vec<usize>,
    graphs: Vec<CudaGraph>,
    scratch: usize,
    start: usize,
    graph_bytes: u64,
    calib: Option<Calib>,
}

/// A group's calibration readings: `pre_out` in slot 0, then each layer's
/// `ROLES16` and its attention input's largest on each new frame.
struct Calib {
    f: layer16::CalibFns,
    out: CudaSlice<f32>,
    host: Vec<f32>,
    layers: usize,
    t: usize,
    /// The readings no audio moves: `pos`, and each layer's `p`.
    constant: BTreeMap<String, f32>,
}

impl Calib {
    fn per_layer(&self) -> usize {
        layer16::ROLES16.len() + self.t
    }

    fn at(&self, layer: usize) -> usize {
        1 + layer * self.per_layer()
    }

    fn frames_at(&self, layer: usize) -> usize {
        self.at(layer) + layer16::ROLES16.len()
    }

    fn slots(&self) -> usize {
        1 + self.layers * self.per_layer()
    }

    fn readings(&self) -> Readings {
        let mut maxima = self.constant.clone();
        maxima.insert("pre_out".into(), self.host[0]);
        let mut frames = BTreeMap::new();
        for l in 0..self.layers {
            for (i, role) in layer16::ROLES16.iter().enumerate() {
                maxima.insert(format!("layers.{l}.{role}"), self.host[self.at(l) + i]);
            }
            let f = self.frames_at(l);
            frames.insert(
                format!("layers.{l}.kv_in"),
                self.host[f..f + self.t].to_vec(),
            );
        }
        // The attention's products have no bias: a slot no frame has filled
        // holds zeros in the graph, and reads nothing.
        Readings {
            maxima,
            frames,
            unfilled: BTreeMap::new(),
        }
    }
}

pub struct CudaBackend {
    spec: BackendSpec,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    rows: Slab,
    slab: CudaSlice<u8>,
    handle: lt::Handle,
    precision: Precision,
    acts: StepActs,
    /// In the engine's order: the package's.
    groups: Vec<Group>,
    /// Each group's lookahead and the card memory it took, in the order loaded.
    loaded: Vec<(u32, u64)>,
    weight_bytes: u64,
    /// Each step row's state row; then its heads and masks, and the layers'
    /// inputs and outputs in turn: every group's.
    idx: CudaSlice<i32>,
    head: CudaSlice<i32>,
    chead: CudaSlice<i32>,
    mask: CudaSlice<u8>,
    fmask: CudaSlice<u8>,
    x: [CudaSlice<u16>; 2],
    host_idx: Vec<i32>,
    /// Each step row's language prompt, where the model has them: every
    /// group's greedy search reads it.
    prompt_ids: CudaSlice<u32>,
    host_prompts: Vec<u32>,
    host_sat: Vec<u8>,
    host_margins: Vec<f32>,
    /// Frames greedy search emitted at its symbol limit, so far.
    pub saturated: u64,
    /// Seconds from `new` to every group's graphs captured, and the graphs' bytes.
    pub start_seconds: f64,
    pub graph_bytes: u64,
    /// The group the last step ran.
    last_group: Option<usize>,
    /// What set the rows, where none were asked.
    pub bound: Option<Bound>,
}

/// Each element the largest of `sizes`'.
fn largest<const N: usize>(sizes: impl Iterator<Item = [usize; N]>) -> [usize; N] {
    sizes.fold([0; N], |a, b| std::array::from_fn(|i| a[i].max(b[i])))
}

fn free_bytes() -> Result<u64, Error> {
    let (free, _) =
        cudarc::driver::result::mem_get_info().map_err(|e| Error::Start(e.to_string()))?;
    Ok(free as u64)
}

/// The kernel modules a group of `shape` builds, as NVRTC is given them:
/// each file's name and its source.
pub fn modules(shape: Shape, vocab: usize) -> [(&'static str, String); 5] {
    [
        ("layer.cu", shape.source(crate::LAYER_CU)),
        ("setup.cu", crate::SETUP_CU.to_owned()),
        ("state.cu", shape.source(crate::STATE_CU)),
        ("pre.cu", crate::PRE_CU.to_owned()),
        (
            "greedy.cu",
            format!("{}{}", greedy::header(vocab), crate::GREEDY_CU),
        ),
    ]
}

/// A card's name and compute capability, and the CUDA version its driver
/// supports, as cuDriverGetVersion gives it (1000 x major + 10 x minor).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    pub name: String,
    pub capability: (i32, i32),
    pub driver: i32,
}

/// The oldest driver this backend runs on, CUDA 13.0: nvrtc.rs loads cubins,
/// never PTX, so minor-version compatibility runs the image's CUDA 13.x on it.
pub const DRIVER_FLOOR: i32 = 13_000;

/// A cuDriverGetVersion number as CUDA's version: 12090 is 12.9.
pub fn cuda_version(driver: i32) -> String {
    format!("{}.{}", driver / 1000, driver % 1000 / 10)
}

/// The oldest compute capability the fp16 path runs on: 7.5 (Turing). The
/// image's NVRTC (13.4) builds every kernel module for it and for no older
/// architecture (measured by compiling for each architecture).
pub const FP16_FLOOR: (i32, i32) = (7, 5);

/// The oldest compute capability FP8's products run on: 8.9 (Ada).
pub const FP8_FLOOR: (i32, i32) = (8, 9);

/// The oldest compute capability this backend runs `precision` on.
pub fn floor(precision: Precision) -> (i32, i32) {
    match precision {
        Precision::Fp8 => FP8_FLOOR,
        Precision::Fp16 => FP16_FLOOR,
    }
}

/// What on the card `precision` needs, for a refusal.
pub fn needs(precision: Precision) -> String {
    let (major, minor) = floor(precision);
    match precision {
        Precision::Fp8 => format!("the cuda backend's FP8 products need {major}.{minor} or newer"),
        Precision::Fp16 => format!("the cuda backend's fp16 kernels need {major}.{minor} or newer"),
    }
}

/// Whether this backend runs `precision` on a card of compute capability
/// `capability`.
pub fn serves(capability: (i32, i32), precision: Precision) -> bool {
    capability >= floor(precision)
}

/// `card`, refused where this backend does not run `precision` on it.
pub fn served(card: Card, precision: Precision) -> Result<Card, Error> {
    match serves(card.capability, precision) {
        true => Ok(card),
        false => Err(Error::Card {
            name: card.name,
            capability: card.capability,
            precision,
        }),
    }
}

/// CUDA device `ordinal`'s name and compute capability, from the driver
/// alone: no context is made and nothing is allocated on the card.
pub fn card(ordinal: usize) -> Result<Card, Error> {
    // SAFETY: it only tries to load the driver library, where cudarc's own
    // first call would panic without one.
    read_card(unsafe { cudarc::driver::sys::is_culib_present() }, ordinal)
}

/// `card`, where `driver` says whether the host has the driver library.
fn read_card(driver: bool, ordinal: usize) -> Result<Card, Error> {
    use cudarc::driver::{result, sys};
    let start = |e: String| Error::Start(e);
    if !driver {
        return Err(start(
            "no CUDA driver library (libcuda) on this host: install the NVIDIA driver, or in a \
             container run with --gpus all and the NVIDIA Container Toolkit"
                .to_owned(),
        ));
    }
    result::init().map_err(|e| start(e.to_string()))?;
    let mut driver = 0;
    // SAFETY: `driver` is a live c_int the call writes.
    unsafe { sys::cuDriverGetVersion(&mut driver) }
        .result()
        .map_err(|e| start(e.to_string()))?;
    let ordinal = std::ffi::c_int::try_from(ordinal).map_err(|e| start(e.to_string()))?;
    let dev = result::device::get(ordinal).map_err(|e| start(e.to_string()))?;
    let attribute = |a| {
        // SAFETY: `dev` is a device `result::device::get` returned.
        unsafe { result::device::get_attribute(dev, a) }.map_err(|e| start(e.to_string()))
    };
    Ok(Card {
        name: result::device::get_name(dev).map_err(|e| start(e.to_string()))?,
        capability: (
            attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ),
        driver,
    })
}

/// Checks every package file a cuda start in `precision` opens: that
/// precision's runtime file. The files checked.
pub fn check(
    package: &mut Package,
    precision: Precision,
) -> Result<std::collections::BTreeSet<String>, Error> {
    let name = package
        .runtime_file(precision)
        .ok_or(Error::NoRuntime(precision))?
        .to_owned();
    package
        .check([name.as_str()])
        .map_err(|e| Error::Start(e.to_string()))?;
    Ok(std::collections::BTreeSet::from([name]))
}

impl CudaBackend {
    /// From `package`'s model and its runtime file in the precision asked.
    pub fn new(package: &Package, options: &Options) -> Result<Self, Error> {
        let runtime = package
            .runtime(options.precision)
            .map_err(|e| Error::Start(e.to_string()))?
            .ok_or(Error::NoRuntime(options.precision))?;
        Self::with(&package.model(), runtime, options)
    }

    /// From `model`, its parameters in `runtime` in the precision asked.
    pub fn with(model: &Model, runtime: Runtime, options: &Options) -> Result<Self, Error> {
        let t0 = Instant::now();
        let precision = options.precision;
        let cached = model.encoder.cache_last_channel[1];
        let asked = lookaheads(&model.lookaheads, cached, &options.lookaheads)?;
        if model.encoder.cache_last_channel[2] != D || model.encoder.cache_last_time[1..] != [D, 8]
        {
            return Err(Error::Start(format!(
                "the encoder's caches are {:?} and {:?}: layer.cu takes [any, {D}] and [{D}, 8]",
                model.encoder.cache_last_channel, model.encoder.cache_last_time
            )));
        }
        if model.decoder.pred_hidden != greedy::H || model.decoder.pred_layers != greedy::LAYERS {
            return Err(Error::Start(format!(
                "greedy search of {} layers of {}: greedy.cu takes {} of {}",
                model.decoder.pred_layers,
                model.decoder.pred_hidden,
                greedy::LAYERS,
                greedy::H
            )));
        }
        let layers_n = model.encoder.cache_last_channel[0];
        served(card(options.device)?, precision)?;
        let ctx =
            crate::context::blocking(options.device).map_err(|e| Error::Start(e.to_string()))?;
        // SAFETY: every buffer the backend makes is used on its one stream,
        // so cudarc's cross-stream events have nothing to order, and they
        // would break the graphs' capture.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(|e| Error::Start(e.to_string()))?;

        // Each group's shape, layout, table and step, in the order asked,
        // before anything is on the card.
        let mut plans = Vec::new();
        for (l, shape) in asked {
            let right = l.right;
            let core = core_of(precision, layers_n, |layer, role| {
                runtime
                    .f16(&format!("r{right}.layers.{layer}.{role}"))
                    .is_ok()
            })
            .map_err(|e| Error::Start(format!("the {} ms graph: {e}", l.lookahead_ms)))?;
            let shape = shape.with_core(core);
            let ranges = start(Ranges::of(&ctx, l.lookahead_ms, precision))?;
            let tops = ranges.table.map_or(ranges::TABLES[0].tops, |t| t.tops);
            let top = *tops.last().expect("a table has a range");
            let layout = Layout::new(
                layers_n,
                model.decoder.pred_hidden,
                model.decoder.pred_layers,
                shape,
            );
            plans.push(Planned {
                l,
                shape,
                framing: l.framing(),
                layout,
                ranges,
                top,
                most_rows: 0,
                buckets: Vec::new(),
            });
        }
        // The engine sees the groups in the package's order.
        let at = |ms: u32| {
            model
                .lookaheads
                .iter()
                .position(|l| l.lookahead_ms == ms)
                .expect("a lookahead of the package")
        };
        let mut order: Vec<usize> = (0..plans.len()).collect();
        order.sort_by_key(|&i| at(plans[i].l.lookahead_ms));
        let group_of = |i: usize| order.iter().position(|&o| o == i).expect("ordered");

        // The state slab first: its size is exact, and a refusal costs seconds.
        let layouts: Vec<Layout> = order.iter().map(|&i| plans[i].layout).collect();
        let free = free_bytes()?;
        let (engine_rows, bound) = match options.rows {
            Some(rows) => (rows, None),
            None => {
                let tops: Vec<(usize, u32)> =
                    plans.iter().map(|p| (p.top, p.l.lookahead_ms)).collect();
                let fit = memory_rows(&Slab::new(0, &layouts), free);
                let (rows, bound) = sized(&tops, options.tick, fit);
                (rows, Some(bound))
            }
        };
        for p in &mut plans {
            p.most_rows = most_step_rows(
                p.top,
                options.max_span.min(engine_rows),
                options.max_step_rows,
            )?;
            p.buckets = options
                .buckets
                .iter()
                .find(|(ms, _)| *ms == p.l.lookahead_ms)
                .map_or_else(|| buckets(p.most_rows), |(_, b)| b.clone());
            match p.buckets.last() {
                Some(&b) if b >= p.most_rows => {}
                b => {
                    return Err(Error::Start(format!(
                        "the largest bucket, {b:?} rows, holds less than a {} ms step's {}",
                        p.l.lookahead_ms, p.most_rows
                    )));
                }
            }
        }
        let rows = Slab::new(engine_rows, &layouts);
        let need = rows.bytes();
        // The fit holds for the card as it is at the refusal: the driver
        // keeps part of what it counts as free from one allocation.
        let refusal = || {
            let fit = most_that_allocate(rows.rows_that_fit(free), |k| {
                let made = stream.alloc_zeros::<u8>(rows.bytes_of(k) as usize).is_ok();
                // A freed allocation goes back to the driver only here.
                let _ = stream.synchronize();
                made
            });
            Error::Rows {
                rows: engine_rows,
                row: rows.row,
                widest: plans[order[rows.widest()]].l.lookahead_ms,
                need,
                free,
                fit,
                precision,
            }
        };
        if need > free || engine_rows <= ENGINE_ROWS {
            return Err(refusal());
        }
        let mut slab = slab_allocated(
            stream
                .alloc_zeros::<u8>(need as usize)
                .map_err(|e| e.to_string()),
            refusal,
        )?;
        for g in 0..order.len() {
            start(start_row(&stream, &mut slab, &rows, g, &model.init_state))?;
        }

        // Then what every group's steps share, for the largest group's step.
        let ms_asked: Vec<u32> = plans.iter().map(|p| p.l.lookahead_ms).collect();
        let no_room = |cause: String| -> Error {
            if out_of_memory(&cause) {
                Error::NoRoom {
                    failed: ms_asked[0],
                    cause,
                    loaded: Vec::new(),
                    free: free_bytes().unwrap_or(0),
                    rest: ms_asked.clone(),
                }
            } else {
                Error::Start(cause)
            }
        };
        let most = plans.iter().map(Planned::largest).max().expect("a group");
        let each = |f: &dyn Fn(&Planned) -> usize| plans.iter().map(f).max().expect("a group");
        let shared = || -> Res<_> {
            let (n, kv) = plans
                .iter()
                .map(|p| Acts::sizes(p.largest(), p.shape, p.shape.t))
                .fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
            let acts = match precision {
                Precision::Fp8 => StepActs::Fp8(Acts::sized(&stream, n, kv)?),
                Precision::Fp16 => StepActs::Fp16(Acts16::sized(&stream, n, kv)?),
            };
            let pre = PreBufs::new(
                &stream,
                largest(
                    plans
                        .iter()
                        .map(|p| PreBufs::sizes(p.largest(), p.framing.window())),
                ),
            )?;
            let greedy = GreedyBufs::new(
                &stream,
                largest(plans.iter().map(|p| {
                    GreedyBufs::sizes(
                        p.largest(),
                        p.framing.frames(),
                        model.decoder.symbols,
                        model.pieces.len(),
                        model.prompt.as_ref().map_or(0, |p| p.intermediate),
                    )
                })),
            )?;
            let steps = each(&|p| p.largest() * p.shape.t);
            Ok((
                acts,
                Arc::new(pre),
                Arc::new(greedy),
                [
                    stream.alloc_zeros::<i32>(most)?,
                    stream.alloc_zeros::<i32>(most)?,
                    stream.alloc_zeros::<i32>(most)?,
                ],
                stream.alloc_zeros::<u8>(each(&|p| p.largest() * p.shape.t * p.shape.frames()))?,
                stream.alloc_zeros::<u8>(steps)?,
                [
                    stream.alloc_zeros::<u16>(steps * D)?,
                    stream.alloc_zeros::<u16>(steps * D)?,
                ],
            ))
        };
        let (acts, pre_bufs, greedy_bufs, [idx, head, chead], mask, fmask, x) =
            shared().map_err(|e| no_room(e.to_string()))?;
        let handle = start(lt::Handle::new().map_err(Into::into))?;
        let prompt_ids = stream
            .alloc_zeros::<u32>(most)
            .map_err(|e| no_room(e.to_string()))?;
        let mut me = Self {
            bound,
            spec: BackendSpec {
                rows: engine_rows,
                max_span: plans.iter().map(|p| p.most_rows).max().expect("a group"),
                by_index: true,
                n_mels: model.features.n_mels,
                blank: model.decoder.blank,
                symbols: model.decoder.symbols,
                prompts: model.prompt.as_ref().map_or(0, |p| p.count),
                groups: order
                    .iter()
                    .map(|&i| GroupSpec {
                        lookahead_ms: plans[i].l.lookahead_ms,
                        framing: plans[i].framing,
                        max_step_rows: Some(plans[i].most_rows),
                    })
                    .collect(),
            },
            idx,
            head,
            chead,
            mask,
            fmask,
            x,
            host_idx: vec![0; most],
            prompt_ids,
            host_prompts: vec![0; most],
            host_sat: vec![0; most],
            host_margins: Vec::new(),
            saturated: 0,
            start_seconds: 0.0,
            graph_bytes: 0,
            last_group: None,
            weight_bytes: 0,
            groups: Vec::new(),
            loaded: Vec::new(),
            ctx,
            stream,
            rows,
            slab,
            handle,
            precision,
            acts,
        };

        // Then each group in turn, the default first: the first that does
        // not fit is named with what loaded before it.
        let mut held = Held::new(me.stream.clone());
        let mut loaded: Vec<(u32, u64)> = Vec::new();
        let mut built: Vec<(usize, Group)> = Vec::new();
        for (i, plan) in plans.iter().enumerate() {
            let (t, before) = (Instant::now(), free_bytes()?);
            let g = group_of(i);
            let made = me
                .group(
                    plan,
                    &runtime,
                    &mut held,
                    &pre_bufs,
                    &greedy_bufs,
                    options,
                    g,
                )
                .and_then(|group| me.captured(group));
            match made {
                Ok(group) => {
                    let bytes = before.saturating_sub(free_bytes()?);
                    tracing::info!(
                        lookahead_ms = group.ms,
                        precision = precision.name(),
                        core = ?group.shape.core,
                        seconds = t.elapsed().as_secs_f64(),
                        graphs = group.graphs.len(),
                        graph_bytes = group.graph_bytes,
                        bytes,
                        "lookahead group started"
                    );
                    loaded.push((group.ms, bytes));
                    built.push((g, group));
                }
                Err(e) => {
                    let cause = e
                        .to_string()
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    return Err(if out_of_memory(&cause) {
                        Error::NoRoom {
                            failed: plan.l.lookahead_ms,
                            cause,
                            loaded,
                            free: free_bytes().unwrap_or(0),
                            rest: ms_asked[i..].to_vec(),
                        }
                    } else {
                        Error::Start(cause)
                    });
                }
            }
        }
        me.loaded = loaded;
        built.sort_by_key(|(g, _)| *g);
        me.groups = built.into_iter().map(|(_, group)| group).collect();
        me.weight_bytes = held.bytes();
        me.graph_bytes = me.groups.iter().map(|g| g.graph_bytes).sum();
        me.start_seconds = t0.elapsed().as_secs_f64();
        tracing::info!(
            lookaheads = ?me.groups.iter().map(|g| g.ms).collect::<Vec<_>>(),
            seconds = me.start_seconds,
            row_bytes = me.rows.row,
            row_group_ms = me.groups[me.rows.widest()].ms,
            slab_bytes = me.rows.bytes(),
            weight_bytes = me.weight_bytes,
            graph_bytes = me.graph_bytes,
            "cuda backend started"
        );
        Ok(me)
    }

    /// Group `g` of `plan`, its graphs not yet captured.
    #[allow(clippy::too_many_arguments)]
    fn group(
        &self,
        plan: &Planned,
        runtime: &voxasr_model::runtime::Runtime,
        held: &mut Held,
        pre_bufs: &Arc<PreBufs>,
        greedy_bufs: &Arc<GreedyBufs>,
        options: &Options,
        g: usize,
    ) -> Res<Group> {
        let (ctx, stream, shape) = (&self.ctx, &self.stream, plan.shape);
        let module = |name: &str, src: &str| {
            crate::module_in(ctx, name, src, &options.cuda_include, &options.cubin_cache)
        };
        let [layer, setup, state, _, _] = modules(shape, self.spec.blank as usize + 1);
        let layer_src = match options.instrument {
            true => format!("#define CALIB16\n{}", layer.1),
            false => layer.1.clone(),
        };
        let layer_cu = module(layer.0, &layer_src)?;
        let setup_cu = module(setup.0, &setup.1)?;
        let state_cu = module(state.0, &state.1)?;
        let f = Fns {
            step_in: state_cu.load_function("step_in")?,
            gather: state_cu.load_function("gather")?,
            scatter: state_cu.load_function("scatter")?,
            step_out: state_cu.load_function("step_out")?,
        };
        let pos = position_table(runtime, shape)?;
        let right = plan.l.right;
        let n = self.rows.layouts[g].layers;
        let layers = match self.precision {
            Precision::Fp8 => Layers::Fp8(
                (0..n)
                    .map(|layer| {
                        let params = crate::params::Layer {
                            rt: runtime,
                            layer,
                            right,
                        };
                        layer::Weights::new(
                            stream,
                            &layer_cu,
                            &setup_cu,
                            &self.handle,
                            &params,
                            shape,
                            &pos,
                            self.acts.ws(),
                            held,
                            &format!("layers.{layer}"),
                        )
                    })
                    .collect::<Res<_>>()?,
            ),
            Precision::Fp16 => Layers::Fp16(
                (0..n)
                    .map(|layer| {
                        let params = crate::params::Layer16 { rt: runtime, layer };
                        layer16::Weights16::new(
                            stream,
                            &layer_cu,
                            &setup_cu,
                            &self.handle,
                            &params,
                            shape,
                            &pos,
                            self.acts.ws(),
                            held,
                            &format!("layers.{layer}"),
                        )
                    })
                    .collect::<Res<_>>()?,
            ),
        };
        let most = plan.largest();
        let pre = PreEncoder::new_in(
            ctx,
            stream.clone(),
            runtime,
            most,
            plan.framing.window(),
            &options.cuda_include,
            &options.cubin_cache,
            &plan.ranges,
            held,
            pre_bufs.clone(),
        )?;
        let greedy_params = crate::params::Greedy {
            rt: runtime,
            blank: self.spec.blank,
            symbols: self.spec.symbols,
            frames: plan.framing.frames(),
        };
        let mut greedy = Greedy::bare_in(
            ctx,
            &greedy_params,
            &options.cuda_include,
            &options.cubin_cache,
            stream.clone(),
            &plan.ranges,
            most,
            held,
            greedy_bufs.clone(),
        )?;
        if options.margins {
            greedy.keep_margins()?;
        }
        if greedy.prompts() != self.spec.prompts {
            return Err(format!(
                "the runtime file's projector takes {} prompts, the model {}",
                greedy.prompts(),
                self.spec.prompts
            )
            .into());
        }
        if self.spec.prompts > 0 {
            greedy.take_prompts_from(&self.prompt_ids)?;
        }

        // Each bucket's range's products, made once a range and checked at
        // every bucket the range holds.
        let tops = plan.ranges.table.map_or(ranges::TABLES[0].tops, |t| t.tops);
        let mut products: Vec<Products> = Vec::new();
        let mut made: Vec<usize> = Vec::new();
        let mut range_of = Vec::new();
        for &b in &plan.buckets {
            let r = ranges::range(tops, b);
            let i = match made.iter().position(|&m| m == r) {
                Some(i) => i,
                None => {
                    products.push(Products {
                        layers: match &layers {
                            Layers::Fp8(ws) => LayerGemms::Fp8(
                                ws.iter()
                                    .map(|w| w.gemms(&self.handle, &plan.ranges, b))
                                    .collect::<Res<_>>()?,
                            ),
                            Layers::Fp16(ws) => LayerGemms::Fp16(
                                ws.iter()
                                    .map(|w| w.gemms(&self.handle, &plan.ranges, b))
                                    .collect::<Res<_>>()?,
                            ),
                        },
                        pre: pre.gemms(&plan.ranges, b)?,
                        greedy: greedy.plans(&plan.ranges, b)?,
                    });
                    made.push(r);
                    products.len() - 1
                }
            };
            products[i].layers.check(&self.handle, b)?;
            range_of.push(i);
        }
        if let Some(t) = plan.ranges.table {
            tracing::info!(
                card = t.card,
                cublaslt = t.cublaslt,
                lookahead_ms = t.lookahead_ms,
                "row ranges from the committed table"
            );
        }
        let calib = match (options.instrument, &layers) {
            (false, _) => None,
            (true, Layers::Fp16(ws)) => {
                let f = layer16::CalibFns::load(&module("calibrate.cu", crate::CALIBRATE_CU)?)?;
                let pos_bytes: Vec<u8> = pos.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut constant =
                    BTreeMap::from([("pos".to_owned(), layer16::halves_max(&pos_bytes))]);
                for (l, w) in ws.iter().enumerate() {
                    constant.insert(format!("layers.{l}.p"), w.position_max(stream)?);
                }
                let mut c = Calib {
                    f,
                    out: stream.alloc_zeros::<f32>(1)?,
                    host: Vec::new(),
                    layers: ws.len(),
                    t: shape.t,
                    constant,
                };
                c.out = stream.alloc_zeros::<f32>(c.slots())?;
                c.host = vec![0.0; c.slots()];
                Some(c)
            }
            (true, Layers::Fp8(_)) => {
                return Err("calibration's readings run on the fp16 encoder".into());
            }
        };
        Ok(Group {
            ms: plan.l.lookahead_ms,
            shape,
            layout: self.rows.layouts[g],
            window: plan.framing.window(),
            f,
            layers,
            pre,
            greedy,
            buckets: plan.buckets.clone(),
            products,
            range_of,
            graphs: Vec::new(),
            scratch: self.rows.scratch(g),
            start: self.rows.start(g),
            graph_bytes: 0,
            calib,
        })
    }

    /// `group` with each bucket's graph captured and warmed, every step row
    /// on its scratch row meanwhile.
    fn captured(&mut self, mut group: Group) -> Res<Group> {
        self.ctx.bind_to_thread()?;
        self.host_idx.fill(group.scratch as i32);
        self.stream.memcpy_htod(&self.host_idx, &mut self.idx)?;
        let before = free_bytes()?;
        for i in 0..group.buckets.len() {
            let g = self.capture(&group, i)?;
            g.launch()?;
            group.graphs.push(g);
        }
        self.stream.synchronize()?;
        group.graph_bytes = before.saturating_sub(free_bytes()?);
        Ok(group)
    }

    /// Group `group`'s buckets.
    pub fn buckets(&self, group: usize) -> &[usize] {
        &self.groups[group].buckets
    }

    /// The slab's rows: the engine's, every group's scratch and starting rows.
    pub fn rows(&self) -> &Slab {
        &self.rows
    }

    /// Each group's lookahead and the card memory it took, its graphs and
    /// the weights it was the first to ask for included, in the order loaded.
    pub fn group_bytes(&self) -> &[(u32, u64)] {
        &self.loaded
    }

    /// The bytes of the weights, held once for every group.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// The median of `iters` launches of the graph `members` rows of group
    /// `group` take, each to the stream's end, in ms: the step without its
    /// copies in and out. The rows it runs are the last step's. Also the
    /// bucket it ran.
    pub fn graph_ms(
        &mut self,
        group: usize,
        members: usize,
        iters: usize,
    ) -> Result<(f64, usize), BackendError> {
        let g = &self.groups[group];
        let i = bucket(&g.buckets, members).ok_or_else(|| -> BackendError {
            format!("{members} members, past the largest bucket").into()
        })?;
        let err = |e: cudarc::driver::DriverError| -> BackendError { e.to_string().into() };
        self.ctx.bind_to_thread().map_err(err)?;
        let mut t: Vec<f64> = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            g.graphs[i].launch().map_err(err)?;
            self.stream.synchronize().map_err(err)?;
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(f64::total_cmp);
        Ok((t[iters / 2], g.buckets[i]))
    }

    /// The median of `iters` steps of `members` rows of group `group`, each
    /// as `Backend::step` runs it, in ms: the features in, the graph, the
    /// tokens out and the synchronise. Rows `0..members` get the group's
    /// starting state in a first step, untimed, since another group's
    /// layout may have written them; so it runs before any stream does.
    pub fn step_ms(
        &mut self,
        group: usize,
        members: usize,
        iters: usize,
    ) -> Result<f64, BackendError> {
        let g = self
            .groups
            .get(group)
            .ok_or_else(|| -> BackendError { format!("no group {group}").into() })?;
        if members == 0 || members > self.spec.rows || iters == 0 {
            return Err(format!(
                "{iters} steps of {members} rows, of {} state rows",
                self.spec.rows
            )
            .into());
        }
        let features = vec![0.0f32; members * MEL * g.window];
        let mut tokens = vec![self.spec.blank; members * g.greedy.frames() * g.greedy.symbols()];
        let prompts = vec![0u32; if self.spec.prompts > 0 { members } else { 0 }];
        let run = |inits: Vec<usize>| Run {
            start: 0,
            len: members,
            read: 0,
            members: (0..members).map(|i| (i, i)).collect(),
            copies: Vec::new(),
            inits,
        };
        let runs = [run(Vec::new())];
        // Frames saturated on silence are not a stream's.
        let saturated = self.saturated;
        let mut t: Vec<f64> = Vec::with_capacity(iters);
        let started = self.step(
            group,
            &[run((0..members).collect())],
            &prompts,
            &features,
            &mut tokens,
        );
        let timed = started.and_then(|()| {
            (0..iters).try_for_each(|_| {
                let t0 = Instant::now();
                self.step(group, &runs, &prompts, &features, &mut tokens)?;
                t.push(t0.elapsed().as_secs_f64() * 1e3);
                Ok::<_, BackendError>(())
            })
        });
        self.saturated = saturated;
        timed?;
        t.sort_by(f64::total_cmp);
        Ok(t[iters / 2])
    }

    /// With `Options::margins`, the last step's best non-blank logit less
    /// the blank's at each decision, [members][frames][symbols].
    pub fn margins(&self) -> &[f32] {
        &self.host_margins
    }

    /// Group `group`'s layout, in the slab's rows.
    pub fn layout(&self, group: usize) -> &Layout {
        &self.groups[group].layout
    }

    /// State row `row`'s bytes, as the last step left them: the whole row,
    /// past its group's layout too.
    pub fn state_row(&mut self, row: usize) -> Result<Vec<u8>, BackendError> {
        let n = self.rows.row;
        let mut out = vec![0u8; n];
        self.ctx
            .bind_to_thread()
            .and_then(|()| {
                self.stream
                    .memcpy_dtoh(&self.slab.slice(row * n..(row + 1) * n), &mut out)
            })
            .and_then(|()| self.stream.synchronize())
            .map_err(|e| -> BackendError { e.to_string().into() })?;
        Ok(out)
    }

    /// Bucket `i`'s step of `group`, every kernel and product on the stream, captured.
    fn capture(&self, group: &Group, i: usize) -> Res<CudaGraph> {
        let s = &self.stream;
        s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let r = self.enqueue(group, i);
        let g = s.end_capture(
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )?;
        r?;
        let g = g.ok_or("an empty capture")?;
        g.upload()?;
        Ok(g)
    }

    /// Bucket `i`'s step of `group`: the state in, the pre-encoder, every
    /// layer, greedy search, the state out.
    fn enqueue(&self, group: &Group, i: usize) -> Res<()> {
        let s = &self.stream;
        let n = group.buckets[i];
        let p = &group.products[group.range_of[i]];
        let l = &group.layout;
        let (row, slab) = (l.row as u64, ptr(&self.slab, s));
        let meta = l.meta as u64;
        let rows = n as i32;
        if let Some(c) = &group.calib {
            c.f.zero(s, &c.out, c.slots())?;
        }
        unsafe {
            s.launch_builder(&group.f.step_in)
                .arg(&self.idx)
                .arg(&slab)
                .arg(&row)
                .arg(&meta)
                .arg(&self.head)
                .arg(&self.chead)
                .arg(&self.mask)
                .arg(&self.fmask)
                .launch(grid(n, 1, NT))?
        };
        let width = greedy::H as i32;
        let offsets = greedy_offsets(l);
        for (dst, off) in group.greedy.state().iter().zip(offsets) {
            unsafe {
                s.launch_builder(&group.f.gather)
                    .arg(&self.idx)
                    .arg(&slab)
                    .arg(&row)
                    .arg(&off)
                    .arg(dst)
                    .arg(&width)
                    .arg(&rows)
                    .launch(grid((n * greedy::H).div_ceil(NT), 1, NT))?
            };
        }
        group.pre.run_at(n, &p.pre)?;
        let mut x = group.pre.out();
        if let Some(c) = &group.calib {
            c.f.max(s, x, group.shape.t * D, 1.0, &c.out, 0)?;
        }
        // Layer k's rows: its rings and convolution cache in each state row.
        let rows_of = |k: usize| {
            let at = slab + (k * l.layer) as u64;
            Rows {
                n,
                idx: &self.idx,
                kring: at,
                vring: at + l.v as u64,
                kv_stride: row,
                cring: at + l.conv as u64,
                conv_stride: row,
                head: &self.head,
                chead: &self.chead,
                mask: &self.mask,
                fmask: &self.fmask,
            }
        };
        match (&group.layers, &p.layers, &self.acts) {
            (Layers::Fp8(ws), LayerGemms::Fp8(gs), StepActs::Fp8(a)) => {
                for (k, (w, g)) in ws.iter().zip(gs).enumerate() {
                    let out = &self.x[k % 2];
                    layer::Run {
                        stream: s,
                        handle: &self.handle,
                        w,
                        g,
                        a,
                        rows: rows_of(k),
                        trace: None,
                    }
                    .step(x, out, &mut |_| Ok(()))?;
                    x = out;
                }
            }
            (Layers::Fp16(ws), LayerGemms::Fp16(gs), StepActs::Fp16(a)) => {
                for (k, (w, g)) in ws.iter().zip(gs).enumerate() {
                    let out = &self.x[k % 2];
                    layer16::Run16 {
                        stream: s,
                        handle: &self.handle,
                        w,
                        g,
                        a,
                        rows: rows_of(k),
                        traces: None,
                        core_trace: None,
                        probe: group.calib.as_ref().map(|c| layer16::Probe16 {
                            f: &c.f,
                            out: &c.out,
                            at: c.at(k),
                            frames_at: c.frames_at(k),
                        }),
                    }
                    .step(x, out)?;
                    x = out;
                }
            }
            _ => {
                return Err(
                    "a group's layers, products and step buffers differ in precision".into(),
                );
            }
        }
        group.greedy.step16_at(n, &p.greedy, x)?;
        for (src, off) in group.greedy.state().iter().zip(offsets) {
            unsafe {
                s.launch_builder(&group.f.scatter)
                    .arg(&self.idx)
                    .arg(&slab)
                    .arg(&row)
                    .arg(&off)
                    .arg(src)
                    .arg(&width)
                    .arg(&rows)
                    .launch(grid((n * greedy::H).div_ceil(NT), 1, NT))?
            };
        }
        unsafe {
            s.launch_builder(&group.f.step_out)
                .arg(&self.idx)
                .arg(&slab)
                .arg(&row)
                .arg(&meta)
                .arg(&rows)
                .launch(grid(n.div_ceil(NT), 1, NT))?
        };
        Ok(())
    }

    /// A whole row's copy on the stream, past its group's layout too, so a
    /// row another group left holds nothing of it.
    fn copy_row(&self, src: usize, dst: usize) -> Res<()> {
        let s = &self.stream;
        let (base, row) = (ptr(&self.slab, s), self.rows.row as u64);
        // SAFETY: both rows lie in the slab, which outlives the copy, and are
        // distinct (plan skips a row's copy onto itself).
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                base + dst as u64 * row,
                base + src as u64 * row,
                row as usize,
                s.cu_stream(),
            )?
        };
        Ok(())
    }

    fn run_step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Res<()> {
        let plan = crate::plan::plan(runs)?;
        let members = plan.rows.len();
        let g = &self.groups[group];
        let (scratch, starting, window) = (g.scratch, g.start, g.window);
        let i = bucket(&g.buckets, members)
            .ok_or_else(|| format!("{members} members, past the largest bucket"))?;
        let n = g.buckets[i];
        for &(src, dst) in &plan.copies {
            self.copy_row(src, dst)?;
        }
        for &row in &plan.inits {
            self.copy_row(starting, row)?;
        }
        for (slot, &row) in self.host_idx.iter_mut().zip(&plan.rows) {
            *slot = row as i32;
        }
        self.host_idx[members..n].fill(scratch as i32);
        let s = self.stream.clone();
        s.memcpy_htod(&self.host_idx[..n], &mut self.idx.slice_mut(..n))?;
        if !prompts.is_empty() {
            // A step row is its member's position; the bucket's padding takes prompt 0.
            self.host_prompts[..members].copy_from_slice(prompts);
            self.host_prompts[members..n].fill(0);
            s.memcpy_htod(&self.host_prompts[..n], &mut self.prompt_ids.slice_mut(..n))?;
        }
        let per = MEL * window;
        let g = &mut self.groups[group];
        s.memcpy_htod(
            &features[..members * per],
            &mut g.pre.features.slice_mut(..members * per),
        )?;
        g.graphs[i].launch()?;
        let (frames, symbols) = (g.greedy.frames(), g.greedy.symbols());
        let (toks, sat) = g.greedy.out();
        s.memcpy_dtoh(&toks.slice(..members * frames * symbols), tokens)?;
        s.memcpy_dtoh(&sat.slice(..members), &mut self.host_sat[..members])?;
        if let Some(m) = g.greedy.margins() {
            self.host_margins.resize(members * frames * symbols, 0.0);
            s.memcpy_dtoh(
                &m.slice(..members * frames * symbols),
                &mut self.host_margins,
            )?;
        }
        if let Some(c) = &mut g.calib {
            s.memcpy_dtoh(&c.out, &mut c.host)?;
        }
        s.synchronize()?;
        self.last_group = Some(group);
        self.saturated += self.host_sat[..members]
            .iter()
            .map(|&b| u64::from(b))
            .sum::<u64>();
        Ok(())
    }
}

/// Greedy search's g, h and c in a row of `l`, in `Greedy::state`'s order.
fn greedy_offsets(l: &Layout) -> [u64; 1 + 2 * greedy::LAYERS] {
    [
        l.greedy as u64,
        l.h(0) as u64,
        l.h(1) as u64,
        l.c(0) as u64,
        l.c(1) as u64,
    ]
}

/// Group `group`'s starting row: every ring zero, the heads and cache length
/// zero, greedy search's g, h and c from the package, and zero past its
/// layout to the row's end.
fn start_row(
    stream: &Arc<CudaStream>,
    slab: &mut CudaSlice<u8>,
    rows: &Slab,
    group: usize,
    init: &[f32],
) -> Res<()> {
    let layout = &rows.layouts[group];
    let want = (1 + 2 * layout.pred_layers) * layout.hidden;
    if init.len() != want {
        return Err(format!(
            "the package's starting state has {} values, not {want}",
            init.len()
        )
        .into());
    }
    let bytes: Vec<u8> = init.iter().flat_map(|v| v.to_le_bytes()).collect();
    let at = rows.start(group) * rows.row + layout.greedy;
    stream.memcpy_htod(&bytes, &mut slab.slice_mut(at..at + bytes.len()))?;
    stream.synchronize()?;
    Ok(())
}

/// The graph's position table for the frames attention sees: the
/// 2 x FRAMES - 1 rows of the package's table around its centre, as the
/// graph's own slice takes them.
pub fn position_table(rt: &voxasr_model::runtime::Runtime, shape: Shape) -> Res<Vec<u16>> {
    let pe = rt.f16("pos_enc.pe")?;
    let (rows, width, n) = (pe.shape[0], pe.shape[1], 2 * shape.frames() - 1);
    if width != D || rows < n {
        return Err(format!("pos_enc.pe is {:?}", pe.shape).into());
    }
    let first = position_first(rows, shape);
    Ok(pe.data[first * D..(first + n) * D].to_vec())
}

/// The first of the 2 x FRAMES - 1 rows the graph takes from a position
/// table of `rows`: FRAMES - 1 before its centre.
fn position_first(rows: usize, shape: Shape) -> usize {
    (rows - 1) / 2 + 1 - shape.frames()
}

// SAFETY: the backend moves to the engine's thread and is never shared (it
// is not Sync). Its cuBLASLt handle and descriptors are host objects any
// one thread may use, and its graphs and buffers belong to its context,
// which `step` binds to the calling thread before any call.
unsafe impl Send for CudaBackend {}

impl Instrumented for CudaBackend {
    /// Empty but on a backend built with `instrument`.
    fn readings(&self) -> Readings {
        self.last_group
            .and_then(|g| self.groups[g].calib.as_ref())
            .map(Calib::readings)
            .unwrap_or_default()
    }
}

impl Backend for CudaBackend {
    fn spec(&self) -> &BackendSpec {
        &self.spec
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError> {
        let members: usize = runs.iter().map(|r| r.members.len()).sum();
        let want = if self.spec.prompts == 0 { 0 } else { members };
        if prompts.len() != want || prompts.iter().any(|&p| p as usize >= self.spec.prompts) {
            return Err(format!(
                "prompts {prompts:?} for {members} members of {} prompts",
                self.spec.prompts
            )
            .into());
        }
        let g = self
            .groups
            .get(group)
            .ok_or_else(|| -> BackendError { format!("no group {group}").into() })?;
        let per = MEL * g.window;
        let per_tok = g.greedy.frames() * g.greedy.symbols();
        if features.len() != members * per || tokens.len() != members * per_tok {
            return Err(format!(
                "group {group}: {} features and {} tokens for {members} members",
                features.len(),
                tokens.len()
            )
            .into());
        }
        if members > *g.buckets.last().unwrap_or(&0) {
            return Err(
                format!("group {group}: {members} members, past the largest bucket").into(),
            );
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| -> BackendError { e.to_string().into() })?;
        self.run_step(group, runs, prompts, features, tokens)
            .map_err(|e| -> BackendError { e.to_string().into() })
    }
}

#[cfg(test)]
mod tests;
