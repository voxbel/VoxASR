//! The ONNX Runtime backend: the model on
//! ONNX Runtime's CPU provider, one encoder call and one greedy-search call
//! per run, a run being a range of state rows the engine's layout planned.
//!
//! Every stream's state (the encoder's caches, the prediction network's
//! state) is a row in one of two sets per state input. A run reads its rows'
//! set `read` and writes the other set in place, through tensors over host
//! memory bound with ONNX Runtime's C API. The cache length is also kept per
//! row and set: it feeds shape arithmetic.

// Host memory is bound to ONNX Runtime by pointer.
#![allow(unsafe_code)]

pub mod copies;
pub mod onnx;

use std::ffi::{CString, c_void};
use std::path::Path;

use ort::AsPointer;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{IoBinding, Session};
use ort::value::{DynValue, Shape, Tensor};
use voxasr_engine::backend::{Backend, BackendError, BackendSpec, GroupSpec};
use voxasr_engine::layout::Run;
use voxasr_model::Package;

use crate::copies::Copies;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ONNX Runtime: {0}")]
    Ort(String),
    #[error("{0}")]
    NoSession(String),
    #[error("{0}")]
    Package(String),
    /// What `--precision` asked for that the package or the GPU lacks.
    #[error("{0}")]
    Precision(String),
    #[error("{name}: the graph's shape {graph:?} is not the package's {meta:?}")]
    Shape {
        name: String,
        graph: Vec<i64>,
        meta: Vec<i64>,
    },
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Check(#[from] voxasr_model::PackageError),
}

/// The error for the `failed` ms lookahead failing to start for `cause`,
/// after the `loaded` ones.
fn lookahead_failed(failed: u32, cause: String, loaded: &[u32]) -> Error {
    // ONNX Runtime's messages can end in a newline, which would split the
    // log record.
    let cause = cause.split_whitespace().collect::<Vec<_>>().join(" ");
    let loaded = match loaded.is_empty() {
        true => "none".to_owned(),
        false => loaded
            .iter()
            .map(|ms| format!("{ms} ms"))
            .collect::<Vec<_>>()
            .join(", "),
    };
    Error::Ort(format!(
        "the {failed} ms lookahead: {cause} (loaded before it: {loaded})"
    ))
}

/// Each state input's row shape: the encoder's two caches, then the
/// prediction network's g, h and c.
fn state_shapes(meta: &voxasr_model::Meta) -> [Vec<i64>; 5] {
    let [cl, cc, cd] = meta.encoder.cache_last_channel.map(|d| d as i64);
    let [tl, td, tt] = meta.encoder.cache_last_time.map(|d| d as i64);
    let (hid, layers) = (
        meta.decoder.pred_hidden as i64,
        meta.decoder.pred_layers as i64,
    );
    [
        vec![cl, cc, cd],
        vec![tl, td, tt],
        vec![hid],
        vec![layers, hid],
        vec![layers, hid],
    ]
}

/// `v` in the order `by` lists its indices.
fn reorder<T>(v: Vec<T>, by: &[usize]) -> Vec<T> {
    let mut slots: Vec<Option<T>> = v.into_iter().map(Some).collect();
    by.iter()
        .map(|&i| slots[i].take().expect("each index once"))
        .collect()
}

/// A lookahead as start-up built or loaded and warmed it.
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    pub lookahead_ms: u32,
    /// Warm-up runs, one per session pair.
    pub runs: usize,
    pub seconds: f64,
}

/// The lookaheads a start loads, in the order it loads them: as asked, the
/// default first, or every one the package has when none is asked.
fn order<'a>(
    meta: &'a voxasr_model::Meta,
    lookaheads: &[u32],
) -> Result<Vec<&'a voxasr_model::Lookahead>, Error> {
    if let Some(ms) = lookaheads
        .iter()
        .find(|ms| meta.lookaheads.iter().all(|l| l.lookahead_ms != **ms))
    {
        return Err(Error::Package(format!(
            "the package has no {ms} ms lookahead"
        )));
    }
    let mut order: Vec<&voxasr_model::Lookahead> = Vec::new();
    let asked: Vec<u32> = match lookaheads.is_empty() {
        true => meta.lookaheads.iter().map(|l| l.lookahead_ms).collect(),
        false => lookaheads.to_vec(),
    };
    for ms in asked {
        if order.iter().all(|l| l.lookahead_ms != ms) {
            order.extend(meta.lookaheads.iter().find(|l| l.lookahead_ms == ms));
        }
    }
    if order.is_empty() {
        return Err(Error::Package("no lookahead to load".into()));
    }
    Ok(order)
}

/// Checks every package file a start at `lookaheads` opens (`Package::check`'s rule): each
/// lookahead's encoder and greedy graphs, then the files those graphs keep
/// their weights in. The files checked.
pub fn check(
    package: &mut Package,
    lookaheads: &[u32],
) -> Result<std::collections::BTreeSet<String>, Error> {
    let mut graphs = std::collections::BTreeSet::new();
    for l in order(&package.meta, lookaheads)? {
        graphs.insert(l.encoder.clone());
        graphs.insert(l.greedy.clone());
    }
    package.check(graphs.iter().map(String::as_str))?;
    let mut weights = std::collections::BTreeSet::new();
    for g in &graphs {
        let bytes = std::fs::read(package.path(g)?)?;
        weights
            .extend(onnx::external_data(&bytes).map_err(|e| Error::Package(format!("{g}: {e}")))?);
    }
    package.check(weights.iter().map(String::as_str))?;
    graphs.extend(weights);
    Ok(graphs)
}

fn ort_err<E: std::fmt::Display>(e: E) -> Error {
    Error::Ort(e.to_string())
}

#[derive(Debug, Clone)]
pub struct Options {
    /// State rows in each set: the engine's streams at least.
    pub rows: usize,
    /// The most rows one run spans.
    pub max_span: usize,
    /// The lookaheads to load; empty loads every one the package has.
    pub lookaheads: Vec<u32>,
}

/// The state inputs in order, with the outputs that replace them.
const STATE: [(&str, &str); 5] = [
    ("cache_last_channel", "cache_last_channel_next"),
    ("cache_last_time", "cache_last_time_next"),
    ("g", "g_next"),
    ("h", "h_next"),
    ("c", "c_next"),
];

struct Names {
    state_in: Vec<CString>,
    state_out: Vec<CString>,
    audio: CString,
    length: CString,
    len_in: CString,
    enc_out: CString,
    enc_len: CString,
    len_out: CString,
    enc: CString,
    tokens: CString,
    saturated: CString,
}

impl Names {
    fn new() -> Self {
        let c = |s: &str| CString::new(s).expect("no NUL");
        Self {
            state_in: STATE.iter().map(|(i, _)| c(i)).collect(),
            state_out: STATE.iter().map(|(_, o)| c(o)).collect(),
            audio: c("audio_signal"),
            length: c("length"),
            len_in: c("cache_last_channel_len"),
            enc_out: c("outputs"),
            enc_len: c("encoded_lengths"),
            len_out: c("cache_last_channel_next_len"),
            enc: c("enc"),
            tokens: c("tokens"),
            saturated: c("saturated"),
        }
    }
}

type ElementType = ort::sys::ONNXTensorElementDataType;

#[derive(Clone, Copy)]
enum Elem {
    F32,
    I64,
    I32,
    Bool,
}

impl Elem {
    fn size(self) -> usize {
        match self {
            Elem::F32 | Elem::I32 => 4,
            Elem::I64 => 8,
            Elem::Bool => 1,
        }
    }

    fn ort(self) -> ElementType {
        match self {
            Elem::F32 => ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            Elem::I64 => ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            Elem::I32 => ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
            Elem::Bool => ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
        }
    }
}

/// A tensor's host memory: the size of one row (one step along the leading
/// dimension), and a row's shape.
struct Slab {
    ptr: *mut c_void,
    rows: usize,
    row: usize,
    row_shape: Vec<i64>,
    elem: ElementType,
}

impl Slab {
    fn at(&self, i: usize) -> *mut c_void {
        assert!(i < self.rows, "row {i} of {}", self.rows);
        // SAFETY: row `i` is inside the slab's allocation of `rows` rows.
        unsafe { (self.ptr as *mut u8).add(i * self.row) as *mut c_void }
    }

    /// The first `n` values of the slab.
    ///
    /// # Safety
    ///
    /// The slab holds `T`s, and nothing else reads or writes it while the
    /// slice lives.
    unsafe fn host<T>(&mut self, n: usize) -> &mut [T] {
        assert!(n * std::mem::size_of::<T>() <= self.rows * self.row);
        // SAFETY: the caller's, and the bound above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, n) }
    }
}

fn status(s: ort::sys::OrtStatusPtr) -> Result<(), Error> {
    if s.0.is_null() {
        return Ok(());
    }
    let api = ort::api();
    // SAFETY: a non-null status holds a message until it is released, here.
    let msg = unsafe { std::ffi::CStr::from_ptr((api.GetErrorMessage)(s.0)) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: the status is this caller's and is not used again.
    unsafe { (api.ReleaseStatus)(s.0) };
    Err(Error::Ort(msg))
}

/// A tensor over this backend's own memory, for binding; ort's own bindings
/// take outputs only as tensors ort allocated.
struct Raw(*mut ort::sys::OrtValue);

impl Raw {
    /// `rows` rows of `s` from row `first`.
    fn over(mem: &MemoryInfo<'static>, s: &Slab, first: usize, rows: usize) -> Result<Self, Error> {
        assert!(
            first + rows <= s.rows,
            "rows {first}..{} of {}",
            first + rows,
            s.rows
        );
        let shape: Vec<i64> = std::iter::once(rows as i64)
            .chain(s.row_shape.iter().copied())
            .collect();
        let mut out = std::ptr::null_mut();
        // SAFETY: the memory is inside the slab, which outlives every binding
        // made over it, and the shape and element type are the slab's.
        status(unsafe {
            (ort::api().CreateTensorWithDataAsOrtValue)(
                mem.ptr(),
                s.at(first),
                rows * s.row,
                shape.as_ptr(),
                shape.len(),
                s.elem,
                &mut out,
            )
        })?;
        Ok(Self(out))
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        // SAFETY: the value is this wrapper's alone.
        unsafe { (ort::api().ReleaseValue)(self.0) };
    }
}

/// Binds each (name, tensor) as an input or an output. The binding keeps
/// its own reference, so the tensors may be dropped afterwards.
fn bind(
    io: &mut IoBinding,
    inputs: &[(&CString, Raw)],
    outputs: &[(&CString, Raw)],
) -> Result<(), Error> {
    let api = ort::api();
    let p = io.ptr_mut();
    // SAFETY: the binding is live; clearing has no other precondition.
    unsafe {
        (api.ClearBoundInputs)(p);
        (api.ClearBoundOutputs)(p);
    }
    for (name, v) in inputs {
        // SAFETY: a live binding, a NUL-terminated name and a live value.
        status(unsafe { (api.BindInput)(p, name.as_ptr(), v.0) })?;
    }
    for (name, v) in outputs {
        // SAFETY: as above.
        status(unsafe { (api.BindOutput)(p, name.as_ptr(), v.0) })?;
    }
    Ok(())
}

/// The rows a session serves, and the batch its warm-up runs.
struct Profile {
    lo: usize,
    opt: usize,
    hi: usize,
}

struct Profiled {
    lo: usize,
    /// The batch its warm-up runs.
    opt: usize,
    hi: usize,
    session: Session,
    io: IoBinding,
}

/// Everything holding ONNX Runtime memory: host tensors from its CPU
/// allocator, and the sessions, whose bindings point into them.
#[derive(Default)]
struct Owner {
    tensors: Vec<DynValue>,
    /// Per lookahead.
    sessions: Vec<Sessions>,
}

/// One lookahead's sessions per batch range.
struct Sessions {
    lookahead_ms: u32,
    enc: Vec<Profiled>,
    greedy: Vec<Profiled>,
}

/// One lookahead's per-run buffers.
struct Group {
    lookahead_ms: u32,
    feats: Slab,
    length: Slab,
    len_in: Slab,
    enc_out: Slab,
    enc_len: Slab,
    len_out: Slab,
    tokens: Slab,
    saturated: Slab,
}

pub struct OrtBackend {
    owner: Owner,
    spec: BackendSpec,
    groups: Vec<Group>,
    host_mem: MemoryInfo<'static>,
    /// Per state input: its two sets of rows.
    sets: Vec<[Slab; 2]>,
    /// Per state input, one row: a new stream's state.
    start: Vec<Slab>,
    /// `cache_last_channel_len` per set and row, on the host.
    lens: [Vec<i64>; 2],
    names: Names,
    copies: Copies,
    loaded: Vec<Loaded>,
    /// Frames where greedy search still emitted at its last symbol.
    pub saturated: u64,
}

// SAFETY: the raw pointers are into memory the backend's own tensors own;
// the engine moves the backend to its thread and uses it from there alone.
unsafe impl Send for OrtBackend {}

impl OrtBackend {
    /// ONNX Runtime from `dylib`, once per process, before any backend.
    pub fn init(dylib: &Path) -> Result<(), Error> {
        ort::init_from(dylib)
            .map_err(ort_err)?
            .with_name("voxasr")
            .commit();
        Ok(())
    }

    pub fn new(package: &Package, options: &Options) -> Result<Self, Error> {
        let Options {
            rows,
            max_span,
            lookaheads,
        } = options;
        let (rows, max_span) = (*rows, *max_span);
        if rows == 0 || max_span == 0 {
            return Err(Error::Package("no rows or no runs".into()));
        }
        let meta = &package.meta;
        let order = order(meta, lookaheads)?;
        let ranges = [Profile {
            lo: 1,
            opt: max_span,
            hi: max_span,
        }];
        let (n_mels, enc_dim) = (meta.features.n_mels, meta.decoder.enc_dim);
        let (hid, layers) = (meta.decoder.pred_hidden, meta.decoder.pred_layers);
        let [cl, cc, cd] = meta.encoder.cache_last_channel;
        let [tl, td, tt] = meta.encoder.cache_last_time;
        let session = |graph: &str, range: &Profile| -> Result<Profiled, Error> {
            let mut b = Session::builder()
                .map_err(ort_err)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(ort_err)?;
            let file = package
                .path(graph)
                .map_err(|e| Error::Package(e.to_string()))?;
            let session = b
                .commit_from_file(&file)
                .map_err(|e| Error::Ort(format!("{}: {e}", file.display())))?;
            let io = session.create_binding().map_err(ort_err)?;
            Ok(Profiled {
                lo: range.lo,
                opt: range.opt,
                hi: range.hi,
                session,
                io,
            })
        };

        let host_mem = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(ort_err)?;
        let mut me = Self {
            owner: Owner::default(),
            spec: BackendSpec {
                rows,
                max_span,
                by_index: false,
                n_mels,
                blank: meta.decoder.blank,
                symbols: meta.decoder.symbols,
                prompts: 0,
                groups: Vec::new(),
            },
            groups: Vec::new(),
            host_mem,
            sets: Vec::new(),
            start: Vec::new(),
            lens: [vec![0; rows], vec![0; rows]],
            names: Names::new(),
            copies: Copies::default(),
            loaded: Vec::new(),
            saturated: 0,
        };
        let state_rows = state_shapes(meta);
        for r in &state_rows {
            let read = me.slab(rows, r, Elem::F32)?;
            let write = me.slab(rows, r, Elem::F32)?;
            me.sets.push([read, write]);
        }
        for r in &state_rows {
            let s = me.slab(1, r, Elem::F32)?;
            me.start.push(s);
        }
        // Free rows hold zeros, not whatever the allocator left: a hole is
        // computed like any row.
        for s in me.sets.iter().flatten().chain(&me.start[..2]) {
            // SAFETY: the whole slab.
            unsafe { std::ptr::write_bytes(s.ptr as *mut u8, 0, s.rows * s.row) };
        }
        let hidden = meta.decoder.pred_hidden;
        let (g0, rest) = package.init_state.split_at(hidden);
        let (h0, c0) = rest.split_at(meta.decoder.pred_layers * hidden);
        for (s, row) in me.start[2..].iter().zip([g0, h0, c0]) {
            assert_eq!(
                row.len() * 4,
                s.row,
                "the package checked the starting state's size"
            );
            // SAFETY: one row of the slab from a slice of the same size.
            unsafe {
                std::ptr::copy_nonoverlapping(row.as_ptr() as *const u8, s.ptr as *mut u8, s.row)
            };
        }

        // Then each lookahead's sessions in turn, made and warmed before the
        // next, so start-up stops at the first that fails.
        for l in &order {
            let t0 = std::time::Instant::now();
            let mut load = || -> Result<usize, Error> {
                let framing = package.framing(l);
                let (window, frames) = (framing.window(), framing.frames());
                let enc = ranges
                    .iter()
                    .map(|r| session(&l.encoder, r))
                    .collect::<Result<Vec<_>, _>>()?;
                let greedy = ranges
                    .iter()
                    .map(|r| session(&l.greedy, r))
                    .collect::<Result<Vec<_>, _>>()?;
                check_shapes(
                    &enc[0].session,
                    &[
                        ("audio_signal", vec![n_mels as i64, window as i64]),
                        ("cache_last_channel", vec![cl as i64, cc as i64, cd as i64]),
                        ("cache_last_time", vec![tl as i64, td as i64, tt as i64]),
                    ],
                )?;
                check_shapes(
                    &greedy[0].session,
                    &[
                        ("enc", vec![enc_dim as i64, frames as i64]),
                        ("g", vec![hid as i64]),
                        ("h", vec![layers as i64, hid as i64]),
                    ],
                )?;
                me.owner.sessions.push(Sessions {
                    lookahead_ms: l.lookahead_ms,
                    enc,
                    greedy,
                });
                let mut length = me.slab(max_span, &[], Elem::I64)?;
                // SAFETY: a fresh slab of max_span i64s.
                unsafe { length.host::<i64>(max_span) }.fill(window as i64);
                let group = Group {
                    lookahead_ms: l.lookahead_ms,
                    feats: me.slab(max_span, &[n_mels as i64, window as i64], Elem::F32)?,
                    length,
                    len_in: me.slab(max_span, &[], Elem::I64)?,
                    enc_out: me.slab(max_span, &[enc_dim as i64, frames as i64], Elem::F32)?,
                    enc_len: me.slab(max_span, &[], Elem::I64)?,
                    len_out: me.slab(max_span, &[], Elem::I64)?,
                    tokens: me.slab(
                        max_span,
                        &[frames as i64, meta.decoder.symbols as i64],
                        Elem::I32,
                    )?,
                    saturated: me.slab(max_span, &[], Elem::Bool)?,
                };
                me.groups.push(group);
                me.spec.groups.push(GroupSpec {
                    lookahead_ms: l.lookahead_ms,
                    framing,
                    max_step_rows: None,
                });
                me.warm_group(me.groups.len() - 1)
            };
            match load() {
                Ok(runs) => {
                    let seconds = t0.elapsed().as_secs_f64();
                    tracing::info!(
                        lookahead_ms = l.lookahead_ms,
                        seconds,
                        runs,
                        "lookahead loaded and warm"
                    );
                    me.loaded.push(Loaded {
                        lookahead_ms: l.lookahead_ms,
                        runs,
                        seconds,
                    });
                }
                Err(e) => {
                    let loaded: Vec<u32> = me.loaded.iter().map(|l| l.lookahead_ms).collect();
                    return Err(lookahead_failed(l.lookahead_ms, e.to_string(), &loaded));
                }
            }
        }
        // The engine sees the groups in the package's order.
        let at = |ms: u32| {
            meta.lookaheads
                .iter()
                .position(|l| l.lookahead_ms == ms)
                .expect("a lookahead of the package")
        };
        let mut by: Vec<usize> = (0..me.groups.len()).collect();
        by.sort_by_key(|&i| at(me.groups[i].lookahead_ms));
        me.groups = reorder(std::mem::take(&mut me.groups), &by);
        me.owner.sessions = reorder(std::mem::take(&mut me.owner.sessions), &by);
        me.spec.groups = reorder(std::mem::take(&mut me.spec.groups), &by);
        assert!(
            me.groups
                .iter()
                .zip(&me.owner.sessions)
                .all(|(g, s)| g.lookahead_ms == s.lookahead_ms),
            "each group's sessions are its own lookahead's"
        );
        me.zero_rows()?;
        Ok(me)
    }

    /// Each lookahead as start-up built or loaded and warmed it, in that
    /// order.
    pub fn loaded(&self) -> &[Loaded] {
        &self.loaded
    }

    /// `n` rows of `row_shape` from ONNX Runtime's CPU allocator.
    fn slab(&mut self, n: usize, row_shape: &[i64], elem: Elem) -> Result<Slab, Error> {
        host_slab(&mut self.owner.tensors, n, row_shape, elem)
    }

    /// Runs every session once, at the most rows it can take, so the first
    /// real step does not pay for ONNX Runtime's first-run work; then gives
    /// every row back its zeros. The number of
    /// runs.
    pub fn warm(&mut self) -> Result<usize, Error> {
        let mut runs = 0;
        for group in 0..self.groups.len() {
            runs += self.warm_group(group)?;
        }
        self.zero_rows()?;
        Ok(runs)
    }

    /// Runs each of `group`'s sessions once, as `warm` does. Leaves the rows
    /// it ran written.
    fn warm_group(&mut self, group: usize) -> Result<usize, Error> {
        let mut runs = 0;
        {
            let sizes: Vec<usize> = self.owner.sessions[group]
                .enc
                .iter()
                .map(|p| {
                    p.opt
                        .clamp(p.lo, p.hi)
                        .min(self.spec.max_span)
                        .min(self.spec.rows)
                })
                .collect();
            for len in sizes {
                let run = Run {
                    start: 0,
                    len,
                    read: 0,
                    members: Vec::new(),
                    copies: Vec::new(),
                    inits: (0..len).collect(),
                };
                self.run(group, &run, &[], &mut [])?;
                runs += 1;
            }
        }
        Ok(runs)
    }

    /// Every state row back to zeros, as a new backend's.
    fn zero_rows(&mut self) -> Result<(), Error> {
        for s in self.sets.iter().flatten() {
            // SAFETY: the whole slab.
            unsafe { std::ptr::write_bytes(s.ptr as *mut u8, 0, s.rows * s.row) };
        }
        self.lens.iter_mut().for_each(|l| l.fill(0));
        Ok(())
    }

    /// One run: copies and starting states into set `read`, then both graphs
    /// over its rows, reading `read` and writing the other set.
    fn run(
        &mut self,
        group: usize,
        run: &Run,
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), Error> {
        let (len, read, write) = (run.len, run.read, 1 - run.read);
        self.copies.clear();
        for &(src, src_set, dst) in &run.copies {
            for pair in &self.sets {
                self.copies
                    .push(pair[read].at(dst), pair[src_set].at(src), pair[read].row);
            }
            self.lens[read][dst] = self.lens[src_set][src];
        }
        for &row in &run.inits {
            for (pair, s) in self.sets.iter().zip(&self.start) {
                self.copies.push(pair[read].at(row), s.ptr, s.row);
            }
            self.lens[read][row] = 0;
        }
        // SAFETY: each copy is one row of a state slab, its destinations rows
        // the layout planned as free or the copy's own, never a source.
        unsafe { self.copies.run() };

        let g = &mut self.groups[group];
        let sessions = &mut self.owner.sessions[group];
        let per = g.feats.row / 4;
        // SAFETY: slabs of max_span rows, len <= max_span, and nothing else
        // holds them while the slices live.
        let (feats, lens_in) =
            unsafe { (g.feats.host::<f32>(len * per), g.len_in.host::<i64>(len)) };
        feats.fill(0.0);
        lens_in.fill(0);
        for &(pos, row) in &run.members {
            let i = row - run.start;
            feats[i * per..(i + 1) * per].copy_from_slice(&features[pos * per..(pos + 1) * per]);
            lens_in[i] = self.lens[read][row];
        }

        let k = sessions
            .enc
            .iter()
            .position(|p| p.lo <= len && len <= p.hi)
            .ok_or_else(|| Error::NoSession(format!("no session for {len} rows")))?;
        let n = &self.names;
        let host = &self.host_mem;
        let on = |s: &Slab, first: usize| Raw::over(host, s, first, len);
        let e = &mut sessions.enc[k];
        bind(
            &mut e.io,
            &[
                (&n.audio, on(&g.feats, 0)?),
                (&n.length, on(&g.length, 0)?),
                (&n.len_in, on(&g.len_in, 0)?),
                (&n.state_in[0], on(&self.sets[0][read], run.start)?),
                (&n.state_in[1], on(&self.sets[1][read], run.start)?),
            ],
            &[
                (&n.enc_out, on(&g.enc_out, 0)?),
                (&n.enc_len, on(&g.enc_len, 0)?),
                (&n.len_out, on(&g.len_out, 0)?),
                (&n.state_out[0], on(&self.sets[0][write], run.start)?),
                (&n.state_out[1], on(&self.sets[1][write], run.start)?),
            ],
        )?;
        drop(e.session.run_binding(&e.io).map_err(ort_err)?);
        let gr = &mut sessions.greedy[k];
        bind(
            &mut gr.io,
            &[
                (&n.enc, on(&g.enc_out, 0)?),
                (&n.state_in[2], on(&self.sets[2][read], run.start)?),
                (&n.state_in[3], on(&self.sets[3][read], run.start)?),
                (&n.state_in[4], on(&self.sets[4][read], run.start)?),
            ],
            &[
                (&n.tokens, on(&g.tokens, 0)?),
                (&n.saturated, on(&g.saturated, 0)?),
                (&n.state_out[2], on(&self.sets[2][write], run.start)?),
                (&n.state_out[3], on(&self.sets[3][write], run.start)?),
                (&n.state_out[4], on(&self.sets[4][write], run.start)?),
            ],
        )?;
        drop(gr.session.run_binding(&gr.io).map_err(ort_err)?);

        let per_tok = g.tokens.row / 4;
        // SAFETY: slabs the runs above wrote and nothing else holds.
        let (toks, lens_out, sat) = unsafe {
            (
                g.tokens.host::<i32>(len * per_tok),
                g.len_out.host::<i64>(len),
                g.saturated.host::<bool>(len),
            )
        };
        for &(pos, row) in &run.members {
            let i = row - run.start;
            tokens[pos * per_tok..(pos + 1) * per_tok]
                .copy_from_slice(&toks[i * per_tok..(i + 1) * per_tok]);
            self.lens[write][row] = lens_out[i];
            self.saturated += u64::from(sat[i]);
        }
        Ok(())
    }
}

/// Every named input's shape past the batch is the package's.
fn check_shapes(session: &Session, want: &[(&str, Vec<i64>)]) -> Result<(), Error> {
    for (name, meta) in want {
        let input = session
            .inputs()
            .iter()
            .find(|i| i.name() == *name)
            .ok_or_else(|| Error::Package(format!("the graph has no input {name}")))?;
        let graph: Vec<i64> = input
            .dtype()
            .tensor_shape()
            .map(|s| s.iter().skip(1).copied().collect())
            .unwrap_or_default();
        // A dimension the graph leaves open (-1) takes the package's.
        if graph.len() != meta.len() || graph.iter().zip(meta).any(|(&g, &m)| g >= 0 && g != m) {
            return Err(Error::Shape {
                name: (*name).to_owned(),
                graph,
                meta: meta.clone(),
            });
        }
    }
    Ok(())
}

/// `n` rows of `row_shape` in host memory from ONNX Runtime's CPU
/// allocator, held alive in `owned`.
fn host_slab(
    owned: &mut Vec<DynValue>,
    n: usize,
    row_shape: &[i64],
    elem: Elem,
) -> Result<Slab, Error> {
    let alloc = &Allocator::default();
    let shape = Shape::new(std::iter::once(n as i64).chain(row_shape.iter().copied()));
    let (ptr, v) = match elem {
        Elem::F32 => {
            let mut t = Tensor::<f32>::new(alloc, shape).map_err(ort_err)?;
            (t.data_ptr_mut(), t.into_dyn())
        }
        Elem::I64 => {
            let mut t = Tensor::<i64>::new(alloc, shape).map_err(ort_err)?;
            (t.data_ptr_mut(), t.into_dyn())
        }
        Elem::I32 => {
            let mut t = Tensor::<i32>::new(alloc, shape).map_err(ort_err)?;
            (t.data_ptr_mut(), t.into_dyn())
        }
        Elem::Bool => {
            let mut t = Tensor::<bool>::new(alloc, shape).map_err(ort_err)?;
            (t.data_ptr_mut(), t.into_dyn())
        }
    };
    owned.push(v);
    let row = row_shape.iter().product::<i64>() as usize * elem.size();
    Ok(Slab {
        ptr,
        rows: n,
        row,
        row_shape: row_shape.to_vec(),
        elem: elem.ort(),
    })
}

impl Backend for OrtBackend {
    fn spec(&self) -> &BackendSpec {
        &self.spec
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        _prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError> {
        let g = &self.groups[group];
        let members: usize = runs.iter().map(|r| r.members.len()).sum();
        let per = g.feats.row / 4;
        let per_tok = g.tokens.row / 4;
        if features.len() != members * per || tokens.len() != members * per_tok {
            return Err(format!(
                "{} features and {} tokens for {members} members",
                features.len(),
                tokens.len()
            )
            .into());
        }
        if let Some(r) = runs
            .iter()
            .find(|r| r.len > self.spec.max_span || r.start + r.len > self.spec.rows)
        {
            return Err(format!("run {r:?} past the backend's rows or span").into());
        }
        for run in runs {
            self.run(group, run, features, tokens)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
