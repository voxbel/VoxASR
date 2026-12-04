//! The encoder's layers as our own (kernels/layer.cu, each layer with its
//! own parameters and scales) chained on one stream, each taking the layer
//! before's output, then greedy search (kernels/greedy.cu) on the last
//! layer's: a step short of the pre-encoder. Each layer's caches, masks and
//! position encoding come from tools/cuda/encoder_refs.py's references;
//! layer 0's input too.
//!
//!   voxasr-cuda-check encoder-run  COMMON --out DIR
//!   voxasr-cuda-check encoder-time COMMON [--iters N]
//!   voxasr-cuda-check encoder-profile COMMON [--iters N]
//!
//! COMMON is the parameters (--package DIR --right R, or --params LAYERS
//! holding <L>/params), --refs LAYERS holding <L>/refs for each layer, and
//! optionally --greedy-refs DIR, with --greedy-params DIR for the trial's.
//! `encoder-run` writes each layer's output (`out<L>`) and, with greedy
//! search, its outputs under DIR/greedy. `encoder-time` times the layers
//! alone and the whole step, launched kernel by kernel and as one CUDA
//! graph.

use std::sync::Arc;

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaStream};
use serde_json::json;

use crate::greedy::Greedy;
use crate::layer::Layer;
use crate::params::Params;
use crate::ranges::Ranges;
use crate::{Args, Blob, D, ParamsFrom, Res, blob, loaded_libraries, median};

struct Encoder {
    stream: Arc<CudaStream>,
    layers: Vec<Layer>,
    greedy: Option<Greedy>,
    ranges: Ranges,
}

impl Encoder {
    fn new(ctx: &Arc<CudaContext>, a: &Args) -> Res<Self> {
        let stream = ctx.new_stream()?;
        let ranges = Ranges::of(ctx, a.shape().ms(), voxasr_model::Precision::Fp8)?;
        let opened = match &a.params {
            ParamsFrom::Package { dir, .. } => Some(crate::Opened::open(dir)?),
            ParamsFrom::Trial(_) => None,
        };
        let mut layers = Vec::new();
        loop {
            let l = layers.len();
            let refs = a.refs.join(l.to_string()).join("refs");
            let blob;
            let from_package;
            let params: &dyn Params = match (&a.params, &opened) {
                (ParamsFrom::Trial(dir), _) => {
                    let dir = dir.join(l.to_string()).join("params");
                    if !dir.is_dir() {
                        break;
                    }
                    blob = Blob::open(&dir)?;
                    &blob
                }
                (ParamsFrom::Package { right, .. }, Some(o)) => {
                    if o.runtime
                        .f16(&format!("layers.{l}.norm_out.weight"))
                        .is_err()
                    {
                        break;
                    }
                    from_package = crate::params::Layer {
                        rt: &o.runtime,
                        layer: l,
                        right: *right,
                    };
                    &from_package
                }
                (ParamsFrom::Package { .. }, None) => unreachable!("opened above"),
            };
            layers.push(Layer::with(ctx, a, params, &refs, stream.clone(), &ranges)?);
        }
        if layers.is_empty() {
            return Err("no layer 0".into());
        }
        // The backend takes its position table from the runtime file, the
        // references from the graph's own slice.
        if let Some(o) = &opened {
            let want = Blob::open(&a.refs.join("0").join("refs"))?.f16s("pos")?.0;
            if crate::backend::position_table(&o.runtime, a.shape())? != want {
                return Err(
                    "the backend's position table is not the references' /pos_enc/Slice".into(),
                );
            }
        }
        let greedy = match &a.greedy_refs {
            None => None,
            Some(r) => {
                let (blob, from_package);
                let params: &dyn Params = match (&a.greedy_params, &a.params, &opened) {
                    (Some(dir), _, _) => {
                        blob = Blob::open(dir)?;
                        &blob
                    }
                    (None, ParamsFrom::Package { right, .. }, Some(o)) => {
                        let look = o
                            .meta
                            .lookaheads
                            .iter()
                            .find(|l| l.right == *right)
                            .ok_or_else(|| format!("no lookahead at R={right}"))?;
                        from_package = crate::params::Greedy {
                            rt: &o.runtime,
                            blank: o.meta.decoder.blank,
                            symbols: o.meta.decoder.symbols,
                            frames: look.framing.frames,
                        };
                        &from_package
                    }
                    _ => {
                        return Err(
                            "--greedy-refs from the trial's parameters wants --greedy-params"
                                .into(),
                        );
                    }
                };
                Some(Greedy::with(
                    ctx,
                    params,
                    r,
                    a.greedy_kernel.as_deref(),
                    stream.clone(),
                    &ranges,
                )?)
            }
        };
        let rows = layers[0].rows();
        if layers.iter().any(|l| l.rows() != rows)
            || greedy.as_ref().is_some_and(|g| g.rows != rows)
        {
            return Err("the layers' and greedy search's rows differ".into());
        }
        Ok(Self {
            stream,
            layers,
            greedy,
            ranges,
        })
    }

    fn layers_step(&self) -> Res<()> {
        let first = &self.layers[0];
        first.step_from(first.input(), &mut |_| Ok(()))?;
        for pair in self.layers.windows(2) {
            pair[1].step_from(pair[0].out(), &mut |_| Ok(()))?;
        }
        Ok(())
    }

    fn step(&self) -> Res<()> {
        self.layers_step()?;
        if let Some(g) = &self.greedy {
            g.step_from16(self.layers.last().unwrap().out())?;
        }
        Ok(())
    }
}

fn write(e: &Encoder, dir: &std::path::Path) -> Res<()> {
    let rows = e.layers[0].rows();
    let outs: Vec<(String, Vec<u16>)> = e
        .layers
        .iter()
        .enumerate()
        .map(|(l, layer)| Ok((format!("out{l}"), e.stream.clone_dtoh(layer.out())?)))
        .collect::<Res<_>>()?;
    let arrays: Vec<blob::Out> = outs
        .iter()
        .map(|(k, v)| blob::Out {
            key: k,
            dtype: "f16",
            shape: vec![rows, e.layers[0].shape().t, D],
            bytes: blob::le(v, u16::to_le_bytes),
        })
        .collect();
    blob::save(dir, &arrays, json!({"layers": e.layers.len()}))?;
    if let Some(g) = &e.greedy {
        g.write(&dir.join("greedy"))?;
    }
    Ok(())
}

fn time(e: &Encoder, iters: usize) -> Res<()> {
    let s = &e.stream;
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
    let graphed = |run: &dyn Fn() -> Res<()>| -> Res<Vec<f64>> {
        s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        run()?;
        let graph = s
            .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
            .ok_or("empty capture")?;
        graph.upload()?;
        each(&|| Ok(graph.launch()?))
    };
    let n = e.layers.len();
    println!(
        "{n} layers, launched: {} per step, median of 5 x {iters}",
        fmt(&each(&|| e.layers_step())?)
    );
    println!(
        "{n} layers, CUDA graph: {} per step, median of 5 x {iters}",
        fmt(&graphed(&|| e.layers_step())?)
    );
    if e.greedy.is_some() {
        println!(
            "{n} layers and greedy search, launched: {} per step, median of 5 x {iters}",
            fmt(&each(&|| e.step())?)
        );
        println!(
            "{n} layers and greedy search, CUDA graph: {} per step, median of 5 x {iters}",
            fmt(&graphed(&|| e.step())?)
        );
    }
    Ok(())
}

pub fn main(ctx: &Arc<CudaContext>, a: &Args) -> Res<()> {
    let e = Encoder::new(ctx, a)?;
    let (major, minor) = crate::nvrtc_version()?;
    eprintln!(
        "{} rows, {} layers{}; NVRTC {major}.{minor}; {}; {}",
        e.layers[0].rows(),
        e.layers.len(),
        if e.greedy.is_some() {
            " and greedy search"
        } else {
            ""
        },
        loaded_libraries(),
        e.ranges
    );
    e.ranges.require_picks()?;
    match a.cmd.as_str() {
        "encoder-run" => {
            e.step()?;
            write(&e, a.out.as_deref().ok_or("--out")?)
        }
        "encoder-time" => time(&e, a.iters),
        // For a trace: 20 + N steps launched kernel by kernel, nothing else.
        "encoder-profile" => {
            for _ in 0..20 + a.iters {
                e.step()?;
            }
            Ok(e.stream.synchronize()?)
        }
        c => Err(format!("unknown command {c}").into()),
    }
}
