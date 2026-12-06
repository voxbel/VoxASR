//! The commands tools/cuda's checks drive on a GPU machine: each kernel alone
//! on the references' inputs, a layer, greedy search and the chained
//! encoder, and the exhaustive quantiser check (src/layer.rs, greedy.rs,
//! encoder.rs).
//!
//!   voxasr-cuda-check layer-* | greedy-* | encoder-* | pre-* ARGS
//!
//! ARGS: --package DIR --right R (the runtime file's parameters) or --params
//! DIR (the trial's), --refs DIR, [--layer L] [--out DIR] [--iters N]
//! [--flush] [--kernel layer.cu] [--greedy-kernel greedy.cu] [--setup
//! setup.cu] [--greedy-refs DIR] [--greedy-params DIR].

use std::path::PathBuf;

use voxasr_backend_cuda::{Args, ParamsFrom, Res, encoder, greedy, layer, pre};

fn args() -> Res<Args> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().ok_or("a command")?;
    let (mut params, mut package, mut right, mut refs, mut layer, mut out) =
        (None, None, None, None, None, None);
    let (mut kernel, mut greedy_kernel, mut setup, mut greedy_refs, mut greedy_params) =
        (None, None, None, None, None);
    let mut trace_kernel = None;
    let (mut iters, mut flush) = (1000, false);
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or(format!("{a} wants a value"));
        match a.as_str() {
            "--params" => params = Some(PathBuf::from(val()?)),
            "--package" => package = Some(PathBuf::from(val()?)),
            "--right" => right = Some(val()?.parse()?),
            "--refs" => refs = Some(PathBuf::from(val()?)),
            "--layer" => layer = Some(val()?.parse()?),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--kernel" => kernel = Some(PathBuf::from(val()?)),
            "--trace-kernel" => trace_kernel = Some(PathBuf::from(val()?)),
            "--greedy-kernel" => greedy_kernel = Some(PathBuf::from(val()?)),
            "--setup" => setup = Some(PathBuf::from(val()?)),
            "--greedy-refs" => greedy_refs = Some(PathBuf::from(val()?)),
            "--greedy-params" => greedy_params = Some(PathBuf::from(val()?)),
            "--iters" => iters = val()?.parse()?,
            "--flush" => flush = true,
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    let params = match (params, package, right) {
        (Some(dir), None, None) => ParamsFrom::Trial(dir),
        (None, Some(dir), Some(right)) => ParamsFrom::Package { dir, right },
        _ => return Err("--params DIR, or --package DIR --right R".into()),
    };
    Ok(Args {
        cmd,
        params,
        refs: refs.ok_or("--refs")?,
        layer,
        kernel,
        trace_kernel,
        greedy_kernel,
        setup,
        greedy_refs,
        greedy_params,
        out,
        iters,
        flush,
    })
}

fn main() -> Res<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().is_some_and(|c| c.starts_with("isolator")) {
        let ctx = voxasr_backend_cuda::context::blocking(0)?;
        // SAFETY: as below, one stream.
        #[allow(unsafe_code)]
        unsafe {
            ctx.disable_event_tracking()
        };
        return voxasr_backend_cuda::isolator::check::main(&ctx, &argv[0], &argv[1..]);
    }
    let a = args()?;
    let ctx = voxasr_backend_cuda::context::blocking(0)?;
    // SAFETY: every command runs on one stream, so cudarc's cross-stream
    // events order nothing; they would also break a CUDA graph's capture.
    #[allow(unsafe_code)]
    unsafe {
        ctx.disable_event_tracking()
    };
    match a.cmd.split('-').next() {
        Some("layer") => layer::main(&ctx, &a),
        Some("layer16") => voxasr_backend_cuda::layer16::main(&ctx, &a),
        Some("greedy") => greedy::main(&ctx, &a),
        Some("encoder") => encoder::main(&ctx, &a),
        Some("pre") => pre::main(&ctx, &a),
        _ => Err(format!("unknown command {}", a.cmd).into()),
    }
}
