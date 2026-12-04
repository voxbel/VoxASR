//! The isolator's bf16 products: each, at the two blocks' shapes, against the
//! exact sum of its own bf16 operands. The reference is the arithmetic.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, ValidAsZeroBits};
use voxasr_backend_cuda::isolator::run::{Dev, Hist, LaneRef};
use voxasr_backend_cuda::isolator::stream::FRAMES;
use voxasr_backend_cuda::isolator::weights::{bf16, bf16_to_f32};
use voxasr_backend_cuda::lt::{Bias, Out, Product};
use voxasr_backend_cuda::{WORKSPACE, ptr};

use super::{Handle, Lcg, device};

/// The two blocks' products, (what, m, k, bias): an attention block's and a Mamba block's (the x product split in
/// two, as the runtime runs it).
const PRODUCTS: [(&str, usize, usize, bool); 12] = [
    ("qkv", 1536, 512, true),
    ("proj", 512, 512, true),
    ("ffn.0", 2048, 512, true),
    ("ffn.3", 512, 2048, true),
    ("in_proj", 2048, 512, false),
    ("x_proj dt", 32, 1024, false),
    ("x_proj bc", 32, 1024, false),
    ("dt_proj", 1024, 32, false),
    ("out_proj", 512, 1024, false),
    ("time output_proj", 512, 512, true),
    ("band output_proj", 512, 1024, true),
    ("linear2", 512, 2048, true),
];

fn ulp(v: f64) -> f64 {
    let b = bf16(v.abs() as f32) & 0x7fff;
    f64::from(bf16_to_f32(b + 1)) - f64::from(bf16_to_f32(b))
}

/// Each isolator product, at one lane's rows (46 bands x 2 frames) and at 64 streams', its bf16 operands
/// accumulated in fp32 with an fp32 bias and rounded once to bf16, is every sampled element's exact sum within
/// k x 2^-24 x the sum of its terms' magnitudes, the bias's rounding, and half an output step. With nonnegative
/// operands the terms' sum is the sum's own, so one step off fails.
#[test]
fn each_isolator_product_gives_its_exact_sum_within_fp32_accumulation() {
    let (_ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(17);
    let ws = stream.alloc_zeros::<u8>(WORKSPACE).unwrap();
    let mut bad = Vec::new();
    for (what, m, k, has_bias) in PRODUCTS {
        for n in [46 * 2, 64 * 46 * 2] {
            for signed in [true, false] {
                let draw = |rng: &mut Lcg, len: usize, scale: f32| -> Vec<u16> {
                    rng.f32(len)
                        .into_iter()
                        .map(|v| bf16(if signed { v * scale } else { v.abs() * scale }))
                        .collect()
                };
                let w = draw(&mut rng, m * k, 1.0 / (k as f32).sqrt());
                let x = draw(&mut rng, n * k, 1.0);
                let bias: Vec<u16> = rng
                    .f32(m)
                    .into_iter()
                    .map(|v| bf16(if signed { v * 0.1 } else { v.abs() * 0.1 }))
                    .collect();
                let (wd, xd, bd) = (
                    stream.clone_htod(&w).unwrap(),
                    stream.clone_htod(&x).unwrap(),
                    stream.clone_htod(&bias).unwrap(),
                );
                let dd = stream.alloc_zeros::<u16>(n * m).unwrap();
                let b = if has_bias {
                    Bias::Bf16(ptr(&bd, &stream))
                } else {
                    Bias::None
                };
                let p = Product::bf16(
                    &handle,
                    what,
                    m as u64,
                    k as u64,
                    n as u64,
                    b,
                    Out::Bf16,
                    1,
                    WORKSPACE,
                )
                .unwrap();
                // SAFETY: w is m x k, x n x k, d n x m, the bias m, ws WORKSPACE bytes, all live past the sync below.
                unsafe {
                    p.run(
                        &handle,
                        n as u64,
                        ptr(&wd, &stream),
                        ptr(&xd, &stream),
                        ptr(&dd, &stream),
                        ptr(&ws, &stream),
                        stream.cu_stream() as _,
                    )
                    .unwrap()
                };
                let d = stream.clone_dtoh(&dd).unwrap();
                let f = |v: &[u16]| -> Vec<f64> {
                    v.iter().map(|&b| f64::from(bf16_to_f32(b))).collect()
                };
                for _ in 0..2048 {
                    let (i, j) = (rng.next() as usize % n, rng.next() as usize % m);
                    let (row, col) = (f(&x[i * k..][..k]), f(&w[j * k..][..k]));
                    let bias_j = if has_bias {
                        f64::from(bf16_to_f32(bias[j]))
                    } else {
                        0.0
                    };
                    let exact: f64 = row.iter().zip(&col).map(|(a, b)| a * b).sum::<f64>() + bias_j;
                    let terms: f64 = row.iter().zip(&col).map(|(a, b)| (a * b).abs()).sum();
                    let got = f64::from(bf16_to_f32(d[i * m + j]));
                    let bound = k as f64 * 2f64.powi(-24) * terms
                        + 2f64.powi(-24) * (exact.abs() + bias_j.abs());
                    if (got - exact).abs() > 0.5 * ulp(got).max(ulp(exact)) + bound {
                        bad.push(format!(
                            "{what} at {n} rows, {}, ({i}, {j}): exact {exact:e}, got {got:e}, bound {bound:e}, {}",
                            if signed { "signed" } else { "nonnegative" },
                            p.describe()
                        ));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} elements outside the bound:\n{}",
        bad.len(),
        bad[..bad.len().min(20)].join("\n")
    );
}

/// Which bf16 product plans cuBLASLt gives at the qkv product's shape, by bias type and output type, over the
/// heuristic's first 8 candidates, each with its own refusal: the heuristic's (no algorithm, with its status) or
/// the crate's (barred). Run with --run-ignored.
#[test]
#[ignore]
fn probe_bf16_plans() {
    let (_ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let b16 = stream.alloc_zeros::<u16>(1536).unwrap();
    let b32 = stream.alloc_zeros::<f32>(1536).unwrap();
    let biases = [
        ("none", Bias::None),
        ("bf16", Bias::Bf16(ptr(&b16, &stream))),
        ("f32", Bias::F32(ptr(&b32, &stream))),
    ];
    for (name, bias) in biases {
        for out in [Out::Bf16, Out::F32] {
            for choice in 0..8 {
                let r = Product::bf16_candidate(
                    &handle,
                    "probe",
                    1536,
                    512,
                    92,
                    bias,
                    out,
                    1,
                    WORKSPACE,
                    choice,
                    voxasr_backend_cuda::lt::SERVED,
                );
                match r {
                    Ok(p) => eprintln!(
                        "bias {name} out {out:?} choice {choice}: plans {}",
                        p.describe()
                    ),
                    Err(e) => eprintln!("bias {name} out {out:?} choice {choice}: refused: {e}"),
                }
            }
        }
    }
}

/// The time attention kernel holds at most 2 query frames a step; any other count is refused before a launch.
#[test]
fn time_attention_refuses_a_frame_count_it_cannot_hold() {
    let (ctx, stream) = device();
    let module = voxasr_backend_cuda::module(
        &ctx,
        "isolator.cu",
        "",
        voxasr_backend_cuda::ISOLATOR_CU,
        None,
    )
    .unwrap();
    let dev = Dev::new(stream.clone(), &module).unwrap();
    let small = stream.alloc_zeros::<u16>(64).unwrap();
    let mut out = stream.alloc_zeros::<u16>(64).unwrap();
    let lanes = stream.clone_htod(&[LaneRef::default()]).unwrap();
    let h = Hist {
        main_k: &small,
        main_v: &small,
        fade_k: &small,
        fade_v: &small,
    };
    for frames in [0, 5] {
        let r = dev.time_attention(&small, &h, &lanes, &mut out, frames, 1);
        assert!(r.is_err(), "{frames} frames launched");
    }
}

/// The isolator's fp32 products, the DFT (2,048 samples to 2,050 components) and its inverse, at 2 and 128
/// frames, against the exact sum of their fp32 operands: within k x 2^-24 x the sum of the terms' magnitudes
/// plus one fp32 rounding. Nonnegative operands make an error past fp32 accumulation fail.
#[test]
fn each_isolator_transform_gives_its_exact_sum_within_fp32_accumulation() {
    let (_ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(29);
    let ws = stream.alloc_zeros::<u8>(WORKSPACE).unwrap();
    let mut bad = Vec::new();
    for (what, m, k) in [("dft", 2050, 2048), ("inverse dft", 2048, 2050)] {
        for n in [2, 128] {
            for signed in [true, false] {
                let draw = |rng: &mut Lcg, len: usize| -> Vec<f32> {
                    rng.f32(len)
                        .into_iter()
                        .map(|v| if signed { v } else { v.abs() })
                        .collect()
                };
                let (w, x) = (draw(&mut rng, m * k), draw(&mut rng, n * k));
                let (wd, xd) = (
                    stream.clone_htod(&w).unwrap(),
                    stream.clone_htod(&x).unwrap(),
                );
                let dd = stream.alloc_zeros::<f32>(n * m).unwrap();
                let p =
                    Product::f32(&handle, what, m as u64, k as u64, n as u64, WORKSPACE).unwrap();
                // SAFETY: w is m x k, x n x k, d n x m, ws WORKSPACE bytes, all live past the sync below.
                unsafe {
                    p.run(
                        &handle,
                        n as u64,
                        ptr(&wd, &stream),
                        ptr(&xd, &stream),
                        ptr(&dd, &stream),
                        ptr(&ws, &stream),
                        stream.cu_stream() as _,
                    )
                    .unwrap()
                };
                let d = stream.clone_dtoh(&dd).unwrap();
                for _ in 0..2048 {
                    let (i, j) = (rng.next() as usize % n, rng.next() as usize % m);
                    let (row, col) = (&x[i * k..][..k], &w[j * k..][..k]);
                    let exact: f64 = row
                        .iter()
                        .zip(col)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let terms: f64 = row
                        .iter()
                        .zip(col)
                        .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
                        .sum();
                    let got = f64::from(d[i * m + j]);
                    let bound = k as f64 * 2f64.powi(-24) * terms + 2f64.powi(-24) * exact.abs();
                    if (got - exact).abs() > bound {
                        bad.push(format!(
                            "{what} at {n} rows, {}, ({i}, {j}): exact {exact:e}, got {got:e}, bound {bound:e}, {}",
                            if signed { "signed" } else { "nonnegative" },
                            p.describe()
                        ));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} elements outside the bound:\n{}",
        bad.len(),
        bad[..bad.len().min(20)].join("\n")
    );
}

/// The band-batched bf16 products, the encoder's (170 to 512) and the decoder heads' (512 to 512, 512 to 340),
/// 46 bands with a bias each, at 2 and 128 rows: every band's sampled outputs are its own exact sum, its own
/// operands and bias, within fp32 accumulation's bound and half a bf16 step, so the batch's strides take each
/// band's own. (cuBLASLt may plan the batch and a band alone differently, so they need not agree bit for bit.)
#[test]
fn a_band_batched_product_is_each_bands_own_sum() {
    let (_ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(31);
    let ws = stream.alloc_zeros::<u8>(WORKSPACE).unwrap();
    let bands = 46;
    for (what, m, k) in [
        ("encoder", 512, 170),
        ("head", 512, 512),
        ("head out", 340, 512),
    ] {
        for n in [2, 128] {
            let bf =
                |v: Vec<f32>, s: f32| -> Vec<u16> { v.into_iter().map(|v| bf16(v * s)).collect() };
            let w = bf(rng.f32(bands * m * k), 1.0 / (k as f32).sqrt());
            let x = bf(rng.f32(bands * n * k), 1.0);
            let b = bf(rng.f32(bands * m), 0.1);
            let (wd, xd, bd) = (
                stream.clone_htod(&w).unwrap(),
                stream.clone_htod(&x).unwrap(),
                stream.clone_htod(&b).unwrap(),
            );
            let all = stream.alloc_zeros::<u16>(bands * n * m).unwrap();
            let batched = Product::bf16(
                &handle,
                what,
                m as u64,
                k as u64,
                n as u64,
                Bias::Bf16(ptr(&bd, &stream)),
                Out::Bf16,
                bands as u32,
                WORKSPACE,
            )
            .unwrap();
            // SAFETY: w is bands x m x k, x bands x n x k, d bands x n x m, the bias bands x m, ws WORKSPACE
            // bytes, all live past the sync below.
            unsafe {
                batched
                    .run(
                        &handle,
                        n as u64,
                        ptr(&wd, &stream),
                        ptr(&xd, &stream),
                        ptr(&all, &stream),
                        ptr(&ws, &stream),
                        stream.cu_stream() as _,
                    )
                    .unwrap()
            };
            let all = stream.clone_dtoh(&all).unwrap();
            let f = |v: u16| f64::from(bf16_to_f32(v));
            let mut bad = Vec::new();
            for band in 0..bands {
                for _ in 0..64 {
                    let (i, j) = (rng.next() as usize % n, rng.next() as usize % m);
                    let row = &x[(band * n + i) * k..][..k];
                    let col = &w[(band * m + j) * k..][..k];
                    let bias = f(b[band * m + j]);
                    let exact: f64 =
                        row.iter().zip(col).map(|(p, q)| f(*p) * f(*q)).sum::<f64>() + bias;
                    let terms: f64 = row
                        .iter()
                        .zip(col)
                        .map(|(p, q)| (f(*p) * f(*q)).abs())
                        .sum();
                    let got = f(all[(band * n + i) * m + j]);
                    let bound = k as f64 * 2f64.powi(-24) * terms
                        + 2f64.powi(-24) * (exact.abs() + bias.abs());
                    if (got - exact).abs() > 0.5 * ulp(got).max(ulp(exact)) + bound {
                        bad.push(format!("{what} at {n} rows, band {band} ({i}, {j}): exact {exact:e}, got {got:e}"));
                    }
                }
            }
            assert!(
                bad.is_empty(),
                "{} outside the bound:\n{}",
                bad.len(),
                bad[..bad.len().min(10)].join("\n")
            );
            assert!(
                all.iter().any(|&v| v != 0),
                "{what} at {n} rows wrote nothing"
            );
        }
    }
}

/// One pinned product's position test: a unit's rows (a lane's or a stream's frames, in
/// each of `bands` bands) give the same output bytes alone and as the first, a middle and the last of 2 to `most`
/// units, the other units' rows drawn at random. Band j's rows of an n-row batch are rows j * n to (j + 1) * n.
#[allow(clippy::too_many_arguments)]
fn positions<'p, T: DeviceRepr + ValidAsZeroBits + Copy + Eq + Unpin>(
    stream: &Arc<CudaStream>,
    handle: &Handle,
    product: impl Fn(u64) -> &'p Product,
    ws: &CudaSlice<u8>,
    w: &CudaSlice<T>,
    (m, k, bands): (usize, usize, usize),
    (per, most): (usize, usize),
    draw: impl Fn(&mut Lcg, usize) -> Vec<T>,
    rng: &mut Lcg,
) -> Vec<String> {
    let unit = draw(rng, bands * per * k);
    let run = |n_units: usize, at: usize, rng: &mut Lcg| -> Vec<T> {
        let n = n_units * per;
        let mut x = draw(rng, bands * n * k);
        for j in 0..bands {
            x[(j * n + at * per) * k..][..per * k].copy_from_slice(&unit[j * per * k..][..per * k]);
        }
        let xd = stream.clone_htod(&x).unwrap();
        let dd = stream.alloc_zeros::<T>(bands * n * m).unwrap();
        // SAFETY: w is bands x m x k, x bands x n x k, d bands x n x m, the product's bias bands x m, ws WORKSPACE
        // bytes, all live past the copy back, which syncs the stream.
        unsafe {
            product(n as u64)
                .run(
                    handle,
                    n as u64,
                    ptr(w, stream),
                    ptr(&xd, stream),
                    ptr(&dd, stream),
                    ptr(ws, stream),
                    stream.cu_stream() as _,
                )
                .unwrap()
        };
        let d = stream.clone_dtoh(&dd).unwrap();
        (0..bands)
            .flat_map(|j| d[(j * n + at * per) * m..][..per * m].to_vec())
            .collect()
    };
    let alone = run(1, 0, rng);
    let mut bad = Vec::new();
    for n_units in [2, 4, 16, 64, most] {
        for at in [0, n_units / 2, n_units - 1] {
            let got = run(n_units, at, rng);
            if got != alone {
                let differ = got.iter().zip(&alone).filter(|(a, b)| a != b).count();
                bad.push(format!(
                    "{} ({per} rows a unit): {differ} of {} differ as unit {at} of {n_units}",
                    product((n_units * per) as u64).describe(),
                    got.len()
                ));
            }
        }
    }
    bad
}

/// Each isolator product pinned as Model::new pins it for 64 streams (lt::pin_every over every row count such a
/// batch runs, with its bias): a lane's 46 bands, or a stream's frame in every band, give the same bytes alone and
/// in every batch, at 1 frame and at 2 (`positions`).
#[test]
fn each_pinned_isolator_product_gives_a_unit_the_same_bytes_alone_and_in_every_batch() {
    use voxasr_backend_cuda::isolator::model::counts;
    use voxasr_backend_cuda::lt::{SERVED, pin_every};
    let (_ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(37);
    let ws = stream.alloc_zeros::<u8>(WORKSPACE).unwrap();
    let streams = 64;
    let bf = |rng: &mut Lcg, n: usize| -> Vec<u16> { rng.f32(n).into_iter().map(bf16).collect() };
    let mut bad = Vec::new();
    let mut bf16_case =
        |what: &str, (m, k, bands): (usize, usize, usize), bias: bool, per: usize, most: usize| {
            let rows = counts(per, most, FRAMES);
            let w: Vec<u16> = rng
                .f32(bands * m * k)
                .into_iter()
                .map(|v| bf16(v / (k as f32).sqrt()))
                .collect();
            let wd = stream.clone_htod(&w).unwrap();
            let bd = stream.clone_htod(&bf(&mut rng, bands * m)).unwrap();
            let b = if bias {
                Bias::Bf16(ptr(&bd, &stream))
            } else {
                Bias::None
            };
            let p = pin_every(&handle, &rows, |choice| {
                Product::bf16_candidate(
                    &handle,
                    what,
                    m as u64,
                    k as u64,
                    *rows.last().unwrap(),
                    b,
                    Out::Bf16,
                    bands as u32,
                    WORKSPACE,
                    choice,
                    SERVED,
                )
            })
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            for unit in [per, per * 2] {
                bad.extend(positions(
                    &stream,
                    &handle,
                    |_| &p,
                    &ws,
                    &wd,
                    (m, k, bands),
                    (unit, most),
                    bf,
                    &mut rng,
                ));
            }
        };
    for (what, m, k, bias) in PRODUCTS {
        bf16_case(what, (m, k, 1), bias, 46, 2 * streams);
    }
    bf16_case("encoder", (512, 170, 46), true, 1, streams);
    bf16_case("decoder head", (512, 512, 46), true, 1, 2 * streams);
    bf16_case("decoder out", (340, 512, 46), true, 1, 2 * streams);
    let f = |rng: &mut Lcg, n: usize| -> Vec<u32> {
        rng.f32(n).into_iter().map(f32::to_bits).collect()
    };
    for (what, m, k) in [("dft", 2050, 2048), ("inverse dft", 2048, 2050)] {
        let rows = counts(1, streams, FRAMES);
        let wd = stream.clone_htod(&f(&mut rng, m * k)).unwrap();
        let p = pin_every(&handle, &rows, |choice| {
            Product::f32_candidate(
                &handle,
                what,
                m as u64,
                k as u64,
                *rows.last().unwrap(),
                WORKSPACE,
                choice,
                SERVED,
            )
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        for unit in [1, 2] {
            bad.extend(positions(
                &stream,
                &handle,
                |_| &p,
                &ws,
                &wd,
                (m, k, 1),
                (unit, streams),
                f,
                &mut rng,
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A step's products: (what, m, k, bands, bias, how many a step runs, rows a stream's lane or stream at 1 frame, lanes
/// a stream at most), the lane products' calls over 4 attention and 3 Mamba blocks.
type StepProduct = (&'static str, usize, usize, usize, bool, usize, usize, usize);

const STEP: [StepProduct; 14] = [
    ("qkv", 1536, 512, 1, true, 8, 46, 2),
    ("proj", 512, 512, 1, true, 11, 46, 2),
    ("ffn.0", 2048, 512, 1, true, 8, 46, 2),
    ("ffn.3", 512, 2048, 1, true, 8, 46, 2),
    ("in_proj", 2048, 512, 1, false, 9, 46, 2),
    ("x_proj", 32, 1024, 1, false, 18, 46, 2),
    ("dt_proj", 1024, 32, 1, false, 9, 46, 2),
    ("out_proj", 512, 1024, 1, false, 9, 46, 2),
    ("band output_proj", 512, 1024, 1, true, 3, 46, 2),
    ("encoder", 512, 170, 46, true, 1, 1, 1),
    ("decoder head", 512, 512, 46, true, 1, 1, 2),
    ("decoder out", 340, 512, 46, true, 1, 1, 2),
    ("dft", 2050, 2048, 1, false, 1, 1, 1),
    ("inverse dft", 2048, 2050, 1, false, 1, 1, 1),
];

/// Reported: each step product's time pinned for 256 streams (lt::pin_every) against the heuristic's own pick at
/// the rows, at 1, 16, 64 and 256 streams stepping 2 frames on their main lanes (a median of 5 timings of 20 runs),
/// and a step's products so weighted; then the position test on the heuristic's own pick at each row count, for a
/// model of 64 streams. VOXASR_PIN_STREAMS sets the pin's streams, VOXASR_COST_STREAMS the counts timed (a capacity
/// edge's own, say) and VOXASR_PIN_FRAMES a step's frames, 2 or 4 (at 4 a tick steps half the streams). Run with
/// --run-ignored.
#[test]
#[ignore]
fn probe_isolator_pins_against_the_heuristic() {
    use cudarc::driver::sys::CUevent_flags;
    use voxasr_backend_cuda::isolator::model::counts;
    use voxasr_backend_cuda::lt::{SERVED, pin_every};
    let (_ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(41);
    let ws = stream.alloc_zeros::<u8>(WORKSPACE).unwrap();
    let make = |what: &str,
                (m, k, bands): (usize, usize, usize),
                bias: Bias,
                pinned: u64,
                choice: Option<usize>| {
        let (m, k) = (m as u64, k as u64);
        match (bands, what.ends_with("dft"), choice) {
            (_, true, None) => Product::f32(&handle, what, m, k, pinned, WORKSPACE),
            (_, true, Some(c)) => {
                Product::f32_candidate(&handle, what, m, k, pinned, WORKSPACE, c, SERVED)
            }
            (b, false, None) => Product::bf16(
                &handle,
                what,
                m,
                k,
                pinned,
                bias,
                Out::Bf16,
                b as u32,
                WORKSPACE,
            ),
            (b, false, Some(c)) => Product::bf16_candidate(
                &handle,
                what,
                m,
                k,
                pinned,
                bias,
                Out::Bf16,
                b as u32,
                WORKSPACE,
                c,
                SERVED,
            ),
        }
    };
    let env = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let top: usize = env("VOXASR_PIN_STREAMS", "256").parse().unwrap();
    let frames: usize = env("VOXASR_PIN_FRAMES", "2").parse().unwrap();
    assert!(frames == FRAMES || frames == 4, "{frames} frames a step");
    let at: Vec<usize> = env("VOXASR_COST_STREAMS", "1,16,64,256")
        .split(',')
        .map(|n| n.trim().parse().unwrap())
        .collect();
    assert!(
        at.iter().all(|&s| s <= top),
        "a count past the pin's {top} streams"
    );
    let (mut pinned_step, mut own_step) = (vec![0.0; at.len()], vec![0.0; at.len()]);
    for (what, m, k, bands, has_bias, calls, per, lanes) in STEP {
        let most = top * per * lanes * frames;
        let x = stream.alloc_zeros::<u32>(bands * most * k).unwrap();
        let d = stream.alloc_zeros::<u32>(bands * most * m).unwrap();
        let w: Vec<u32> = rng
            .f32(bands * m * k)
            .into_iter()
            .map(|v| (v / (k as f32).sqrt()).to_bits())
            .collect();
        let wd = stream.clone_htod(&w).unwrap();
        let bd = stream.alloc_zeros::<u16>(bands * m).unwrap();
        let bias = if has_bias {
            Bias::Bf16(ptr(&bd, &stream))
        } else {
            Bias::None
        };
        let rows = counts(per, top * lanes, frames);
        let pin = pin_every(&handle, &rows, |c| {
            make(what, (m, k, bands), bias, *rows.last().unwrap(), Some(c))
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        let time = |p: &Product, n: u64| -> f64 {
            // SAFETY: w, x, d and the bias hold the product's operands at n rows, ws WORKSPACE bytes, all live past
            // the event's sync.
            let run = || unsafe {
                p.run(
                    &handle,
                    n,
                    ptr(&wd, &stream),
                    ptr(&x, &stream),
                    ptr(&d, &stream),
                    ptr(&ws, &stream),
                    stream.cu_stream() as _,
                )
                .unwrap()
            };
            for _ in 0..5 {
                run();
            }
            let mut v = Vec::new();
            for _ in 0..5 {
                let e0 = stream
                    .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                    .unwrap();
                for _ in 0..20 {
                    run();
                }
                let e1 = stream
                    .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                    .unwrap();
                e1.synchronize().unwrap();
                v.push(f64::from(e0.elapsed_ms(&e1).unwrap()) / 20.0);
            }
            voxasr_backend_cuda::median(v)
        };
        let mut line = format!(
            "{what} ({m} x {k}, {bands} bands, {calls} a step) pinned {}:",
            pin.describe()
        );
        for (i, &s) in at.iter().enumerate() {
            let n = (s * per * frames) as u64;
            let own = make(what, (m, k, bands), bias, n, None).unwrap();
            let (tp, to) = (time(&pin, n), time(&own, n));
            pinned_step[i] += calls as f64 * tp;
            own_step[i] += calls as f64 * to;
            line += &format!(
                " | {s} streams {tp:.4} ms, own {to:.4} ms ({}), {:.3}x",
                own.describe(),
                tp / to
            );
        }
        eprintln!("{line}");
    }
    for (i, s) in at.iter().enumerate() {
        eprintln!(
            "a step's products at {s} streams: pinned {:.3} ms, the heuristic's own {:.3} ms, {:.3}x",
            pinned_step[i],
            own_step[i],
            pinned_step[i] / own_step[i]
        );
    }
    // The position test on the heuristic's own pick at each row count, a model of 64 streams.
    let streams = 64;
    let bf = |rng: &mut Lcg, n: usize| -> Vec<u16> { rng.f32(n).into_iter().map(bf16).collect() };
    let f = |rng: &mut Lcg, n: usize| -> Vec<u32> {
        rng.f32(n).into_iter().map(f32::to_bits).collect()
    };
    let (mut tried, mut failed) = (0, 0);
    for (what, m, k, bands, has_bias, _, per, lanes) in STEP {
        let most = streams * lanes;
        let bd = stream.clone_htod(&bf(&mut rng, bands * m)).unwrap();
        let bias = if has_bias {
            Bias::Bf16(ptr(&bd, &stream))
        } else {
            Bias::None
        };
        for unit in (1..=frames).map(|f| f * per) {
            let own: std::collections::HashMap<u64, Product> = [1, 2, 4, 16, 64, most]
                .iter()
                .map(|&u| {
                    let n = (u * unit) as u64;
                    (n, make(what, (m, k, bands), bias, n, None).unwrap())
                })
                .collect();
            let bad = if what.ends_with("dft") {
                let wd = stream.clone_htod(&f(&mut rng, m * k)).unwrap();
                positions(
                    &stream,
                    &handle,
                    |n| &own[&n],
                    &ws,
                    &wd,
                    (m, k, bands),
                    (unit, most),
                    f,
                    &mut rng,
                )
            } else {
                let wd = stream.clone_htod(&bf(&mut rng, bands * m * k)).unwrap();
                positions(
                    &stream,
                    &handle,
                    |n| &own[&n],
                    &ws,
                    &wd,
                    (m, k, bands),
                    (unit, most),
                    bf,
                    &mut rng,
                )
            };
            tried += 1;
            if !bad.is_empty() {
                failed += 1;
                eprintln!(
                    "the heuristic's own picks, {what}, {unit} rows a unit:\n  {}",
                    bad.join("\n  ")
                );
            }
        }
    }
    eprintln!(
        "the heuristic's own picks: {failed} of {tried} products and unit sizes fail the position test"
    );
}

/// The resampling FIRs on 3 streams of 1 s (src/isolator/fir.rs): 16 kHz pushed in pieces of 1 to 320 samples a
/// tick, the 48 kHz result handed down in pieces of 1 to 960. Each output is its float64 sum over the fp32 taps
/// within fp32 accumulation (the taps' count plus two roundings of its terms' magnitudes, the up FIR's gain of 3
/// included, each rounding at least fp32's subnormal step: the outermost taps are near 1e-21), and pieces of 320
/// and 960 give the same bytes. Ring sizes are the batch's.
#[test]
fn the_isolator_firs_are_their_float64_sums_and_the_same_bytes_in_any_pieces() {
    use voxasr_backend_cuda::isolator::fir::{FACTOR, taps_f32};
    use voxasr_backend_cuda::isolator::run::StreamRef;
    let (ctx, stream) = device();
    let module = voxasr_backend_cuda::module(
        &ctx,
        "isolator.cu",
        "",
        voxasr_backend_cuda::ISOLATOR_CU,
        None,
    )
    .unwrap();
    let dev = Dev::new(stream.clone(), &module).unwrap();
    let h = taps_f32();
    let hd = stream.clone_htod(&h).unwrap();
    let (iring, aring, rring, rows, len) = (4096usize, 8192usize, 4096usize, 3usize, 16000usize);
    let mut rng = Lcg(43);
    let inputs: Vec<Vec<f32>> = (0..rows).map(|_| rng.f32(len)).collect();
    let up = |pieces: &mut dyn FnMut() -> usize| -> Vec<Vec<f32>> {
        let mut in16 = stream.alloc_zeros::<f32>(rows * iring).unwrap();
        let mut audio = stream.alloc_zeros::<f32>(rows * aring).unwrap();
        let (mut done, mut outs) = (vec![0usize; rows], vec![Vec::new(); rows]);
        while done.iter().any(|&d| d < len) {
            let mut refs = Vec::new();
            for r in 0..rows {
                let n = pieces().min(len - done[r]);
                for (j, &v) in inputs[r][done[r]..done[r] + n].iter().enumerate() {
                    let at = r * iring + (done[r] + j) % iring;
                    stream
                        .memcpy_htod(&[v], &mut in16.slice_mut(at..at + 1))
                        .unwrap();
                }
                refs.push(StreamRef {
                    row: r as i32,
                    count: n as i32,
                    first: done[r] as i64,
                    total: 0,
                });
            }
            let t = stream.clone_htod(&refs).unwrap();
            dev.fir_up(&in16, iring, &mut audio, aring, &hd, &t, 320, rows)
                .unwrap();
            let all = stream.clone_dtoh(&audio).unwrap();
            for (r, s) in refs.iter().enumerate() {
                for i in 3 * s.first as usize..3 * (s.first + s.count as i64) as usize {
                    outs[r].push(all[r * aring + i % aring]);
                }
                done[r] += s.count as usize;
            }
        }
        outs
    };
    let down = |x48: &[Vec<f32>], pieces: &mut dyn FnMut() -> usize| -> Vec<Vec<f32>> {
        let mut ring = stream.alloc_zeros::<f32>(rows * rring).unwrap();
        let (per, n48) = (321usize, x48[0].len());
        let mut out = stream.alloc_zeros::<f32>(rows * per).unwrap();
        let (mut fed, mut emitted, mut outs) = (
            vec![0usize; rows],
            vec![0usize; rows],
            vec![Vec::new(); rows],
        );
        while fed.iter().any(|&f| f < n48) {
            let (mut src, mut puts, mut refs) = (vec![0f32; rows * 960], Vec::new(), Vec::new());
            for r in 0..rows {
                let n = pieces().min(n48 - fed[r]);
                src[r * 960..r * 960 + n].copy_from_slice(&x48[r][fed[r]..fed[r] + n]);
                puts.push(StreamRef {
                    row: r as i32,
                    count: n as i32,
                    first: fed[r] as i64,
                    total: 0,
                });
                fed[r] += n;
                let ready = fed[r].div_ceil(FACTOR);
                refs.push(StreamRef {
                    row: r as i32,
                    count: (ready - emitted[r]) as i32,
                    first: emitted[r] as i64,
                    total: 0,
                });
                emitted[r] = ready;
            }
            let (sd, pt, rt) = (
                stream.clone_htod(&src).unwrap(),
                stream.clone_htod(&puts).unwrap(),
                stream.clone_htod(&refs).unwrap(),
            );
            dev.samples_put(&sd, 960, &mut ring, rring, &pt, 960, rows)
                .unwrap();
            dev.fir_down(&ring, rring, &hd, &rt, &mut out, per, per, rows)
                .unwrap();
            let all = stream.clone_dtoh(&out).unwrap();
            for (r, s) in refs.iter().enumerate() {
                outs[r].extend_from_slice(&all[r * per..r * per + s.count as usize]);
            }
        }
        outs
    };
    let mut prng = Lcg(44);
    let ups = up(&mut || 1 + (prng.next() % 320) as usize);
    let ups_even = up(&mut || 320);
    assert_eq!(ups, ups_even, "the up FIR in other pieces");
    let downs = down(&ups, &mut || 1 + (prng.next() % 960) as usize);
    let downs_even = down(&ups, &mut || 960);
    assert_eq!(downs, downs_even, "the down FIR in other pieces");
    let (u, tiny) = (2f64.powi(-24), 2f64.powi(-149));
    let mut bad = Vec::new();
    for r in 0..rows {
        let x = &inputs[r];
        for (m, &got) in ups[r].iter().enumerate() {
            let (n, p) = (m / FACTOR, m % FACTOR);
            let (mut exact, mut mag, mut terms) = (0f64, 0f64, 0usize);
            for k in (0..).take_while(|k| FACTOR * k + p < h.len() && *k <= n) {
                let t = f64::from(h[FACTOR * k + p]) * f64::from(x[n - k]);
                exact += t;
                mag += t.abs();
                terms += 1;
            }
            let (exact, bound) = (3.0 * exact, (terms + 2) as f64 * (u * 3.0 * mag + tiny));
            if (f64::from(got) - exact).abs() > bound {
                bad.push(format!(
                    "up, stream {r}, output {m}: {got} against {exact}, bound {bound:e}"
                ));
            }
        }
        let y = &ups[r];
        for (n, &got) in downs[r].iter().enumerate() {
            let (mut exact, mut mag, mut terms) = (0f64, 0f64, 0usize);
            for j in (0..h.len()).take_while(|j| *j <= FACTOR * n) {
                let t = f64::from(h[j]) * f64::from(y[FACTOR * n - j]);
                exact += t;
                mag += t.abs();
                terms += 1;
            }
            let bound = (terms + 2) as f64 * (u * mag + tiny);
            if (f64::from(got) - exact).abs() > bound {
                bad.push(format!(
                    "down, stream {r}, output {n}: {got} against {exact}, bound {bound:e}"
                ));
            }
        }
        assert_eq!(ups[r].len(), FACTOR * len, "stream {r}'s 48 kHz samples");
        assert_eq!(downs[r].len(), len, "stream {r}'s 16 kHz samples");
    }
    assert!(
        bad.is_empty(),
        "{} of the FIRs' outputs off:\n{}",
        bad.len(),
        bad[..bad.len().min(10)].join("\n")
    );
}

/// rope_write's rotary angles from the table give every query, key and value the bits the angles computed in each
/// thread gave (kernels/isolator.cu before the table, rebuilt here by putting its lines back), at the ages of frame 0,
/// of frame 1198 (a main lane at 798, a crossfade lane at 198) and of a main lane's first frames after a swap (200),
/// a lane each, 2 frames.
#[test]
fn rope_writes_table_angles_give_the_bits_its_own_angles_gave() {
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    use voxasr_backend_cuda::isolator::{BANDS, HEAD, HEADS, WIDTH};
    let (ctx, stream) = device();
    let table = "  const float cf = rope[2 * (pos * (HEAD / 2) + i)], sf = rope[2 * (pos * (HEAD / 2) + i) + 1];";
    let own = "  double s, c;\n  sincos((double)pos * pow(10000.0, -(double)i / (HEAD / 2)), &s, &c);\n  \
               const float cf = (float)c, sf = (float)s;";
    let src = voxasr_backend_cuda::ISOLATOR_CU;
    assert_eq!(src.matches(table).count(), 1, "rope_write's table line");
    let dir = tempfile_dir();
    let old_cu = dir.join("isolator.cu");
    std::fs::write(&old_cu, src.replace(table, own)).unwrap();
    let load = |path: Option<&std::path::Path>| {
        let m = voxasr_backend_cuda::module(&ctx, "isolator.cu", "", src, path).unwrap();
        Dev::new(stream.clone(), &m).unwrap()
    };
    let (new, old) = (load(None), load(Some(&old_cu)));
    // (hist row, fade, slots, age): frame 0; frame 1198's main and crossfade lanes; a main lane just past a swap.
    let lanes = [
        (0, 0, MAIN_SLOTS, 0),
        (1, 0, MAIN_SLOTS, 798),
        (1, 1, FADE_SLOTS, 198),
        (2, 0, MAIN_SLOTS, 200),
    ];
    let refs: Vec<LaneRef> = lanes
        .iter()
        .enumerate()
        .map(|(m, &(hist, fade, slots, first))| LaneRef {
            hist,
            fade,
            slots: slots as i32,
            first,
            state: 2 * hist + fade,
            stream: m as i32,
        })
        .collect();
    let (frames, n) = (2usize, lanes.len());
    let tokens = n * BANDS * frames;
    let mut rng = Lcg(47);
    let qkv: Vec<u16> = rng.f32(tokens * 3 * WIDTH).into_iter().map(bf16).collect();
    let run = |dev: &Dev| -> Vec<Vec<u16>> {
        let qkv_d = stream.clone_htod(&qkv).unwrap();
        let mut q = stream.alloc_zeros::<u16>(tokens * WIDTH).unwrap();
        let per = |slots: usize| 3 * BANDS * HEADS * slots * HEAD;
        let (mk, mv) = (
            stream.alloc_zeros::<u16>(per(MAIN_SLOTS)).unwrap(),
            stream.alloc_zeros::<u16>(per(MAIN_SLOTS)).unwrap(),
        );
        let (fk, fv) = (
            stream.alloc_zeros::<u16>(per(FADE_SLOTS)).unwrap(),
            stream.alloc_zeros::<u16>(per(FADE_SLOTS)).unwrap(),
        );
        let t = stream.clone_htod(&refs).unwrap();
        let h = Hist {
            main_k: &mk,
            main_v: &mv,
            fade_k: &fk,
            fade_v: &fv,
        };
        dev.rope_write(&qkv_d, &mut q, &h, &t, frames, n).unwrap();
        [&q, &mk, &mv, &fk, &fv]
            .iter()
            .map(|b| stream.clone_dtoh(*b).unwrap())
            .collect()
    };
    let (a, b) = (run(&new), run(&old));
    for (what, (x, y)) in [
        "queries",
        "main keys",
        "main values",
        "crossfade keys",
        "crossfade values",
    ]
    .iter()
    .zip(a.iter().zip(&b))
    {
        let differ = x.iter().zip(y).filter(|(p, q)| p != q).count();
        assert_eq!(differ, 0, "{what}: {differ} of {} differ", x.len());
    }
    assert!(a[1].iter().any(|&v| v != 0), "rope_write wrote no keys");
    std::fs::remove_dir_all(&dir).ok();
}

/// A fresh directory for one test's files.
fn tempfile_dir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "voxasr-isolator-{}-{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A step's lanes as the rope test's: (hist row, fade, slots, age): frame 0; frame 1198's main and crossfade lanes;
/// a main lane just past a swap.
fn history_lanes() -> Vec<LaneRef> {
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    [
        (0, 0, MAIN_SLOTS, 0),
        (1, 0, MAIN_SLOTS, 798),
        (1, 1, FADE_SLOTS, 198),
        (2, 0, MAIN_SLOTS, 200),
    ]
    .iter()
    .enumerate()
    .map(|(m, &(hist, fade, slots, first))| LaneRef {
        hist,
        fade,
        slots: slots as i32,
        first,
        state: 2 * hist + fade,
        stream: m as i32,
    })
    .collect()
}

fn isolator_dev(ctx: &Arc<cudarc::driver::CudaContext>, stream: &Arc<CudaStream>) -> Dev {
    let m = voxasr_backend_cuda::module(
        ctx,
        "isolator.cu",
        "",
        voxasr_backend_cuda::ISOLATOR_CU,
        None,
    )
    .unwrap();
    Dev::new(stream.clone(), &m).unwrap()
}

/// The FP8 write against src/isolator/fp8.rs's store of the bf16 rope_write's own keys and values
/// on the same input: every head's codes and scale, bit for bit, and the same queries. Lane 0's first frame is at
/// position 0, where the rotation leaves a key as it is, so its heads are set: zeros (scale 1), 448 with E4M3
/// midpoints (scale 1, so each element a tie), a head whose small elements come out subnormal, and a value head
/// that separates dividing by the scale from multiplying by its reciprocal.
#[test]
fn rope_write_fp8_stores_the_readings_codes_of_rope_writes_own_keys_and_values() {
    use voxasr_backend_cuda::isolator::fp8;
    use voxasr_backend_cuda::isolator::run::{Fp8Slab, Hist8};
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    use voxasr_backend_cuda::isolator::{BANDS, HEAD, HEADS, WIDTH};
    let (ctx, stream) = device();
    let dev = isolator_dev(&ctx, &stream);
    let lanes = history_lanes();
    let (frames, n, rows) = (2usize, lanes.len(), 3usize);
    let tokens = n * BANDS * frames;
    let mut rng = Lcg(53);
    let mut qkv: Vec<u16> = rng.f32(tokens * 3 * WIDTH).into_iter().map(bf16).collect();
    let ties: Vec<f32> = (0..HEAD)
        .map(|d| match d {
            0 => 448.0,
            _ => {
                let c = (d % 0x7e) as u8;
                (fp8::value(c) + fp8::value(c + 1)) / 2.0
            }
        })
        .collect();
    let small: Vec<f32> = (0..HEAD)
        .map(|d| if d == 0 { 1.0 } else { (d as f32) / 65536.0 })
        .collect();
    // A value head whose second element over its scale rounds to 0x83, where times the scale's reciprocal it would
    // round to 0x84: the store's true division, which the captured steps never separate.
    let mut divided = vec![0.0f32; HEAD];
    divided[0] = 27.25;
    divided[1] = -436.0 / 1_048_576.0;
    let (c, s) = fp8::store(&divided);
    assert_eq!(
        (c[1], fp8::code(divided[1] * (1.0 / s))),
        (0x83, 0x84),
        "the division head no longer separates"
    );
    for (part, head, v) in [
        (1, 0, vec![0.0; HEAD]),
        (1, 1, ties.clone()),
        (1, 2, small.clone()),
        (2, 3, ties),
        (2, 4, small),
        (2, 5, divided),
    ] {
        let at = part * WIDTH + head * HEAD;
        for (d, x) in v.iter().enumerate() {
            assert_eq!(bf16_to_f32(bf16(*x)), *x, "{x} is not a bf16 value");
            qkv[at + d] = bf16(*x);
        }
    }
    let qkv_d = stream.clone_htod(&qkv).unwrap();
    let t = stream.clone_htod(&lanes).unwrap();
    let per = |slots: usize| rows * BANDS * HEADS * slots * HEAD;
    let z16 = |slots: usize| stream.alloc_zeros::<u16>(per(slots)).unwrap();
    let (mk, mv, fk, fv) = (
        z16(MAIN_SLOTS),
        z16(MAIN_SLOTS),
        z16(FADE_SLOTS),
        z16(FADE_SLOTS),
    );
    let mut q16 = stream.alloc_zeros::<u16>(tokens * WIDTH).unwrap();
    let h = Hist {
        main_k: &mk,
        main_v: &mv,
        fade_k: &fk,
        fade_v: &fv,
    };
    dev.rope_write(&qkv_d, &mut q16, &h, &t, frames, n).unwrap();
    let z8 = |slots: usize| Fp8Slab::zeros(&dev, rows, slots).unwrap();
    let (mk8, mv8, fk8, fv8) = (
        z8(MAIN_SLOTS),
        z8(MAIN_SLOTS),
        z8(FADE_SLOTS),
        z8(FADE_SLOTS),
    );
    let mut q8 = stream.alloc_zeros::<u16>(tokens * WIDTH).unwrap();
    let h8 = Hist8 {
        main_k: &mk8,
        main_v: &mv8,
        fade_k: &fk8,
        fade_v: &fv8,
    };
    dev.rope_write_fp8(&qkv_d, &mut q8, &h8, &t, frames, n)
        .unwrap();
    assert_eq!(
        stream.clone_dtoh(&q16).unwrap(),
        stream.clone_dtoh(&q8).unwrap(),
        "the queries"
    );
    let (mut heads, mut set) = (0usize, [0usize; 3]);
    for (what, bf, slab, fade) in [
        ("main keys", &mk, &mk8, 0),
        ("main values", &mv, &mv8, 0),
        ("crossfade keys", &fk, &fk8, 1),
        ("crossfade values", &fv, &fv8, 1),
    ] {
        let (b, codes, scales) = (
            stream.clone_dtoh(bf).unwrap(),
            stream.clone_dtoh(&slab.codes).unwrap(),
            stream.clone_dtoh(&slab.scales).unwrap(),
        );
        for l in lanes.iter().filter(|l| l.fade == fade) {
            for band in 0..BANDS {
                for hh in 0..HEADS {
                    for f in 0..frames {
                        let slot = (((l.hist as usize * BANDS + band) * HEADS + hh)
                            * l.slots as usize)
                            + l.first as usize
                            + f;
                        let head: Vec<f32> = b[slot * HEAD..][..HEAD]
                            .iter()
                            .map(|&x| bf16_to_f32(x))
                            .collect();
                        let (want, scale) = fp8::store(&head);
                        let at = format!(
                            "{what}, lane age {}, band {band}, head {hh}, frame {f}",
                            l.first
                        );
                        assert_eq!(scales[slot].to_bits(), scale.to_bits(), "{at}: scale");
                        assert_eq!(&codes[slot * HEAD..][..HEAD], &want[..], "{at}: codes");
                        heads += 1;
                        if l.first == 0 && band == 0 && f == 0 {
                            set[0] += usize::from(scale == 1.0 && want.iter().all(|&c| c == 0));
                            set[1] += usize::from(scale == 1.0 && want[0] == 0x7e);
                            // The small heads and the division head: the ties head's midpoints near zero store
                            // subnormal codes too.
                            set[2] += usize::from(
                                scale != 1.0 && want.iter().any(|&c| c & 0x78 == 0 && c & 7 != 0),
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(heads, 4 * BANDS * HEADS * frames * 2, "heads checked");
    assert_eq!(
        set,
        [1, 2, 3],
        "the set heads (zeros, ties, subnormals with the division head) as stored"
    );
}

/// time_attention_fp8 against the bf16 time_attention over the same history read back (src/isolator/fp8.rs's
/// load: each code's value times its slot's scale, in bf16): every output bit for bit at 1 to 4 frames a step (3 and
/// 4 by the 4-frame kernels), the main and crossfade lanes of lanes_for_four, codes of every finite value.
#[test]
fn time_attention_fp8_equals_the_bf16_attention_over_its_history_read_back() {
    use voxasr_backend_cuda::isolator::fp8;
    use voxasr_backend_cuda::isolator::run::{Fp8Slab, Hist8};
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    use voxasr_backend_cuda::isolator::{BANDS, HEAD, HEADS, WIDTH};
    let (ctx, stream) = device();
    let dev = isolator_dev(&ctx, &stream);
    let lanes = lanes_for_four();
    let (n, rows) = (lanes.len(), 3usize);
    let mut rng = Lcg(59);
    let slab = |rng: &mut Lcg, slots: usize| -> (Vec<u8>, Vec<f32>) {
        let heads = rows * BANDS * HEADS * slots;
        let codes = (0..heads * HEAD)
            .map(|_| match (rng.next() % 256) as u8 {
                0x7f => 0x7e,
                0xff => 0xfe,
                c => c,
            })
            .collect();
        let scales = (0..heads)
            .map(|_| (1 + rng.next() % 1000) as f32 / 65536.0)
            .collect();
        (codes, scales)
    };
    let back = |(codes, scales): &(Vec<u8>, Vec<f32>)| -> Vec<u16> {
        codes
            .iter()
            .enumerate()
            .map(|(i, &c)| bf16(fp8::load(c, scales[i / HEAD])))
            .collect()
    };
    let parts = [
        slab(&mut rng, MAIN_SLOTS),
        slab(&mut rng, MAIN_SLOTS),
        slab(&mut rng, FADE_SLOTS),
        slab(&mut rng, FADE_SLOTS),
    ];
    let up8 = |(codes, scales): &(Vec<u8>, Vec<f32>)| Fp8Slab {
        codes: stream.clone_htod(codes).unwrap(),
        scales: stream.clone_htod(scales).unwrap(),
    };
    let s8: Vec<Fp8Slab> = parts.iter().map(up8).collect();
    let s16: Vec<CudaSlice<u16>> = parts
        .iter()
        .map(|p| stream.clone_htod(&back(p)).unwrap())
        .collect();
    let t = stream.clone_htod(&lanes).unwrap();
    let h = Hist {
        main_k: &s16[0],
        main_v: &s16[1],
        fade_k: &s16[2],
        fade_v: &s16[3],
    };
    let h8 = Hist8 {
        main_k: &s8[0],
        main_v: &s8[1],
        fade_k: &s8[2],
        fade_v: &s8[3],
    };
    for frames in 1..=4usize {
        let q: Vec<u16> = rng
            .f32(n * BANDS * frames * WIDTH)
            .into_iter()
            .map(bf16)
            .collect();
        let q = stream.clone_htod(&q).unwrap();
        let mut o16 = stream
            .alloc_zeros::<u16>(n * BANDS * frames * WIDTH)
            .unwrap();
        let mut o8 = stream
            .alloc_zeros::<u16>(n * BANDS * frames * WIDTH)
            .unwrap();
        dev.time_attention(&q, &h, &t, &mut o16, frames, n).unwrap();
        dev.time_attention_fp8(&q, &h8, &t, &mut o8, frames, n)
            .unwrap();
        let (a, b) = (
            stream.clone_dtoh(&o16).unwrap(),
            stream.clone_dtoh(&o8).unwrap(),
        );
        assert!(
            a.iter().any(|&v| v != 0),
            "{frames} frames: the attention wrote nothing"
        );
        let differ: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
        assert!(
            differ.is_empty(),
            "{frames} frames: {} of {} outputs differ, the first at {}",
            differ.len(),
            a.len(),
            differ[0]
        );
    }
    let (q, mut o8) = (
        stream.alloc_zeros::<u16>(64).unwrap(),
        stream.alloc_zeros::<u16>(64).unwrap(),
    );
    for frames in [0, 5] {
        let r = dev.time_attention_fp8(&q, &h8, &t, &mut o8, frames, 1);
        assert!(r.is_err(), "{frames} frames launched");
    }
}

/// history_copy_fp8 at a swap: row 1's first FADE_SLOTS main slots of every band and head become its crossfade
/// lane's, codes and scales; every other slot and row stays as it was.
#[test]
fn history_copy_fp8_moves_each_slots_codes_and_scale() {
    use voxasr_backend_cuda::isolator::run::Fp8Slab;
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    use voxasr_backend_cuda::isolator::{BANDS, HEAD, HEADS};
    let (ctx, stream) = device();
    let dev = isolator_dev(&ctx, &stream);
    let (rows, row) = (3usize, 1usize);
    let mut rng = Lcg(61);
    let mut fill = |slots: usize| -> (Vec<u8>, Vec<f32>) {
        let heads = rows * BANDS * HEADS * slots;
        (
            (0..heads * HEAD)
                .map(|_| (rng.next() % 0x7f) as u8)
                .collect(),
            (0..heads).map(|_| (1 + rng.next() % 1000) as f32).collect(),
        )
    };
    let (main, fade) = (fill(MAIN_SLOTS), fill(FADE_SLOTS));
    let up = |(c, s): &(Vec<u8>, Vec<f32>)| Fp8Slab {
        codes: stream.clone_htod(c).unwrap(),
        scales: stream.clone_htod(s).unwrap(),
    };
    let (mut to, from) = (up(&main), up(&fade));
    dev.history_copy_fp8(&from, FADE_SLOTS, &mut to, MAIN_SLOTS, FADE_SLOTS, row)
        .unwrap();
    let (codes, scales) = (
        stream.clone_dtoh(&to.codes).unwrap(),
        stream.clone_dtoh(&to.scales).unwrap(),
    );
    let mut copied = 0;
    for r in 0..rows {
        for bh in 0..BANDS * HEADS {
            for s in 0..MAIN_SLOTS {
                let at = (r * BANDS * HEADS + bh) * MAIN_SLOTS + s;
                let (wc, ws) = if r == row && s < FADE_SLOTS {
                    copied += 1;
                    let src = (r * BANDS * HEADS + bh) * FADE_SLOTS + s;
                    (&fade.0[src * HEAD..][..HEAD], fade.1[src])
                } else {
                    (&main.0[at * HEAD..][..HEAD], main.1[at])
                };
                assert_eq!(
                    &codes[at * HEAD..][..HEAD],
                    wc,
                    "row {r}, band and head {bh}, slot {s}: codes"
                );
                assert_eq!(
                    scales[at], ws,
                    "row {r}, band and head {bh}, slot {s}: scale"
                );
            }
        }
    }
    assert_eq!(copied, BANDS * HEADS * FADE_SLOTS);
}

/// The main and crossfade lanes with room for 4 frames: frame 0; a main lane 796 frames old and its crossfade lane
/// 196; a main lane just past a swap.
fn lanes_for_four() -> Vec<LaneRef> {
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    [
        (0, 0, MAIN_SLOTS, 0),
        (1, 0, MAIN_SLOTS, 796),
        (1, 1, FADE_SLOTS, 196),
        (2, 0, MAIN_SLOTS, 200),
    ]
    .iter()
    .enumerate()
    .map(|(m, &(hist, fade, slots, first))| LaneRef {
        hist,
        fade,
        slots: slots as i32,
        first,
        state: 2 * hist + fade,
        stream: m as i32,
    })
    .collect()
}

fn ulp_bf16(x: f64) -> f64 {
    if x == 0.0 {
        2f64.powi(-133)
    } else {
        2f64.powi(x.abs().log2().floor() as i32 - 7)
    }
}

/// time_attention at 1 to 4 frames a step against its float64 reading: each frame at position first + f over its
/// lane's slots up to itself (the window 1200 frames), the softmax of q . k / 8, the weighted values. Every output
/// within 64 x 2^-24 of its terms (the sum of p |v|) plus half a bf16 step, compare.py's attention rule; 3 and 4
/// frames run the 4-frame kernel.
#[test]
fn time_attention_at_one_to_four_frames_is_its_float64_reading() {
    use voxasr_backend_cuda::isolator::stream::{FADE_SLOTS, MAIN_SLOTS};
    use voxasr_backend_cuda::isolator::{BANDS, HEAD, HEADS, WIDTH};
    let (ctx, stream) = device();
    let dev = isolator_dev(&ctx, &stream);
    let lanes = lanes_for_four();
    let (n, rows) = (lanes.len(), 3usize);
    let mut rng = Lcg(67);
    let host: Vec<Vec<u16>> = [MAIN_SLOTS, MAIN_SLOTS, FADE_SLOTS, FADE_SLOTS]
        .iter()
        .map(|&slots| {
            rng.f32(rows * BANDS * HEADS * slots * HEAD)
                .into_iter()
                .map(bf16)
                .collect()
        })
        .collect();
    let dev_h: Vec<CudaSlice<u16>> = host.iter().map(|v| stream.clone_htod(v).unwrap()).collect();
    let h = Hist {
        main_k: &dev_h[0],
        main_v: &dev_h[1],
        fade_k: &dev_h[2],
        fade_v: &dev_h[3],
    };
    let t = stream.clone_htod(&lanes).unwrap();
    for frames in 1..=4usize {
        let q: Vec<u16> = rng
            .f32(n * BANDS * frames * WIDTH)
            .into_iter()
            .map(bf16)
            .collect();
        let qd = stream.clone_htod(&q).unwrap();
        let mut out = stream
            .alloc_zeros::<u16>(n * BANDS * frames * WIDTH)
            .unwrap();
        dev.time_attention(&qd, &h, &t, &mut out, frames, n)
            .unwrap();
        let got = stream.clone_dtoh(&out).unwrap();
        let (mut worst, mut checked) = (0f64, 0usize);
        for (li, l) in lanes.iter().enumerate() {
            let slots = l.slots as usize;
            let (k, v) = if l.fade == 1 {
                (&host[2], &host[3])
            } else {
                (&host[0], &host[1])
            };
            for b in 0..BANDS {
                for hh in 0..HEADS {
                    let base = ((l.hist as usize * BANDS + b) * HEADS + hh) * slots;
                    for f in 0..frames {
                        let token = (li * BANDS + b) * frames + f;
                        let qv: Vec<f64> = (0..HEAD)
                            .map(|d| f64::from(bf16_to_f32(q[(token * HEADS + hh) * HEAD + d])))
                            .collect();
                        let pos = l.first as usize + f;
                        let lo = pos.saturating_sub(1199);
                        let scores: Vec<f64> = (lo..=pos)
                            .map(|j| {
                                (0..HEAD)
                                    .map(|d| {
                                        qv[d] * f64::from(bf16_to_f32(k[(base + j) * HEAD + d]))
                                    })
                                    .sum::<f64>()
                                    / 8.0
                            })
                            .collect();
                        let top = scores.iter().cloned().fold(f64::MIN, f64::max);
                        let w: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let sum: f64 = w.iter().sum();
                        for d in 0..HEAD {
                            let (mut o, mut terms) = (0f64, 0f64);
                            for (jj, j) in (lo..=pos).enumerate() {
                                let x = f64::from(bf16_to_f32(v[(base + j) * HEAD + d]));
                                o += w[jj] / sum * x;
                                terms += w[jj] / sum * x.abs();
                            }
                            let g = f64::from(bf16_to_f32(got[(token * HEADS + hh) * HEAD + d]));
                            let allowed = 64.0 * 2f64.powi(-24) * terms
                                + 0.5 * ulp_bf16(g.abs().max(o.abs()));
                            worst = worst.max((g - o).abs() / allowed);
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, n * BANDS * HEADS * frames * HEAD);
        assert!(
            worst <= 1.0,
            "{frames} frames: an output at {worst:.3} of its bound"
        );
    }
}
