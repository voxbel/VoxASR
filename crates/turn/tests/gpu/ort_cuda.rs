//! ONNX Runtime's CUDA provider, run only in a child process of this test binary. The ort crate releases ONNX
//! Runtime's environment from `.fini_array`, which runs after the exit handlers ONNX Runtime registered when it was
//! loaded; with the CUDA provider registered, that release reads memory those handlers freed, and the process can
//! abort at exit. A test asks `run` for a job's result; the child does the job, writes its result and ends with
//! `_exit`, so no exit handler runs in a process that registered the provider.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use voxasr_engine::scorer::{Ask, Scorer};
use voxasr_engine::voice::Vad;
use voxasr_turn::{Device, Silero, SmartTurn};

const JOB: &str = "VOXASR_ORT_CUDA_JOB";
const OUT: &str = "VOXASR_ORT_CUDA_OUT";

/// The provider on card VOXASR_CUDA_DEVICE (0 if unset), for a job in the child.
fn device() -> Device {
    assert!(
        std::env::var_os(JOB).is_some(),
        "ONNX Runtime's CUDA provider is registered only in ort_cuda's child"
    );
    Device::Cuda {
        device_id: std::env::var("VOXASR_CUDA_DEVICE").map_or(0, |d| d.parse().unwrap()),
    }
}

/// `job`'s result, with `args`, from a child process of this test binary running `child`.
pub fn run(job: &str, args: Value) -> Value {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let out = std::env::temp_dir().join(format!(
        "voxasr-ort-cuda-{}-{call}-{job}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&out);
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "ort_cuda::child",
            "--include-ignored",
            "--test-threads",
            "1",
            "--nocapture",
        ])
        .env(JOB, json!({"job": job, "args": args}).to_string())
        .env(OUT, &out)
        .status()
        .unwrap();
    assert!(status.success(), "{job} in the child: {status}");
    let text =
        std::fs::read_to_string(&out).unwrap_or_else(|e| panic!("{job}: {}: {e}", out.display()));
    std::fs::remove_file(&out).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The child: the job `run` names, its result written where `run` reads it. Run alone, it does nothing.
#[test]
#[ignore = "ort_cuda::run's child"]
fn child() {
    let Ok(job) = std::env::var(JOB) else {
        return;
    };
    let job: Value = serde_json::from_str(&job).unwrap();
    let args = &job["args"];
    let result = match job["job"].as_str().unwrap() {
        "smart_windows" => smart_windows(),
        "smart_times" => smart_times(),
        "eot_scores" => eot_scores(),
        "silero_fixture" => silero_fixture(),
        "silero_reference" => silero_reference(),
        "silero_times" => silero_times(args["limit"].as_u64().unwrap() as usize),
        other => panic!("no job {other}"),
    };
    std::fs::write(std::env::var(OUT).unwrap(), result.to_string()).unwrap();
    exit_without_handlers();
}

#[allow(unsafe_code)]
fn exit_without_handlers() -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe extern "C" {
        fn _exit(status: std::ffi::c_int) -> !;
    }
    // SAFETY: _exit takes a status and ends the process; the job's result is on disk and its output flushed, and
    // skipping the exit handlers is the point (the module's doc).
    unsafe { _exit(0) }
}

fn smart_model() -> PathBuf {
    PathBuf::from(
        std::env::var("VOXASR_SMART_TURN")
            .expect("VOXASR_SMART_TURN names smart-turn-v3.2-gpu.onnx"),
    )
}

fn smart() -> SmartTurn {
    super::init();
    SmartTurn::open(&smart_model(), device()).unwrap()
}

/// `super::windows()` scored in one batch, and each alone.
fn smart_windows() -> Value {
    let turns = super::windows();
    let asked: Vec<Ask> = turns.iter().cloned().map(super::ask).collect();
    let mut gpu = smart();
    let batch = gpu.score(&asked);
    let alone: Vec<f32> = turns
        .iter()
        .map(|t| gpu.score(&[super::ask(t.clone())])[0])
        .collect();
    json!({"batch": batch, "alone": alone})
}

/// The device memory the scorer holds after warming at each size the server warms, and at each size the median
/// time of a whole call and of the model's run on ready features (smart_turn_kernel's timing test).
fn smart_times() -> Value {
    let sizes = super::smart_turn_kernel::sizes();
    let all: Vec<Ask> = super::windows().into_iter().map(super::ask).collect();
    let ctx = cudarc::driver::CudaContext::new(
        std::env::var("VOXASR_CUDA_DEVICE").map_or(0, |d| d.parse().unwrap()),
    )
    .unwrap();
    ctx.bind_to_thread().unwrap();
    let before = super::smart_turn_kernel::free();
    let mut theirs = smart();
    theirs.warm(&sizes).unwrap();
    ctx.bind_to_thread().unwrap();
    let held = before - super::smart_turn_kernel::free();
    let mut rows = Vec::new();
    for &b in &sizes {
        let batch: Vec<Ask> = (0..b).map(|j| all[j % all.len()].clone()).collect();
        let z =
            super::smart_turn_kernel::median_ms(&mut || assert_eq!(theirs.score(&batch).len(), b));
        let input = super::smart_turn_kernel::features(&batch);
        let mut copies: Vec<Vec<f32>> = (0..12).map(|_| input.clone()).collect();
        let zr = super::smart_turn_kernel::median_ms(&mut || {
            let x = copies.pop().unwrap();
            assert_eq!(theirs.features_run(x).unwrap().len(), b)
        });
        rows.push(json!([b, z, zr]));
    }
    json!({"held": held, "rows": rows})
}

/// eot-bench's rows (smart_turn_kernel's eot-bench test), each row's windows' scores in its order, a batch at a
/// time.
fn eot_scores() -> Value {
    let mut theirs = smart();
    let (dir, ids) = super::smart_turn_kernel::eot_rows();
    let rows: Vec<Vec<f32>> = ids
        .iter()
        .map(|id| {
            super::smart_turn_kernel::eot_batches(&dir, id)
                .flat_map(|batch| {
                    let asked: Vec<Ask> = batch.into_iter().map(|(_, a)| a).collect();
                    theirs.score(&asked)
                })
                .collect()
        })
        .collect();
    json!(rows)
}

fn silero_model() -> PathBuf {
    PathBuf::from(
        std::env::var("VOXASR_SILERO_VAD").expect("VOXASR_SILERO_VAD names silero_vad.onnx"),
    )
}

fn silero() -> Silero {
    super::init();
    Silero::open(Path::new(&silero_model()), device()).unwrap()
}

/// silero_kernel's fixture streams heard as its whole-model test hears them.
fn silero_fixture() -> Value {
    json!(super::silero_kernel::hear_fixture(&mut silero()))
}

/// The offline harness's streams (`tests/fixtures/vad_reference.json`) heard as the released detector's test
/// hears them: each stream's probabilities and the count of calls.
fn silero_reference() -> Value {
    let streams = super::reference_streams();
    let (got, calls) = super::hear_reference(&mut silero(), &streams);
    json!({"got": got, "calls": calls})
}

/// silero_kernel's timing test's calls: each size, frames a stream and median ms.
fn silero_times(limit: usize) -> Value {
    let sizes = super::silero_kernel::sizes(limit);
    let mut theirs = silero();
    theirs.warm(&sizes).unwrap();
    let rows: Vec<Value> = super::silero_kernel::call_times(&mut theirs as &mut dyn Vad, &sizes)
        .into_iter()
        .map(|(b, per, ms)| json!([b, per, ms]))
        .collect();
    json!(rows)
}
