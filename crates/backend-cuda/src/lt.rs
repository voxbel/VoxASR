//! Matrix products on cuBLASLt with one algorithm per product, chosen once
//! and pinned: D[n][m] = X[n][k] W[k][m], W
//! stored [m][k] (cuBLASLt's "TN"). A row's result must not depend on how
//! many rows run with it, so the algorithm, split-K included, is the
//! heuristic's pick at one row count, used at every other, each checked
//! there by cuBLASLt.
//!
//! On sm_120 and sm_89 cuBLASLt plans FP8 with one scale per operand only;
//! the weights' channel factors are applied by the kernel that reads each
//! product.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::mem::{MaybeUninit, size_of_val};

use cudarc::cublaslt::result as lt;
use cudarc::cublaslt::sys;
use cudarc::cublaslt::sys::cublasLtMatmulDescAttributes_t as Desc;

#[derive(Debug, thiserror::Error)]
pub enum LtError {
    #[error("cuBLASLt {what}: {source}")]
    Call {
        what: &'static str,
        source: cudarc::cublaslt::result::CublasError,
    },
    #[error("cuBLASLt has no algorithm for {what} at m {m} n {n} k {k}: {why}")]
    NoAlgorithm {
        what: String,
        m: u64,
        n: u64,
        k: u64,
        /// The heuristic's own answer: its status, or how many algorithms it returned.
        why: String,
    },
    #[error("the algorithm pinned for {what} at {pinned} rows does not run at {n} rows: {source}")]
    Unpinnable {
        what: String,
        pinned: u64,
        n: u64,
        source: cudarc::cublaslt::result::CublasError,
    },
    #[error(
        "the heuristic's algorithm {choice} for {what} at {pinned} rows is barred (lt::BARRED, or split-K partials added in fp16 out): {config}"
    )]
    Barred {
        what: String,
        pinned: u64,
        choice: usize,
        config: String,
        algo: Config,
    },
}

/// An algorithm's identity as cuBLASLt reports it: every attribute of
/// cublasLtMatmulAlgoConfigGetAttribute, in the order id, tile, stages,
/// split-K, reduction scheme, CTA swizzling, custom option, inner shape,
/// cluster shape.
pub type Config = [u32; 9];

/// Algorithms no product takes, on any card, as (id, tile, stages,
/// split-K), whatever their other attributes: each gave a stream's rows
/// other bytes at other positions in a step on the RTX PRO 6000. The first
/// two failed the position test's draws (2026-11-07); the other two failed
/// an accepting draw in the 80 ms table's search, ff linear2 at 1 to 64
/// streams (2026-11-09, an RTX PRO 6000, read by
/// probe_pins_on_the_accepting_draws). The last four
/// failed the position test's draws as the heuristic's own picks at 160 ms
/// in fp16 with no fp16 table, for q, out and pw2, ff linear1, joint.enc,
/// joint.pred and the LSTM's products (2026-11-13,
/// an RTX PRO 6000). The next four failed it at
/// 80, 560 and 1120 ms in fp16, the same way, on the RTX PRO 6000: joint.pred
/// at all three, ff linear2, joint.enc and q, out and pw2 at 80 ms
/// (2026-11-13); the L4's
/// heuristic picks passed it at all three. The last failed it as
/// pre_encode.out's own pick at 8 streams in fp16 at 80 ms, where that
/// lookahead's table search stopped on it, 59 of 65 draws (2026-11-13). The rule is the
/// algorithm's, on every product and row count.
pub const BARRED: [[u32; 4]; 13] = [
    [67, 13, 36, 1],
    [67, 313, 36, 1],
    [67, 394, 36, 16],
    [67, 13, 36, 5],
    [67, 12, 36, 1],
    [67, 13, 34, 8],
    [67, 13, 34, 10],
    [67, 12, 35, 1],
    [67, 13, 35, 10],
    [67, 13, 35, 8],
    [67, 13, 34, 16],
    [67, 13, 36, 4],
    [67, 313, 36, 8],
];

/// How far past a barred pick of its own the heuristic's next is looked for.
pub const PAST_BARRED: usize = 8;

/// cuBLASLt's batch invariance flags (CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS,
/// marked experimental in cublasLt.h), set on a product's descriptor before
/// the heuristic is asked, as it changes the heuristic's algorithms.
pub type Invariance = sys::cublasLtMatmulBatchInvarianceFlags_t;

/// What the server's products set: DISABLED, which an explicit value makes
/// win over CUBLAS_BATCH_INVARIANCE_FLAGS in the environment.
pub const SERVED: Invariance = Invariance::CUBLASLT_BATCH_INVARIANCE_DISABLED;

/// Whether `config` is one of BARRED's.
pub fn barred(config: &Config) -> bool {
    BARRED.iter().any(|b| config[..4] == b[..])
}

/// Whether `config` adds its split-K partials outside the compute type: with
/// split-K above 1, cuBLASLt's in-place (1) and output-type (4) reduction
/// schemes add them in the output's type, so an fp16-output product taking
/// one is not accumulated in fp32, as the fp16 path's products must be: one
/// sampled element read 60.344 for an exact 60.320, against the fp32
/// accumulation's bound of 0.0193. The compute-type scheme (2) adds them in fp32.
pub fn reduces_outside_compute(config: &Config) -> bool {
    config[3] > 1 && config[4] != 2
}

fn call<T>(
    what: &'static str,
    r: Result<T, cudarc::cublaslt::result::CublasError>,
) -> Result<T, LtError> {
    r.map_err(|source| LtError::Call { what, source })
}

/// A bf16 product's output type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Bf16,
    F32,
}

/// A bf16 product's bias: none, or a device vector of m in bf16 or f32. It is read at every run, so it must
/// outlive the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bias {
    None,
    Bf16(u64),
    F32(u64),
}

/// A cuBLASLt handle, destroyed with this value.
pub struct Handle(sys::cublasLtHandle_t);

impl Handle {
    pub fn new() -> Result<Self, LtError> {
        call("handle", lt::create_handle()).map(Self)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle was created by this value and is used by nothing else.
        let _ = unsafe { lt::destroy_handle(self.0) };
    }
}

/// The FP8 operands' scaling: one factor each; cuBLASLt's "outer vector"
/// mode, a factor per output channel for W and per row for X; or one factor
/// for X and a per-channel alpha (pointer mode
/// ALPHA_DEVICE_VECTOR_BETA_ZERO) standing in for W's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scaling {
    Scalar,
    OuterVec,
    AlphaVec,
}

/// An FP8 product's scaling and its C and D types.
#[derive(Clone, Copy, Debug)]
pub struct Fp8 {
    pub scaling: Scaling,
    pub c: sys::cudaDataType,
    pub d: sys::cudaDataType,
}

pub struct Product {
    what: String,
    desc: sys::cublasLtMatmulDesc_t,
    a: sys::cublasLtMatrixLayout_t,
    types: [sys::cudaDataType; 3],
    m: u64,
    k: u64,
    pinned: u64,
    rows: u64,
    algo: sys::cublasLtMatmulAlgo_t,
    alpha: Option<u64>,
    beta: f32,
    /// Alpha and beta are fp16, as a 16-bit compute type wants them.
    half_scales: bool,
    /// Independent products run as one, each operand's laid one after the next (1 for none).
    batch: u32,
    /// The workspace every run gives it, in bytes; an algorithm needing
    /// more at some row count is refused there.
    pub workspace: usize,
}

/// One row count's operand layouts.
struct Layouts([sys::cublasLtMatrixLayout_t; 3]);

impl Drop for Layouts {
    fn drop(&mut self) {
        for l in self.0 {
            // SAFETY: each layout was created by this value and is used by nothing else.
            let _ = unsafe { lt::destroy_matrix_layout(l) };
        }
    }
}

/// # Safety
/// `desc` must be a live descriptor and `v` of the attribute's type.
unsafe fn set<T>(desc: sys::cublasLtMatmulDesc_t, attr: Desc, v: &T) -> Result<(), LtError> {
    call("descriptor", unsafe {
        lt::set_matmul_desc_attribute(desc, attr, v as *const T as *const c_void, size_of_val(v))
    })
}

/// One algorithm for every row count a product runs at: `make(choice)` for the heuristic's candidates in turn,
/// the first that is not barred (lt::BARRED and the split-K rule) and runs at every count in `rows`. A row's bytes
/// then do not depend on how many rows run with it.
pub fn pin_every(
    handle: &Handle,
    rows: &[u64],
    make: impl Fn(usize) -> Result<Product, LtError>,
) -> Result<Product, LtError> {
    let mut last = None;
    for choice in 0..=PAST_BARRED {
        match make(choice) {
            Ok(p) => match rows.iter().find_map(|&n| p.check(handle, n).err()) {
                None => return Ok(p),
                Some(e) => last = Some(e),
            },
            Err(e @ LtError::Barred { .. }) => last = Some(e),
            Err(e) => return Err(last.unwrap_or(e)),
        }
    }
    Err(last.expect("at least one candidate tried"))
}

/// Makes `layout` `count` matrices `stride` elements apart (CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT and
/// _STRIDED_BATCH_OFFSET); a count of 1 leaves it one matrix.
fn batched(layout: sys::cublasLtMatrixLayout_t, count: u32, stride: u64) -> Result<(), LtError> {
    if count == 1 {
        return Ok(());
    }
    use sys::cublasLtMatrixLayoutAttribute_t as L;
    let (count, stride) = (count as i32, stride as i64);
    // SAFETY: the layout is live and each value is its attribute's type (int32_t, int64_t).
    unsafe {
        call(
            "layout",
            lt::set_matrix_layout_attribute(
                layout,
                L::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                (&count as *const i32).cast(),
                size_of_val(&count),
            ),
        )?;
        call(
            "layout",
            lt::set_matrix_layout_attribute(
                layout,
                L::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                (&stride as *const i64).cast(),
                size_of_val(&stride),
            ),
        )
    }
}

impl Product {
    /// An FP8 product, D = X W in `plan.d`. `w_scale`, `x_scale` and
    /// `d_scale` are device f32: one each under `Scaling::Scalar`, m and n
    /// of them under `Scaling::OuterVec`, m and one under
    /// `Scaling::AlphaVec`; `d_scale` one, for an FP8 D. All are read at
    /// every run, so they must outlive the product.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        plan: Fp8,
        w_scale: u64,
        x_scale: u64,
        d_scale: u64,
        workspace: usize,
    ) -> Result<Self, LtError> {
        Self::own_pick(|choice| {
            Self::fp8_candidate(
                handle, what, m, k, pinned, plan, w_scale, x_scale, d_scale, workspace, choice,
                SERVED,
            )
        })
    }

    /// `fp8` with the heuristic's `choice`th algorithm at `pinned` rows (0
    /// is its pick) under `invariance`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_candidate(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        plan: Fp8,
        w_scale: u64,
        x_scale: u64,
        d_scale: u64,
        workspace: usize,
        choice: usize,
        invariance: Invariance,
    ) -> Result<Self, LtError> {
        use sys::cublasLtMatmulMatrixScale_t as Mode;
        use sys::cudaDataType::{CUDA_R_8F_E4M3, CUDA_R_32F};
        let desc = call(
            "descriptor",
            lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, CUDA_R_32F),
        )?;
        let mode = match plan.scaling {
            Scaling::Scalar | Scaling::AlphaVec => Mode::CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F,
            Scaling::OuterVec => Mode::CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
        } as u32;
        let alpha = (plan.scaling == Scaling::AlphaVec).then_some(w_scale);
        // SAFETY: `desc` is live and each value is of its attribute's type.
        unsafe {
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode)?;
            if alpha.is_some() {
                let vector =
                    sys::cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO
                        as u32;
                set(desc, Desc::CUBLASLT_MATMUL_DESC_POINTER_MODE, &vector)?;
            } else {
                set(desc, Desc::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale)?;
            }
            set(desc, Desc::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale)?;
            if plan.d == CUDA_R_8F_E4M3 {
                set(desc, Desc::CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_scale)?;
            }
        }
        Self::pinned(
            handle,
            format!("FP8 {what}"),
            desc,
            [CUDA_R_8F_E4M3, plan.c, plan.d],
            m,
            k,
            pinned,
            alpha,
            0.0,
            workspace,
            choice,
            invariance,
            1,
        )
    }

    /// An fp16 product, D = X W (+ bias[m]), then ReLU when `relu`, with
    /// fp32 accumulation and one rounding to fp16, as an fp16 Conv or
    /// MatMul with its bias rounds: a pointwise convolution with its ReLU,
    /// or a product whose bias the graph adds after (bias 0). `bias` is a
    /// device fp16 vector of m, or 0 for none; it is read at every run, so
    /// it must outlive the product.
    #[allow(clippy::too_many_arguments)]
    pub fn fp16(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        bias: u64,
        relu: bool,
        workspace: usize,
    ) -> Result<Self, LtError> {
        Self::own_pick(|choice| {
            Self::fp16_candidate(
                handle, what, m, k, pinned, bias, relu, workspace, choice, SERVED,
            )
        })
    }

    /// `fp16` with the heuristic's `choice`th algorithm at `pinned` rows (0
    /// is its pick) under `invariance`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp16_candidate(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        bias: u64,
        relu: bool,
        workspace: usize,
        choice: usize,
        invariance: Invariance,
    ) -> Result<Self, LtError> {
        use sys::cudaDataType::{CUDA_R_16F, CUDA_R_32F};
        let desc = call(
            "descriptor",
            lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, CUDA_R_32F),
        )?;
        // SAFETY: `desc` is live and each value is of its attribute's type.
        unsafe {
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;
            use sys::cublasLtEpilogue_t as E;
            let epilogue = match (bias != 0, relu) {
                (true, true) => Some(E::CUBLASLT_EPILOGUE_RELU_BIAS),
                (true, false) => Some(E::CUBLASLT_EPILOGUE_BIAS),
                (false, true) => Some(E::CUBLASLT_EPILOGUE_RELU),
                (false, false) => None,
            };
            if let Some(e) = epilogue {
                set(desc, Desc::CUBLASLT_MATMUL_DESC_EPILOGUE, &(e as u32))?;
            }
            if bias != 0 {
                set(desc, Desc::CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias)?;
            }
        }
        Self::pinned(
            handle,
            format!("fp16 {what}"),
            desc,
            [CUDA_R_16F, CUDA_R_16F, CUDA_R_16F],
            m,
            k,
            pinned,
            None,
            0.0,
            workspace,
            choice,
            invariance,
            1,
        )
    }

    /// A bf16 product, D = X W (+ bias[m]), with fp32 accumulation and one rounding to D's type: the isolator's.
    /// The bias is added before the rounding. `out` is D's type. With `batch`
    /// above 1 it is that many products run as one, each operand's laid after the last: W's m x k, X's n x k,
    /// D's n x m and the bias's m.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        bias: Bias,
        out: Out,
        batch: u32,
        workspace: usize,
    ) -> Result<Self, LtError> {
        Self::own_pick(|choice| {
            Self::bf16_candidate(
                handle, what, m, k, pinned, bias, out, batch, workspace, choice, SERVED,
            )
        })
    }

    /// An fp32 product, D = X W, fp32 in and out with fp32 compute (CUBLAS_COMPUTE_32F, no TF32): the
    /// isolator's transforms.
    pub fn f32(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        workspace: usize,
    ) -> Result<Self, LtError> {
        Self::own_pick(|choice| {
            Self::f32_candidate(handle, what, m, k, pinned, workspace, choice, SERVED)
        })
    }

    /// `f32` with the heuristic's `choice`th algorithm at `pinned` rows (0 is its pick) under `invariance`.
    #[allow(clippy::too_many_arguments)]
    pub fn f32_candidate(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        workspace: usize,
        choice: usize,
        invariance: Invariance,
    ) -> Result<Self, LtError> {
        use sys::cudaDataType::CUDA_R_32F;
        let desc = call(
            "descriptor",
            lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, CUDA_R_32F),
        )?;
        // SAFETY: `desc` is live and each value is of its attribute's type.
        unsafe {
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;
        }
        Self::pinned(
            handle,
            format!("fp32 {what}"),
            desc,
            [CUDA_R_32F, CUDA_R_32F, CUDA_R_32F],
            m,
            k,
            pinned,
            None,
            0.0,
            workspace,
            choice,
            invariance,
            1,
        )
    }

    /// `bf16` with the heuristic's `choice`th algorithm at `pinned` rows (0 is its pick) under `invariance`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_candidate(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        bias: Bias,
        out: Out,
        batch: u32,
        workspace: usize,
        choice: usize,
        invariance: Invariance,
    ) -> Result<Self, LtError> {
        use sys::cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        let desc = call(
            "descriptor",
            lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, CUDA_R_32F),
        )?;
        // SAFETY: `desc` is live and each value is of its attribute's type.
        unsafe {
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;
            let typed = match bias {
                Bias::None => None,
                Bias::Bf16(p) => Some((p, CUDA_R_16BF)),
                Bias::F32(p) => Some((p, CUDA_R_32F)),
            };
            if let Some((p, t)) = typed {
                use sys::cublasLtEpilogue_t as E;
                set(
                    desc,
                    Desc::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    &(E::CUBLASLT_EPILOGUE_BIAS as u32),
                )?;
                set(desc, Desc::CUBLASLT_MATMUL_DESC_BIAS_POINTER, &p)?;
                set(desc, Desc::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &(t as i32))?;
                if batch > 1 {
                    set(
                        desc,
                        Desc::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                        &(m as i64),
                    )?;
                }
            }
        }
        let d = match out {
            Out::Bf16 => CUDA_R_16BF,
            Out::F32 => CUDA_R_32F,
        };
        Self::pinned(
            handle,
            format!("bf16 {what}"),
            desc,
            [CUDA_R_16BF, d, d],
            m,
            k,
            pinned,
            None,
            0.0,
            workspace,
            choice,
            invariance,
            batch,
        )
    }

    /// An fp32 product on TF32 tensor cores, as TensorRT runs the greedy
    /// graph's: D = X W (+ bias[m]) (+ D when `accumulate`). `bias` is a
    /// device f32 vector of m, or 0 for none; it is read at every run, so it
    /// must outlive the product.
    #[allow(clippy::too_many_arguments)]
    pub fn tf32(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        bias: u64,
        accumulate: bool,
        workspace: usize,
    ) -> Result<Self, LtError> {
        Self::own_pick(|choice| {
            Self::tf32_candidate(
                handle, what, m, k, pinned, bias, accumulate, workspace, choice, SERVED,
            )
        })
    }

    /// `make` at the heuristic's own pick, choice 0, or where that is barred
    /// its next that is not, as Ranges::product takes it where no table picks.
    fn own_pick(make: impl Fn(usize) -> Result<Self, LtError>) -> Result<Self, LtError> {
        let mut made = make(0);
        for choice in 1..=PAST_BARRED {
            match made {
                Err(LtError::Barred { .. }) => made = make(choice),
                _ => break,
            }
        }
        made
    }

    /// `tf32` with the heuristic's `choice`th algorithm at `pinned` rows (0
    /// is its pick) under `invariance`.
    #[allow(clippy::too_many_arguments)]
    pub fn tf32_candidate(
        handle: &Handle,
        what: &str,
        m: u64,
        k: u64,
        pinned: u64,
        bias: u64,
        accumulate: bool,
        workspace: usize,
        choice: usize,
        invariance: Invariance,
    ) -> Result<Self, LtError> {
        use sys::cudaDataType::CUDA_R_32F;
        let desc = call(
            "descriptor",
            lt::create_matmul_desc(
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
                CUDA_R_32F,
            ),
        )?;
        // SAFETY: `desc` is live and each value is of its attribute's type.
        unsafe {
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;
            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;
            if bias != 0 {
                let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS as u32;
                set(desc, Desc::CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)?;
                set(desc, Desc::CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias)?;
            }
        }
        Self::pinned(
            handle,
            format!("TF32 {what}"),
            desc,
            [CUDA_R_32F, CUDA_R_32F, CUDA_R_32F],
            m,
            k,
            pinned,
            None,
            if accumulate { 1.0 } else { 0.0 },
            workspace,
            choice,
            invariance,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pinned(
        handle: &Handle,
        what: String,
        desc: sys::cublasLtMatmulDesc_t,
        types: [sys::cudaDataType; 3],
        m: u64,
        k: u64,
        pinned: u64,
        alpha: Option<u64>,
        beta: f32,
        workspace: usize,
        choice: usize,
        invariance: Invariance,
        batch: u32,
    ) -> Result<Self, LtError> {
        let a = call("layout", lt::create_matrix_layout(types[0], k, m, k as i64))?;
        if let Err(e) = batched(a, batch, m * k) {
            // SAFETY: `a` was created just above and nothing else holds it.
            let _ = unsafe { lt::destroy_matrix_layout(a) };
            return Err(e);
        }
        let mut product = Self {
            what,
            desc,
            a,
            types,
            m,
            k,
            pinned,
            rows: pinned,
            // SAFETY: an all-zero algorithm is a valid value to overwrite.
            algo: unsafe { MaybeUninit::zeroed().assume_init() },
            alpha,
            beta,
            half_scales: false,
            batch,
            workspace,
        };
        // An explicit value takes precedence over CUBLAS_BATCH_INVARIANCE_FLAGS, which would
        // otherwise change the heuristic's algorithms (and the bytes) from the environment.
        // SAFETY: the descriptor is live (the product owns it) and the value is the attribute's type.
        unsafe {
            set(
                product.desc,
                Desc::CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS,
                &(invariance as u32),
            )?;
        }
        let layouts = product.layouts(pinned)?;
        let pref = call("preference", lt::create_matmul_pref())?;
        // SAFETY: `pref` is live and the value is a usize, as the attribute wants.
        let set_pref = call("preference", unsafe {
            lt::set_matmul_pref_attribute(
                pref,
                sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &workspace as *const usize as *const c_void,
                size_of_val(&workspace),
            )
        });
        let [b, c, d] = layouts.0;
        let none = |why: String| LtError::NoAlgorithm {
            what: product.what.clone(),
            m,
            n: pinned,
            k,
            why,
        };
        // SAFETY: every descriptor and layout is live, and cuBLASLt writes at
        // most `choice + 1` results into a vector that long.
        let heuristic = set_pref.and_then(|()| unsafe {
            let mut results: Vec<sys::cublasLtMatmulHeuristicResult_t> = (0..=choice)
                .map(|_| MaybeUninit::zeroed().assume_init())
                .collect();
            let mut returned = 0;
            sys::cublasLtMatmulAlgoGetHeuristic(
                handle.0,
                desc,
                a,
                b,
                c,
                d,
                pref,
                results.len() as i32,
                results.as_mut_ptr(),
                &mut returned,
            )
            .result()
            .map_err(|e| none(format!("the heuristic failed: {e:?}")))?;
            if (returned as usize) <= choice {
                return Err(none(format!(
                    "the heuristic returned {returned} algorithms, none at {choice}"
                )));
            }
            Ok(results.swap_remove(choice))
        });
        // SAFETY: `pref` was created above and nothing else holds it.
        let _ = unsafe { lt::destroy_matmul_pref(pref) };
        let heuristic = heuristic?;
        product.algo = heuristic.algo;
        let config = product.config();
        let fp32_out = product.types[2] == sys::cudaDataType::CUDA_R_32F;
        if barred(&config) || (!fp32_out && reduces_outside_compute(&config)) {
            return Err(LtError::Barred {
                what: product.what.clone(),
                pinned,
                choice,
                config: product.describe(),
                algo: config,
            });
        }
        Ok(product)
    }

    fn layouts(&self, n: u64) -> Result<Layouts, LtError> {
        let [b, c, d] = self.types;
        let mut made: Vec<sys::cublasLtMatrixLayout_t> = Vec::with_capacity(3);
        let result = (|| {
            for (t, rows, stride) in [
                (b, self.k, self.k * n),
                (c, self.m, self.m * n),
                (d, self.m, self.m * n),
            ] {
                let l = call("layout", lt::create_matrix_layout(t, rows, n, rows as i64))?;
                made.push(l);
                batched(l, self.batch, stride)?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(Layouts([made[0], made[1], made[2]])),
            Err(e) => {
                for l in made {
                    // SAFETY: each layout was created just above and nothing else holds it.
                    let _ = unsafe { lt::destroy_matrix_layout(l) };
                }
                Err(e)
            }
        }
    }

    /// The pinned algorithm's identity, for a report: its id, tile, stages and split-K.
    pub fn describe(&self) -> String {
        let [
            id,
            tile,
            stages,
            split,
            reduction,
            swizzle,
            custom,
            inner,
            cluster,
        ] = self.config();
        format!(
            "algo {id} tile {tile} stages {stages} split-K {split} (reduction {reduction}, swizzle {swizzle}, \
             custom {custom}, inner {inner}, cluster {cluster})"
        )
    }

    /// The pinned algorithm's identity (Config). An attribute cuBLASLt does
    /// not report reads as u32::MAX.
    pub fn config(&self) -> Config {
        use sys::cublasLtMatmulAlgoConfigAttributes_t as A;
        // The shapes are uint16_t, the rest 32-bit (cublasLt.h).
        let get = |attr: A, size: usize| -> u32 {
            let (mut v, mut written) = (0u32, 0usize);
            // SAFETY: the algorithm is live and cuBLASLt writes at most `size` (at most 4) bytes into `v`.
            let r = unsafe {
                sys::cublasLtMatmulAlgoConfigGetAttribute(
                    &self.algo,
                    attr,
                    (&mut v as *mut u32).cast(),
                    size,
                    &mut written,
                )
            };
            if r == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && written == size {
                v
            } else {
                u32::MAX
            }
        };
        [
            get(A::CUBLASLT_ALGO_CONFIG_ID, 4),
            get(A::CUBLASLT_ALGO_CONFIG_TILE_ID, 4),
            get(A::CUBLASLT_ALGO_CONFIG_STAGES_ID, 4),
            get(A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 4),
            get(A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, 4),
            get(A::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 4),
            get(A::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 4),
            get(A::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, 2),
            get(A::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, 2),
        ]
    }

    /// The pinned algorithm's least alignment for A, B, C and D, in bytes,
    /// of pointers and leading dimensions (CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_*);
    /// u32::MAX where cuBLASLt does not report one.
    pub fn min_alignment(&self) -> [u32; 4] {
        use sys::cublasLtMatmulAlgoCapAttributes_t as C;
        let get = |attr: C| -> u32 {
            let (mut v, mut written) = (0u32, 0usize);
            // SAFETY: the algorithm is live and cuBLASLt writes at most 4 bytes into `v`.
            let r = unsafe {
                sys::cublasLtMatmulAlgoCapGetAttribute(
                    &self.algo,
                    attr,
                    (&mut v as *mut u32).cast(),
                    4,
                    &mut written,
                )
            };
            if r == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && written == 4 {
                v
            } else {
                u32::MAX
            }
        };
        [
            get(C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES),
            get(C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES),
            get(C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES),
            get(C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES),
        ]
    }

    /// The operands' types, A and B's (W and X), C's and D's, and the leading
    /// dimensions in elements of A, B and of C and D: k, k and m.
    pub fn operands(&self) -> ([sys::cudaDataType; 3], [u64; 3]) {
        (self.types, [self.k, self.k, self.m])
    }

    /// The descriptor's batch invariance flags (cublasLtMatmulBatchInvarianceFlags_t).
    pub fn batch_invariance(&self) -> Result<u32, LtError> {
        let (mut v, mut written) = (u32::MAX, 0usize);
        // SAFETY: the descriptor is live and cuBLASLt writes at most 4 bytes into `v`.
        let r = unsafe {
            sys::cublasLtMatmulDescGetAttribute(
                self.desc,
                Desc::CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS,
                (&mut v as *mut u32).cast(),
                4,
                &mut written,
            )
        };
        call("descriptor", r.result()).map(|()| v)
    }

    /// The algorithm itself, which two products share when they run alike.
    pub fn algo(&self) -> [u64; 8] {
        self.algo.data
    }

    /// The row count the algorithm was chosen at.
    pub fn pinned_at(&self) -> u64 {
        self.pinned
    }

    /// The product to run at `n` rows, its pinned algorithm checked there.
    pub fn running_at(mut self, handle: &Handle, n: u64) -> Result<Self, LtError> {
        self.check(handle, n)?;
        self.rows = n;
        Ok(self)
    }

    /// The rows it runs at: `running_at`'s, or the pinned count.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The pinned algorithm runs at `n` rows within its workspace, `n` above
    /// or below the row count it was chosen at.
    pub fn check(&self, handle: &Handle, n: u64) -> Result<(), LtError> {
        let layouts = self.layouts(n)?;
        let [b, c, d] = layouts.0;
        let mut result = MaybeUninit::uninit();
        // SAFETY: every descriptor and layout is live and `result` is written by cuBLASLt.
        let status = unsafe {
            sys::cublasLtMatmulAlgoCheck(
                handle.0,
                self.desc,
                self.a,
                b,
                c,
                d,
                &self.algo,
                result.as_mut_ptr(),
            )
        };
        status.result().map_err(|source| LtError::Unpinnable {
            what: self.what.clone(),
            pinned: self.pinned,
            n,
            source,
        })?;
        // SAFETY: cuBLASLt wrote the result on success.
        let result = unsafe { result.assume_init() };
        if result.workspaceSize > self.workspace {
            return Err(LtError::Unpinnable {
                what: self.what.clone(),
                pinned: self.pinned,
                n,
                source: cudarc::cublaslt::result::CublasError(
                    sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
                ),
            });
        }
        Ok(())
    }

    /// D = X W for `n` rows with the pinned algorithm.
    ///
    /// # Safety
    /// `w` (m x k), `x` (n x k) and `d` (n x m) must be device buffers of the
    /// product's types, and `ws` one of at least `self.workspace` bytes, all
    /// alive until `stream` has run the product.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &self,
        handle: &Handle,
        n: u64,
        w: u64,
        x: u64,
        d: u64,
        ws: u64,
        stream: sys::cudaStream_t,
    ) -> Result<(), LtError> {
        let layouts = self.layouts(n)?;
        let [lb, lc, ld] = layouts.0;
        let one = 1.0f32;
        let (one16, beta16) = (0x3c00u16, if self.beta == 0.0 { 0u16 } else { 0x3c00 });
        let alpha = match (self.alpha, self.half_scales) {
            (Some(v), _) => v as *const c_void,
            (None, false) => &one as *const f32 as *const c_void,
            (None, true) => &one16 as *const u16 as *const c_void,
        };
        let beta = if self.half_scales {
            &beta16 as *const u16 as *const c_void
        } else {
            &self.beta as *const f32 as *const c_void
        };
        // SAFETY: the caller's buffers are as documented and every
        // descriptor and layout is live for the call.
        call("matmul", unsafe {
            lt::matmul(
                handle.0,
                self.desc,
                alpha,
                beta,
                w as *const c_void,
                self.a,
                x as *const c_void,
                lb,
                d as *const c_void,
                lc,
                d as *mut c_void,
                ld,
                &self.algo,
                ws as *mut c_void,
                self.workspace,
                stream,
            )
        })
    }
}

impl Drop for Product {
    fn drop(&mut self) {
        // SAFETY: the descriptor and layout were created by this value and are used by nothing else.
        unsafe {
            let _ = lt::destroy_matmul_desc(self.desc);
            let _ = lt::destroy_matrix_layout(self.a);
        }
    }
}

#[cfg(test)]
mod tests;
