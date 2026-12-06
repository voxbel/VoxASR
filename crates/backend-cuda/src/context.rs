//! The one place a CUDA context is made.

use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, result, sys};

/// CUDA device `ordinal`'s primary context, its waits on the card blocking: a thread that waits for a stream, an
/// event or a copy sleeps until the card is done, where CUDA's default spins a CPU core while the process has fewer
/// active contexts than CPUs. Setting the flag again on an active primary context is allowed from CUDA 11.
pub fn blocking(ordinal: usize) -> Result<Arc<CudaContext>, DriverError> {
    result::init()?;
    let dev = result::device::get(ordinal as std::ffi::c_int)?;
    let flag = sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC as std::ffi::c_uint;
    // SAFETY: `dev` is a device the driver returned, and the call takes it and a flags word.
    unsafe { sys::cuDevicePrimaryCtxSetFlags_v2(dev, flag) }.result()?;
    CudaContext::new(ordinal)
}
