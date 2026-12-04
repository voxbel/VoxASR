//! NVTX ranges over the tick's phases and steps, for Nsight Systems, with
//! the `nvtx` feature (off by default). Without it a range is nothing and
//! its name is never made.

/// NVTX pops the range its thread pushed last, so a range is not `Send`:
/// it ends on the thread that began it.
#[cfg(feature = "nvtx")]
pub(crate) struct Range(std::marker::PhantomData<*const ()>);

#[cfg(feature = "nvtx")]
impl Drop for Range {
    fn drop(&mut self) {
        nvtx::range_pop!();
    }
}

#[cfg(not(feature = "nvtx"))]
pub(crate) struct Range;

/// A range on this thread from here until the result drops, named by
/// `name` when the feature is on.
#[cfg(feature = "nvtx")]
pub(crate) fn range(name: impl FnOnce() -> String) -> Range {
    nvtx::range_push!("{}", name());
    Range(std::marker::PhantomData)
}

#[cfg(not(feature = "nvtx"))]
#[inline(always)]
pub(crate) fn range(_name: impl FnOnce() -> String) -> Range {
    Range
}
