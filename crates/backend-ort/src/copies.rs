//! Row copies within the state slabs, on the host.

use std::ffi::c_void;

/// Copies between rows, merged where both ends run on.
#[derive(Default)]
pub struct Copies {
    pub(crate) dsts: Vec<*mut c_void>,
    pub(crate) srcs: Vec<*const c_void>,
    pub(crate) sizes: Vec<usize>,
}

impl Copies {
    pub fn push(&mut self, dst: *mut c_void, src: *const c_void, bytes: usize) {
        if let (Some(&d), Some(&s), Some(n)) =
            (self.dsts.last(), self.srcs.last(), self.sizes.last_mut())
            && d as usize + *n == dst as usize
            && s as usize + *n == src as usize
        {
            *n += bytes;
            return;
        }
        self.dsts.push(dst);
        self.srcs.push(src);
        self.sizes.push(bytes);
    }

    pub fn clear(&mut self) {
        self.dsts.clear();
        self.srcs.clear();
        self.sizes.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    /// Every copy, finished when this returns.
    ///
    /// # Safety
    ///
    /// Every pair holds its size in host memory, and no destination overlaps
    /// a source or another destination.
    pub unsafe fn run(&self) {
        for ((&d, &s), &n) in self.dsts.iter().zip(&self.srcs).zip(&self.sizes) {
            // SAFETY: the caller's.
            unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, n) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_merge_only_where_both_ends_run_on() {
        let mut c = Copies::default();
        let (d, s) = (0x1000usize, 0x9000usize);
        c.push(d as _, s as _, 16);
        c.push((d + 16) as _, (s + 16) as _, 16);
        c.push((d + 32) as _, (s + 64) as _, 16);
        c.push((d + 64) as _, (s + 80) as _, 16);
        assert_eq!(c.sizes, [32, 16, 16]);
        assert_eq!(
            c.dsts.iter().map(|&p| p as usize).collect::<Vec<_>>(),
            [d, d + 32, d + 64]
        );
    }

    #[test]
    fn copies_on_the_host_land_row_for_row() {
        let src: Vec<u32> = (0..40).collect();
        let mut dst = vec![0u32; 40];
        let row = 4 * 4;
        let mut c = Copies::default();
        for (i, s) in [7usize, 2, 3, 9].iter().enumerate() {
            // SAFETY: rows 0..4 of dst and 2..10 of src are inside them.
            let (d, s) = unsafe {
                (
                    (dst.as_mut_ptr() as *mut u8).add(i * row),
                    (src.as_ptr() as *const u8).add(s * row),
                )
            };
            c.push(d as _, s as _, row);
        }
        // SAFETY: the rows are disjoint and inside both vectors.
        unsafe { c.run() };
        assert_eq!(
            &dst[..16],
            &[28, 29, 30, 31, 8, 9, 10, 11, 12, 13, 14, 15, 36, 37, 38, 39]
        );
    }
}
