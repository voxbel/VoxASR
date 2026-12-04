//! A lookahead's step as the kernels see it: T
//! new encoder frames, the lookahead's right context and one, attended with
//! the release's CACHED frames of cache in rings of FRAMES = CACHED + T slots.

use crate::{CONV_CACHE, DK};

/// Where the attention core's tensors are: through the graph's FP8
/// quantisers (Q+u and Q+v, K, V, the position term, the scores, the
/// probabilities), or in fp16 where the graph quantises none of them, as the
/// package's 80 ms graph has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Core {
    Fp8,
    Fp16,
}

impl Core {
    /// The FP8 core's quantisers, as the runtime file names a layer's roles.
    pub const ROLES: [&str; 7] = ["q_u", "q_v", "k", "v", "p", "ac", "prob"];

    /// The core of a graph of `layers` layers whose layer quantises `role`
    /// where `has(layer, role)`: every role in every layer, or none in any.
    pub fn of(layers: usize, has: impl Fn(usize, &str) -> bool) -> Result<Self, String> {
        let first = Self::ROLES.iter().any(|r| has(0, r));
        for layer in 0..layers {
            if let Some(role) = Self::ROLES.iter().find(|r| has(layer, r) != first) {
                return Err(format!(
                    "layer {layer} {} the {role} quantiser that layer 0 {}: the core is FP8 in every layer or in none",
                    if first { "lacks" } else { "has" },
                    if first { "has" } else { "lacks" },
                ));
            }
        }
        Ok(if first { Self::Fp8 } else { Self::Fp16 })
    }

    /// Bytes of one K or V element in its ring.
    pub const fn kv_bytes(self) -> usize {
        match self {
            Self::Fp8 => 1,
            Self::Fp16 => 2,
        }
    }
}

/// layer.cu's softmax's frames a step, at most (its `static_assert`).
pub(crate) const MAX_FRAMES: usize = 96;
/// A block's static shared memory, which the attention core's arrays fill
/// (layer.cu's `static_assert`).
pub(crate) const CORE_SHARED: usize = 49_152;

/// Whether layer.cu takes `t` new frames a step behind `cached` frames of
/// attention cache, and the limit it passes where it does not: at most
/// MAX_FRAMES frames, cache and new together, and the core's arrays,
/// 4 T FRAMES + 3,072 T bytes, within CORE_SHARED.
pub(crate) fn fits(cached: usize, t: usize) -> Result<(), String> {
    let frames = cached + t;
    if frames > MAX_FRAMES {
        return Err(format!(
            "{frames} frames a step, the cache's {cached} and {t} new, where layer.cu's softmax takes at most {MAX_FRAMES}"
        ));
    }
    let bytes = core_shared(frames, t);
    if bytes > CORE_SHARED {
        return Err(format!(
            "{bytes} bytes of the attention core's shared memory at {frames} frames, {t} of them new, where a block takes at most {CORE_SHARED}"
        ));
    }
    Ok(())
}

/// The attention core's static shared bytes, as layer.cu declares them:
/// `score[T][FRAMES]`, `part[4][T][DK]`, `qu[T][DK]` and `qv[T][DK]`, floats.
pub(crate) const fn core_shared(frames: usize, t: usize) -> usize {
    4 * (t * frames + 4 * t * DK + 2 * t * DK)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// New encoder frames a step.
    pub t: usize,
    /// Encoder frames of attention cache, the release's `sliding_window - 1`.
    pub cached: usize,
    pub core: Core,
}

impl Shape {
    /// The lookahead of right context `right`, the package's `right`,
    /// behind `cached` frames of attention cache, its core FP8.
    pub const fn of_right(right: usize, cached: usize) -> Self {
        Self {
            t: right + 1,
            cached,
            core: Core::Fp8,
        }
    }

    pub const fn with_core(self, core: Core) -> Self {
        Self { core, ..self }
    }

    /// The lookahead in ms: an encoder frame is 80 ms, the 10 ms hop
    /// subsampled 8 times.
    pub const fn ms(self) -> u32 {
        80 * self.t as u32
    }

    /// Attention's frames a step: the cache's and the new.
    pub const fn frames(self) -> usize {
        self.cached + self.t
    }

    /// The position encoding's 2 FRAMES - 1 rows, padded to a multiple of
    /// 16 for its product.
    pub const fn pos_rows(self) -> usize {
        (2 * self.frames() - 1).next_multiple_of(16)
    }

    /// The position table's rows a head the attention core reads: query
    /// frame t and slot p read row p + T - 1 - t.
    pub const fn pos_table_rows(self) -> usize {
        self.frames() + self.t - 1
    }

    /// A layer's convolution ring: its cache's frames and a step's.
    pub const fn conv_slots(self) -> usize {
        CONV_CACHE + self.t
    }

    /// The `#define`s layer.cu and state.cu take the lookahead from, then a
    /// `#line` so NVRTC's line numbers are the file's.
    pub fn header(self) -> String {
        format!(
            "#define FRAMES {}\n#define CACHED {}\n#define T {}\n#define CONV_SLOTS {}\n#line 1\n",
            self.frames(),
            self.cached,
            self.t,
            self.conv_slots()
        )
    }

    /// `src` with the header in front.
    pub fn source(self, src: &str) -> String {
        format!("{}{src}", self.header())
    }
}

#[cfg(test)]
mod tests;
