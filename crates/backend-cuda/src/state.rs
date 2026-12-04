//! The state slab: one row a stream, updated in
//! place. A row holds every layer's K and V rings (FRAMES slots of D, FP8 or
//! fp16 as the lookahead's core is)
//! and convolution ring (fp16, CONV_SLOTS slots of D), the lookahead's
//! (src/shape.rs), then the row's ring
//! heads and attention cache length, then greedy search's g, h and c (f32).
//! Lookahead groups share one row space, every row the largest group's
//! size, each group's layout inside it. Past the engine's rows sit each
//! group's scratch row, which its padding rows point at, then each group's
//! starting row, which a new stream's row is copied from whole.

#[cfg(test)]
use crate::Core;
use crate::{D, Shape};
/// Every part of a row starts on this, for the kernels' wide loads.
const ALIGN: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// One row of the slab, in bytes: at least `used`.
    pub row: usize,
    /// The bytes this layout's parts take, from the row's start.
    pub used: usize,
    pub layers: usize,
    /// Each layer's part of a row, in bytes: its K ring, then its V ring,
    /// then its convolution ring, at offsets 0, `v` and `conv`.
    pub layer: usize,
    pub v: usize,
    pub conv: usize,
    /// The ring head, the convolution ring's head and the attention cache's
    /// length, an i32 each.
    pub meta: usize,
    /// Greedy search's g [hidden], then h and c [pred_layers][hidden], f32.
    pub greedy: usize,
    pub hidden: usize,
    pub pred_layers: usize,
}

fn up(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

impl Layout {
    pub fn new(layers: usize, hidden: usize, pred_layers: usize, shape: Shape) -> Self {
        let ring = shape.frames() * D * shape.core.kv_bytes();
        let (v, conv) = (up(ring), up(ring) + up(ring));
        let layer = conv + up(shape.conv_slots() * D * 2);
        let meta = layers * layer;
        let greedy = meta + up(3 * 4);
        let row = greedy + up((1 + 2 * pred_layers) * hidden * 4);
        Self {
            row,
            used: row,
            layers,
            layer,
            v,
            conv,
            meta,
            greedy,
            hidden,
            pred_layers,
        }
    }

    pub fn h(&self, layer: usize) -> usize {
        self.greedy + (1 + layer) * self.hidden * 4
    }

    pub fn c(&self, layer: usize) -> usize {
        self.greedy + (1 + self.pred_layers + layer) * self.hidden * 4
    }

    /// This layout in a slab whose rows are `row` bytes, at least its own.
    pub fn within(self, row: usize) -> Self {
        assert!(
            row >= self.used,
            "a row of {row} bytes holds no layout of {}",
            self.used
        );
        Self { row, ..self }
    }
}

/// The rows of several lookahead groups in one row space: `rows` engine rows
/// of the largest group's size, then each group's scratch row, then each
/// group's starting row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slab {
    /// One row, in bytes.
    pub row: usize,
    pub rows: usize,
    /// Each group's layout, every one at `row`.
    pub layouts: Vec<Layout>,
}

impl Slab {
    /// `rows` engine rows for groups of `layouts`, in the groups' order.
    pub fn new(rows: usize, layouts: &[Layout]) -> Self {
        let row = layouts.iter().map(|l| l.used).max().expect("a group");
        Self {
            row,
            rows,
            layouts: layouts.iter().map(|l| l.within(row)).collect(),
        }
    }

    /// The group whose rows set the row size: the first of the largest.
    pub fn widest(&self) -> usize {
        self.layouts
            .iter()
            .position(|l| l.used == self.row)
            .expect("a group sets the row")
    }

    /// Group `group`'s scratch row, which its padding rows point at.
    pub fn scratch(&self, group: usize) -> usize {
        self.rows + group
    }

    /// Group `group`'s starting row, which its new streams' rows copy whole.
    pub fn start(&self, group: usize) -> usize {
        self.rows + self.layouts.len() + group
    }

    pub fn bytes(&self) -> u64 {
        self.bytes_of(self.rows)
    }

    /// The slab's bytes for `rows` engine rows and the groups' own.
    pub fn bytes_of(&self, rows: usize) -> u64 {
        (rows + 2 * self.layouts.len()) as u64 * self.row as u64
    }

    /// The most engine rows whose slab fits in `free` bytes.
    pub fn rows_that_fit(&self, free: u64) -> usize {
        (free / self.row as u64).saturating_sub(2 * self.layouts.len() as u64) as usize
    }
}

#[cfg(test)]
mod tests;
