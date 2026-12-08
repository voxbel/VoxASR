//! Many isolator streams in one step:
//! the rows of the state slabs, and each step's lanes. A step runs every stream with new frames: each one's main
//! lane, and, for those in a crossfade, its second lane, as rows of one batch; each lane's age, the blend's weights,
//! and the streams whose second lane starts (its Mamba state copied from the main lane's) or whose window ends (the
//! swap) follow each stream's own schedule (`stream::at`).

use super::run::{Blend, LaneRef, StreamRef};
use super::stream::{FADE_SLOTS, MAIN_SLOTS, MOST_FRAMES, at};
use super::{HOP, N_FFT};

/// The rows of a slab: each stream holds one from its join to its leave.
#[derive(Debug, Clone)]
pub struct Rows {
    used: Vec<bool>,
}

impl Rows {
    pub fn new(capacity: usize) -> Self {
        Self {
            used: vec![false; capacity],
        }
    }

    /// The lowest free row, now held; None when every row is.
    pub fn take(&mut self) -> Option<usize> {
        let r = self.used.iter().position(|u| !u)?;
        self.used[r] = true;
        Some(r)
    }

    /// Frees `row` for reuse; false if it was not held.
    pub fn free(&mut self, row: usize) -> bool {
        match self.used.get_mut(row) {
            Some(u) if *u => {
                *u = false;
                true
            }
            _ => false,
        }
    }

    pub fn held(&self) -> usize {
        self.used.iter().filter(|u| **u).count()
    }
}

/// A stream in a step: its slab row and the step's first frame, counted from the stream's own first frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    pub row: usize,
    pub first: u64,
}

/// One lane of a step: the step's stream it belongs to (its index in the members), its slab row, whether it is
/// the second lane, and its age at the step's first frame (its rotary position and its history slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lane {
    pub member: usize,
    pub row: usize,
    pub second: bool,
    pub age: usize,
}

/// A step of `count` frames (at most MOST_FRAMES) for every member.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The members' main lanes in order, then the second lanes of those in a crossfade, in the members' order.
    pub lanes: Vec<Lane>,
    /// For each member in a crossfade: its main lane's and second lane's indices in `lanes`, and the second lane's
    /// weight at each of the step's frames (0 past `count`).
    pub blends: Vec<(usize, usize, [f32; MOST_FRAMES])>,
    /// Rows whose second lane starts this step: its Mamba states are copied from the main lane's before it.
    pub starts: Vec<usize>,
    /// Rows whose window ends with this step: the swap runs after it.
    pub swaps: Vec<usize>,
}

/// The step of `members`, each `count` frames (at most MOST_FRAMES) from its own first frame, with the package's windows
/// or (`windows` false) plain streams.
pub fn plan(members: &[Member], count: usize, windows: bool) -> Plan {
    let mut lanes = Vec::with_capacity(2 * members.len());
    for (i, m) in members.iter().enumerate() {
        lanes.push(Lane {
            member: i,
            row: m.row,
            second: false,
            age: at(m.first, windows).main_age,
        });
    }
    let (mut blends, mut starts, mut swaps) = (Vec::new(), Vec::new(), Vec::new());
    for (i, m) in members.iter().enumerate() {
        let a = at(m.first, windows);
        if let Some((age, _)) = a.second {
            let second = lanes.len();
            lanes.push(Lane {
                member: i,
                row: m.row,
                second: true,
                age,
            });
            let mut w = [0f32; MOST_FRAMES];
            for (f, wf) in w.iter_mut().enumerate().take(count) {
                *wf = at(m.first + f as u64, windows)
                    .second
                    .map_or(0.0, |(_, w)| w);
            }
            blends.push((i, second, w));
            if age == 0 {
                starts.push(m.row);
            }
        }
        if windows && at(m.first + count as u64 - 1, true).swap_after {
            swaps.push(m.row);
        }
    }
    Plan {
        lanes,
        blends,
        starts,
        swaps,
    }
}

/// Every step size a graphed batch of `capacity` rows stepping at most `frames` frames can run with a members'
/// bucket that `members` falls in: (frames, members' bucket, lanes' bucket) for each frames count and each lanes'
/// bucket its members reach, any of them in a crossfade (with `windows`) adding a second lane.
pub fn keys(
    capacity: usize,
    frames: usize,
    windows: bool,
    members: usize,
) -> Vec<(usize, usize, usize)> {
    let bm = bucket(members.min(capacity), capacity);
    let mut keys = std::collections::BTreeSet::new();
    for n in (1..=capacity).filter(|&n| bucket(n, capacity) == bm) {
        let most = if windows { 2 * n } else { n };
        for nl in n..=most {
            for count in 1..=frames {
                keys.insert((count, bm, bucket(nl, 2 * capacity)));
            }
        }
    }
    keys.into_iter().collect()
}

/// The smallest bucket that holds `n`: one, a multiple of the encoder's SPACING (backend.rs), or `most`.
pub fn bucket(n: usize, most: usize) -> usize {
    use crate::backend::SPACING;
    if n <= 1 {
        return n.min(most);
    }
    n.div_ceil(SPACING).saturating_mul(SPACING).min(most)
}

/// A step's tables as its kernels read them.
#[derive(Debug, Clone, PartialEq)]
pub struct Tables {
    /// Each member's analysis frames: its row, the step's frames, its first sample (the first frame's centre less
    /// half a window) and its samples so far.
    pub frames: Vec<StreamRef>,
    /// Each member's ring: its row and the step's first frame.
    pub ring: Vec<StreamRef>,
    pub lanes: Vec<LaneRef>,
    pub blends: Vec<Blend>,
}

/// The tables of the step `p` of `members` (each with its samples so far in `totals`), `count` frames, padded to
/// `bm` members and `bl` lanes: a padding member or lane reads and writes only the slabs' scratch row `scratch`
/// (its Mamba lane row 2 scratch), so the real rows' work is the unpadded step's.
pub fn tables(
    members: &[Member],
    totals: &[u64],
    p: &Plan,
    count: usize,
    scratch: usize,
    bm: usize,
    bl: usize,
) -> Tables {
    let (n, nl) = (members.len(), p.lanes.len());
    assert!(
        bm >= n && bl >= nl,
        "{n} members and {nl} lanes padded to {bm} and {bl}"
    );
    let at = |row: usize, first: i64, total: i64| StreamRef {
        row: row as i32,
        count: count as i32,
        first,
        total,
    };
    let pad_member = |v: &mut Vec<StreamRef>| v.resize(bm, at(scratch, 0, 0));
    let mut frames: Vec<StreamRef> = members
        .iter()
        .zip(totals)
        .map(|(me, &total)| {
            at(
                me.row,
                me.first as i64 * HOP as i64 - (N_FFT / 2) as i64,
                total as i64,
            )
        })
        .collect();
    pad_member(&mut frames);
    let mut ring: Vec<StreamRef> = members
        .iter()
        .map(|me| at(me.row, me.first as i64, 0))
        .collect();
    pad_member(&mut ring);
    let mut lanes: Vec<LaneRef> = p
        .lanes
        .iter()
        .map(|l| LaneRef {
            hist: l.row as i32,
            fade: i32::from(l.second),
            slots: if l.second { FADE_SLOTS } else { MAIN_SLOTS } as i32,
            first: l.age as i32,
            state: (2 * l.row + usize::from(l.second)) as i32,
            stream: l.member as i32,
        })
        .collect();
    // A padding lane takes a padding member's encoder output if there is one; it reads a real one's otherwise.
    lanes.resize(
        bl,
        LaneRef {
            hist: scratch as i32,
            fade: 0,
            slots: MAIN_SLOTS as i32,
            first: 0,
            state: 2 * scratch as i32,
            stream: if bm > n { n } else { 0 } as i32,
        },
    );
    let mut blends: Vec<Blend> = (0..n)
        .map(|i| Blend {
            main: i as i32,
            second: -1,
            w: [0.0; MOST_FRAMES],
        })
        .collect();
    for &(i, second, w) in &p.blends {
        blends[i] = Blend {
            main: i as i32,
            second: second as i32,
            w,
        };
    }
    // A padding member blends a padding lane if there is one, a real one otherwise; its output goes to the scratch
    // row's ring.
    blends.resize(
        bm,
        Blend {
            main: if bl > nl { nl } else { 0 } as i32,
            second: -1,
            w: [0.0; MOST_FRAMES],
        },
    );
    Tables {
        frames,
        ring,
        lanes,
        blends,
    }
}

#[cfg(test)]
mod tests;
