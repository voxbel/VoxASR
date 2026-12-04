//! Where each slot's state lives between steps, and how a step reads and
//! writes it without copying.
//!
//! The engine keeps two sets of state rows. A slot's state is in one row,
//! in one of the two sets. A run steps a contiguous range of rows: it reads
//! set `read` and writes set `1 - read`, so each member's state moves to
//! the other set and stays in its row. Rows in the range that are not
//! members are holes, which get silence and whose outputs are discarded: a
//! hole is a free row, or the row of a slot whose state is in set `read`,
//! so the write lands on that slot's stale set. A run computes every row it
//! spans, so a hole costs a step's work for a row each time it is stepped.
//!
//! A step is packed into one run of exactly its members:
//! the block that needs the fewest copies, a copy being a member outside it
//! or in the set it does not read, or a stray inside it (a slot that last
//! stepped with the step's members, as a window a tick late leaves it),
//! which moves to a free row outside first. A step wider than a run, or one
//! for which every block holds another group's row or lacks free rows
//! outside it for its moves, spans gaps instead: it
//! attaches the others to its largest run, copying each into a free row
//! beside or inside it; failing that it moves the whole step into free rows.
//! A slot that has just been reset gets its row at its first step, where the
//! starting state is written in place of a copy.
//!
//! A backend that takes its members as row indices (`BackendSpec::by_index`)
//! keeps one set and has no use for a block: for it nothing moves. A slot
//! takes the lowest free row at its first step and keeps it until it is
//! released, and a step is one run of its members' rows, wherever they are,
//! with no copies and no starting states but new streams'.

use std::cmp::Reverse;

/// Why a step could not be planned.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error("slot {0} is in the step twice")]
    Twice(usize),
    #[error("slot {slot} is past the layout's {slots} slots")]
    OutOfRange { slot: usize, slots: usize },
    /// A bug: with as many rows as slots, every new stream has one.
    #[error("no free row for a new stream")]
    NoFreeRow,
}

/// For a backend that takes row indices a step is one run: `start` is 0,
/// `len` its members' count, `read` 0, and it writes set 0 in place.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    pub start: usize,
    pub len: usize,
    /// The set the run reads; it writes the other.
    pub read: usize,
    /// For each member, its position in the step and its row.
    pub members: Vec<(usize, usize)>,
    /// State to copy into set `read` before the run: source row, source set, row.
    pub copies: Vec<(usize, usize, usize)>,
    /// Rows whose set `read` gets a new stream's starting state before the run.
    pub inits: Vec<usize>,
}

/// Slots a plan moves out of a run's way: slot, row, set.
type Moves = Vec<(usize, usize, usize)>;

#[derive(Clone)]
pub struct Layout {
    row_of: Vec<Option<usize>>,
    owner: Vec<Option<usize>>,
    /// Per owned row, the set holding its owner's state.
    set: Vec<usize>,
    max_span: usize,
    /// The most free rows a run spans between two members.
    gap: usize,
    /// Per slot, the plan it last stepped in, counting from 1.
    last: Vec<u64>,
    plans: u64,
    /// The backend takes row indices: no row moves, and every state is in
    /// set 0.
    by_index: bool,
    /// Off, every step spans gaps as it did before packing: the probe
    /// compares the two.
    #[cfg(test)]
    packing: bool,
}

impl Layout {
    pub fn new(slots: usize, rows: usize, max_span: usize) -> Self {
        assert!(rows >= slots && max_span > 0);
        Self {
            row_of: vec![None; slots],
            owner: vec![None; rows],
            set: vec![0; rows],
            max_span,
            gap: 8,
            last: vec![0; slots],
            plans: 0,
            by_index: false,
            #[cfg(test)]
            packing: true,
        }
    }

    /// The layout for a backend that takes its members as row indices.
    pub fn by_index(slots: usize, rows: usize) -> Self {
        Self {
            by_index: true,
            ..Self::new(slots, rows, rows.max(1))
        }
    }

    /// The slot starts a new stream: its old row, if any, is free, and it
    /// gets a row at its first step.
    pub fn reset(&mut self, slot: usize) {
        self.release(slot);
    }

    pub fn release(&mut self, slot: usize) {
        if let Some(row) = self.row_of[slot].take() {
            self.owner[row] = None;
        }
    }

    /// Where `slot`'s state is: row and set, once it has stepped.
    #[cfg(test)]
    pub fn place(&self, slot: usize) -> Option<(usize, usize)> {
        self.row_of[slot].map(|r| (r, self.set[r]))
    }

    /// Runs for one step over `slots`, in no particular order, and the
    /// layout as it will be once they have run. A refused step changes
    /// nothing.
    pub fn plan(&mut self, slots: &[usize]) -> Result<Vec<Run>, PlanError> {
        let b = slots.len();
        let mut seen = vec![false; self.row_of.len()];
        for &s in slots {
            if s >= self.row_of.len() {
                return Err(PlanError::OutOfRange {
                    slot: s,
                    slots: self.row_of.len(),
                });
            }
            if seen[s] {
                return Err(PlanError::Twice(s));
            }
            seen[s] = true;
        }
        if self.by_index {
            return self.where_they_are(slots);
        }
        #[cfg(test)]
        let packing = self.packing;
        #[cfg(not(test))]
        let packing = true;
        if packing && let Some((run, moved)) = self.pack(slots, &seen) {
            return Ok(self.commit(slots, vec![run], &moved));
        }
        let member_row = |row: usize| self.owner[row].is_some_and(|o| seen[o]);
        let mut placed: Vec<(usize, usize)> = vec![];
        let mut fresh: Vec<usize> = vec![];
        for (pos, &s) in slots.iter().enumerate() {
            match self.row_of[s] {
                Some(r) => placed.push((pos, r)),
                None => fresh.push(pos),
            }
        }
        placed.sort_by_key(|&(_, r)| r);

        // Maximal runs of placed members: one set, bridged only by holes.
        let mut runs: Vec<Vec<(usize, usize)>> = vec![];
        for &(pos, row) in &placed {
            let s = self.set[row];
            let joins = runs.last().is_some_and(|run: &Vec<(usize, usize)>| {
                let (first, last) = (run[0].1, run.last().unwrap().1);
                self.set[last] == s
                    && row - last - 1 <= self.gap
                    && row - first < self.max_span
                    && (last + 1..row)
                        .all(|h| !member_row(h) && self.owner[h].is_none_or(|_| self.set[h] == s))
            });
            if joins {
                runs.last_mut().unwrap().push((pos, row));
            } else {
                runs.push(vec![(pos, row)]);
            }
        }
        runs.sort_by_key(|r| std::cmp::Reverse(r.len()));

        let mut taken = vec![false; self.owner.len()];
        let mut out = vec![];
        if runs.is_empty() {
            // Every member is new: blocks of free rows.
            for chunk in fresh.chunks(self.max_span) {
                let n = chunk.len();
                match self.free_block(n, &taken) {
                    Some(start) => {
                        (start..start + n).for_each(|r| taken[r] = true);
                        let rows: Vec<usize> = (start..start + n).collect();
                        out.push(Run {
                            start,
                            len: n,
                            read: 0,
                            members: chunk.iter().copied().zip(rows.iter().copied()).collect(),
                            copies: vec![],
                            inits: rows,
                        });
                    }
                    None => {
                        for &pos in chunk {
                            let row = self.free_block(1, &taken).ok_or(PlanError::NoFreeRow)?;
                            taken[row] = true;
                            out.push(Run {
                                start: row,
                                len: 1,
                                read: 0,
                                members: vec![(pos, row)],
                                copies: vec![],
                                inits: vec![row],
                            });
                        }
                    }
                }
            }
            return Ok(self.commit(slots, out, &[]));
        }

        // Attach the others to the largest run: free holes inside it first,
        // then free rows past either end.
        let main = runs[0].clone();
        let read = self.set[main[0].1];
        let (mut lo, mut hi) = (main[0].1, main.last().unwrap().1);
        let mut candidates: Vec<usize> = (lo..=hi).filter(|&r| self.owner[r].is_none()).collect();
        candidates.reverse();
        let mut next_free =
            |lo: &mut usize, hi: &mut usize, taken: &mut Vec<bool>| -> Option<usize> {
                while let Some(r) = candidates.pop() {
                    if !taken[r] {
                        taken[r] = true;
                        return Some(r);
                    }
                }
                if *hi + 1 < self.owner.len()
                    && self.owner[*hi + 1].is_none()
                    && !taken[*hi + 1]
                    && *hi + 1 - *lo < self.max_span
                {
                    *hi += 1;
                    taken[*hi] = true;
                    return Some(*hi);
                }
                if *lo > 0
                    && self.owner[*lo - 1].is_none()
                    && !taken[*lo - 1]
                    && *hi - (*lo - 1) < self.max_span
                {
                    *lo -= 1;
                    taken[*lo] = true;
                    return Some(*lo);
                }
                None
            };
        let mut run = Run {
            start: 0,
            len: 0,
            read,
            members: main.clone(),
            copies: vec![],
            inits: vec![],
        };
        // A copied member's old row stays owned until commit, so copies may
        // take only the free rows the new streams do not need.
        let free = self.owner.iter().filter(|o| o.is_none()).count();
        let mut spare = free.saturating_sub(fresh.len());
        let mut left: Vec<Vec<(usize, usize)>> = vec![];
        for other in &runs[1..] {
            let mut rest = vec![];
            for &(pos, row) in other {
                let dst = if spare > 0 {
                    next_free(&mut lo, &mut hi, &mut taken)
                } else {
                    None
                };
                match dst {
                    Some(dst) => {
                        spare -= 1;
                        run.copies.push((row, self.set[row], dst));
                        run.members.push((pos, dst));
                    }
                    None => rest.push((pos, row)),
                }
            }
            if !rest.is_empty() {
                left.push(rest);
            }
        }
        let mut fresh_left = vec![];
        for &pos in &fresh {
            match next_free(&mut lo, &mut hi, &mut taken) {
                Some(dst) => {
                    run.inits.push(dst);
                    run.members.push((pos, dst));
                }
                None => fresh_left.push(pos),
            }
        }
        let unplaced = left.iter().map(Vec::len).sum::<usize>() + fresh_left.len();
        if unplaced > 0 {
            // No room beside the largest run: move the whole step into free rows.
            let none = vec![false; self.owner.len()];
            if let Some(start) = self.free_block(b, &none) {
                let mut moved = Run {
                    start,
                    len: b,
                    read: 0,
                    members: vec![],
                    copies: vec![],
                    inits: vec![],
                };
                for (pos, &s) in slots.iter().enumerate() {
                    let dst = start + pos;
                    match self.row_of[s] {
                        Some(r) => moved.copies.push((r, self.set[r], dst)),
                        None => moved.inits.push(dst),
                    }
                    moved.members.push((pos, dst));
                }
                out.push(moved);
                return Ok(self.commit(slots, out, &[]));
            }
        }
        run.start = lo;
        run.len = hi - lo + 1;
        out.push(run);
        // What could not be attached: where it is if that is one run, else
        // gathered into free rows together, so the step costs two runs.
        let mut pieces: Vec<Vec<(usize, usize)>> = vec![];
        for rest in left {
            let mut i = 0;
            while i < rest.len() {
                let mut j = i + 1;
                while j < rest.len()
                    && rest[j].1 == rest[j - 1].1 + 1
                    && self.set[rest[j].1] == self.set[rest[i].1]
                {
                    j += 1;
                }
                pieces.push(rest[i..j].to_vec());
                i = j;
            }
        }
        if pieces.len() + usize::from(!fresh_left.is_empty()) > 1
            && let Some(start) = self.free_block(unplaced, &taken)
        {
            let mut block = Run {
                start,
                len: unplaced,
                read: 0,
                members: vec![],
                copies: vec![],
                inits: vec![],
            };
            let mut dst = start;
            for &(pos, row) in pieces.iter().flatten() {
                block.copies.push((row, self.set[row], dst));
                block.members.push((pos, dst));
                dst += 1;
            }
            for &pos in &fresh_left {
                block.inits.push(dst);
                block.members.push((pos, dst));
                dst += 1;
            }
            out.push(block);
            return Ok(self.commit(slots, out, &[]));
        }
        for piece in pieces {
            let (start, end) = (piece[0].1, piece.last().unwrap().1);
            out.push(Run {
                start,
                len: end - start + 1,
                read: self.set[start],
                members: piece,
                copies: vec![],
                inits: vec![],
            });
        }
        for pos in fresh_left {
            let row = match self.free_block(1, &taken) {
                Some(r) => r,
                None => return Err(PlanError::NoFreeRow),
            };
            taken[row] = true;
            out.push(Run {
                start: row,
                len: 1,
                read: 0,
                members: vec![(pos, row)],
                copies: vec![],
                inits: vec![row],
            });
        }
        Ok(self.commit(slots, out, &[]))
    }

    /// The step for a backend that takes row indices: one run of every slot
    /// where its row is, a slot without one at the lowest free row.
    fn where_they_are(&mut self, slots: &[usize]) -> Result<Vec<Run>, PlanError> {
        let mut run = Run {
            start: 0,
            len: slots.len(),
            read: 0,
            members: Vec::with_capacity(slots.len()),
            copies: vec![],
            inits: vec![],
        };
        // Rows below this are owned or taken by this plan.
        let mut free = 0;
        for (pos, &s) in slots.iter().enumerate() {
            let row = match self.row_of[s] {
                Some(row) => row,
                None => {
                    while self.owner.get(free).is_some_and(Option::is_some) {
                        free += 1;
                    }
                    if free == self.owner.len() {
                        return Err(PlanError::NoFreeRow);
                    }
                    run.inits.push(free);
                    free += 1;
                    free - 1
                }
            };
            run.members.push((pos, row));
        }
        Ok(self.commit(slots, vec![run], &[]))
    }

    /// One run of exactly the step's rows, and the slots it moves out of
    /// its way (slot, row, set): the block, reading either set, that needs
    /// the fewest copies. Only the step's strays may be moved: slots that
    /// last stepped in the plan most of its members last stepped in, as a
    /// window a tick late leaves its row among its group's. Moving another
    /// group's row would make that group take it back at its next step, and
    /// the two would trade it from then on. Ties go to the block with free
    /// rows on both sides, up to an eighth of its size each, then to the
    /// lower start: a group sits that far from the next, with room for a
    /// late window or a new stream, and closer where rows are short. None
    /// if the step is wider than a run, or every block holds another
    /// group's row or lacks free rows outside it for its moves.
    fn pack(&self, slots: &[usize], seen: &[bool]) -> Option<(Run, Moves)> {
        let (k, rows) = (slots.len(), self.owner.len());
        if k == 0 || k > self.max_span || k > rows {
            return None;
        }
        let free = |r: usize| self.owner[r].is_none();
        let mut stamps: Vec<u64> = slots
            .iter()
            .filter(|&&s| self.row_of[s].is_some())
            .map(|&s| self.last[s])
            .collect();
        let placed = stamps.len();
        stamps.sort_unstable();
        // The most common, the latest of equals.
        let group = stamps
            .chunk_by(|a, b| a == b)
            .max_by_key(|c| (c.len(), c[0]))
            .map(|c| c[0]);
        let other = |r: usize| self.owner[r].is_some_and(|o| !seen[o]);
        let stray =
            |r: usize| other(r) && self.owner[r].is_some_and(|o| Some(self.last[o]) == group);
        let blocked = |r: usize| usize::from(other(r) && !stray(r));
        let free_rows = (0..rows).filter(|&r| free(r)).count();
        // Free rows running down from row r - 1, and up from row r.
        let mut below = vec![0; rows + 1];
        let mut above = vec![0; rows + 1];
        for r in 0..rows {
            below[r + 1] = if free(r) { below[r] + 1 } else { 0 };
        }
        for r in (0..rows).rev() {
            above[r] = if free(r) { above[r + 1] + 1 } else { 0 };
        }
        let margin = k.div_ceil(8);
        // Copies, room on both sides (more first), start.
        type Key = (usize, Reverse<usize>, usize);
        let mut best: Option<(Key, usize, usize)> = None;
        for read in 0..2 {
            let in_place = |r: usize| usize::from(!free(r) && !other(r) && self.set[r] == read);
            let (mut here, mut strays, mut held, mut free_in) = (0, 0, 0, 0);
            for r in 0..k {
                here += in_place(r);
                strays += usize::from(stray(r));
                held += blocked(r);
                free_in += usize::from(free(r));
            }
            for start in 0..=rows - k {
                if start > 0 {
                    let (gone, new) = (start - 1, start + k - 1);
                    here = here + in_place(new) - in_place(gone);
                    strays = strays + usize::from(stray(new)) - usize::from(stray(gone));
                    held = held + blocked(new) - blocked(gone);
                    free_in = free_in + usize::from(free(new)) - usize::from(free(gone));
                }
                if held > 0 || free_rows - free_in < strays {
                    continue;
                }
                let (b, a) = (below[start], above[start + k]);
                let key = (
                    placed - here + strays,
                    Reverse(b.min(margin) + a.min(margin)),
                    start,
                );
                if best.as_ref().is_none_or(|(k, ..)| key < *k) {
                    best = Some((key, start, read));
                }
            }
        }
        let (_, start, read) = best?;
        let block = start..start + k;

        // Other slots out first, each to the nearest free row outside, so
        // the copies that fill their rows come after the copies that read them.
        let mut copies = vec![];
        let mut moved = vec![];
        let (mut down, mut up) = (start, start + k);
        let mut nearest_free = || -> usize {
            while down > 0 && !free(down - 1) {
                down -= 1;
            }
            while up < rows && !free(up) {
                up += 1;
            }
            let below = (down > 0).then(|| start - (down - 1));
            let above = (up < rows).then(|| up + 1 - (start + k));
            match (below, above) {
                (Some(b), Some(a)) if b < a => {
                    down -= 1;
                    down
                }
                (_, Some(_)) => {
                    up += 1;
                    up - 1
                }
                (Some(_), None) => {
                    down -= 1;
                    down
                }
                (None, None) => unreachable!("counted: free rows outside the block for every move"),
            }
        };
        let mut fill: Vec<usize> = vec![];
        for r in block.clone() {
            if let Some(o) = self.owner[r] {
                if !seen[o] {
                    let dst = nearest_free();
                    copies.push((r, self.set[r], dst));
                    moved.push((o, dst, read));
                    fill.push(r);
                }
            } else {
                fill.push(r);
            }
        }
        let mut fill = fill.into_iter();
        let mut members = Vec::with_capacity(k);
        let mut inits = vec![];
        let mut fresh = vec![];
        for (pos, &s) in slots.iter().enumerate() {
            match self.row_of[s] {
                Some(r) if block.contains(&r) => {
                    if self.set[r] != read {
                        copies.push((r, self.set[r], r));
                    }
                    members.push((pos, r));
                }
                Some(r) => {
                    let dst = fill
                        .next()
                        .expect("a row in the block for each member outside it");
                    copies.push((r, self.set[r], dst));
                    members.push((pos, dst));
                }
                None => fresh.push(pos),
            }
        }
        for pos in fresh {
            let dst = fill.next().expect("a row in the block for each new stream");
            inits.push(dst);
            members.push((pos, dst));
        }
        let run = Run {
            start,
            len: k,
            read,
            members,
            copies,
            inits,
        };
        Some((run, moved))
    }

    /// The first `n` free rows in a row, not taken by this plan.
    fn free_block(&self, n: usize, taken: &[bool]) -> Option<usize> {
        if n == 0 || n > self.max_span {
            return None;
        }
        let mut run = 0;
        for (r, (owner, &t)) in self.owner.iter().zip(taken).enumerate() {
            if owner.is_none() && !t {
                run += 1;
                if run == n {
                    return Some(r + 1 - n);
                }
            } else {
                run = 0;
            }
        }
        None
    }

    /// Slots moved out of a run's way take their new rows; then the layout
    /// takes the runs' places.
    fn commit(
        &mut self,
        slots: &[usize],
        runs: Vec<Run>,
        moved: &[(usize, usize, usize)],
    ) -> Vec<Run> {
        for &(s, dst, set) in moved {
            let old = self.row_of[s].replace(dst).expect("a moved slot has a row");
            self.owner[old] = None;
            self.owner[dst] = Some(s);
            self.set[dst] = set;
        }
        for run in &runs {
            for &(pos, row) in &run.members {
                let s = slots[pos];
                if let Some(old) = self.row_of[s]
                    && old != row
                    && self.owner[old] == Some(s)
                {
                    self.owner[old] = None;
                }
                self.row_of[s] = Some(row);
                self.owner[row] = Some(s);
                self.set[row] = if self.by_index { 0 } else { 1 - run.read };
                self.last[s] = self.plans + 1;
            }
        }
        self.plans += 1;
        runs
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    /// What each row of each set holds: a new stream's starting state, a
    /// slot's state at a version, or nothing anyone may read.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Cell {
        Start,
        State(usize, u64),
        Garbage,
    }

    /// Two sets of rows, stepped by runs as the engine steps them; it
    /// checks every member reads its own latest state.
    struct Memory {
        max_span: usize,
        cells: [Vec<Cell>; 2],
        version: Vec<u64>,
        copied: usize,
        runs: usize,
        holes: usize,
    }

    impl Memory {
        fn new(rows: usize, slots: usize, max_span: usize) -> Self {
            Self {
                max_span,
                cells: [vec![Cell::Garbage; rows], vec![Cell::Garbage; rows]],
                version: vec![0; slots],
                copied: 0,
                runs: 0,
                holes: 0,
            }
        }

        fn reset(&mut self, slot: usize) {
            self.version[slot] = 0;
        }

        fn latest(&self, slot: usize) -> Cell {
            match self.version[slot] {
                0 => Cell::Start,
                v => Cell::State(slot, v),
            }
        }

        fn step(&mut self, slots: &[usize], runs: &[Run]) {
            let mut stepped = vec![0; slots.len()];
            for run in runs {
                assert!(
                    run.len <= self.max_span,
                    "a run of {} rows past {}",
                    run.len,
                    self.max_span
                );
                self.runs += 1;
                for &(src, sset, dst) in &run.copies {
                    self.cells[run.read][dst] = self.cells[sset][src];
                    self.copied += 1;
                }
                let members: std::collections::HashMap<usize, usize> =
                    run.members.iter().map(|&(p, r)| (r, p)).collect();
                for &row in &run.inits {
                    let s = slots[members[&row]];
                    assert_eq!(
                        self.latest(s),
                        Cell::Start,
                        "slot {s} starts afresh only after a reset"
                    );
                    self.cells[run.read][row] = Cell::Start;
                }
                for row in run.start..run.start + run.len {
                    match members.get(&row) {
                        Some(&pos) => {
                            let s = slots[pos];
                            assert!(
                                self.cells[run.read][row] == self.latest(s),
                                "slot {s} at row {row} reads {:?}, not {:?}",
                                self.cells[run.read][row],
                                self.latest(s)
                            );
                            self.version[s] += 1;
                            self.cells[1 - run.read][row] = Cell::State(s, self.version[s]);
                            stepped[pos] += 1;
                        }
                        None => {
                            self.holes += 1;
                            self.cells[1 - run.read][row] = Cell::Garbage;
                        }
                    }
                }
            }
            assert!(
                stepped.iter().all(|&n| n == 1),
                "every member steps once: {stepped:?}"
            );
        }

        /// Every live slot's state is where the layout says, unharmed.
        fn check(&self, layout: &Layout, live: &[usize]) {
            for &s in live {
                if let Some((row, set)) = layout.place(s) {
                    assert_eq!(
                        self.cells[set][row],
                        Cell::State(s, self.version[s]),
                        "slot {s} at row {row}, set {set}"
                    );
                }
            }
        }
    }

    /// xorshift64*.
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) % n.max(1)
        }
    }

    #[test]
    fn lockstep_runs_in_place_after_the_first_step() {
        let (slots, rows) = (64, 80);
        let mut l = Layout::new(slots, rows, 64);
        let mut m = Memory::new(rows, slots, l.max_span);
        let all: Vec<usize> = (0..slots).collect();
        all.iter().for_each(|&s| l.reset(s));
        for k in 0..20 {
            let runs = l.plan(&all).unwrap();
            m.step(&all, &runs);
            m.check(&l, &all);
            assert_eq!(runs.len(), 1, "step {k}");
        }
        assert_eq!((m.copied, m.holes), (0, 0));
    }

    #[test]
    fn phase_groups_run_in_place_once_placed() {
        let (slots, rows, buckets) = (96, 120, 8);
        let mut l = Layout::new(slots, rows, 96);
        let mut m = Memory::new(rows, slots, l.max_span);
        let groups: Vec<Vec<usize>> = (0..buckets)
            .map(|b| (0..slots).filter(|s| s % buckets == b).collect())
            .collect();
        (0..slots).for_each(|s| l.reset(s));
        for round in 0..30 {
            for g in &groups {
                let runs = l.plan(g).unwrap();
                m.step(g, &runs);
                assert_eq!(runs.len(), 1, "round {round}");
            }
            m.check(&l, &(0..slots).collect::<Vec<_>>());
        }
        assert_eq!(m.copied, 0, "placed at their first step, never moved");
    }

    #[test]
    fn a_stream_that_ends_leaves_a_gap_its_group_closes_with_one_copy() {
        let (slots, rows) = (16, 24);
        let mut l = Layout::new(slots, rows, 16);
        let mut m = Memory::new(rows, slots, l.max_span);
        let mut g: Vec<usize> = (0..8).collect();
        g.iter().for_each(|&s| l.reset(s));
        for _ in 0..3 {
            let runs = l.plan(&g).unwrap();
            m.step(&g, &runs);
        }
        l.release(3);
        g.retain(|&s| s != 3);
        let runs = l.plan(&g).unwrap();
        m.step(&g, &runs);
        m.check(&l, &g);
        assert_eq!(
            (runs.len(), m.copied, runs[0].len, m.holes),
            (1, 1, 7, 0),
            "seven members in seven rows: one copied into the gap"
        );
    }

    #[test]
    fn a_stream_that_slips_a_tick_costs_a_few_copies_and_no_holes() {
        let (slots, rows) = (32, 40);
        let mut l = Layout::new(slots, rows, 32);
        let mut m = Memory::new(rows, slots, l.max_span);
        let a: Vec<usize> = (0..16).collect();
        let b: Vec<usize> = (16..32).collect();
        (0..32).for_each(|s| l.reset(s));
        for _ in 0..2 {
            for g in [&a, &b] {
                let runs = l.plan(g).unwrap();
                m.step(g, &runs);
            }
        }
        let placed = m.copied;
        // Slot 5's chunk is late: it misses a's tick and steps with b's.
        let a_less: Vec<usize> = a.iter().copied().filter(|&s| s != 5).collect();
        let b_more: Vec<usize> = b.iter().copied().chain([5]).collect();
        for g in [&a_less, &b_more, &a, &b] {
            let runs = l.plan(g).unwrap();
            m.step(g, &runs);
            m.check(&l, &(0..32).collect::<Vec<_>>());
        }
        // Moved out of a's block, the gap it leaves filled, into b's run and
        // back to a's: a few rows, never a whole group.
        let copied = m.copied - placed;
        assert!(copied <= 4, "{copied} rows copied");
        assert_eq!(m.holes, 0, "hole rows computed");
    }

    #[test]
    fn a_stream_that_changes_phase_moves_once_to_its_new_group() {
        let (slots, rows) = (32, 48);
        let mut l = Layout::new(slots, rows, 32);
        let mut m = Memory::new(rows, slots, l.max_span);
        let a: Vec<usize> = (0..16).collect();
        let b: Vec<usize> = (16..32).collect();
        (0..32).for_each(|s| l.reset(s));
        for g in [&a, &b] {
            let runs = l.plan(g).unwrap();
            m.step(g, &runs);
        }
        let placed = m.copied;
        let a_less: Vec<usize> = a.iter().copied().filter(|&s| s != 5).collect();
        let b_more: Vec<usize> = b.iter().copied().chain([5]).collect();
        for _ in 0..10 {
            for g in [&a_less, &b_more] {
                let runs = l.plan(g).unwrap();
                m.step(g, &runs);
            }
        }
        m.check(&l, &(0..32).collect::<Vec<_>>());
        let copied = m.copied - placed;
        assert!(copied <= 3, "{copied} rows copied");
        assert_eq!(m.holes, 0, "hole rows computed");
        assert!(
            m.runs <= 2 + 20 + 2,
            "{} runs: the straggler should join a run, not run alone",
            m.runs
        );
    }

    #[test]
    fn streams_that_come_and_go_always_read_their_own_latest_state() {
        for seed in 1..40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (slots, buckets) = (48, 1 + rng.below(8) as usize);
            let rows = slots + rng.below(24) as usize;
            let mut l = Layout::new(slots, rows, 1 + rng.below(48) as usize + 8);
            let mut m = Memory::new(rows, slots, l.max_span);
            let mut bucket: Vec<Option<usize>> = vec![None; slots];
            for tick in 0..400 {
                // Streams join and leave; now and then one slips a tick.
                for s in 0..slots {
                    match bucket[s] {
                        None if rng.below(40) == 0 => {
                            l.reset(s);
                            m.reset(s);
                            bucket[s] = Some(rng.below(buckets as u64) as usize);
                        }
                        Some(_) if rng.below(60) == 0 => {
                            l.release(s);
                            bucket[s] = None;
                        }
                        _ => {}
                    }
                }
                let step: Vec<usize> = (0..slots)
                    .filter(|&s| {
                        bucket[s].is_some_and(|b| {
                            (b + usize::from(rng.below(20) == 0)) % buckets == tick % buckets
                        })
                    })
                    .collect();
                if step.is_empty() {
                    continue;
                }
                let runs = match l.plan(&step) {
                    Ok(r) => r,
                    Err(e) => panic!("seed {seed} tick {tick}: {e}"),
                };
                for r in &runs {
                    assert!(r.len >= r.members.len() && r.start + r.len <= rows);
                    assert!(
                        r.members
                            .iter()
                            .all(|&(_, row)| (r.start..r.start + r.len).contains(&row))
                    );
                }
                m.step(&step, &runs);
                let live: Vec<usize> = (0..slots).filter(|&s| bucket[s].is_some()).collect();
                m.check(&l, &live);
            }
        }
    }

    #[test]
    fn churn_on_phase_groups_packs_every_step_with_few_copies() {
        let mut rng = Rng(0x00c0_ffee);
        let (slots, rows, buckets) = (512, 640, 8);
        let mut l = Layout::new(slots, rows, 512);
        let mut m = Memory::new(rows, slots, l.max_span);
        let mut bucket: Vec<Option<usize>> = (0..slots).map(|s| Some(s % buckets)).collect();
        (0..slots).for_each(|s| l.reset(s));
        let (mut restarted, mut copies, mut placed) = (0, Vec::with_capacity(8000), 0);
        for tick in 0..8000 {
            // Copies from here on: the groups' first placement is done.
            if tick == 80 {
                (restarted, placed) = (0, m.copied);
            }
            // A stream of about five minutes on 20 ms ticks ends one time in
            // 15,000; a slot is refilled as soon as it frees.
            for s in 0..slots {
                if rng.below(15_000) == 0 {
                    l.release(s);
                    l.reset(s);
                    m.reset(s);
                    bucket[s] = Some(rng.below(buckets as u64) as usize);
                    restarted += 1;
                }
            }
            let step: Vec<usize> = (0..slots)
                .filter(|&s| bucket[s] == Some(tick % buckets))
                .collect();
            let before = m.copied;
            let runs = l.plan(&step).unwrap();
            m.step(&step, &runs);
            assert_eq!(
                (runs.len(), runs.iter().map(|r| r.len).sum::<usize>()),
                (1, step.len()),
                "tick {tick}: one run of exactly its members"
            );
            if tick >= 80 {
                copies.push(m.copied - before);
            }
        }
        m.check(&l, &(0..slots).collect::<Vec<_>>());
        let copied = m.copied - placed;
        copies.sort_unstable();
        let at = |q: usize| copies[(copies.len() - 1) * q / 100];
        let line = format!(
            "copies a step: p50 {}, p99 {}, max {}; {} in all for {restarted} streams restarted",
            at(50),
            at(99),
            copies[copies.len() - 1],
            copied
        );
        eprintln!("{line}");
        // A restart frees a row in one group and starts a stream in another:
        // the gap is closed by one copy, and room for the new stream may
        // move one other stream out of the way, which its own group then
        // takes back.
        assert!(copied <= 3 * restarted, "{line}");
        assert!(copies[copies.len() - 1] <= 8, "{line}");
        assert_eq!(m.holes, 0, "{line}");
    }

    #[test]
    fn late_windows_cost_copies_not_holes() {
        // 8 phases on 20 ms ticks, as at 160 ms; a window is stepped a tick
        // late one time in 50, and the stream's next window is on time.
        let (streams, rows, phases) = (256, 384, 8);
        let mut rng = Rng(0x5eed_1a7e);
        let mut l = Layout::new(streams, rows, rows);
        let mut m = Memory::new(rows, streams, rows);
        (0..streams).for_each(|s| l.reset(s));
        let (mut late, mut slipped): (Vec<usize>, usize) = (vec![], 0);
        for tick in 0..4000 {
            let mut step = std::mem::take(&mut late);
            for s in (0..streams).filter(|s| s % phases == tick % phases) {
                if rng.below(50) == 0 {
                    late.push(s);
                    slipped += 1;
                } else {
                    step.push(s);
                }
            }
            let runs = l.plan(&step).unwrap();
            m.step(&step, &runs);
            assert_eq!(
                (runs.len(), runs.iter().map(|r| r.len).sum::<usize>()),
                (1, step.len()),
                "tick {tick}: one run of exactly its members"
            );
        }
        m.check(&l, &(0..streams).collect::<Vec<_>>());
        eprintln!("{} rows copied for {slipped} late windows", m.copied);
        assert!(
            m.copied <= 4 * slipped,
            "{} rows copied for {slipped} late windows",
            m.copied
        );
    }

    /// The fewest copies any block of exactly `step`'s size needs, reading
    /// either set: a member outside it or in the other set, and a stray
    /// inside it (a slot not in the step that last stepped with most of its
    /// members), which must move to a free row outside it. None if every
    /// block holds another slot's row or lacks the free rows outside it for
    /// those moves. Brute force, to check the planner against.
    fn fewest_copies(l: &Layout, step: &[usize]) -> Option<usize> {
        let rows = l.owner.len();
        let b = step.len();
        let placed: Vec<usize> = step
            .iter()
            .copied()
            .filter(|&s| l.row_of[s].is_some())
            .collect();
        // The plan most placed members last stepped in, the latest of equals.
        let group = placed
            .iter()
            .map(|&s| l.last[s])
            .max_by_key(|&t| (placed.iter().filter(|&&s| l.last[s] == t).count(), t));
        let placed = placed.len();
        let mut best: Option<usize> = None;
        for read in 0..2 {
            for start in 0..=rows - b {
                let block = start..start + b;
                let (mut in_place, mut others, mut held) = (0, 0, 0);
                for r in block.clone() {
                    match l.owner[r] {
                        Some(o) if step.contains(&o) => in_place += usize::from(l.set[r] == read),
                        Some(o) if Some(l.last[o]) == group => others += 1,
                        Some(_) => held += 1,
                        None => {}
                    }
                }
                let free_outside = (0..rows)
                    .filter(|r| !block.contains(r) && l.owner[*r].is_none())
                    .count();
                if held == 0 && free_outside >= others {
                    let copies = placed - in_place + others;
                    best = Some(best.map_or(copies, |b| b.min(copies)));
                }
            }
        }
        best
    }

    #[test]
    fn a_step_packs_into_the_block_that_needs_the_fewest_copies() {
        let mut packed = 0;
        for seed in 1..80u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let (slots, buckets) = (24, 1 + rng.below(6) as usize);
            let rows = slots + rng.below(16) as usize;
            let mut l = Layout::new(slots, rows, rows);
            let mut m = Memory::new(rows, slots, rows);
            let mut bucket: Vec<Option<usize>> = vec![None; slots];
            for tick in 0..300 {
                for s in 0..slots {
                    match bucket[s] {
                        None if rng.below(30) == 0 => {
                            l.reset(s);
                            m.reset(s);
                            bucket[s] = Some(rng.below(buckets as u64) as usize);
                        }
                        Some(_) if rng.below(60) == 0 => {
                            l.release(s);
                            bucket[s] = None;
                        }
                        _ => {}
                    }
                }
                let step: Vec<usize> = (0..slots)
                    .filter(|&s| {
                        bucket[s].is_some_and(|b| {
                            (b + usize::from(rng.below(10) == 0)) % buckets == tick % buckets
                        })
                    })
                    .collect();
                if step.is_empty() {
                    continue;
                }
                let want = fewest_copies(&l, &step);
                let before = m.copied;
                let runs = l
                    .plan(&step)
                    .unwrap_or_else(|e| panic!("seed {seed} tick {tick}: {e}"));
                m.step(&step, &runs);
                if let Some(want) = want {
                    assert_eq!(
                        (runs.len(), runs[0].len, m.copied - before),
                        (1, step.len(), want),
                        "seed {seed} tick {tick}: one run of exactly its members, with the fewest copies"
                    );
                    packed += 1;
                }
                let live: Vec<usize> = (0..slots).filter(|&s| bucket[s].is_some()).collect();
                m.check(&l, &live);
            }
        }
        assert!(packed > 10_000, "{packed} steps had a block to pack into");
    }

    /// Slots from `first` on in `rows`, one a row, each in set 0, as if
    /// they had stepped there together in plan `plan`.
    fn occupy(
        l: &mut Layout,
        m: &mut Memory,
        first: usize,
        rows: std::ops::Range<usize>,
        plan: u64,
    ) {
        for (k, row) in rows.enumerate() {
            let s = first + k;
            l.row_of[s] = Some(row);
            l.owner[row] = Some(s);
            l.set[row] = 0;
            l.last[s] = plan;
            m.version[s] = 1;
            m.cells[0][row] = Cell::State(s, 1);
        }
        l.plans = l.plans.max(plan);
    }

    #[test]
    fn a_new_group_starts_with_room_on_both_sides_where_rows_allow() {
        let (slots, rows) = (48, 64);
        let mut l = Layout::new(slots, rows, rows);
        let mut m = Memory::new(rows, slots, rows);
        // Free: rows 4 to 19 (16) and 24 to 63 (40).
        occupy(&mut l, &mut m, 0, 0..4, 1);
        occupy(&mut l, &mut m, 4, 20..24, 2);
        let fresh: Vec<usize> = (24..40).collect();
        fresh.iter().for_each(|&s| l.reset(s));
        let runs = l.plan(&fresh).unwrap();
        m.step(&fresh, &runs);
        assert_eq!((runs.len(), runs[0].len, m.copied), (1, 16, 0));
        // Two free rows, an eighth of 16, on either side: the 16 free rows
        // fit it with none, so it goes to the 40, right after two of them.
        assert_eq!(runs[0].start, 26, "a block of 16 at {}", runs[0].start);

        // A group of 4 keeps one free row on either side: the lowest such
        // block, one row above slots 0 to 3.
        let fresh: Vec<usize> = (40..44).collect();
        fresh.iter().for_each(|&s| l.reset(s));
        let runs = l.plan(&fresh).unwrap();
        m.step(&fresh, &runs);
        assert_eq!((runs.len(), runs[0].len, runs[0].start), (1, 4, 5));
    }

    #[test]
    fn a_group_hemmed_in_by_another_moves_itself_not_the_others_row() {
        let (slots, rows) = (32, 40);
        let mut l = Layout::new(slots, rows, rows);
        let mut m = Memory::new(rows, slots, rows);
        occupy(&mut l, &mut m, 0, 0..8, 1);
        occupy(&mut l, &mut m, 8, 8..16, 2);
        let a: Vec<usize> = (0..8).chain([16]).collect();
        let b: Vec<usize> = (8..16).collect();
        l.reset(16);
        m.reset(16);
        for g in [&a, &b, &a, &b] {
            let runs = l.plan(g).unwrap();
            m.step(g, &runs);
            m.check(&l, &(0..17).collect::<Vec<_>>());
            assert_eq!(runs.len(), 1);
            assert!(
                b.iter().all(|&s| l.place(s).unwrap().0 == s),
                "b's rows stay b's"
            );
        }
        assert_eq!(m.holes, 0, "hole rows computed");
        assert_eq!(m.copied, 8, "a's eight rows, once");
    }

    #[test]
    fn a_stray_moves_to_the_nearest_free_row_below_or_above() {
        let (slots, rows) = (32, 40);
        let mut l = Layout::new(slots, rows, rows);
        let mut m = Memory::new(rows, slots, rows);
        // a: slots 0 to 9 in rows 10 to 19, slot 5 among them; b above it.
        occupy(&mut l, &mut m, 0, 10..20, 1);
        occupy(&mut l, &mut m, 10, 20..24, 2);
        let a_less: Vec<usize> = (0..10).filter(|&s| s != 5).collect();
        let runs = l.plan(&a_less).unwrap();
        m.step(&a_less, &runs);
        m.check(&l, &(0..14).collect::<Vec<_>>());
        assert_eq!((runs.len(), runs[0].start, runs[0].len), (1, 10, 9));
        // Row 9 is one below the block; the first free row above is 24.
        assert_eq!(
            l.place(5).unwrap().0,
            9,
            "slot 5 moved to the nearest free row"
        );
    }

    #[test]
    fn a_step_of_exactly_a_runs_width_packs_into_one_run() {
        let (slots, rows) = (16, 16);
        let mut l = Layout::new(slots, rows, 8);
        let mut m = Memory::new(rows, slots, 8);
        // Eight members in rows 0 to 3 and 5 to 8, a stray of theirs in row 4.
        occupy(&mut l, &mut m, 0, 0..4, 1);
        occupy(&mut l, &mut m, 8, 4..5, 1);
        occupy(&mut l, &mut m, 4, 5..9, 1);
        let step: Vec<usize> = (0..8).collect();
        let runs = l.plan(&step).unwrap();
        m.step(&step, &runs);
        m.check(&l, &(0..9).collect::<Vec<_>>());
        assert_eq!((runs.len(), runs[0].len, m.holes), (1, 8, 0));
    }

    #[test]
    fn another_groups_row_is_never_moved_even_when_no_block_is_left() {
        // Two groups placed by their own steps, side by side in rows that
        // leave no block of ten beside a's eight: a's step spans gaps
        // rather than take a row of b's.
        let (slots, rows) = (18, 18);
        let mut l = Layout::new(slots, rows, rows);
        let mut m = Memory::new(rows, slots, rows);
        let a: Vec<usize> = (0..8).collect();
        let b: Vec<usize> = (8..16).collect();
        (0..16).for_each(|s| l.reset(s));
        for g in [&a, &b, &a, &b] {
            let runs = l.plan(g).unwrap();
            m.step(g, &runs);
        }
        let b_rows: Vec<usize> = b.iter().map(|&s| l.place(s).unwrap().0).collect();
        let grown: Vec<usize> = a.iter().copied().chain([16, 17]).collect();
        l.reset(16);
        l.reset(17);
        m.reset(16);
        m.reset(17);
        let runs = l.plan(&grown).unwrap();
        m.step(&grown, &runs);
        m.check(&l, &(0..18).collect::<Vec<_>>());
        let now: Vec<usize> = b.iter().map(|&s| l.place(s).unwrap().0).collect();
        assert_eq!(now, b_rows, "b's rows stay b's");
    }

    #[test]
    fn a_step_too_wide_for_one_run_splits() {
        let mut l = Layout::new(10, 10, 4);
        let all: Vec<usize> = (0..10).collect();
        let mut m = Memory::new(10, 10, l.max_span);
        let runs = l.plan(&all).unwrap();
        m.step(&all, &runs);
        assert!(runs.iter().all(|r| r.len <= 4));
        for _ in 0..3 {
            let runs = l.plan(&all).unwrap();
            m.step(&all, &runs);
            m.check(&l, &all);
        }
    }

    enum Op {
        Reset(usize),
        Release(usize),
        Step(&'static [usize]),
    }

    /// The ops on a layout and the memory model; every step must plan.
    fn replay(slots: usize, rows: usize, ops: &[Op]) {
        let mut l = Layout::new(slots, rows, 64);
        let mut m = Memory::new(rows, slots, l.max_span);
        let mut live = vec![false; slots];
        for (k, op) in ops.iter().enumerate() {
            match *op {
                Op::Reset(s) => {
                    l.reset(s);
                    m.reset(s);
                    live[s] = true;
                }
                Op::Release(s) => {
                    l.release(s);
                    live[s] = false;
                }
                Op::Step(step) => {
                    let runs = l.plan(step).unwrap_or_else(|e| panic!("op {k}: {e}"));
                    m.step(step, &runs);
                    let live: Vec<usize> = (0..slots).filter(|&s| live[s]).collect();
                    m.check(&l, &live);
                }
            }
        }
    }

    #[test]
    fn a_new_stream_gets_a_row_when_rows_equal_slots() {
        use Op::*;
        // 0 and 2 step apart, so their states sit in different sets; 1's
        // slot takes a new stream that joins a step with both.
        replay(
            3,
            3,
            &[
                Reset(0),
                Reset(1),
                Reset(2),
                Step(&[0, 1, 2]),
                Step(&[0]),
                Release(1),
                Reset(1),
                Step(&[0, 2, 1]),
            ],
        );
    }

    #[test]
    fn a_new_stream_gets_a_row_when_spare_rows_have_gone_to_copies() {
        use Op::*;
        #[rustfmt::skip]
        let ops = [
            Reset(1), Reset(4), Reset(6), Reset(7), Reset(0), Release(1), Reset(3), Reset(5), Release(6), Reset(1),
            Reset(2), Reset(6), Step(&[5, 6]), Release(4), Release(3), Step(&[1]), Reset(3), Reset(4), Release(5),
            Release(7), Step(&[1, 2, 4]), Release(2), Step(&[1]), Reset(2), Release(3), Reset(5), Reset(7),
            Step(&[2, 6, 7]), Release(7), Reset(3), Reset(7), Step(&[1, 5]), Release(0), Release(1), Release(7),
            Reset(0), Reset(1), Release(2), Release(4), Reset(7), Step(&[5]), Reset(2), Step(&[6]), Release(1),
            Reset(4), Step(&[2, 3, 6]), Reset(1), Step(&[2, 5, 7]), Step(&[0, 1, 2, 3, 4, 5, 6]),
        ];
        replay(8, 10, &ops);
    }

    #[test]
    fn streams_that_churn_hard_always_get_rows() {
        for (slots, rows) in [(3, 3), (8, 8), (8, 10), (12, 15), (16, 20), (32, 40)] {
            for seed in 1..60u64 {
                let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                let mut l = Layout::new(slots, rows, 1 + rng.below(slots as u64) as usize);
                let mut m = Memory::new(rows, slots, l.max_span);
                let mut live = vec![false; slots];
                for tick in 0..300 {
                    // A free slot is taken one tick in two; a live stream ends one in six.
                    for s in 0..slots {
                        if !live[s] && rng.below(2) == 0 {
                            l.reset(s);
                            m.reset(s);
                            live[s] = true;
                        } else if live[s] && rng.below(6) == 0 {
                            l.release(s);
                            live[s] = false;
                        }
                    }
                    let step: Vec<usize> = (0..slots)
                        .filter(|&s| live[s] && rng.below(2) == 0)
                        .collect();
                    if step.is_empty() {
                        continue;
                    }
                    let runs = l.plan(&step).unwrap_or_else(|e| {
                        panic!("{slots} slots, {rows} rows, seed {seed}, tick {tick}: {e}")
                    });
                    m.step(&step, &runs);
                    let live: Vec<usize> = (0..slots).filter(|&s| live[s]).collect();
                    m.check(&l, &live);
                }
            }
        }
    }

    /// Two layouts through the same history.
    fn twins() -> (Layout, Layout) {
        let make = || {
            let mut l = Layout::new(6, 8, 4);
            (0..6).for_each(|s| l.reset(s));
            l.plan(&[0, 1, 2, 3]).unwrap();
            l.plan(&[4, 5, 0]).unwrap();
            l.release(2);
            l
        };
        (make(), make())
    }

    #[test]
    fn a_refused_step_leaves_the_layout_as_it_was() {
        for (bad, want) in [
            (&[0, 6][..], PlanError::OutOfRange { slot: 6, slots: 6 }),
            (&[1, 3, 1][..], PlanError::Twice(1)),
        ] {
            let (mut refused, mut clean) = twins();
            assert_eq!(refused.plan(bad), Err(want.clone()));
            let next = [3, 4, 1, 0];
            assert_eq!(refused.plan(&next), clean.plan(&next), "after {want}");
            for s in 0..6 {
                assert_eq!(refused.place(s), clean.place(s), "slot {s} after {want}");
            }
        }
    }

    /// What `late_window_scene` measured over ticks 2,000 to 3,000.
    #[derive(Debug)]
    struct Scene {
        members: usize,
        spanned: usize,
        runs: usize,
        most: usize,
        steps: usize,
        copies: usize,
    }

    /// `n` streams opening over 1,000 ticks into `rows` rows at 8 phases
    /// (160 ms on 20 ms ticks), each window a tick late `late_in_1000` times
    /// in 1,000 with the stream's next one on time, packed or spanning gaps.
    fn late_window_scene(n: usize, rows: usize, late_in_1000: u64, packing: bool) -> Scene {
        let mut l = Layout::new(n, rows, rows);
        l.packing = packing;
        let mut m = Memory::new(rows, n, rows);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let open: Vec<usize> = (0..n).map(|i| i * 1000 / n).collect();
        let phase: Vec<usize> = open.iter().map(|&t| (t + 13) % 8).collect();
        let mut started = vec![false; n];
        let mut late: Vec<usize> = vec![];
        let mut scene = Scene {
            members: 0,
            spanned: 0,
            runs: 0,
            most: 0,
            steps: 0,
            copies: 0,
        };
        let mut copied = 0;
        for t in 0..3000 {
            let mut due = std::mem::take(&mut late);
            for s in 0..n {
                if open[s] + 13 <= t && phase[s] == t % 8 {
                    if late_in_1000 > 0 && rng.below(1000) < late_in_1000 {
                        late.push(s);
                    } else {
                        due.push(s);
                    }
                }
            }
            for &s in &due {
                if !started[s] {
                    l.reset(s);
                    started[s] = true;
                }
            }
            if t == 2000 {
                copied = m.copied;
            }
            if due.is_empty() {
                continue;
            }
            let planned = l.plan(&due).unwrap();
            m.step(&due, &planned);
            if t >= 2000 {
                scene.members += due.len();
                scene.spanned += planned.iter().map(|r| r.len).sum::<usize>();
                scene.runs += planned.len();
                scene.most = scene.most.max(planned.len());
                scene.steps += 1;
            }
        }
        m.check(&l, &(0..n).collect::<Vec<_>>());
        scene.copies = m.copied - copied;
        scene
    }

    impl Scene {
        fn holes(&self) -> f64 {
            100.0 * (self.spanned as f64 / self.members as f64 - 1.0)
        }
        fn runs_a_step(&self) -> f64 {
            self.runs as f64 / self.steps as f64
        }
        fn copies_a_step(&self) -> f64 {
            self.copies as f64 / self.steps as f64
        }
    }

    #[test]
    fn a_quarter_more_rows_than_streams_keeps_each_step_one_run() {
        // The spare rows: with 0.1, 1 and 5% of windows late a step
        // packs with a quarter more rows than streams, and scatters over runs
        // with 2% more.
        for late_in_1000 in [1, 10, 50] {
            let roomy = late_window_scene(256, 320, late_in_1000, true);
            assert!(
                roomy.runs_a_step() <= 1.05 && roomy.most <= 2,
                "{late_in_1000} in 1,000 late: {roomy:?}"
            );
            let tight = late_window_scene(256, 262, late_in_1000, true);
            assert!(
                tight.runs_a_step() > 1.5,
                "{late_in_1000} in 1,000 late: {tight:?}"
            );
        }
    }

    /// The late-window measurement: 1,408 streams in 2,058 rows,
    /// spanning gaps as before packing, then packed.
    #[test]
    #[ignore = "a probe: run it by name"]
    fn late_windows_at_1408_streams() {
        println!("| Planner | Windows late | Hole rows | Copies a step | Runs a step |");
        println!("| --- | --- | --- | --- | --- |");
        for packing in [false, true] {
            for late_in_1000 in [0u64, 1, 10, 50] {
                let s = late_window_scene(1408, 2058, late_in_1000, packing);
                println!(
                    "| {} | {:.1}% | {:.1}% | {:.1} | {:.3} |",
                    if packing { "packed" } else { "spanning gaps" },
                    late_in_1000 as f64 / 10.0,
                    s.holes(),
                    s.copies_a_step(),
                    s.runs_a_step(),
                );
            }
        }
    }

    /// Runs and copies a step against spare rows: the
    /// late-window scene with VOXASR_PROBE_STREAMS streams (default 1,408)
    /// in that many rows times 1.02, 1.05, 1.1, 1.25 and 1.5, packed.
    #[test]
    #[ignore = "a probe: run it by name"]
    fn late_windows_by_spare_rows() {
        let n: usize = std::env::var("VOXASR_PROBE_STREAMS").map_or(1408, |v| v.parse().unwrap());
        println!("{n} streams");
        println!(
            "| Rows over streams | Rows | Windows late | Hole rows | Runs a step | Most runs in a step | Copies a step |"
        );
        println!("| --- | --- | --- | --- | --- | --- | --- |");
        for ratio in [1.02f64, 1.05, 1.1, 1.25, 1.5] {
            let rows = (n as f64 * ratio).ceil() as usize;
            for late_in_1000 in [1u64, 10, 50] {
                let s = late_window_scene(n, rows, late_in_1000, true);
                println!(
                    "| {ratio} | {rows} | {:.1}% | {:.1}% | {:.2} | {} | {:.1} |",
                    late_in_1000 as f64 / 10.0,
                    s.holes(),
                    s.runs_a_step(),
                    s.most,
                    s.copies_a_step(),
                );
            }
        }
    }

    /// One set of rows written in place, as a backend that takes row
    /// indices keeps it; it checks every member reads its own latest state
    /// and counts the rows the steps copy.
    struct InPlace {
        cells: Vec<Cell>,
        version: Vec<u64>,
        copied: usize,
    }

    impl InPlace {
        fn new(rows: usize, slots: usize) -> Self {
            Self {
                cells: vec![Cell::Garbage; rows],
                version: vec![0; slots],
                copied: 0,
            }
        }

        fn reset(&mut self, slot: usize) {
            self.version[slot] = 0;
        }

        fn latest(&self, slot: usize) -> Cell {
            match self.version[slot] {
                0 => Cell::Start,
                v => Cell::State(slot, v),
            }
        }

        /// One step: its copies, then its starting states, then every
        /// member where its row is.
        fn step(&mut self, slots: &[usize], runs: &[Run]) {
            assert_eq!(runs.len(), 1, "one run a step: {runs:?}");
            let run = &runs[0];
            assert_eq!(
                (run.start, run.len, run.read),
                (0, slots.len(), 0),
                "{run:?}"
            );
            for &(src, set, dst) in &run.copies {
                assert_eq!(set, 0, "a copy from set {set}");
                self.cells[dst] = self.cells[src];
                self.copied += 1;
            }
            for &row in &run.inits {
                self.cells[row] = Cell::Start;
            }
            let mut stepped = vec![0; slots.len()];
            let mut rows = std::collections::HashSet::new();
            for &(pos, row) in &run.members {
                let s = slots[pos];
                assert!(rows.insert(row), "row {row} twice in one step");
                assert!(
                    self.cells[row] == self.latest(s),
                    "slot {s} at row {row} reads {:?}, not {:?}",
                    self.cells[row],
                    self.latest(s)
                );
                self.version[s] += 1;
                self.cells[row] = Cell::State(s, self.version[s]);
                stepped[pos] += 1;
            }
            assert!(
                stepped.iter().all(|&n| n == 1),
                "every member steps once: {stepped:?}"
            );
        }

        /// Every live slot's state is where the layout says, unharmed.
        fn check(&self, layout: &Layout, live: &[usize]) {
            for &s in live {
                if let Some((row, set)) = layout.place(s) {
                    assert_eq!(set, 0, "slot {s} in set {set}");
                    assert_eq!(
                        self.cells[row],
                        Cell::State(s, self.version[s]),
                        "slot {s} at row {row}"
                    );
                }
            }
        }
    }

    /// By index a slot keeps the row of its first step, whatever
    /// steps it joins, and no step copies a row. A backlog first: eleven
    /// slots, four a step, the least lately stepped first, so each step
    /// joins the rest of one earlier step's slots to the head of the next.
    /// Then two cohorts in turn, and a slot that slips from one to the other.
    #[test]
    fn by_index_a_slot_keeps_its_first_row_under_a_backlog_and_after_a_slip() {
        let (slots, rows) = (11, 11);
        let mut l = Layout::by_index(slots, rows);
        let mut m = InPlace::new(rows, slots);
        let mut first: Vec<Option<usize>> = vec![None; slots];
        let mut turn: std::collections::VecDeque<usize> = (0..slots).collect();
        let mut step = |l: &mut Layout, m: &mut InPlace, slots: &[usize]| {
            let runs = l.plan(slots).unwrap();
            m.step(slots, &runs);
            assert!(runs[0].copies.is_empty(), "{slots:?}: {runs:?}");
            for (&s, &(_, row)) in slots.iter().zip(&runs[0].members) {
                assert_eq!(l.place(s), Some((row, 0)));
                assert_eq!(*first[s].get_or_insert(row), row, "slot {s} moved");
            }
            runs[0].inits.len()
        };
        let mut inits = vec![];
        for _ in 0..40 {
            let now: Vec<usize> = turn.drain(..4).collect();
            turn.extend(&now);
            inits.push(step(&mut l, &mut m, &now));
        }
        assert_eq!(inits[..3], [4, 4, 3]);
        assert!(inits[3..].iter().all(|&n| n == 0), "{inits:?}");
        for round in 0..6 {
            let (mut a, mut b) = (vec![0, 1, 2, 3, 4], vec![5, 6, 7, 8, 9, 10]);
            if round >= 2 {
                b.push(a.pop().unwrap());
            }
            assert_eq!(step(&mut l, &mut m, &a), 0);
            assert_eq!(step(&mut l, &mut m, &b), 0);
        }
        m.check(&l, &(0..slots).collect::<Vec<_>>());
        assert_eq!(m.copied, 0);
    }

    /// With as many rows as slots, streams that come and go in phase groups
    /// and slip between them always read their own latest state, a new
    /// stream takes the lowest free row, and no step copies a row.
    #[test]
    fn by_index_streams_that_come_and_go_read_their_own_state_and_move_no_row() {
        for seed in 1..40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (slots, buckets) = (48, 1 + rng.below(8) as usize);
            let mut l = Layout::by_index(slots, slots);
            let mut m = InPlace::new(slots, slots);
            let mut bucket: Vec<Option<usize>> = vec![None; slots];
            let mut row: Vec<Option<usize>> = vec![None; slots];
            for tick in 0..400 {
                for s in 0..slots {
                    match bucket[s] {
                        None if rng.below(40) == 0 => {
                            l.reset(s);
                            m.reset(s);
                            bucket[s] = Some(rng.below(buckets as u64) as usize);
                        }
                        Some(_) if rng.below(60) == 0 => {
                            l.release(s);
                            (bucket[s], row[s]) = (None, None);
                        }
                        _ => {}
                    }
                }
                let step: Vec<usize> = (0..slots)
                    .filter(|&s| {
                        bucket[s].is_some_and(|b| {
                            (b + usize::from(rng.below(20) == 0)) % buckets == tick % buckets
                        })
                    })
                    .collect();
                if step.is_empty() {
                    continue;
                }
                let free: Vec<usize> = (0..slots).filter(|r| !row.contains(&Some(*r))).collect();
                let runs = l
                    .plan(&step)
                    .unwrap_or_else(|e| panic!("seed {seed} tick {tick}: {e}"));
                m.step(&step, &runs);
                let new = step.iter().filter(|&&s| row[s].is_none()).count();
                assert_eq!(runs[0].inits, free[..new], "seed {seed} tick {tick}");
                for (&s, &(_, at)) in step.iter().zip(&runs[0].members) {
                    assert_eq!(
                        *row[s].get_or_insert(at),
                        at,
                        "seed {seed} tick {tick}: slot {s}"
                    );
                }
                let live: Vec<usize> = (0..slots).filter(|&s| bucket[s].is_some()).collect();
                m.check(&l, &live);
            }
            assert_eq!(m.copied, 0, "seed {seed}");
        }
    }

    /// By index a refused step changes nothing, and with every row owned a
    /// slot past them is refused, not given another's.
    #[test]
    fn by_index_a_refused_step_leaves_the_layout_as_it_was() {
        let mut l = Layout::by_index(4, 4);
        l.plan(&[0, 1, 2]).unwrap();
        let places = |l: &Layout| (0..4).map(|s| l.place(s)).collect::<Vec<_>>();
        let before = places(&l);
        assert_eq!(l.plan(&[3, 3]), Err(PlanError::Twice(3)));
        assert_eq!(
            l.plan(&[3, 4]),
            Err(PlanError::OutOfRange { slot: 4, slots: 4 })
        );
        assert_eq!(places(&l), before);
        let runs = l.plan(&[3, 0]).unwrap();
        assert_eq!(runs[0].members, [(0, 3), (1, before[0].unwrap().0)]);
        assert_eq!(runs[0].inits, [3]);
    }
}
