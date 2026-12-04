//! One step of the engine's runs on one set of state. The engine plans for
//! two sets: a run reads set `read` and writes the other, and its copies
//! and starting states go into set `read`, in order, a later copy writing a
//! row an earlier one read (a stray moved out of a run's way, then a member
//! copied into the row it left). This backend keeps one set and updates it
//! in place, which holds every slot's live state as long as:
//!
//! - every run's copies, in the engine's order, then every starting state,
//!   are written before any member is stepped, so a copy reads the state
//!   from before the step, as two sets do;
//! - only the members' rows are stepped: a hole's row can hold a live state
//!   that two sets would leave in the set the run does not write;
//! - no copy reads a row the step has written in the other set, which one
//!   set cannot tell apart; `plan` refuses such a step.

use std::collections::HashMap;

use voxasr_engine::layout::Run;

/// One step's work on one set of state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Row copies, source then destination, in order.
    pub copies: Vec<(usize, usize)>,
    /// Rows that get the starting state, after the copies.
    pub inits: Vec<usize>,
    /// Each member's row, by its position in the step.
    pub rows: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error("member position {0} is in the step twice")]
    Twice(usize),
    #[error("member position {0} is missing from the step")]
    Missing(usize),
    #[error("row {0} is written twice in the step")]
    WrittenTwice(usize),
    #[error("row {row} is read in set {read} after the step wrote it in set {written}")]
    OtherSet {
        row: usize,
        read: usize,
        written: usize,
    },
}

pub fn plan(runs: &[Run]) -> Result<Plan, PlanError> {
    let members: usize = runs.iter().map(|r| r.members.len()).sum();
    let mut rows = vec![None; members];
    for &(pos, row) in runs.iter().flat_map(|r| &r.members) {
        match rows.get_mut(pos) {
            Some(slot @ None) => *slot = Some(row),
            Some(Some(_)) => return Err(PlanError::Twice(pos)),
            // Past the members' count, so some position below it is missing.
            None => {}
        }
    }
    let rows = rows
        .iter()
        .enumerate()
        .map(|(pos, r)| r.ok_or(PlanError::Missing(pos)))
        .collect::<Result<Vec<_>, _>>()?;
    // The set each row was last written in this step.
    let mut written: HashMap<usize, usize> = HashMap::new();
    let mut copies = Vec::new();
    let mut inits = Vec::new();
    for run in runs {
        for &(src, set, dst) in &run.copies {
            read_in(&written, src, set)?;
            if src == dst {
                continue;
            }
            if written.insert(dst, run.read).is_some() {
                return Err(PlanError::WrittenTwice(dst));
            }
            copies.push((src, dst));
        }
        for &row in &run.inits {
            if written.insert(row, run.read).is_some() {
                return Err(PlanError::WrittenTwice(row));
            }
            inits.push(row);
        }
    }
    for run in runs {
        for &(_, row) in &run.members {
            read_in(&written, row, run.read)?;
        }
    }
    Ok(Plan {
        copies,
        inits,
        rows,
    })
}

/// A read of `row` in `set`, refused after the step wrote it in the other.
fn read_in(written: &HashMap<usize, usize>, row: usize, set: usize) -> Result<(), PlanError> {
    match written.get(&row) {
        Some(&w) if w != set => Err(PlanError::OtherSet {
            row,
            read: set,
            written: w,
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
