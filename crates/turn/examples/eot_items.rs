//! eot-bench's items on our kernels, for `tools/eot/auc.py score`:
//!
//! ```sh
//! cargo run --release -p voxasr-turn --features gpu --example eot_items -- \
//!     --dir <tools/eot/fetch.py's output> --items items.jsonl --out probs.jsonl
//! ```
//!
//! `--items` is `tools/eot/auc.py items`'s output: one JSON object a line with `id`, `row`, `start_ms`
//! (the turn's start) and `at_ms` (the decision point), in ms from the row's start; other fields are
//! ignored. A row's audio is `<dir>/audio/<row>.s16`, 16 kHz linear16.
//!
//! `--out` gets one JSON object a line for each item, in the items' order: `id`, `smart_turn` (Smart
//! Turn's probability over the item's turn, its last 8 s with zeros in front when shorter) and `silero`
//! (Silero's probability for each whole 512-sample frame before the decision point, at most the last
//! 156 of them, oldest first, Silero having run over the row from its start).
//!
//! The models are the released files named by VOXASR_SMART_TURN and VOXASR_SILERO_VAD, on card
//! VOXASR_CUDA_DEVICE (0 if unset); the kernels compile with the CUDA headers in VOXASR_CUDA_INCLUDE or
//! `$CUDA_HOME/include`, kept in VOXASR_CUBIN_CACHE or a directory under the system's temporary one.

use std::collections::HashMap;
use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;

use cudarc::driver::CudaContext;
use serde_json::{Value, json};
use voxasr_engine::voice::Vad;
use voxasr_turn::cuda::{Kernels, Silero, SmartTurn};
use voxasr_turn::eot_bench::hear;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut dir, mut items, mut out) = (None, None, None);
    while let Some(a) = args.next() {
        let v = args.next().ok_or(format!("{a} needs a value"))?;
        match a.as_str() {
            "--dir" => dir = Some(PathBuf::from(v)),
            "--items" => items = Some(PathBuf::from(v)),
            "--out" => out = Some(PathBuf::from(v)),
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    let (Some(dir), Some(items), Some(out)) = (dir, items, out) else {
        return Err("--dir, --items and --out are all needed".into());
    };
    let env = |var: &str| std::env::var_os(var).ok_or(format!("{var} is not set"));
    let kernels = Kernels {
        include: match std::env::var_os("VOXASR_CUDA_INCLUDE") {
            Some(p) => PathBuf::from(p),
            None => PathBuf::from(env("CUDA_HOME")?).join("include"),
        },
        cache: std::env::var_os("VOXASR_CUBIN_CACHE")
            .map_or_else(|| std::env::temp_dir().join("voxasr-cubins"), PathBuf::from),
    };
    let card = std::env::var("VOXASR_CUDA_DEVICE").map_or(Ok(0), |d| d.parse())?;
    let ctx = CudaContext::new(card)?;
    let mut turn = SmartTurn::open(
        &PathBuf::from(env("VOXASR_SMART_TURN")?),
        ctx.clone(),
        &kernels,
    )?;
    let mut vad = Silero::open(&PathBuf::from(env("VOXASR_SILERO_VAD")?), ctx, &kernels)?;
    vad.warm(&[1])?;

    // each row's items in the file's order, the rows in the order they first appear
    let mut rows: Vec<String> = Vec::new();
    let mut by_row: HashMap<String, Vec<(String, u64, u64)>> = HashMap::new();
    for line in std::io::BufReader::new(std::fs::File::open(&items)?).lines() {
        let v: Value = serde_json::from_str(&line?)?;
        let field = |k: &str| v.get(k).ok_or(format!("an item with no {k}: {v}"));
        let row = field("row")?
            .as_str()
            .ok_or("row is not a string")?
            .to_owned();
        let id = field("id")?
            .as_str()
            .ok_or("id is not a string")?
            .to_owned();
        let ms = |k: &str| field(k).map(|x| x.as_u64().ok_or(format!("{k} is not a whole number")));
        let (start, at) = (ms("start_ms")??, ms("at_ms")??);
        if start > at {
            return Err(format!("{id}: its turn starts after its decision point").into());
        }
        if !by_row.contains_key(&row) {
            rows.push(row.clone());
        }
        by_row.entry(row).or_default().push((id, start, at));
    }

    let mut w = BufWriter::new(std::fs::File::create(&out)?);
    for (n, row) in rows.iter().enumerate() {
        let bytes = std::fs::read(dir.join("audio").join(format!("{row}.s16")))?;
        let audio: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
            .collect();
        let its = &by_row[row];
        let points: Vec<(u64, u64)> = its.iter().map(|&(_, s, a)| (s, a)).collect();
        for ((id, _, _), h) in its
            .iter()
            .zip(hear(&mut turn, &mut vad, n as u64, &audio, &points)?)
        {
            writeln!(
                w,
                "{}",
                json!({"id": id, "smart_turn": h.smart_turn, "silero": h.silero})
            )?;
        }
        if (n + 1) % 200 == 0 {
            eprintln!("{} of {} rows", n + 1, rows.len());
        }
    }
    w.flush()?;
    eprintln!("{} rows", rows.len());
    Ok(())
}
