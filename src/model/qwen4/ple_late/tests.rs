//! Late rows read from the fill on give the bytes of reads issued at the write.

use std::path::PathBuf;

use super::*;
use crate::residency::lookup_table::{TableFile, TableIo, TableOptions};

/// A direct-read table of `n_rows` rows of 90 bytes (rows straddle pages) and its rows' bytes,
/// with a row cache of `cache` bytes (0: none).
fn direct_table(dir: &std::path::Path, n_rows: u64, cache: u64) -> (LookupTable, Vec<u8>) {
    let rb = 90usize;
    let rows: Vec<u8> = (0..n_rows as usize * rb)
        .map(|i| ((i / rb) * 131 + (i % rb) * 7) as u8 ^ ((i / rb) >> 8) as u8)
        .collect();
    let path = dir.join("ngram.bin");
    std::fs::write(&path, &rows).unwrap();
    let file = TableFile {
        path,
        offset: 0,
        n_rows,
        row_bytes: rb,
    };
    let opts = TableOptions {
        io: TableIo::Direct,
        ram: Default::default(),
        ram_cache_bytes: Some(cache),
        inflight: 4,
        aio_max: 0,
        keep_awake_ms: 0,
        node: None,
        unified: false,
        fault_ahead: false,
        refill: true,
    };
    (LookupTable::open(file, &opts, None).unwrap(), rows)
}

/// A temporary directory under the build directory: tmpfs refuses O_DIRECT (that falls back,
/// still exact).
fn build_tempdir() -> tempfile::TempDir {
    let base = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target"));
    std::fs::create_dir_all(&base).unwrap();
    tempfile::tempdir_in(&base).unwrap()
}

/// The tests that read or set the global early-read switch, one at a time.
static EARLY_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn early_reads_give_the_rows_of_late_ones() {
    let _switch = EARLY_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let dir = build_tempdir();
    let (table, bytes) = direct_table(dir.path(), 3000, 0);
    let rows: Vec<i32> = [7, 2999, 45, 45, 0, 1234].to_vec();
    let want: Vec<u8> = rows
        .iter()
        .flat_map(|&r| bytes[r as usize * 90..][..90].to_vec())
        .collect();
    for early in [true, false] {
        set_ple_early_reads(early);
        let late = LateRows::new(rows.clone(), &table, false);
        set_ple_early_reads(true);
        assert_eq!(late.issued(), early);
        assert_eq!(late.rows, rows);
        assert!(late.bytes(&table).unwrap() == want, "early {early}");
    }
    // Issued reads left uncollected (a failed step's) do not disturb later ones.
    drop(LateRows::new(rows.clone(), &table, false));
    assert!(LateRows::new(rows, &table, false).bytes(&table).unwrap() == want);
}

/// #1392 part 6: a prompt step's fill leaves its rows to the write while the store's
/// read-ahead is out (issuing would wait for it), and the write gives the same bytes; with no
/// read-ahead out, or for other steps, the fill issues them as before.
#[test]
fn a_prompt_fill_leaves_the_read_ahead_to_the_write() {
    let _switch = EARLY_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let dir = build_tempdir();
    let (table, bytes) = direct_table(dir.path(), 3000, 1 << 20);
    let rows: Vec<i32> = [7, 2999, 45, 45, 0, 1234].to_vec();
    let want: Vec<u8> = rows
        .iter()
        .flat_map(|&r| bytes[r as usize * 90..][..90].to_vec())
        .collect();
    assert!(!table.prefetches_out());
    assert!(LateRows::new(rows.clone(), &table, true).issued());
    for prompt in [true, false] {
        table.prefetch(&ids(&[3, 2500, 1234, 7]));
        assert!(table.prefetches_out());
        let late = LateRows::new(rows.clone(), &table, prompt);
        assert_eq!(late.issued(), !prompt, "prompt {prompt}");
        assert!(late.bytes(&table).unwrap() == want, "prompt {prompt}");
        // Either way the read-ahead was taken in.
        assert!(!table.prefetches_out());
    }
}

#[test]
fn row_ids_are_the_rows() {
    assert_eq!(ids(&[0, 5, 1 << 20]), vec![0, 5, 1 << 20]);
}
