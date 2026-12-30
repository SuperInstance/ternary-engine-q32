//! The 48-byte gridclaw-wire DELTA_SLOT (tag 11) layout, and the reference golden.
//!
//! Field layout (all little-endian), identical to gridclaw-wire `delta.rs`:
//!   cmd_type:u32 @ 0, id:u32 @ 4, timestamp:u64 @ 8, data_a:u64 @ 16,
//!   data_b:u64 @ 24, result:u64 @ 32, batch_data:u64 @ 40.
//! For a DELTA_SLOT the payload semantics here are the reference two Q32.32
//! projections: data_a = dot, data_b = dot2, batch_data = (tie << 32) | replica.

use crate::q32::Q32;
use crate::ternary;

/// Length of a DELTA_SLOT in bytes.
pub const DELTA_SLOT_LEN: usize = 48;
/// DELTA_SLOT command type (gridclaw-wire tag 11).
pub const CMD_DELTA_SLOT: u32 = 11;

/// Canonical the projection study tile parameters.
pub const GOLDEN_SEED: u32 = 0xDE03;
pub const GOLDEN_CELL: u32 = 0xDE03;
pub const GOLDEN_N_TRITS: u32 = 1024;
pub const GOLDEN_REPLICA: u32 = 1;
pub const GOLDEN_TIE: u32 = 0;
pub const GOLDEN_CLOCK: u64 = 0;

/// A decoded 48-byte DELTA_SLOT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSlot {
    pub cmd_type: u32,
    pub id: u32,
    pub timestamp: u64,
    pub data_a: u64,
    pub data_b: u64,
    pub result: u64,
    pub batch_data: u64,
}

impl DeltaSlot {
    /// Build a canonical DELTA_SLOT (tag 11, result = 0).
    pub const fn new(
        cell: u32,
        clock: u64,
        data_a: u64,
        data_b: u64,
        tie: u32,
        replica: u32,
    ) -> Self {
        Self {
            cmd_type: CMD_DELTA_SLOT,
            id: cell,
            timestamp: clock,
            data_a,
            data_b,
            result: 0,
            batch_data: ((tie as u64) << 32) | replica as u64,
        }
    }

    /// The 48-byte little-endian wire encoding.
    pub fn to_le_bytes(self) -> [u8; DELTA_SLOT_LEN] {
        let mut out = [0u8; DELTA_SLOT_LEN];
        out[0..4].copy_from_slice(&self.cmd_type.to_le_bytes());
        out[4..8].copy_from_slice(&self.id.to_le_bytes());
        out[8..16].copy_from_slice(&self.timestamp.to_le_bytes());
        out[16..24].copy_from_slice(&self.data_a.to_le_bytes());
        out[24..32].copy_from_slice(&self.data_b.to_le_bytes());
        out[32..40].copy_from_slice(&self.result.to_le_bytes());
        out[40..48].copy_from_slice(&self.batch_data.to_le_bytes());
        out
    }

    /// Decode from 48 little-endian bytes.
    pub fn from_le_bytes(b: &[u8; DELTA_SLOT_LEN]) -> Self {
        fn u32_at(b: &[u8], i: usize) -> u32 {
            u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
        }
        fn u64_at(b: &[u8], i: usize) -> u64 {
            u64::from_le_bytes([
                b[i],
                b[i + 1],
                b[i + 2],
                b[i + 3],
                b[i + 4],
                b[i + 5],
                b[i + 6],
                b[i + 7],
            ])
        }
        Self {
            cmd_type: u32_at(b, 0),
            id: u32_at(b, 4),
            timestamp: u64_at(b, 8),
            data_a: u64_at(b, 16),
            data_b: u64_at(b, 24),
            result: u64_at(b, 32),
            batch_data: u64_at(b, 40),
        }
    }

    /// The replica id (low 32 bits of batch_data).
    pub const fn replica(self) -> u32 {
        self.batch_data as u32
    }

    /// The tie value (high 32 bits of batch_data).
    pub const fn tie(self) -> u32 {
        (self.batch_data >> 32) as u32
    }
}

/// Regenerate the canonical the projection study golden slot: 1024 trits, seed 0xDE03, cell
/// 0xDE03, clock 0, replica 1, tie 0. Returns (slot bytes, dot, dot2, mag).
///
/// The dot/dot2 projections are the *raw* Q32.32 values (as u64 bit patterns)
/// carried in data_a/data_b; see RESULTS.md for the expected hex.
pub fn golden_slot() -> ([u8; DELTA_SLOT_LEN], Q32, Q32, u64) {
    let mut words = [0u32; (GOLDEN_N_TRITS / ternary::TRITS_PER_WORD) as usize];
    for (w, slot) in words.iter_mut().enumerate() {
        *slot = ternary::tile_word((w as u32) * ternary::TRITS_PER_WORD, GOLDEN_SEED);
    }
    let p = ternary::project(&words, GOLDEN_CLOCK as u32);
    let slot = DeltaSlot::new(
        GOLDEN_CELL,
        GOLDEN_CLOCK,
        p.dot.to_bits(),
        p.dot2.to_bits(),
        GOLDEN_TIE,
        GOLDEN_REPLICA,
    )
    .to_le_bytes();
    (slot, p.dot, p.dot2, p.mag)
}
