//! the projection study (ternary-slot) golden reproduction + FNV-1a128 receipts.
//!
//! The 48-byte DELTA_SLOT hex below is the reference canonical golden (N=1024 trits,
//! seed/cell 0xDE03, clock 0, replica 1, tie 0), copied verbatim from
//! ternary-slot/RESULTS.md §2 and its golden/delta_slot_48_ternary.hex file.

use ternary_engine::delta_slot::{golden_slot, DeltaSlot, DELTA_SLOT_LEN};
use ternary_engine::hash::fnv1a128;

const GOLDEN_HEX: &str =
    "0b00000003de000000000000000000006fb6e9ac090000000de81ff61900000000000000000000000100000000000000";
const GOLDEN_DOT: u64 = 0x0000_0009_ace9_b66f;
const GOLDEN_DOT2: u64 = 0x0000_0019_f61f_e80d;
const GOLDEN_MAG: u64 = 557;
const GOLDEN_FNV: [u32; 4] = [0xda03_cefe, 0x48c8_a8ec, 0x22b2_7d60, 0xcccd_ee1a];

fn hex_encode(b: &[u8]) -> String {
    let mut s = String::new();
    for &x in b {
        s.push_str(&format!("{:02x}", x));
    }
    s
}

#[test]
fn golden_slot_matches_de03_byte_for_byte() {
    let (slot, dot, dot2, mag) = golden_slot();
    assert_eq!(slot.len(), DELTA_SLOT_LEN);
    assert_eq!(hex_encode(&slot), GOLDEN_HEX);
    assert_eq!(dot.to_bits(), GOLDEN_DOT);
    assert_eq!(dot2.to_bits(), GOLDEN_DOT2);
    assert_eq!(mag, GOLDEN_MAG);
}

#[test]
fn golden_slot_field_layout_is_canonical() {
    let (slot, ..) = golden_slot();
    let d = DeltaSlot::from_le_bytes(&slot);
    assert_eq!(d.cmd_type, 11);
    assert_eq!(d.id, 0xDE03);
    assert_eq!(d.timestamp, 0);
    assert_eq!(d.data_a, GOLDEN_DOT);
    assert_eq!(d.data_b, GOLDEN_DOT2);
    assert_eq!(d.result, 0);
    assert_eq!(d.replica(), 1);
    assert_eq!(d.tie(), 0);
    // round-trip
    assert_eq!(d.to_le_bytes(), slot);
}

#[test]
fn fnv1a128_receipt_matches_de03() {
    let (slot, ..) = golden_slot();
    let digest = fnv1a128(&slot);
    // digest bytes are big-endian: [l3, l2, l1, l0]
    assert_eq!(
        u32::from_be_bytes(digest[0..4].try_into().unwrap()),
        GOLDEN_FNV[0]
    );
    assert_eq!(
        u32::from_be_bytes(digest[4..8].try_into().unwrap()),
        GOLDEN_FNV[1]
    );
    assert_eq!(
        u32::from_be_bytes(digest[8..12].try_into().unwrap()),
        GOLDEN_FNV[2]
    );
    assert_eq!(
        u32::from_be_bytes(digest[12..16].try_into().unwrap()),
        GOLDEN_FNV[3]
    );
    assert_eq!(hex_encode(&digest), "da03cefe48c8a8ec22b27d60cccdee1a");
}

#[test]
fn fnv1a128_standard_vectors() {
    // Standard FNV-1a 128 vectors (also cross-checked in gridclaw-wire).
    assert_eq!(
        hex_encode(&fnv1a128(b"")),
        "6c62272e07bb014262b821756295c58d"
    );
    assert_eq!(
        hex_encode(&fnv1a128(b"a")),
        "d228cb696f1a8caf78912b704e4a8964"
    );
}

#[test]
fn fnv1a128_gridclaw_wire_delta_slot_reference() {
    // The gridclaw-wire DELTA_SLOT_48 golden bytes (cell 5, replica 9, clock 77,
    // tie 2, payload 1..=16) -> digest dfff9be358dd8bd7e5f404f602c4d005.
    let gw: [u8; 48] = [
        0x0b, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x4d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x02,
        0x00, 0x00, 0x00,
    ];
    assert_eq!(
        hex_encode(&fnv1a128(&gw)),
        "dfff9be358dd8bd7e5f404f602c4d005"
    );
}
