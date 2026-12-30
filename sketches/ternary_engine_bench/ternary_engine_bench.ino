// ternary_engine_bench.ino — compile-only M33 (Zephyr) mirror of the ternary-engine
// Rust crate's core kernel (see kernel.h). setup() prints the de-03 golden slot hex
// + FNV-1a128 receipt + matvec/MLP checksums for a future on-board cross-check.
// Never uploaded/flashed.

#include "kernel.h"

void setup() {
    Serial.begin(115200);
    const uint32_t C = 0x9E3779B9u, C2 = 0x85EBCA6Bu;

    // ---- de-03 golden: 1024 trits, seed 0xDE03, clock 0 ----
    Q32 d1 = {0, 0}, d2 = {0, 0};
    uint64_t mag = 0;
    for (uint32_t w = 0; w < 64; w++) {
        uint32_t word = tile_word(w * 16u, 0xDE03u);
        reduce_word_limb(&d1, word, w, 0u, C);
        reduce_word_limb(&d2, word, w, 0u, C2);
        mag += mag_word(word);
    }
    uint8_t slot[48];
    pack_slot(slot, 0xDE03u, 0ull, q32_as_u64(&d1), q32_as_u64(&d2), 0u, 1u);
    F128 f = fnv1a128(slot, 48);
    Serial.print("dot="); Serial.print((unsigned long)(q32_as_u64(&d1) >> 32), HEX);
    Serial.print((unsigned long)(q32_as_u64(&d1) & 0xffffffffu), HEX);
    Serial.print(" dot2="); Serial.print((unsigned long)(q32_as_u64(&d2) >> 32), HEX);
    Serial.print((unsigned long)(q32_as_u64(&d2) & 0xffffffffu), HEX);
    Serial.print(" mag="); Serial.println((unsigned long)mag);
    Serial.print("fnv="); Serial.print(f.l3, HEX); Serial.print(f.l2, HEX);
    Serial.print(f.l1, HEX); Serial.println(f.l0, HEX);

    // ---- MLP mirror golden: 4 -> 8 ReLU -> 3 ----
    Q8 x[4]; for (int i = 0; i < 4; i++) x[i] = gen_q8(0xC000 + (uint32_t)i);
    Q8 h[8];
    for (int j = 0; j < 8; j++) {
        int64_t acc = ((int64_t)gen_q8(0xB100 + (uint32_t)j)) << 24;
        for (int i = 0; i < 4; i++) acc += (int64_t)gen_q8(0xA100 + (uint32_t)(i * 8 + j)) * x[i];
        h[j] = relu_q8(requant_q16_q8(acc));
    }
    Q8 out[3];
    for (int j = 0; j < 3; j++) {
        int64_t acc = ((int64_t)gen_q8(0xB200 + (uint32_t)j)) << 24;
        for (int i = 0; i < 8; i++) acc += (int64_t)gen_q8(0xA200 + (uint32_t)(i * 3 + j)) * h[i];
        out[j] = requant_q16_q8(acc);
    }
    Serial.print("mlp=");
    for (int j = 0; j < 3; j++) { Serial.print(out[j]); Serial.print(' '); }
    Serial.println();
}

void loop() {}
