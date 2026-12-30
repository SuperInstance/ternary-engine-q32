// kernel.h — Q32.32 32-bit-limb / ternary / FNV / Q8.24 MLP mirror of the
// ternary-engine Rust crate, for the arduino:zephyr:unoq compile-only check.
// Mirrors de-03 slot_common.h semantics bit-for-bit (no __int128 anywhere).
#ifndef TERNARY_ENGINE_KERNEL_H
#define TERNARY_ENGINE_KERNEL_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Q32.32 32-bit-limb accumulator (mirrors Cortex-M33; no 64-bit add in core)
typedef struct { uint32_t lo; uint32_t hi; } Q32;
static inline void q32_add_frac(Q32* a, uint32_t f) {
    uint32_t lo = a->lo + f;
    uint32_t carry = (lo < a->lo) ? 1u : 0u;
    a->lo = lo;
    a->hi += carry;
}
static inline void q32_sub_frac(Q32* a, uint32_t f) {
    uint32_t lo = a->lo;
    uint32_t borrow = (lo < f) ? 1u : 0u;
    a->lo = lo - f;
    a->hi -= borrow;
}
static inline uint64_t q32_as_u64(const Q32* a) {
    return ((uint64_t)a->hi << 32) | (uint64_t)a->lo;
}

// ---- splitmix32 + tile gen (de-03 identical)
static inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x21f0aaadu;
    x = (x ^ (x >> 15)) * 0x735a2d97u;
    x = x ^ (x >> 15);
    return x;
}
static inline uint32_t tile_word(uint32_t base, uint32_t seed) {
    uint32_t w = 0;
    for (int j = 0; j < 16; j++) {
        uint32_t code = splitmix32(base + (uint32_t)j + seed) & 3u;
        uint32_t c = (code == 3u) ? 0u : code;
        w |= (c & 3u) << (2 * j);
    }
    return w;
}
static inline uint32_t mag_word(uint32_t word) {
    return __builtin_popcount((word | (word >> 1)) & 0x55555555u);
}
static inline void reduce_word_limb(Q32* acc, uint32_t word, uint32_t w, uint32_t t, uint32_t C) {
    uint32_t base = w * 16u + t;
    for (int j = 0; j < 16; j++) {
        uint32_t code = (word >> (2 * j)) & 3u;
        uint32_t x = (base + (uint32_t)j) * C;
        if (code == 1u) q32_add_frac(acc, x);
        else if (code == 2u) q32_sub_frac(acc, x);
    }
}

// ---- 48-byte DELTA_SLOT packing (little-endian)
static inline void put_u32le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xff); p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff); p[3] = (uint8_t)((v >> 24) & 0xff);
}
static inline void put_u64le(uint8_t* p, uint64_t v) {
    put_u32le(p, (uint32_t)(v & 0xffffffffu)); put_u32le(p + 4, (uint32_t)(v >> 32));
}
static inline void pack_slot(uint8_t out[48], uint32_t cell, uint64_t clock,
                             uint64_t data_a, uint64_t data_b, uint32_t tie, uint32_t replica) {
    put_u32le(out + 0, 11u); put_u32le(out + 4, cell); put_u64le(out + 8, clock);
    put_u64le(out + 16, data_a); put_u64le(out + 24, data_b);
    put_u64le(out + 32, 0); put_u64le(out + 40, ((uint64_t)tie << 32) | (uint64_t)replica);
}

// ---- FNV-1a128 (32-bit limbs, no __int128)
typedef struct { uint32_t l0, l1, l2, l3; } F128;
static inline F128 fnv_mul_prime(F128 h) {
    uint32_t r0, r1, r2, r3;
    uint64_t t = (uint64_t)h.l0 * 0x13bu; r0 = (uint32_t)t; uint64_t carry = t >> 32;
    t = (uint64_t)h.l1 * 0x13bu + carry; r1 = (uint32_t)t; carry = t >> 32;
    t = (uint64_t)h.l2 * 0x13bu + carry; r2 = (uint32_t)t; carry = t >> 32;
    t = (uint64_t)h.l3 * 0x13bu + carry; r3 = (uint32_t)t;
    uint32_t s2 = (h.l0 & 0xFFu) << 24;
    uint32_t s3 = (h.l0 >> 8) | ((h.l1 & 0xFFu) << 24);
    uint32_t a2 = r2 + s2; uint32_t cy = (a2 < r2) ? 1u : 0u;
    uint32_t a3 = r3 + s3 + cy;
    F128 out = { r0, r1, a2, a3 };
    return out;
}
static inline F128 fnv1a128(const uint8_t* data, size_t n) {
    F128 h = { 0x6295c58du, 0x62b82175u, 0x07bb0142u, 0x6c62272eu };
    for (size_t i = 0; i < n; i++) { h.l0 ^= data[i]; h = fnv_mul_prime(h); }
    return h;
}

// ---- small Q8.24 MLP mirror (linear 4->8 ReLU -> 3) ----
typedef int32_t Q8;
static inline Q8 gen_q8(uint32_t seed) { return (Q8)(splitmix32(seed)) >> 8; }
static inline Q8 requant_q16_q8(int64_t x) {
    const int64_t HALF = 1LL << 23;
    int64_t r = (x >= 0) ? ((x + HALF) >> 24) : -(((-x) + HALF) >> 24);
    if (r > 0x7fffffffLL) return 0x7fffffff;
    if (r < -0x7fffffffLL - 1) return -0x7fffffff - 1;
    return (Q8)r;
}
static inline Q8 relu_q8(Q8 x) { return (x < 0) ? 0 : x; }

#ifdef __cplusplus
}
#endif

#endif // TERNARY_ENGINE_KERNEL_H
