//! Fixed-point GRU cell interface tests.

mod common;

use common::Rng;
use ternary_engine::activation::{Q8, Q8_ONE};
use ternary_engine::gru::GruCell;
use ternary_engine::lin::gen_q8;

/// Zero-weight GRU: z = r = sigmoid(0) = 0.5, n = tanh(0) = 0, so h' = 0.5 * h.
#[test]
fn zero_weight_gru_halves_hidden_state_exactly() {
    let w_ih = [0i32; 3]; // 3*hidden * input = 3*1*1
    let w_hh = [0i32; 3];
    let b_ih = [0i32; 3];
    let b_hh = [0i32; 3];
    let cell = GruCell::new(1, 1, &w_ih, &w_hh, &b_ih, &b_hh);
    let x = [0i32];
    let mut h = [Q8_ONE];
    let mut next = [0i32; 1];
    cell.step(&x, &h, &mut next);
    assert_eq!(next[0], Q8_ONE / 2, "h halves exactly (z=0.5, n=0)");
    h = next;
    cell.step(&x, &h, &mut next);
    assert_eq!(next[0], Q8_ONE / 4, "h halves again");
}

#[test]
fn gru_is_deterministic_and_stable() {
    let mut rng = Rng::new(0x0C00);
    let input_size = 2usize;
    let hidden_size = 3usize;
    let w_ih: Vec<Q8> = (0..3 * hidden_size * input_size)
        .map(|_| gen_q8(rng.next_u32()))
        .collect();
    let w_hh: Vec<Q8> = (0..3 * hidden_size * hidden_size)
        .map(|_| gen_q8(rng.next_u32()))
        .collect();
    let b_ih: Vec<Q8> = (0..3 * hidden_size)
        .map(|_| gen_q8(rng.next_u32()))
        .collect();
    let b_hh: Vec<Q8> = (0..3 * hidden_size)
        .map(|_| gen_q8(rng.next_u32()))
        .collect();
    let cell = GruCell::new(input_size, hidden_size, &w_ih, &w_hh, &b_ih, &b_hh);

    let x = [gen_q8(0xAAAA), gen_q8(0xBBBB)];
    let mut a = [0i32; 3];
    let mut b = [0i32; 3];
    let mut na = [0i32; 3];
    let mut nb = [0i32; 3];
    for _ in 0..4 {
        cell.step(&x, &a, &mut na);
        cell.step(&x, &b, &mut nb);
        a = na;
        b = nb;
    }
    assert_eq!(a, b, "deterministic");
    // hidden state stays within Q8.24 [-1, 1] (bounded by the tanh/sigmoid path)
    for &v in &a {
        assert!((-(Q8_ONE)..=Q8_ONE).contains(&v), "h in [-1,1]: {v}");
    }
    // sequence input advances deterministically too
    let xs = [gen_q8(1), gen_q8(2)];
    let mut c = [0i32; 3];
    cell.step(&xs, &a, &mut c);
    assert_ne!(c, a); // different input -> different state (sanity, not proof)
}
