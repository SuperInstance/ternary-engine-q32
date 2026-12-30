//! A small fixed-point GRU cell interface (experimental recurrent-cell interface). [design]
//!
//! Standard GRU update, with gates computed in Q16.48 and quantized through the
//! fixed-point sigmoid/tanh approximations of [crate::activation]:
//!
//! ```text
//! z = sigmoid(W_iz x + b_iz + W_hz h + b_hz)   // update gate
//! r = sigmoid(W_ir x + b_ir + W_hr h + b_hr)   // reset gate
//! n = tanh(  (W_in x + b_in) + r * (W_hn h + b_hn) )  // candidate (reset gates
//!                                                      // only the recurrent part)
//! h' = (1 - z) * n + z * h
//! ```
//!
//! Weights are Q8.24, packed in gate-major order (z, r, n) for both the input
//! (`w_ih`, shape [3*hidden, input]) and recurrent (`w_hh`, [3*hidden, hidden])
//! parts; biases `b_ih`/`b_hh` are [3*hidden] each. The hidden state `h` and output
//! `h'` are Q8.24 in [-1, 1]. The reset-gated recurrent term is requantized to Q8.24
//! before the element-wise multiply by r (keeping every intermediate within i64).
//!
//! [GruCell::step] is **Jacobi** (all gates read the incoming state `h_in`; the new
//! state goes to `h_out`), which is the correct recurrent semantics — the caller
//! swaps the two buffers between steps.
//!
//! This is a deterministic *interface/design*, not a trained or verified model.

use crate::activation::{requant_q16_to_q8, sigmoid_q8, tanh_q8, Q8, Q8_ONE};

/// A fixed-point GRU cell over borrowed (no-alloc) Q8.24 weight/bias slices.
#[derive(Clone, Copy)]
pub struct GruCell<'a> {
    pub input_size: usize,
    pub hidden_size: usize,
    /// [3*hidden][input], gate-major z,r,n.
    pub w_ih: &'a [Q8],
    /// [3*hidden][hidden], gate-major z,r,n.
    pub w_hh: &'a [Q8],
    /// [3*hidden] input bias, gate-major z,r,n.
    pub b_ih: &'a [Q8],
    /// [3*hidden] recurrent bias, gate-major z,r,n.
    pub b_hh: &'a [Q8],
}

impl<'a> GruCell<'a> {
    pub const fn new(
        input_size: usize,
        hidden_size: usize,
        w_ih: &'a [Q8],
        w_hh: &'a [Q8],
        b_ih: &'a [Q8],
        b_hh: &'a [Q8],
    ) -> Self {
        Self {
            input_size,
            hidden_size,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
        }
    }

    /// One GRU step. `h_in` is the incoming hidden state, `h_out` receives the
    /// next hidden state, `x` the current input. All Q8.24.
    ///
    /// **Precondition:** slice lengths match the documented shapes.
    pub fn step(&self, x: &[Q8], h_in: &[Q8], h_out: &mut [Q8]) {
        let hs = self.hidden_size;
        for g in 0..hs {
            // ---- z gate (update) ----
            let mut z_acc = (self.b_ih[g] as i64 + self.b_hh[g] as i64) << 24;
            for (i, &xi) in x.iter().enumerate() {
                z_acc += (self.w_ih[g * self.input_size + i] as i64) * (xi as i64);
            }
            for (j, &hj) in h_in.iter().enumerate() {
                z_acc += (self.w_hh[g * hs + j] as i64) * (hj as i64);
            }
            let z = sigmoid_q8(z_acc);

            // ---- r gate (reset) ----
            let r_off = hs;
            let mut r_acc = (self.b_ih[r_off + g] as i64 + self.b_hh[r_off + g] as i64) << 24;
            for (i, &xi) in x.iter().enumerate() {
                r_acc += (self.w_ih[(r_off + g) * self.input_size + i] as i64) * (xi as i64);
            }
            for (j, &hj) in h_in.iter().enumerate() {
                r_acc += (self.w_hh[(r_off + g) * hs + j] as i64) * (hj as i64);
            }
            let r = sigmoid_q8(r_acc);

            // ---- n candidate: (W_in x + b_in) + r * (W_hn h + b_hn) ----
            let n_off = 2 * hs;
            let mut n_in = (self.b_ih[n_off + g] as i64 + self.b_hh[n_off + g] as i64) << 24;
            for (i, &xi) in x.iter().enumerate() {
                n_in += (self.w_ih[(n_off + g) * self.input_size + i] as i64) * (xi as i64);
            }
            let mut n_rec = 0i64;
            for (j, &hj) in h_in.iter().enumerate() {
                n_rec += (self.w_hh[(n_off + g) * hs + j] as i64) * (hj as i64);
            }
            // Gate only the recurrent part: requantize n_rec to Q8.24, then
            // r * n_rec_q8 is Q16.48 (within range since |r| <= 1, |n_rec_q8| <= 128).
            let n_rec_q8 = requant_q16_to_q8(n_rec);
            let n_full = n_in + (r as i64) * (n_rec_q8 as i64); // Q16.48
            let n = tanh_q8(n_full);

            // ---- h' = (1 - z) * n + z * h ----
            let zc = Q8_ONE - z;
            let h_acc = (zc as i64) * (n as i64) + (z as i64) * (h_in[g] as i64); // Q16.48
            h_out[g] = requant_q16_to_q8(h_acc);
        }
    }
}
