#!/usr/bin/env python3
"""Derive the piecewise-linear sigmoid Q8.24 constants used in src/activation.rs.

Knots at every integer k in -8..=8; value sigmoid(k)=1/(1+e^-k) rounded to Q8.24;
segment slopes rounded to Q8.24. Negative knots are the 1's-complement of the
positive ones (exact symmetry). Regenerates the Y0/SLOPE tables verbatim.
"""
import math

SC = 1 << 24

def sig(x):
    return 1.0 / (1.0 + math.exp(-x))

print("Y0 (k=0..=8):")
for k in range(9):
    print(f"  0x{round(sig(k)*SC):08x}, // {k}")
print("SLOPE (segments [0,1]..[7,8]):")
for k in range(8):
    s = sig(k + 1) - sig(k)
    print(f"  0x{round(s*SC):08x}, // [{k},{k+1}]")
