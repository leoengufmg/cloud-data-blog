// Random initialization of Tensor views with a stateless, counter-based RNG.
// Element i (in row-major logical order) always gets the same value for a given seed,
// whatever the launch configuration, the strides or the number of elements written.
#pragma once
#include <cstdint>
#include "tensor.cuh"

// Fills the view with values uniform in [lo, hi] (hi itself only through float rounding).
void init_uniform(Tensor t, uint64_t seed, float lo, float hi);

// Fills the view with normal samples N(mean, std^2) via Box-Muller.
// Samples are truncated at about 5.77 standard deviations (24-bit uniforms).
void init_normal(Tensor t, uint64_t seed, float mean, float std);
