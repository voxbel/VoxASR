// FP8 calibration's instrument: each role's
// largest magnitude on a step's first member, into a slot of `out`, which
// the step zeroes first. A non-negative float's bits order as its value,
// and a NaN's above every finite one, so atomicMax on the bits keeps the
// largest and a NaN, which calibration then refuses.
#include <cuda_fp16.h>

__device__ __forceinline__ float larger(float m, float a) { return (a > m || isnan(a)) ? a : m; }

__device__ __forceinline__ float warp_larger(float m) {
  for (int o = 16; o > 0; o >>= 1) m = larger(m, __shfl_xor_sync(0xffffffffu, m, o));
  return m;
}

__device__ __forceinline__ void into(float* slot, float m) {
  atomicMax((unsigned int*)slot, __float_as_uint(m));
}

extern "C" __global__ void calib_zero(float* out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = 0.f;
}

// The largest magnitude of x's first n values, times `scale`, into out[slot].
extern "C" __global__ void calib_absmax16(const __half* x, int n, float scale, float* out, int slot) {
  float m = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    m = larger(m, fabsf(__half2float(x[i])));
  m = warp_larger(m);
  if ((threadIdx.x & 31) == 0) into(out + slot, m * scale);
}

// Each of x's first `frames` rows of `width` values: its largest magnitude
// into out[slot + row], one block a row.
extern "C" __global__ void calib_absmax16_frames(const __half* x, int width, float* out, int slot) {
  const __half* row = x + (size_t)blockIdx.x * width;
  float m = 0.f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) m = larger(m, fabsf(__half2float(row[i])));
  m = warp_larger(m);
  if ((threadIdx.x & 31) == 0) into(out + slot + blockIdx.x, m);
}
