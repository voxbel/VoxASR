// The harness's own kernels, beside each language's: setup and
// read-back, never in the timed step.
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define HEADS 8
#define DK 128
#define D (HEADS * DK)

__device__ __forceinline__ unsigned char to_fp8(float v) {
  return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float from_fp8(unsigned char b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

// QuantizeLinear of n fp16 values to FP8 bytes.
extern "C" __global__ void quant(const __half* src, unsigned char* dst, int n, float s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = to_fp8(__half2float(src[i]) / s);
}

// linear_pos's output as the core reads it: FP8 of P / s_p by head, its
// first gridDim.y rows, the rows the core's relative shift reads
// (src/shape.rs, pos_table_rows). P [rows][D] arrives in fp16 short of its
// per-channel factor f (attn.cu, attn_core).
extern "C" __global__ void pos_table(const __half* P, const float* f, unsigned char* p8, float sp) {
  const int hd = blockIdx.x, j = blockIdx.y, d = threadIdx.x, c = hd * DK + d;
  const float v = __half2float(__float2half_rn(__half2float(P[(size_t)j * D + c]) * f[c]));
  p8[((size_t)hd * gridDim.y + j) * DK + d] = to_fp8(v / sp);
}

// pos_table for an fp16 attention core: P's rows in fp16, no quantiser.
extern "C" __global__ void pos_table16(const __half* P, const float* f, __half* p16) {
  const int hd = blockIdx.x, j = blockIdx.y, d = threadIdx.x, c = hd * DK + d;
  p16[((size_t)hd * gridDim.y + j) * DK + d] = __float2half_rn(__half2float(P[(size_t)j * D + c]) * f[c]);
}

// DequantizeLinear of n FP8 bytes to fp16.
extern "C" __global__ void dequant(const unsigned char* src, __half* dst, int n, float s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(from_fp8(src[i]) * s);
}

// Reads n 16-byte words, so the L2 holds them and nothing of the step's,
// and leaves no dirty line to write back during it.
extern "C" __global__ void flush(const uint4* buf, unsigned long long n, unsigned* sink) {
  unsigned acc = 0;
  for (unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const uint4 v = buf[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) *sink = acc;
}
