// One whole encoder layer of an FP8 encoder graph (encoder-r<R>.fp8.s16.onnx)
// as our own kernels around cuBLASLt's FP8 products (measured in the
// layer trial). FRAMES, CACHED, T and CONV_SLOTS are the lookahead's, from the
// header the backend puts in front of this file (src/shape.rs).
// Every quantiser of the graph is applied where the graph applies it, with
// the fp16 rounding of each fp16 op and of each DequantizeLinear output.
//
// The fp16 path is each kernel without
// its quantisers and channel factors, from fp16 products: the `16` kernels,
// the same templates with Q8 false. It rounds to fp16 at the points
// tools/cuda/layer16.py's ROUNDS lists, and nowhere else. With TRACE16
// defined (the check's build), each of them writes its fp32 value at each
// point to `trace`, slot by slot, before rounding it.
//
// Activations are token-major, [row][frame][channel]. Each product runs at
// its smallest channel scale (cuBLASLt plans FP8 at one scale per operand),
// so its consumer multiplies channel c by f[c] first (attn.cu).
//
// State, in place:
// - K and V rings, FRAMES slots of FP8 a row each, at the K and V
//   quantisers' scales: time position p of a row is slot (head + p) %
//   FRAMES, positions below CACHED cached, the T from CACHED this step's.
// - The conv cache's ring, CONV_SLOTS slots of fp16 a row: position p is
//   slot (chead + p) % CONV_SLOTS, 0..7 cached, the T from 8 this step's.
// `advance` moves both heads by T after the step.
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#ifdef TRACE16
#define TRACE_PARAM , float* trace
#define TRACE_PTR trace
#define TRACE(slot, n, i, v) trace[(size_t)(slot) * (n) + (i)] = (v)
#else
#define TRACE_PARAM
#define TRACE_PTR nullptr
#define TRACE(slot, n, i, v)
#endif

#define HEADS 8
#define DK 128
#define D (HEADS * DK)
#define CONV_CACHE 8
#define KW 9
#define NT 256
#define PER (D / NT)

__device__ __forceinline__ unsigned char to_fp8(float v) {
  return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float from_fp8(unsigned char b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

__device__ __forceinline__ float h(float v) { return __half2float(__float2half_rn(v)); }

__device__ __forceinline__ float dq(unsigned char b, float s) { return h(from_fp8(b) * s); }

// QuantizeLinear then DequantizeLinear; `inv` is 1 / s (attn.cu's fq).
// QuantizeLinear: v / s in fp32, rounded to e4m3 half to even. v * inv alone, inv = 1 / s, can miss the
// fp32 quotient by an ulp and so break an exact tie the other way; one residual step, with the residual
// exact through the FMA, gives the quotient itself (checked against the division by the host's
// layer-quant over every finite fp16 input at every scale). The step turns -0 into +0, a different
// FP8 byte, so the sign is the product's.
__device__ __forceinline__ unsigned char q8(float v, float s, float inv) {
  const float q = v * inv;
  const float r = fmaf(-q, s, v);
  return to_fp8(copysignf(fmaf(r, inv, q), q));
}

// QuantizeLinear then DequantizeLinear.
__device__ __forceinline__ float fq(float v, float s, float inv) { return dq(q8(v, s, inv), s); }

__device__ __forceinline__ float sigmoid_h(float v) { return h(1.f / (1.f + expf(-v))); }

__device__ __forceinline__ float swish_h(float v) { return h(v * sigmoid_h(v)); }

// The sum over a block of NT threads; `red` holds NT / 32 floats.
__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < NT / 32; i++) s += red[i];
  return s;
}

// LayerNormalization over D channels held PER a thread (channel c = tid * PER + i),
// in fp32, rounded to fp16 once at the end.
__device__ __forceinline__ void layer_norm(const float* x, float* y, const float* g, const float* b, float eps,
                                           float* red) {
  float s = 0.f;
  for (int i = 0; i < PER; i++) s += x[i];
  const float mean = block_sum(s, red) / D;
  float q = 0.f;
  for (int i = 0; i < PER; i++) q += (x[i] - mean) * (x[i] - mean);
  const float inv = 1.f / sqrtf(block_sum(q, red) / D + eps);
  const int c0 = threadIdx.x * PER;
  for (int i = 0; i < PER; i++) y[i] = h((x[i] - mean) * inv * g[c0 + i] + b[c0 + i]);
}

// layer_norm before its fp16 rounding: the fp16 path's, which traces it.
__device__ __forceinline__ void layer_norm_raw(const float* x, float* y, const float* g, const float* b, float eps,
                                               float* red) {
  float s = 0.f;
  for (int i = 0; i < PER; i++) s += x[i];
  const float mean = block_sum(s, red) / D;
  float q = 0.f;
  for (int i = 0; i < PER; i++) q += (x[i] - mean) * (x[i] - mean);
  const float inv = 1.f / sqrtf(block_sum(q, red) / D + eps);
  const int c0 = threadIdx.x * PER;
  for (int i = 0; i < PER; i++) y[i] = (x[i] - mean) * inv * g[c0 + i] + b[c0 + i];
}

// FF1's input: the layer input's quantiser, FF1's norm and quantiser, to the
// FP8 bytes FF1's first product reads; in fp16, the norm alone to fp16
// (trace slot 0, the norm). One block per token.
template <bool Q8>
__device__ __forceinline__ void ln_in_(const __half* x, unsigned char* out8, __half* out16, const float* g,
                                       const float* b, float eps, float s_in, float s_out, float* trace) {
  if constexpr (Q8) {
    __shared__ float red[NT / 32];
    const size_t at = (size_t)blockIdx.x * D + threadIdx.x * PER;
    float v[PER], y[PER];
    const float iin = 1.f / s_in, iout = 1.f / s_out;
    for (int i = 0; i < PER; i++) v[i] = fq(__half2float(x[at + i]), s_in, iin);
    layer_norm(v, y, g, b, eps, red);
    for (int i = 0; i < PER; i++) out8[at + i] = q8(y[i], s_out, iout);
  } else {
    __shared__ float red[NT / 32];
    const size_t at = (size_t)blockIdx.x * D + threadIdx.x * PER;
    float v[PER], y[PER];
    for (int i = 0; i < PER; i++) v[i] = __half2float(x[at + i]);
    layer_norm_raw(v, y, g, b, eps, red);
    for (int i = 0; i < PER; i++) {
      TRACE(0, (size_t)gridDim.x * D, at + i, y[i]);
      out16[at + i] = __float2half_rn(y[i]);
    }
  }
}
extern "C" __global__ void __launch_bounds__(NT) ln_in(const __half* x, unsigned char* out8, const float* g,
                                                       const float* b, float eps, float s_in, float s_out) {
  ln_in_<true>(x, out8, nullptr, g, b, eps, s_in, s_out, nullptr);
}
extern "C" __global__ void __launch_bounds__(NT) ln_in16(const __half* x, __half* out, const float* g,
                                                         const float* b, float eps TRACE_PARAM) {
  ln_in_<false>(x, nullptr, out, g, b, eps, 1.f, 1.f, TRACE_PTR);
}

// An FF's activation between its products: the first product's channel
// factor, swish (Sigmoid and Mul, each rounded to fp16), its quantiser.
// `n` elements of `width` channels, 8 a thread.
extern "C" __global__ void __launch_bounds__(NT) swish_q(const __half* g, const float* f, unsigned char* out8,
                                                         int n, int width, float s) {
  const size_t at = ((size_t)blockIdx.x * NT + threadIdx.x) * 8;
  if (at >= (size_t)n) return;
  const int c0 = (int)(at % width);
  const float inv = 1.f / s;
  __half v[8];
  unsigned char q[8];
  *(uint4*)v = *(const uint4*)(g + at);
  for (int i = 0; i < 8; i++) q[i] = q8(swish_h(h(__half2float(v[i]) * f[c0 + i])), s, inv);
  *(uint2*)(out8 + at) = *(uint2*)q;
}

// swish_q without its factor and quantiser: the fp16 path's (trace slots 0
// the Sigmoid, 1 the Mul). Its own body: through a template, NVRTC 13.4 gives
// swish_q other code at sm_120 (tools/cuda/fp8_code.py).
extern "C" __global__ void __launch_bounds__(NT) swish16(const __half* g, __half* out, int n TRACE_PARAM) {
  const size_t at = ((size_t)blockIdx.x * NT + threadIdx.x) * 8;
  if (at >= (size_t)n) return;
  __half v[8], o[8];
  *(uint4*)v = *(const uint4*)(g + at);
  for (int i = 0; i < 8; i++) {
    const float x = __half2float(v[i]);
    const float sig = 1.f / (1.f + expf(-x));
    TRACE(0, n, at + i, sig);
    const float m = x * h(sig);
    TRACE(1, n, at + i, m);
    o[i] = __float2half_rn(m);
  }
  *(uint4*)(out + at) = *(uint4*)o;
}

// Where a product's output meets the residual stream, one block per token.
// The four places differ as the graph does (layer_ref.py):
//   FF1:  sum = resid + Q(0.5 * out); writes the raw sum (attention's add
//         reads it unquantised) and normalises Q(sum).
//   ATT:  sum = resid + Q(out); writes and normalises Q(sum).
//   CONV: sum = resid + out; writes and normalises Q(sum).
//   FF2:  sum = resid + Q(0.5 * out); normalises the raw sum, writes the
//         norm in fp16 (the layer's output).
// The norm goes out through its quantiser as FP8 bytes, except FF2's.
// In fp16 there are no quantisers: the sum is the raw sum at every place,
// written where a later place reads it, and the norm goes out in fp16
// (trace slots 0 the half, at FF1 and FF2; 1 the sum; 2 the norm).
enum Place { FF1, ATT, CONV, FF2 };

template <Place P, bool Q8 = true>
__device__ __forceinline__ void res_ln(const __half* g, const float* f, const __half* resid, __half* sum_out,
                                       unsigned char* norm8, __half* norm16, const float* lg, const float* lb,
                                       float eps, float s_branch, float s_sum, float s_norm, float* trace = nullptr) {
  if constexpr (Q8) {
    __shared__ float red[NT / 32];
    const int c0 = threadIdx.x * PER;
    const size_t at = (size_t)blockIdx.x * D + c0;
    const float ib = 1.f / s_branch, isum = 1.f / s_sum, inorm = 1.f / s_norm;
    float x[PER], y[PER];
    for (int i = 0; i < PER; i++) {
      float o = h(__half2float(g[at + i]) * f[c0 + i]);
      if (P == FF1 || P == FF2) o = fq(h(o * 0.5f), s_branch, ib);
      if (P == ATT) o = fq(o, s_branch, ib);
      const float sum = h(__half2float(resid[at + i]) + o);
      if (P == FF1) {
        sum_out[at + i] = __float2half_rn(sum);
        x[i] = fq(sum, s_sum, isum);
      } else if (P == FF2) {
        x[i] = sum;
      } else {
        x[i] = fq(sum, s_sum, isum);
        sum_out[at + i] = __float2half_rn(x[i]);
      }
    }
    layer_norm(x, y, lg, lb, eps, red);
    if (P == FF2) {
      for (int i = 0; i < PER; i++) norm16[at + i] = __float2half_rn(y[i]);
    } else {
      for (int i = 0; i < PER; i++) norm8[at + i] = q8(y[i], s_norm, inorm);
    }
  } else {
    __shared__ float red[NT / 32];
    const int c0 = threadIdx.x * PER;
    const size_t at = (size_t)blockIdx.x * D + c0;
    const size_t nt = (size_t)gridDim.x * D;
    float x[PER], y[PER];
    for (int i = 0; i < PER; i++) {
      float o = __half2float(g[at + i]);
      if (P == FF1 || P == FF2) {
        const float hv = o * 0.5f;
        TRACE(0, nt, at + i, hv);
        o = h(hv);
      }
      const float s32 = __half2float(resid[at + i]) + o;
      TRACE(1, nt, at + i, s32);
      x[i] = h(s32);
      if (P != FF2) sum_out[at + i] = __float2half_rn(x[i]);
    }
    layer_norm_raw(x, y, lg, lb, eps, red);
    for (int i = 0; i < PER; i++) {
      TRACE(2, nt, at + i, y[i]);
      norm16[at + i] = __float2half_rn(y[i]);
    }
  }
}

#define RES_LN(name, P)                                                                                   \
  extern "C" __global__ void __launch_bounds__(NT)                                                        \
      name(const __half* g, const float* f, const __half* resid, __half* sum_out, unsigned char* norm8,   \
           __half* norm16, const float* lg, const float* lb, float eps, float s_branch, float s_sum,      \
           float s_norm) {                                                                                \
    res_ln<P>(g, f, resid, sum_out, norm8, norm16, lg, lb, eps, s_branch, s_sum, s_norm);                 \
  }
RES_LN(res_ln_ff1, FF1)
RES_LN(res_ln_att, ATT)
RES_LN(res_ln_conv, CONV)
RES_LN(res_ln_ff2, FF2)

// The fp16 places: the product's fp16 output, the residual, the sum out
// (unused at FF2) and the norm in fp16.
#define RES_LN16(name, P)                                                                                 \
  extern "C" __global__ void __launch_bounds__(NT)                                                        \
      name(const __half* g, const __half* resid, __half* sum_out, __half* norm16, const float* lg,         \
           const float* lb, float eps TRACE_PARAM) {                                                      \
    res_ln<P, false>(g, nullptr, resid, sum_out, nullptr, norm16, lg, lb, eps, 1.f, 1.f, 1.f, TRACE_PTR);  \
  }
RES_LN16(res_ln16_ff1, FF1)
RES_LN16(res_ln16_att, ATT)
RES_LN16(res_ln16_conv, CONV)
RES_LN16(res_ln16_ff2, FF2)

// K and V of `n` frames a row into the rings at time positions p0..p0+n-1:
// the K/V product's channel factors, then the K and V quantisers (Q8) or
// fp16 as the graph leaves them (kv_write16: an fp16 core's rings). One
// block per (frame, row), 128 threads of 8 channels. Row r's rings start
// rows[r] * stride bytes in; the other inputs are by row.
template <bool Q8>
__device__ __forceinline__ void kv_write_(const __half* kv, const float* f, unsigned char* kring, unsigned char* vring,
                                          const int* rows, unsigned long long stride, const int* head, int n, int p0,
                                          float sk, float sv) {
  const int i = blockIdx.x, r = blockIdx.y, c0 = threadIdx.x * 8;
  const int slot = (head[r] + p0 + i) % FRAMES;
  const __half* src = kv + ((size_t)r * n + i) * 2 * D;
  __half a[8], b[8];
  *(uint4*)a = *(const uint4*)(src + c0);
  *(uint4*)b = *(const uint4*)(src + D + c0);
  if constexpr (Q8) {
    const float ik = 1.f / sk, iv = 1.f / sv;
    unsigned char qk[8], qv[8];
    for (int j = 0; j < 8; j++) {
      qk[j] = q8(h(__half2float(a[j]) * f[c0 + j]), sk, ik);
      qv[j] = q8(h(__half2float(b[j]) * f[D + c0 + j]), sv, iv);
    }
    const size_t at = (size_t)rows[r] * stride + (size_t)slot * D + c0;
    *(uint2*)(kring + at) = *(uint2*)qk;
    *(uint2*)(vring + at) = *(uint2*)qv;
  } else {
    __half hk[8], hv[8];
    for (int j = 0; j < 8; j++) {
      hk[j] = __float2half_rn(h(__half2float(a[j]) * f[c0 + j]));
      hv[j] = __float2half_rn(h(__half2float(b[j]) * f[D + c0 + j]));
    }
    const size_t at = (size_t)rows[r] * stride + ((size_t)slot * D + c0) * 2;
    *(uint4*)(kring + at) = *(uint4*)hk;
    *(uint4*)(vring + at) = *(uint4*)hv;
  }
}

#define KV_PARAMS                                                                                             \
  const __half *kv, const float *f, unsigned char *kring, unsigned char *vring, const int *rows,             \
      unsigned long long stride, const int *head, int n, int p0, float sk, float sv
#define KV_ARGS kv, f, kring, vring, rows, stride, head, n, p0, sk, sv
extern "C" __global__ void __launch_bounds__(128) kv_write(KV_PARAMS) { kv_write_<true>(KV_ARGS); }
extern "C" __global__ void __launch_bounds__(128) kv_write16(KV_PARAMS) { kv_write_<false>(KV_ARGS); }

struct Scales {
  float x, pos_in, p, q_u, q_v, k, v, ac, prob, ctx, div, fill, fill_after;
};

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Calibration's larger of two readings, as calibrate.cu's: a NaN kept for
// calibration to refuse, where fmaxf drops it.
__device__ __forceinline__ float calib_larger(float m, float a) { return (a > m || isnan(a)) ? a : m; }

__device__ __forceinline__ float calib_warp_larger(float m) {
  for (int o = 16; o > 0; o >>= 1) m = calib_larger(m, __shfl_xor_sync(0xffffffffu, m, o));
  return m;
}

// Each warp's run of slots: the last warp's is shorter when FRAMES is not a
// multiple of 4. SHORT is a constant, so the run's bound check costs nothing
// where every run is whole.
#define PER_WARP ((FRAMES + 3) / 4)
#define SHORT (FRAMES % 4 != 0)
// The softmax reads a frame's scores 32 at a time, 3 a lane.
static_assert(FRAMES <= 96, "the softmax takes at most 96 frames");
// attn_core's score, part, qu and qv within a block's 48 KiB of static shared
// memory (src/shape.rs core_shared).
static_assert(sizeof(float) * (T * FRAMES + 4 * T * DK + 2 * T * DK) <= 49152,
              "the attention core's shared arrays pass 48 KiB");

// A lane's 4 channels of a ring slot or position row: FP8 bytes through
// their quantiser's scale (Q8), or fp16.
template <bool Q8>
struct Lane4;
template <>
struct Lane4<true> {
  using W = uchar4;
  static __device__ __forceinline__ void get(W w, float s, float out[4]) {
    out[0] = dq(w.x, s), out[1] = dq(w.y, s), out[2] = dq(w.z, s), out[3] = dq(w.w, s);
  }
};
template <>
struct Lane4<false> {
  using W = uint2;
  static __device__ __forceinline__ void get(W w, float, float out[4]) {
    __half v[4];
    *(uint2*)v = w;
    for (int i = 0; i < 4; i++) out[i] = __half2float(v[i]);
  }
};

// attn.cu's attn_core. With Q8, K and V from the FP8 rings, already through
// their quantisers, and every quantiser the FP8 graph puts in the core; else
// the core as the 80 ms graph leaves it, fp16 rings and table, no quantiser
// but the context's (attn_core16). One block per (head, row), 4 warps. Row
// r's rings start rows[r] * stride bytes in; the other inputs are by row.
// Query frame t sits at time position CACHED + t, and its position term for
// slot position pos is row pos + T - 1 - t of the head's position table.
#define CORE_PARAMS                                                                                            \
  const __half *q, const float *fq_, const unsigned char *kring, const unsigned char *vring,                   \
      const unsigned char *p8, const float *bias_u, const float *bias_v, const unsigned char *mask,           \
      const int *head, const int *rows, unsigned long long stride, unsigned char *ctx, Scales s
#define CORE_ARGS q, fq_, kring, vring, p8, bias_u, bias_v, mask, head, rows, stride, ctx, s
// With CALIB (attn_core16c, a CALIB16 build), it also writes member 0's
// core roles' largest magnitudes, over the slots it does not mask, into
// calib[slot] on: q_u, q_v, k, v, ac, prob (calibrate.cu's slots).
template <bool Q8, bool CTX16 = false, bool CALIB = false>
__device__ __forceinline__ void attn_core(CORE_PARAMS, float* calib = nullptr, int slot = 0) {
  using L = Lane4<Q8>;
  constexpr int E = Q8 ? 1 : 2;  // bytes an element of the rings and the table
  const int hd = blockIdx.x, r = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, d0 = lane * 4, c0 = hd * DK + d0;
  __shared__ float score[T][FRAMES];
  __shared__ float part[4][T][DK];
  // Q+u and Q+v, each lane its own 4 channels: in registers they spill at T=14.
  __shared__ float qu[T][DK], qv[T][DK];

  const int s0 = warp * PER_WARP;
  const int n = min(PER_WARP, FRAMES - s0);
  typename L::W kr[PER_WARP], vr[PER_WARP];
#pragma unroll
  for (int i = 0; i < PER_WARP; i++)
    if (!SHORT || i < n)
      kr[i] = *(const typename L::W*)(kring + (size_t)rows[r] * stride + ((size_t)(s0 + i) * D + c0) * E);
#pragma unroll
  for (int i = 0; i < PER_WARP; i++)
    if (!SHORT || i < n)
      vr[i] = *(const typename L::W*)(vring + (size_t)rows[r] * stride + ((size_t)(s0 + i) * D + c0) * E);

  const float iqu = 1.f / s.q_u, iqv = 1.f / s.q_v, iac = 1.f / s.ac;
  for (int t = warp; t < T; t += 4) {
    for (int i = 0; i < 4; i++) {
      const float qq = h(__half2float(q[((size_t)r * T + t) * D + c0 + i]) * fq_[c0 + i]);
      qu[t][d0 + i] = Q8 ? fq(h(qq + bias_u[c0 + i]), s.q_u, iqu) : h(qq + bias_u[c0 + i]);
      qv[t][d0 + i] = Q8 ? fq(h(qq + bias_v[c0 + i]), s.q_v, iqv) : h(qq + bias_v[c0 + i]);
    }
  }
  __syncthreads();
  // Member 0's readings, each thread's own until the warps' end.
  float m_qu = 0.f, m_qv = 0.f, m_k = 0.f, m_v = 0.f, m_ac = 0.f, m_prob = 0.f;
  if constexpr (CALIB) {
    if (r == 0)
      for (int i = threadIdx.x; i < T * DK; i += blockDim.x) {
        m_qu = calib_larger(m_qu, fabsf(qu[i / DK][i % DK]));
        m_qv = calib_larger(m_qv, fabsf(qv[i / DK][i % DK]));
      }
  }
  const int h0 = head[r];
  const unsigned char* pt = p8 + (size_t)hd * (FRAMES + T - 1) * DK * E;
#pragma unroll
  for (int i = 0; i < PER_WARP; i++) {
    if (SHORT && i >= n) break;
    const int pos = (s0 + i - h0 + FRAMES) % FRAMES;
    float k[4];
    L::get(kr[i], s.k, k);
    if constexpr (CALIB) {
      if (r == 0 && !mask[(size_t)r * T * FRAMES + pos])
        for (int j = 0; j < 4; j++) m_k = calib_larger(m_k, fabsf(k[j]));
    }
    // Two query frames at a time: their four warp sums run together, and
    // all T frames' at once spill at T=14.
    for (int t0 = 0; t0 < T; t0 += 2) {
      float ac[2] = {0.f, 0.f}, bd[2] = {0.f, 0.f};
      for (int g = 0; g < 2 && t0 + g < T; g++) {
        const int t = t0 + g;
        float p[4];
        L::get(*(const typename L::W*)(pt + ((pos + T - 1 - t) * DK + d0) * E), s.p, p);
        for (int j = 0; j < 4; j++) {
          ac[g] += qu[t][d0 + j] * k[j];
          bd[g] += qv[t][d0 + j] * p[j];
        }
      }
      for (int g = 0; g < 2 && t0 + g < T; g++) {
        ac[g] = warp_sum(ac[g]);
        bd[g] = warp_sum(bd[g]);
      }
      if (lane == 0) {
        for (int g = 0; g < 2 && t0 + g < T; g++) {
          const int t = t0 + g;
          const float a = Q8 ? fq(h(ac[g]), s.ac, iac) : h(ac[g]);
          if constexpr (CALIB) {
            if (r == 0 && !mask[((size_t)r * T + t) * FRAMES + pos]) m_ac = calib_larger(m_ac, fabsf(a));
          }
          const float sc = h(h(a + h(bd[g])) / s.div);
          score[t][pos] = mask[((size_t)r * T + t) * FRAMES + pos] ? s.fill : sc;
        }
      }
    }
  }
  __syncthreads();

  for (int t = warp; t < T; t += 4) {
    const float ip = 1.f / s.prob;
    float v[3], m = -__int_as_float(0x7f800000);
    for (int i = 0; i < 3; i++) {
      const int j = lane + 32 * i;
      v[i] = j < FRAMES ? score[t][j] : -__int_as_float(0x7f800000);
      m = fmaxf(m, v[i]);
    }
    m = warp_max(m);
    float e[3], sum = 0.f;
    for (int i = 0; i < 3; i++) {
      e[i] = lane + 32 * i < FRAMES ? expf(v[i] - m) : 0.f;
      sum += e[i];
    }
    sum = warp_sum(sum);
    for (int i = 0; i < 3; i++) {
      const int j = lane + 32 * i;
      if (j < FRAMES) {
        const float pr = mask[((size_t)r * T + t) * FRAMES + j] ? s.fill_after : h(e[i] / sum);
        if constexpr (CALIB) {
          if (r == 0) m_prob = calib_larger(m_prob, fabsf(pr));
        }
        score[t][j] = Q8 ? fq(pr, s.prob, ip) : pr;
      }
    }
  }
  __syncthreads();

  float acc[T][4] = {};
#pragma unroll
  for (int i = 0; i < PER_WARP; i++) {
    if (SHORT && i >= n) break;
    const int pos = (s0 + i - h0 + FRAMES) % FRAMES;
    float v[4];
    L::get(vr[i], s.v, v);
    if constexpr (CALIB) {
      if (r == 0 && !mask[(size_t)r * T * FRAMES + pos])
        for (int j = 0; j < 4; j++) m_v = calib_larger(m_v, fabsf(v[j]));
    }
    for (int t = 0; t < T; t++) {
      const float w = score[t][pos];
      for (int j = 0; j < 4; j++) acc[t][j] += w * v[j];
    }
  }
  for (int t = 0; t < T; t++)
    for (int j = 0; j < 4; j++) part[warp][t][d0 + j] = acc[t][j];
  __syncthreads();

  const int d = threadIdx.x;
  const float ic = 1.f / s.ctx;
  for (int t = 0; t < T; t++) {
    const float c = part[0][t][d] + part[1][t][d] + part[2][t][d] + part[3][t][d];
    // The line below is tools/cuda/core_trace.py's anchor: kept as it is.
    if constexpr (!CTX16)
    ctx[((size_t)r * T + t) * D + hd * DK + d] = q8(h(c), s.ctx, ic);
    if constexpr (CTX16) ((__half*)ctx)[((size_t)r * T + t) * D + hd * DK + d] = __float2half_rn(c);
  }
  if constexpr (CALIB) {
    if (r == 0) {
      const float m[6] = {m_qu, m_qv, m_k, m_v, m_ac, m_prob};
      for (int i = 0; i < 6; i++) {
        const float w = calib_warp_larger(m[i]);
        if (lane == 0) atomicMax((unsigned int*)(calib + slot + i), __float_as_uint(w));
      }
    }
  }
}
extern "C" __global__ void __launch_bounds__(128) attn_core8(CORE_PARAMS) { attn_core<true>(CORE_ARGS); }
extern "C" __global__ void __launch_bounds__(128) attn_core16(CORE_PARAMS) { attn_core<false>(CORE_ARGS); }
// The fp16 path's core: attn_core16 with its context in fp16, `ctx` an __half*.
extern "C" __global__ void __launch_bounds__(128) attn_core16h(CORE_PARAMS) { attn_core<false, true>(CORE_ARGS); }
#ifdef CALIB16
// attn_core16h with calibration's readings of member 0's core roles.
extern "C" __global__ void __launch_bounds__(128) attn_core16c(CORE_PARAMS, float* calib, int slot) {
  attn_core<false, true, true>(CORE_ARGS, calib, slot);
}
#endif

// The convolution module after its first product, one block per row: the
// product's channel factors, GLU (Split, Sigmoid, Mul), the frame mask
// (masked frames are `fill`), the two new frames into the cache ring, the
// depthwise convolution over cache and new frames (fp16 weights, one
// rounding), its LayerNorm over channels, swish, and the second product's
// quantiser, to FP8 bytes. `dw` (if not null) gets the depthwise output.
// Row r's ring starts rows[r] * stride bytes in; the other inputs are by row.
// In fp16, no channel factors and no quantiser: swish to fp16 (trace slots
// 0 the GLU's Sigmoid, 1 its Mul, 2 the depthwise sum, 3 the norm, 4
// swish's Sigmoid, 5 its Mul, each by (row, frame, channel)).
template <bool Q8>
__device__ __forceinline__ void conv_module_(
    const __half* g, const float* f, const unsigned char* fmask, __half* cring, const int* rows,
    unsigned long long stride, const int* chead,
    const float* w, const float* lg, const float* lb, float eps, float fill, float s_out, unsigned char* out8,
    __half* out16, __half* dw, float* trace) {
  if constexpr (Q8) {
    __shared__ float red[NT / 32];
    const int r = blockIdx.x, c0 = threadIdx.x * PER;
    const int h0 = chead[r];
    __half* ring = (__half*)((unsigned char*)cring + (size_t)rows[r] * stride);
    for (int t = 0; t < T; t++) {
      const size_t at = ((size_t)r * T + t) * 2 * D;
      const bool masked = fmask[(size_t)r * T + t];
      for (int i = 0; i < PER; i++) {
        const int c = c0 + i;
        const float a = h(__half2float(g[at + c]) * f[c]);
        const float b = h(__half2float(g[at + D + c]) * f[D + c]);
        const float glu = masked ? fill : h(a * sigmoid_h(b));
        ring[(size_t)((h0 + CONV_CACHE + t) % CONV_SLOTS) * D + c] = __float2half_rn(glu);
      }
    }
    // Each thread reads back only its own channels, so no barrier is needed.
    // A frame at a time: all T frames' depthwise outputs at once spill at T=14.
    const float iout = 1.f / s_out;
    for (int t = 0; t < T; t++) {
      float x[PER], y[PER];
      for (int i = 0; i < PER; i++) {
        const int c = c0 + i;
        float acc = 0.f;
        for (int j = 0; j < KW; j++) acc += w[c * KW + j] * __half2float(ring[(size_t)((h0 + t + j) % CONV_SLOTS) * D + c]);
        x[i] = h(acc);
        if (dw) dw[((size_t)r * T + t) * D + c] = __float2half_rn(x[i]);
      }
      layer_norm(x, y, lg, lb, eps, red);
      for (int i = 0; i < PER; i++) out8[((size_t)r * T + t) * D + c0 + i] = q8(swish_h(y[i]), s_out, iout);
    }
  } else {
    __shared__ float red[NT / 32];
    const int r = blockIdx.x, c0 = threadIdx.x * PER;
    const int h0 = chead[r];
    __half* ring = (__half*)((unsigned char*)cring + (size_t)rows[r] * stride);
    const size_t nt = (size_t)gridDim.x * T * D;
    for (int t = 0; t < T; t++) {
      const size_t at = ((size_t)r * T + t) * 2 * D;
      const bool masked = fmask[(size_t)r * T + t];
      for (int i = 0; i < PER; i++) {
        const int c = c0 + i;
        const size_t e = ((size_t)r * T + t) * D + c;
        const float a = __half2float(g[at + c]), b = __half2float(g[at + D + c]);
        const float sig = 1.f / (1.f + expf(-b));
        TRACE(0, nt, e, sig);
        const float m = a * h(sig);
        TRACE(1, nt, e, m);
        ring[(size_t)((h0 + CONV_CACHE + t) % CONV_SLOTS) * D + c] = __float2half_rn(masked ? fill : m);
      }
    }
    for (int t = 0; t < T; t++) {
      float x[PER], y[PER];
      for (int i = 0; i < PER; i++) {
        const int c = c0 + i;
        float acc = 0.f;
        for (int j = 0; j < KW; j++) acc += w[c * KW + j] * __half2float(ring[(size_t)((h0 + t + j) % CONV_SLOTS) * D + c]);
        TRACE(2, nt, ((size_t)r * T + t) * D + c, acc);
        x[i] = h(acc);
        if (dw) dw[((size_t)r * T + t) * D + c] = __float2half_rn(x[i]);
      }
      layer_norm_raw(x, y, lg, lb, eps, red);
      for (int i = 0; i < PER; i++) {
        const size_t e = ((size_t)r * T + t) * D + c0 + i;
        TRACE(3, nt, e, y[i]);
        const float v = h(y[i]);
        const float sig = 1.f / (1.f + expf(-v));
        TRACE(4, nt, e, sig);
        const float m = v * h(sig);
        TRACE(5, nt, e, m);
        out16[e] = __float2half_rn(m);
      }
    }
  }
}
extern "C" __global__ void __launch_bounds__(NT) conv_module(
    const __half* g, const float* f, const unsigned char* fmask, __half* cring, const int* rows,
    unsigned long long stride, const int* chead,
    const float* w, const float* lg, const float* lb, float eps, float fill, float s_out, unsigned char* out8,
    __half* dw) {
  conv_module_<true>(g, f, fmask, cring, rows, stride, chead, w, lg, lb, eps, fill, s_out, out8, nullptr, dw, nullptr);
}
extern "C" __global__ void __launch_bounds__(NT) conv_module16(
    const __half* g, const unsigned char* fmask, __half* cring, const int* rows, unsigned long long stride,
    const int* chead, const float* w, const float* lg, const float* lb, float eps, float fill, __half* out16,
    __half* dw TRACE_PARAM) {
  conv_module_<false>(g, nullptr, fmask, cring, rows, stride, chead, w, lg, lb, eps, fill, 1.f, nullptr, out16, dw,
                      TRACE_PTR);
}

// After the step: each row's K/V ring head and conv ring head move by T.
extern "C" __global__ void advance(int* head, int* chead, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  head[r] = (head[r] + T) % FRAMES;
  chead[r] = (chead[r] + T) % CONV_SLOTS;
}

// The quantiser against QuantizeLinear's own division (the host's layer-quant): v[i] at scale s.
extern "C" __global__ void q8_check(const float* v, int n, float s, unsigned char* fast, unsigned char* divided) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    fast[i] = q8(v[i], s, 1.f / s);
    divided[i] = to_fp8(v[i] / s);
  }
}
