// The pre-encoder (NeMo's depthwise-striding subsampling, fp16 as in the
// package's FP8 graphs): the window's features through three stride-2 3x3
// convolutions and two pointwise ones, ReLUs between, to [frame][4352]
// for the output product. Activations are channels-last, [row][t][f][256],
// so the pointwise convolutions and the output product are plain products
// on cuBLASLt (src/pre.rs). Every tensor the graph names is rounded to
// fp16 where the graph rounds it.
//
// These kernels assume a whole window, as the server passes every one
// (backend-ort fills `length` with the window): the graph's time masks are
// all ones then, and none is applied.
#include <cuda_fp16.h>

#define C 256
#define K 3
#define STRIDE 2
// Padding before each axis; after-padding is implied by the output size.
#define PAD 2

// features [row][mel][t] in fp32, as the server's window, to x16
// [row][t][mel] in fp16: the graph's Cast and Transpose.
extern "C" __global__ void cast_t(const float* features, __half* x16, int mel, int t_len) {
  const int r = blockIdx.x, t = blockIdx.y;
  for (int f = threadIdx.x; f < mel; f += blockDim.x)
    x16[((size_t)r * t_len + t) * mel + f] = __float2half_rn(features[((size_t)r * mel + f) * t_len + t]);
}

// conv.0 (one input channel to C) with its bias, then ReLU: x16 [row][t][f]
// to y [row][to][fo][C]. One block a (row, output frame), a thread a channel.
extern "C" __global__ void conv0(const __half* x16, const __half* w, const __half* b, __half* y, int t_len, int f_len,
                                 int to_len, int fo_len) {
  const int r = blockIdx.x, to = blockIdx.y, c = threadIdx.x;
  float wc[K * K];
  for (int i = 0; i < K * K; i++) wc[i] = __half2float(w[c * K * K + i]);
  const float bc = __half2float(b[c]);
  for (int fo = 0; fo < fo_len; fo++) {
    float acc = bc;
    for (int dt = 0; dt < K; dt++) {
      const int t = to * STRIDE + dt - PAD;
      if (t < 0 || t >= t_len) continue;
      for (int df = 0; df < K; df++) {
        const int f = fo * STRIDE + df - PAD;
        if (f < 0 || f >= f_len) continue;
        acc = fmaf(wc[dt * K + df], __half2float(x16[((size_t)r * t_len + t) * f_len + f]), acc);
      }
    }
    y[(((size_t)r * to_len + to) * fo_len + fo) * C + c] = __float2half_rn(fmaxf(__half2float(__float2half_rn(acc)), 0.f));
  }
}

// A depthwise 3x3 stride-2 convolution with its bias (conv.2, conv.5):
// x [row][t][f][C] to y [row][to][fo][C]. One block a (row, output frame),
// a thread a channel.
extern "C" __global__ void dw(const __half* x, const __half* w, const __half* b, __half* y, int t_len, int f_len,
                              int to_len, int fo_len) {
  const int r = blockIdx.x, to = blockIdx.y, c = threadIdx.x;
  float wc[K * K];
  for (int i = 0; i < K * K; i++) wc[i] = __half2float(w[c * K * K + i]);
  const float bc = __half2float(b[c]);
  for (int fo = 0; fo < fo_len; fo++) {
    float acc = bc;
    for (int dt = 0; dt < K; dt++) {
      const int t = to * STRIDE + dt - PAD;
      if (t < 0 || t >= t_len) continue;
      for (int df = 0; df < K; df++) {
        const int f = fo * STRIDE + df - PAD;
        if (f < 0 || f >= f_len) continue;
        acc = fmaf(wc[dt * K + df], __half2float(x[(((size_t)r * t_len + t) * f_len + f) * C + c]), acc);
      }
    }
    y[(((size_t)r * to_len + to) * fo_len + fo) * C + c] = __float2half_rn(acc);
  }
}

// The output product's bias, on the frames the graph's Slice keeps: mm
// [row][frames][D] in fp16 (the product, rounded) plus b, rounded again, to
// out [row][frames - skip][D]. Two fp16 values sum exactly in fp32.
extern "C" __global__ void out_bias(const __half* mm, const __half* b, __half* out, int frames, int skip, int d) {
  const int r = blockIdx.x, t = blockIdx.y;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    out[((size_t)r * (frames - skip) + t) * d + i] =
        __float2half_rn(__half2float(mm[((size_t)r * frames + t + skip) * d + i]) + __half2float(b[i]));
}
