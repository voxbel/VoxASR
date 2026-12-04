// Ports inworld-voice-isolation 1.0.0's model.py and streaming.py: see src/isolator/NOTICE.
//
// The isolator's kernels, one attention block and one Mamba block on one lane.
// Tokens are laid out [stream][band][frame][width]: token n = (stream * BANDS + band) * frames + frame. The time
// paths run along a row's frames, the band paths across a (stream, frame)'s bands. Between kernels tensors are in
// the dtype the reference holds them in under bf16 autocast (the residual stream and the norms' outputs fp32,
// every product's output bf16); inside, every kernel computes in fp32.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define WIDTH 512
#define HEADS 8
#define HEAD 64
#define BANDS 46
#define INNER 1024
#define STATE 16
#define CONV 4
#define DT_RANK 32
#define NT 128

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float load(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ bf16 round_bf16(float v) { return __float2bfloat16_rn(v); }

// E4M3 as src/isolator/fp8.rs reads it: the nearest code, a tie to the even one, past 448 to 448; a code's value.
__device__ __forceinline__ unsigned char to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float from_e4m3(unsigned char c) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3)));
}
// An FP8 history element read back as src/isolator/fp8.rs's store holds it: the code's value times its scale, in bf16.
__device__ __forceinline__ float load8(const unsigned char* p, float scale) {
  return __bfloat162float(__float2bfloat16_rn(from_e4m3(*p) * scale));
}

// A block's sum of each thread's v; every thread gets it. `shared` holds NT / 32 floats.
__device__ __forceinline__ float block_sum(float v, float* shared) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  float s = 0.f;
  for (int w = 0; w < NT / 32; ++w) s += shared[w];
  return s;
}

// torch.nn.LayerNorm(512) of one token: the biased variance of the centred values, eps 1e-5.
__device__ __forceinline__ void layer_norm(const float* x, float* y, const float* g, const float* b,
                                           float* shared) {
  constexpr int PER = WIDTH / NT;
  float v[PER];
  float s = 0.f;
  for (int i = 0; i < PER; ++i) {
    v[i] = x[threadIdx.x + i * NT];
    s += v[i];
  }
  const float mean = block_sum(s, shared) / WIDTH;
  float q = 0.f;
  for (int i = 0; i < PER; ++i) {
    v[i] -= mean;
    q += v[i] * v[i];
  }
  const float inv = rsqrtf(block_sum(q, shared) / WIDTH + 1e-5f);
  for (int i = 0; i < PER; ++i) {
    const int j = threadIdx.x + i * NT;
    y[j] = v[i] * inv * g[j] + b[j];
  }
}

// The norm before a product: fp32 tokens in, their norm in bf16 out (the product's operand). A block a token.
extern "C" __global__ void __launch_bounds__(NT)
    ln_bf16(const float* x, bf16* out, const float* g, const float* b) {
  __shared__ float shared[NT / 32];
  __shared__ float y[WIDTH];
  const long n = blockIdx.x;
  layer_norm(x + n * WIDTH, y, g, b, shared);
  __syncthreads();
  for (int j = threadIdx.x; j < WIDTH; j += NT) out[n * WIDTH + j] = round_bf16(y[j]);
}

// output_proj's norm and the residual: a bf16 product's output normed in fp32 and added to the fp32 residual.
extern "C" __global__ void __launch_bounds__(NT)
    ln_add(const bf16* x, float* residual, const float* g, const float* b) {
  __shared__ float shared[NT / 32];
  __shared__ float in[WIDTH];
  __shared__ float y[WIDTH];
  const long n = blockIdx.x;
  for (int j = threadIdx.x; j < WIDTH; j += NT) in[j] = load(x + n * WIDTH + j);
  __syncthreads();
  layer_norm(in, y, g, b, shared);
  __syncthreads();
  for (int j = threadIdx.x; j < WIDTH; j += NT) residual[n * WIDTH + j] += y[j];
}

// The residual add: residual += d, d a bf16 product's output.
extern "C" __global__ void add_bf16(float* residual, const bf16* d, long count) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) residual[i] += load(d + i);
}

// The exact GELU, 0.5 x (1 + erf(x / sqrt 2)), torch.nn.GELU()'s default, as 0.5 x erfc(-x / sqrt 2): the sum
// 1 + erf cancels in fp32 for negative x, where the output is small.
extern "C" __global__ void gelu(const bf16* x, bf16* y, long count) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = load(x + i);
    y[i] = round_bf16(0.5f * v * erfcf(-v * 0.70710678118654752f));
  }
}

// An fp32 tensor as the bf16 operand of a product (autocast's cast).
extern "C" __global__ void to_bf16(const float* x, bf16* y, long count) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) y[i] = round_bf16(x[i]);
}

// A lane of a step: its row in a block's history slab, which slab (0 the main lanes', 1 the crossfade lanes'), that
// slab's slots, its age at the step's first frame, its row in the Mamba tail and state slabs ([row][band]...), and
// its stream's index among the step's streams. Token row r of a step is lane r / BANDS's band r % BANDS. A history
// slab is [row][band][head][slots][HEAD].
struct LaneRef {
  int hist;
  int fade;
  int slots;
  int first;
  int state;
  int stream;
};

__device__ __forceinline__ long hist_row(const LaneRef& L) { return (long)L.hist * BANDS * HEADS * L.slots * HEAD; }

// Rotary positions by lane age, and the history's write. qkv is the qkv product's output, [token][3][head][dim].
// Frame f of a row is at position first + f; its rotated query goes to q [token][head][dim], its rotated key and
// its value to slot first + f of the row's history, [row][head][slot][dim]. The package's rope_tables: angle
// p * 10000^(-i / 32) for the first half's i, cos and sin of it; x1 c - x2 s and x1 s + x2 c.
// The rotary angles' cos and sin, [position][HEAD / 2][2], each by rope_write's expression in double, then rounded
// to float, for positions 0 to ROPE_POSITIONS - 1: a lane's age never passes MAIN_SLOTS + FRAMES.
#define ROPE_POSITIONS 1024
extern "C" __global__ void rope_table(float* cs) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ROPE_POSITIONS * (HEAD / 2)) return;
  const int pos = t / (HEAD / 2), i = t % (HEAD / 2);
  double s, c;
  sincos((double)pos * pow(10000.0, -(double)i / (HEAD / 2)), &s, &c);
  cs[2 * t] = (float)c;
  cs[2 * t + 1] = (float)s;
}

// A rotated key and its value, as bf16 values, to slot `slot` of a head's history: bf16 slabs, or (rope_write_fp8,
// src/isolator/fp8.rs's store) each divided by its head's largest magnitude over 448 (1 for a
// head of zeros) and rounded to E4M3, the scales to [row][band][head][slot]. A warp holds a head.
struct Bf16Write {
  bf16 *mk, *mv, *fk, *fv;
  __device__ __forceinline__ void put(const LaneRef& L, long slot, int i, float ka, float kb, float va, float vb) const {
    bf16* ko = (L.fade ? fk : mk) + slot * HEAD;
    bf16* vo = (L.fade ? fv : mv) + slot * HEAD;
    ko[i] = round_bf16(ka);
    ko[i + HEAD / 2] = round_bf16(kb);
    vo[i] = round_bf16(va);
    vo[i + HEAD / 2] = round_bf16(vb);
  }
};

__device__ __forceinline__ void store8(unsigned char* o, float* scale, float a, float b, int i) {
  float m = fmaxf(fabsf(a), fabsf(b));
  for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
  // The variant's amax / 448 as torch computes it on the GPU, where the variant ran: times the float reciprocal.
  const float s = m > 0.f ? m * (1.f / 448.f) : 1.f;
  o[i] = to_e4m3(a / s);
  o[i + HEAD / 2] = to_e4m3(b / s);
  if (i == 0) *scale = s;
}

struct Fp8Write {
  unsigned char *mk, *mv, *fk, *fv;
  float *mks, *mvs, *fks, *fvs;
  __device__ __forceinline__ void put(const LaneRef& L, long slot, int i, float ka, float kb, float va, float vb) const {
    store8((L.fade ? fk : mk) + slot * HEAD, (L.fade ? fks : mks) + slot, ka, kb, i);
    store8((L.fade ? fv : mv) + slot * HEAD, (L.fade ? fvs : mvs) + slot, va, vb, i);
  }
};

template <class W>
__device__ __forceinline__ void rope_write_of(const bf16* qkv, bf16* q, const W& w, const LaneRef* lanes, int frames,
                                              const float* rope) {
  const long token = blockIdx.x;
  const int row = token / frames, f = token % frames;
  const LaneRef L = lanes[row / BANDS];
  const int band = row % BANDS, slots = L.slots, pos = L.first + f;
  const int h = threadIdx.x / (HEAD / 2), i = threadIdx.x % (HEAD / 2);
  if (h >= HEADS) return;
  const float cf = rope[2 * (pos * (HEAD / 2) + i)], sf = rope[2 * (pos * (HEAD / 2) + i) + 1];
  const bf16* qp = qkv + token * 3 * WIDTH + h * HEAD;
  const bf16* kp = qp + WIDTH;
  const bf16* vp = qp + 2 * WIDTH;
  const float q1 = load(qp + i), q2 = load(qp + i + HEAD / 2);
  const float k1 = load(kp + i), k2 = load(kp + i + HEAD / 2);
  bf16* qo = q + (token * HEADS + h) * HEAD;
  qo[i] = round_bf16(q1 * cf - q2 * sf);
  qo[i + HEAD / 2] = round_bf16(q1 * sf + q2 * cf);
  const float ka = __bfloat162float(round_bf16(k1 * cf - k2 * sf));
  const float kb = __bfloat162float(round_bf16(k1 * sf + k2 * cf));
  const long slot = (((long)L.hist * BANDS + band) * HEADS + h) * slots + pos;
  w.put(L, slot, i, ka, kb, load(vp + i), load(vp + i + HEAD / 2));
}

extern "C" __global__ void rope_write(const bf16* qkv, bf16* q, bf16* main_k, bf16* main_v, bf16* fade_k,
                                      bf16* fade_v, const LaneRef* lanes, int frames, const float* rope) {
  rope_write_of(qkv, q, Bf16Write{main_k, main_v, fade_k, fade_v}, lanes, frames, rope);
}

extern "C" __global__ void rope_write_fp8(const bf16* qkv, bf16* q, unsigned char* main_k, float* main_ks,
                                          unsigned char* main_v, float* main_vs, unsigned char* fade_k, float* fade_ks,
                                          unsigned char* fade_v, float* fade_vs, const LaneRef* lanes, int frames,
                                          const float* rope) {
  rope_write_of(qkv, q, Fp8Write{main_k, main_v, fade_k, fade_v, main_ks, main_vs, fade_ks, fade_vs}, lanes, frames,
                rope);
}

// The history a time attention reads, a (lane, band, head)'s keys and values at a slot, two of a key's dimensions a
// warp lane: bf16 slabs ([row][band][head][slot][HEAD]), or FP8 E4M3 codes laid out alike with a scale a slot
// ([row][band][head][slot]).
struct Bf16History {
  const bf16 *mk, *mv, *fk, *fv;
  struct View {
    const bf16 *k, *v;
    __device__ __forceinline__ void at(long j, int d0, float& k0, float& k1, float& v0, float& v1) const {
      k0 = load(k + j * HEAD + d0);
      k1 = load(k + j * HEAD + d0 + 1);
      v0 = load(v + j * HEAD + d0);
      v1 = load(v + j * HEAD + d0 + 1);
    }
  };
  __device__ __forceinline__ View head(const LaneRef& L, int band, int h) const {
    const long off = hist_row(L) + ((long)band * HEADS + h) * (long)L.slots * HEAD;
    return View{(L.fade ? fk : mk) + off, (L.fade ? fv : mv) + off};
  }
};

struct Fp8History {
  const unsigned char *mk, *mv, *fk, *fv;
  const float *mks, *mvs, *fks, *fvs;
  struct View {
    const unsigned char *k, *v;
    const float *ks, *vs;
    __device__ __forceinline__ void at(long j, int d0, float& k0, float& k1, float& v0, float& v1) const {
      const float sk = ks[j], sv = vs[j];
      k0 = load8(k + j * HEAD + d0, sk);
      k1 = load8(k + j * HEAD + d0 + 1, sk);
      v0 = load8(v + j * HEAD + d0, sv);
      v1 = load8(v + j * HEAD + d0 + 1, sv);
    }
  };
  __device__ __forceinline__ View head(const LaneRef& L, int band, int h) const {
    const long first = (((long)L.hist * BANDS + band) * HEADS + h) * L.slots;
    return View{(L.fade ? fk : mk) + first * HEAD, (L.fade ? fv : mv) + first * HEAD, (L.fade ? fks : mks) + first,
                (L.fade ? fvs : mvs) + first};
  }
};

// The time attention: each of the step's frames' queries against its lane's history and the step's frames up to
// itself, within the trained window (itself and the window - 1 frames before it), scaled by 1/8. A block a (row,
// head), so the history is read once a step for every frame: a warp a stride of the keys, each lane two of a key's
// 64 dimensions, each frame's softmax running in fp32 per warp, the warps merged at the end. out is
// [token][head][dim] in bf16, as the package's attention returns it. MAXF query frames at most a step.
#define TA_FRAMES 2
template <int MAXF, class H>
__device__ __forceinline__ void time_attention_of(const bf16* q, const H& hist, const LaneRef* lanes, bf16* out,
                                                  int frames, int window) {
  __shared__ float m_s[NT / 32][MAXF], l_s[NT / 32][MAXF];
  __shared__ float acc_s[NT / 32][MAXF][HEAD];
  const int h = blockIdx.x % HEADS;
  const long row = blockIdx.x / HEADS;
  const LaneRef L = lanes[row / BANDS];
  const int band = row % BANDS, first = L.first;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int d0 = 2 * lane;
  float qv[MAXF][2], m[MAXF], l[MAXF], acc[MAXF][2];
  for (int f = 0; f < MAXF; ++f) {
    const bool live = f < frames;
    const long token = row * frames + f;
    qv[f][0] = live ? load(q + (token * HEADS + h) * HEAD + d0) : 0.f;
    qv[f][1] = live ? load(q + (token * HEADS + h) * HEAD + d0 + 1) : 0.f;
    m[f] = -__int_as_float(0x7f800000);
    l[f] = 0.f;
    acc[f][0] = acc[f][1] = 0.f;
  }
  const int last = first + frames - 1;
  const int lo = max(0, first - window + 1);
  const typename H::View kv = hist.head(L, band, h);
  for (int j = lo + warp; j <= last; j += NT / 32) {
    float k0, k1, v0, v1;
    kv.at(j, d0, k0, k1, v0, v1);
    for (int f = 0; f < frames && f < MAXF; ++f) {
      const int pos = first + f;
      float s = qv[f][0] * k0 + qv[f][1] * k1;
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (j > pos || j <= pos - window) continue;
      s *= 0.125f;
      const float mn = fmaxf(m[f], s);
      const float scale = expf(m[f] - mn), w = expf(s - mn);
      l[f] = l[f] * scale + w;
      acc[f][0] = acc[f][0] * scale + w * v0;
      acc[f][1] = acc[f][1] * scale + w * v1;
      m[f] = mn;
    }
  }
  for (int f = 0; f < MAXF; ++f) {
    if (lane == 0) {
      m_s[warp][f] = m[f];
      l_s[warp][f] = l[f];
    }
    acc_s[warp][f][d0] = acc[f][0];
    acc_s[warp][f][d0 + 1] = acc[f][1];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < MAXF * HEAD; e += NT) {
    const int f = e / HEAD, d = e % HEAD;
    if (f >= frames) continue;
    float mx = -__int_as_float(0x7f800000);
    for (int w = 0; w < NT / 32; ++w) mx = fmaxf(mx, m_s[w][f]);
    float total = 0.f, v = 0.f;
    for (int w = 0; w < NT / 32; ++w) {
      if (m_s[w][f] == -__int_as_float(0x7f800000)) continue;
      const float scale = expf(m_s[w][f] - mx);
      total += l_s[w][f] * scale;
      v += acc_s[w][f][d] * scale;
    }
    out[((row * frames + f) * HEADS + h) * HEAD + d] = round_bf16(v / total);
  }
}

extern "C" __global__ void __launch_bounds__(NT)
    time_attention(const bf16* q, const bf16* main_k, const bf16* main_v, const bf16* fade_k, const bf16* fade_v,
                   const LaneRef* lanes, bf16* out, int frames, int window) {
  time_attention_of<TA_FRAMES>(q, Bf16History{main_k, main_v, fade_k, fade_v}, lanes, out, frames, window);
}

extern "C" __global__ void __launch_bounds__(NT)
    time_attention_fp8(const bf16* q, const unsigned char* main_k, const float* main_ks, const unsigned char* main_v,
                       const float* main_vs, const unsigned char* fade_k, const float* fade_ks,
                       const unsigned char* fade_v, const float* fade_vs, const LaneRef* lanes, bf16* out, int frames,
                       int window) {
  time_attention_of<TA_FRAMES>(
      q, Fp8History{main_k, main_v, fade_k, fade_v, main_ks, main_vs, fade_ks, fade_vs}, lanes, out, frames, window);
}

// The same for steps of 3 or 4 frames (4 every second tick).
extern "C" __global__ void __launch_bounds__(NT)
    time_attention4(const bf16* q, const bf16* main_k, const bf16* main_v, const bf16* fade_k, const bf16* fade_v,
                    const LaneRef* lanes, bf16* out, int frames, int window) {
  time_attention_of<4>(q, Bf16History{main_k, main_v, fade_k, fade_v}, lanes, out, frames, window);
}

extern "C" __global__ void __launch_bounds__(NT)
    time_attention_fp8_4(const bf16* q, const unsigned char* main_k, const float* main_ks, const unsigned char* main_v,
                         const float* main_vs, const unsigned char* fade_k, const float* fade_ks,
                         const unsigned char* fade_v, const float* fade_vs, const LaneRef* lanes, bf16* out,
                         int frames, int window) {
  time_attention_of<4>(
      q, Fp8History{main_k, main_v, fade_k, fade_v, main_ks, main_vs, fade_ks, fade_vs}, lanes, out, frames, window);
}

// The exclusive projection, in place: each head's output less its component along its own value,
// coefficient (o . v) / max(v . v, 1e-6), in fp32 (model.exclusive). v is the qkv product's value.
extern "C" __global__ void exclusive(bf16* out, const bf16* qkv) {
  const long token = blockIdx.x;
  const int h = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (h >= HEADS) return;
  bf16* o = out + (token * HEADS + h) * HEAD;
  const bf16* v = qkv + token * 3 * WIDTH + 2 * WIDTH + h * HEAD;
  float ov = 0.f, vv = 0.f;
  for (int d = lane; d < HEAD; d += 32) {
    const float a = load(o + d), b = load(v + d);
    ov += a * b;
    vv += b * b;
  }
  for (int s = 16; s > 0; s >>= 1) {
    ov += __shfl_xor_sync(0xffffffffu, ov, s);
    vv += __shfl_xor_sync(0xffffffffu, vv, s);
  }
  const float coef = ov / fmaxf(vv, 1e-6f);
  for (int d = lane; d < HEAD; d += 32) o[d] = round_bf16(load(o + d) - coef * load(v + d));
}

// Attention across a (stream, frame)'s 46 band tokens, every band seeing every band, scaled by 1/8, no mask and
// no exclusive projection. qkv is the band transformer's in_proj output, [token][3][head][dim]; out is
// [token][head][dim]. A block a (stream, frame, head), a thread a query band.
extern "C" __global__ void __launch_bounds__(64) band_attention(const bf16* qkv, bf16* out, int frames) {
  __shared__ float ks[BANDS][HEAD + 1];
  __shared__ float vs[BANDS][HEAD + 1];
  const int h = blockIdx.x % HEADS;
  const int f = (blockIdx.x / HEADS) % frames;
  const long stream = blockIdx.x / HEADS / frames;
  for (int e = threadIdx.x; e < BANDS * HEAD; e += blockDim.x) {
    const int band = e / HEAD, d = e % HEAD;
    const long token = (stream * BANDS + band) * frames + f;
    ks[band][d] = load(qkv + token * 3 * WIDTH + WIDTH + h * HEAD + d);
    vs[band][d] = load(qkv + token * 3 * WIDTH + 2 * WIDTH + h * HEAD + d);
  }
  __syncthreads();
  const int qb = threadIdx.x;
  if (qb >= BANDS) return;
  const long token = (stream * BANDS + qb) * frames + f;
  float qv[HEAD];
  for (int d = 0; d < HEAD; ++d) qv[d] = load(qkv + token * 3 * WIDTH + h * HEAD + d);
  float s[BANDS], mx = -__int_as_float(0x7f800000);
  for (int j = 0; j < BANDS; ++j) {
    float a = 0.f;
    for (int d = 0; d < HEAD; ++d) a += qv[d] * ks[j][d];
    s[j] = a * 0.125f;
    mx = fmaxf(mx, s[j]);
  }
  float total = 0.f;
  for (int j = 0; j < BANDS; ++j) {
    s[j] = expf(s[j] - mx);
    total += s[j];
  }
  for (int d = 0; d < HEAD; ++d) {
    float a = 0.f;
    for (int j = 0; j < BANDS; ++j) a += s[j] * vs[j][d];
    out[(token * HEADS + h) * HEAD + d] = round_bf16(a / total);
  }
}

// One sequence's token: along a row's frames, or across a (stream, frame)'s bands, either way.
struct Seq {
  int frames;     // the step's frames
  int across;     // 0: along time, a sequence a row; 1: across the bands, a sequence a (stream, frame)
  int backward;   // across the bands, from the last band to the first
};

// The token of position i of sequence s, and the sequence's length.
__device__ __forceinline__ long seq_token(Seq q, long s, int i) {
  if (!q.across) return s * q.frames + i;
  const long stream = s / q.frames;
  const int f = s % q.frames;
  const int band = q.backward ? BANDS - 1 - i : i;
  return (stream * BANDS + band) * q.frames + f;
}

__device__ __forceinline__ int seq_len(Seq q) { return q.across ? BANDS : q.frames; }

__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

// Mamba's causal depthwise convolution of width 4 and its SiLU, on the in_proj output's first half u
// ([token][2 * INNER]). Along time the 3 frames before the step come from `tail` ([row][INNER][3], bf16, as the
// package carries it) and the step's last 3 inputs go back to it; across the bands the sequence starts from
// zeros. A thread a (sequence, channel); u_out is [token][INNER] in bf16.
extern "C" __global__ void conv_silu(const bf16* xz, bf16* tail, bf16* u_out, const float* w, const float* bias,
                                     Seq q, long sequences, const LaneRef* lanes) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= sequences * INNER) return;
  const long s = t / INNER;
  const int c = t % INNER;
  // Along time, sequence s is lane s / BANDS's band s % BANDS; its tail is that lane's state row's.
  const long r = q.across ? 0 : (long)lanes[s / BANDS].state * BANDS + s % BANDS;
  const int len = seq_len(q);
  float hist[CONV - 1];
  for (int j = 0; j < CONV - 1; ++j) hist[j] = q.across ? 0.f : load(tail + (r * INNER + c) * (CONV - 1) + j);
  const float w0 = w[c * CONV], w1 = w[c * CONV + 1], w2 = w[c * CONV + 2], w3 = w[c * CONV + 3], b = bias[c];
  for (int i = 0; i < len; ++i) {
    const long token = seq_token(q, s, i);
    const float x = load(xz + token * 2 * INNER + c);
    const float y = b + w0 * hist[0] + w1 * hist[1] + w2 * hist[2] + w3 * x;
    u_out[token * INNER + c] = round_bf16(silu(y));
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2] = x;
  }
  if (!q.across)
    for (int j = 0; j < CONV - 1; ++j) tail[(r * INNER + c) * (CONV - 1) + j] = round_bf16(hist[j]);
}

// Mamba's step size: softplus(dt_proj(dt) + dt_proj.bias) in fp32, torch's softplus (x past 20 is x). dtp is the
// dt_proj product's output without its bias, [token][INNER].
extern "C" __global__ void softplus_dt(const bf16* dtp, const float* bias, float* delta, long tokens) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * INNER) return;
  const float x = load(dtp + i) + bias[i % INNER];
  delta[i] = x > 20.f ? x : log1pf(expf(x));
}

// The selective scan, in fp32: h = exp(delta a) h + delta b u, y = c . h + d u, then y times SiLU(z), with
// a = -exp(A_log). u is the convolution's output ([token][INNER]), b and c the x product's last 32 columns
// ([token][2 * STATE]), z the in_proj output's second half. Along time the state comes from and goes back to
// `state` ([row][INNER][STATE]); across the bands it starts at zero and is not kept. A thread a (sequence,
// channel); y is [token][INNER] in bf16, as the package hands it to out_proj.
extern "C" __global__ void scan(const bf16* u, const float* delta, const bf16* bc, const bf16* xz,
                                const float* a_log, const float* d, float* state, bf16* y, Seq q, long sequences,
                                const LaneRef* lanes) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= sequences * INNER) return;
  const long s = t / INNER;
  const int c = t % INNER;
  const long r = q.across ? 0 : (long)lanes[s / BANDS].state * BANDS + s % BANDS;
  float a[STATE], h[STATE];
  for (int n = 0; n < STATE; ++n) {
    a[n] = -expf(a_log[c * STATE + n]);
    h[n] = q.across ? 0.f : state[(r * INNER + c) * STATE + n];
  }
  const float skip = d[c];
  const int len = seq_len(q);
  for (int i = 0; i < len; ++i) {
    const long token = seq_token(q, s, i);
    const float dt = delta[token * INNER + c], x = load(u + token * INNER + c);
    float out = 0.f;
    for (int n = 0; n < STATE; ++n) {
      h[n] = expf(dt * a[n]) * h[n] + dt * load(bc + token * 2 * STATE + n) * x;
      out += h[n] * load(bc + token * 2 * STATE + STATE + n);
    }
    out += skip * x;
    y[token * INNER + c] = round_bf16(out * silu(load(xz + token * 2 * INNER + INNER + c)));
  }
  if (!q.across)
    for (int n = 0; n < STATE; ++n) state[(r * INNER + c) * STATE + n] = h[n];
}

// The time Mamba's output_proj operand: its out_proj output plus the block's input, as bf16.
extern "C" __global__ void add_cast(const bf16* a, const float* x, bf16* out, long count) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = round_bf16(load(a + i) + x[i]);
}

// The band Mamba's output_proj operand: [forward + x, backward + x] for each token, as bf16 ([token][2 * WIDTH]).
// The backward scan wrote its outputs at their own bands, so no flip is needed here.
extern "C" __global__ void cat_cast(const bf16* fwd, const bf16* bwd, const float* x, bf16* out, long tokens) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * WIDTH) return;
  const long token = i / WIDTH;
  const int j = i % WIDTH;
  out[token * 2 * WIDTH + j] = round_bf16(load(fwd + i) + x[i]);
  out[token * 2 * WIDTH + WIDTH + j] = round_bf16(load(bwd + i) + x[i]);
}

// ---- One stream's analysis, encoder, decoder and synthesis (streaming.Stream, _PackedBands) ----------------

#define N_FFT 2048
#define HOP 480
#define BINS 1025
#define COMPONENTS (2 * BINS)
#define ENC_IN 170
#define DEC_OUT 340

// Each band's first component and its count, the encoder's input (stream.rs band_components).
struct Band {
  int first;
  int count;
};

// A stream of a step: its slab row, the absolute sample its step's first frame starts at (frames) or its first
// position in the rings (rings, overlap-add), the samples it holds or releases, where its output goes.
struct StreamRef {
  int row;
  int count;
  long first;
  long total;
};

// `count` analysis frames of each stream from its sample ring (`ring` samples a row, a power of two): frame f's
// sample n is absolute sample first + f * HOP + n, zero before the stream's first sample and from `total` on
// (Stream._analyze). The window is in the DFT matrix. out is [stream][frame][N_FFT].
extern "C" __global__ void frames(const float* audio, long ring, const StreamRef* streams, int count, float* out) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (t >= (long)count * N_FFT) return;
  const StreamRef S = streams[m];
  const long s = S.first + (t / N_FFT) * HOP + t % N_FFT;
  out[(long)m * count * N_FFT + t] = (s >= 0 && s < S.total) ? audio[(long)S.row * ring + (s & (ring - 1))] : 0.f;
}

// The band encoders' input (_PackedBands.encode): each band's components, layer-normed over their own count
// (biased variance, eps 1e-5) with the band's affine, padded with zeros to ENC_IN, in bf16 as autocast hands it to
// the batched product. spec is [frame][COMPONENTS]; out is [band][frame][ENC_IN]; g and b are [band][ENC_IN],
// zero past the band's count. A block a (band, frame).
extern "C" __global__ void __launch_bounds__(NT)
    enc_in(const float* spec, const Band* bands, const float* g, const float* b, bf16* out, int count) {
  __shared__ float shared[NT / 32];
  const int band = blockIdx.x / count, f = blockIdx.x % count;
  const Band bd = bands[band];
  const float* x = spec + (long)f * COMPONENTS + bd.first;
  float v[2];
  float s = 0.f;
  for (int i = 0; i < 2; ++i) {
    const int j = threadIdx.x + i * NT;
    v[i] = j < bd.count ? x[j] : 0.f;
    s += v[i];
  }
  const float mean = block_sum(s, shared) / bd.count;
  float q = 0.f;
  for (int i = 0; i < 2; ++i) {
    const int j = threadIdx.x + i * NT;
    v[i] = j < bd.count ? v[i] - mean : 0.f;
    q += v[i] * v[i];
  }
  const float inv = rsqrtf(block_sum(q, shared) / bd.count + 1e-5f);
  bf16* o = out + ((long)band * count + f) * ENC_IN;
  for (int i = 0; i < 2; ++i) {
    const int j = threadIdx.x + i * NT;
    if (j < ENC_IN) o[j] = round_bf16(j < bd.count ? v[i] * inv * g[band * ENC_IN + j] + b[band * ENC_IN + j] : 0.f);
  }
}

// The encoder's output into the fp32 residual: the batched product's bf16 [band][stream * count + frame][WIDTH]
// plus the band's embedding, then the look-ahead embedding, each add rounded to fp32 as the package's are; each
// lane takes its stream's features, x being [lane][band][frame][WIDTH] (Stream._backbone's repeat).
extern "C" __global__ void enc_out(const bf16* enc, const float* band_emb, const float* look, float* x,
                                   const LaneRef* lanes, int count, int streams) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long per = (long)BANDS * count * WIDTH;
  const int l = blockIdx.y;
  if (t >= per) return;
  const int j = t % WIDTH, f = (t / WIDTH) % count, band = t / WIDTH / count;
  const long src = ((long)band * streams * count + (long)lanes[l].stream * count + f) * WIDTH + j;
  x[l * per + t] = __fadd_rn(__fadd_rn(load(enc + src), band_emb[band * WIDTH + j]), look[j]);
}

// The decoder heads' input (_PackedBands.decode): the fixed scale and shift (scale1 is 1 + scale), a layer norm
// with no affine of its own, then the band's (head_norm) affine, each operation rounded to fp32 as the package's
// are; in bf16 for the batched product. x is [lane][band][frame][WIDTH]; out is [band][lane * count + frame][WIDTH],
// each band's rows together. A block a (lane, band, frame).
extern "C" __global__ void __launch_bounds__(NT)
    dec_in(const float* x, const float* scale1, const float* shift, const float* g, const float* b, bf16* out,
           int count, int lanes) {
  __shared__ float shared[NT / 32];
  constexpr int PER = WIDTH / NT;
  const int f = blockIdx.x % count;
  const int band = (blockIdx.x / count) % BANDS;
  const int l = blockIdx.x / count / BANDS;
  const float* xp = x + (long)blockIdx.x * WIDTH;
  float v[PER];
  float s = 0.f;
  for (int i = 0; i < PER; ++i) {
    const int j = threadIdx.x + i * NT;
    v[i] = __fadd_rn(__fmul_rn(xp[j], scale1[j]), shift[j]);
    s += v[i];
  }
  const float mean = block_sum(s, shared) / WIDTH;
  float q = 0.f;
  for (int i = 0; i < PER; ++i) {
    v[i] -= mean;
    q += v[i] * v[i];
  }
  const float inv = rsqrtf(block_sum(q, shared) / WIDTH + 1e-5f);
  bf16* o = out + ((long)band * lanes * count + (long)l * count + f) * WIDTH;
  for (int i = 0; i < PER; ++i) {
    const int j = threadIdx.x + i * NT;
    o[j] = round_bf16(__fadd_rn(__fmul_rn(v[i] * inv, g[band * WIDTH + j]), b[band * WIDTH + j]));
  }
}

// The decoder's output gathered back to the bins (_PackedBands.decode's keep): band rows y [band][row][DEC_OUT],
// bf16, to raw [row][BINS][4] in fp32, a band's 4 x width outputs being its bins' 4 values in turn.
extern "C" __global__ void dec_out(const bf16* y, const Band* bands, float* raw, int rows) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long)rows * COMPONENTS * 2) return;
  const long r = t / (COMPONENTS * 2);
  const int e = t % (COMPONENTS * 2);
  const int bin = e / 4;
  int band = 0;
  while (band + 1 < BANDS && bands[band + 1].first <= 2 * bin) ++band;
  const int i = e - 2 * bands[band].first;
  raw[t] = load(y + ((long)band * rows + r) * DEC_OUT + i);
}

// Each stream's decoder output (Stream._windowed): raw [lane][frame][BINS * 4]; a stream in a crossfade blends its
// main lane and its second lane by the second's weight per frame, each operation rounded to fp32 as the package's
// are; one not in a crossfade takes its main lane's. A blend is (main lane, second lane or -1, weights). out is
// [stream][frame][BINS * 4].
struct Blend {
  int main;
  int second;
  float w[4];
};

extern "C" __global__ void blend(const float* raw, const Blend* blends, float* out, int count) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long per = (long)count * BINS * 4;
  const int m = blockIdx.y;
  if (t >= per) return;
  const Blend B = blends[m];
  const float a = raw[B.main * per + t];
  if (B.second < 0) {
    out[m * per + t] = a;
    return;
  }
  const float w = B.w[t / (BINS * 4)];
  out[m * per + t] = __fadd_rn(__fmul_rn(a, __fsub_rn(1.f, w)), __fmul_rn(raw[B.second * per + t], w));
}

// Each stream's `count` frames [stream][frame][n] into its ring of RING frames ([row][RING][n]) at frames
// first.. (mod RING), or (`get`) out of it.
extern "C" __global__ void ring_put(const float* src, float* ring, const StreamRef* streams, int count, int n,
                                    int frames_kept) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (t >= (long)count * n) return;
  const StreamRef S = streams[m];
  const int f = t / n, e = t % n;
  ring[((long)S.row * frames_kept + (S.first + f) % frames_kept) * n + e] = src[((long)m * count + f) * n + e];
}

extern "C" __global__ void ring_get(const float* ring, float* out, const StreamRef* streams, int count, int n,
                                    int frames_kept) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (t >= (long)count * n) return;
  const StreamRef S = streams[m];
  const int f = t / n, e = t % n;
  out[((long)m * count + f) * n + e] = ring[((long)S.row * frames_kept + (S.first + f) % frames_kept) * n + e];
}

// The correction (model.correction, bounded_correction) of `count` frames: spectrum S [frame][COMPONENTS], the
// decoder's raw [frame][BINS][4]; the change S (2 tanh(r0) + 2i tanh(r1)) plus the residual tanh(r2, r3), its
// norm held to at most 1, times `bound` |S|. delta is [frame][COMPONENTS].
extern "C" __global__ void correction(const float* spec, const float* raw, float* delta, int count, float bound) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long)count * BINS) return;
  const float sr = spec[2 * t], si = spec[2 * t + 1];
  const float* r = raw + 4 * t;
  const float mr = 2.f * tanhf(r[0]), mi = 2.f * tanhf(r[1]);
  const float cr = tanhf(r[2]), ci = tanhf(r[3]);
  const float norm = fmaxf(sqrtf(cr * cr + ci * ci), 1.f);
  const float mag = bound * hypotf(sr, si);
  delta[2 * t] = (sr * mr - si * mi) + cr / norm * mag;
  delta[2 * t + 1] = (sr * mi + si * mr) + ci / norm * mag;
}

// Each stream's `count` synthesized frames [stream][frame][N_FFT] (windowed) overlap-added into its rings ([row]
// [ring]) from absolute position first (frame f at first + f * HOP), and the squared window into the envelope's
// (Stream._synthesize_ready). A thread a position, adding the frames over it in order, as the package does.
extern "C" __global__ void ola_add(const float* frames, const float* w2, float* ola, float* env, long ring,
                                   const StreamRef* streams, int count) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (q >= N_FFT + (count - 1) * HOP) return;
  const StreamRef S = streams[m];
  const long p = (long)S.row * ring + ((S.first + q) & (ring - 1));
  for (int f = 0; f < count; ++f) {
    const int n = q - f * HOP;
    if (n < 0 || n >= N_FFT) continue;
    ola[p] += frames[((long)m * count + f) * N_FFT + n];
    env[p] += w2[n];
  }
}

// Each stream's released samples first..first + its count (Stream._release): the input plus the overlap-added
// change over its envelope (at least 1e-11), output sample i being the rings' position i + N_FFT / 2; the
// positions read are cleared for the rings' next turn. out is [stream][per], per the most samples a tick releases.
extern "C" __global__ void release(const float* audio, long aring, float* ola, float* env, long oring,
                                   const StreamRef* streams, float* out, int per) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  const StreamRef S = streams[m];
  if (t >= S.count) return;
  const long i = S.first + t;
  const long p = (long)S.row * oring + ((i + N_FFT / 2) & (oring - 1));
  out[(long)m * per + t] =
      __fadd_rn(audio[(long)S.row * aring + (i & (aring - 1))], __fdiv_rn(ola[p], fmaxf(env[p], 1e-11f)));
  ola[p] = 0.f;
  env[p] = 0.f;
}

// The swap at a window's boundary for slab row `row`: the crossfade lane's history ([band][head][from_slots][HEAD]),
// its first `copy` slots, into the main history ([band][head][to_slots][HEAD]).
extern "C" __global__ void history_copy(const bf16* from, int from_slots, bf16* to, int to_slots, int copy,
                                        int row) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long per = (long)copy * HEAD;
  if (t >= (long)BANDS * HEADS * per) return;
  const long rh = t / per, e = t % per;
  from += (long)row * BANDS * HEADS * from_slots * HEAD;
  to += (long)row * BANDS * HEADS * to_slots * HEAD;
  to[rh * to_slots * HEAD + e] = from[rh * from_slots * HEAD + e];
}

// history_copy for an FP8 history: the codes, and each copied slot's scale ([row][band][head][slot]).
extern "C" __global__ void history_copy_fp8(const unsigned char* from, const float* from_s, int from_slots,
                                            unsigned char* to, float* to_s, int to_slots, int copy, int row) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long per = (long)copy * HEAD;
  if (t >= (long)BANDS * HEADS * per) return;
  const long head = (long)row * BANDS * HEADS + t / per, e = t % per;
  to[head * to_slots * HEAD + e] = from[head * from_slots * HEAD + e];
  if (e % HEAD == 0) to_s[head * to_slots + e / HEAD] = from_s[head * from_slots + e / HEAD];
}

// The 16 to 48 kHz FIR (src/isolator/fir.rs): each stream's next count 16 kHz
// samples from first, written to the 48 kHz ring at 3 first on: y[3n + p] = 3 sum_k h[3k + p] x[n - k], x zero
// before the stream, the taps summed in the order of k. in16 is [row][iring], audio [row][aring].
extern "C" __global__ void fir_up(const float* in16, long iring, float* audio, long aring, const float* h, int taps,
                                  const StreamRef* streams) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const StreamRef S = streams[blockIdx.y];
  if (t >= 3 * S.count) return;
  const int p = t % 3;
  const long n = S.first + t / 3;
  const float* x = in16 + (long)S.row * iring;
  float acc = 0.f;
  for (int k = 0; 3 * k + p < taps && n - k >= 0; ++k) acc = __fmaf_rn(h[3 * k + p], x[(n - k) & (iring - 1)], acc);
  audio[(long)S.row * aring + ((3 * n + p) & (aring - 1))] = __fmul_rn(3.f, acc);
}

// Each stream's count samples of src ([stream][per]) into its ring ([row][rsize]) at first on.
extern "C" __global__ void samples_put(const float* src, int per, float* ring, long rsize, const StreamRef* streams) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const StreamRef S = streams[blockIdx.y];
  if (t >= S.count) return;
  ring[(long)S.row * rsize + ((S.first + t) & (rsize - 1))] = src[(long)blockIdx.y * per + t];
}

// The 48 to 16 kHz FIR (step 8): each stream's next count 16 kHz outputs from first, y[n] = sum_j h[j] x[3n - j]
// over its released 48 kHz samples (r48, [row][rsize]), x zero before the stream, the taps summed in the order of j.
// out is [stream][per].
extern "C" __global__ void fir_down(const float* r48, long rsize, const float* h, int taps, const StreamRef* streams,
                                    float* out, int per) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const StreamRef S = streams[blockIdx.y];
  if (t >= S.count) return;
  const long n = S.first + t;
  const float* x = r48 + (long)S.row * rsize;
  float acc = 0.f;
  for (int j = 0; j < taps && 3 * n - j >= 0; ++j) acc = __fmaf_rn(h[j], x[(3 * n - j) & (rsize - 1)], acc);
  out[(long)blockIdx.y * per + t] = acc;
}
