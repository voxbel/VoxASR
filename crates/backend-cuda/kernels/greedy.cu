// Greedy RNNT search over a step's encoder frames, as the package's greedy
// graph does it (tools/export/package.py's Greedy), around cuBLASLt's TF32
// products, in fp32. For each frame, SYMBOLS joint evaluations for every
// row at once: a row emits while its argmax is not the blank, and a row that
// emitted blank stays silent for the rest of the frame. The prediction
// network (an embedding and two LSTM layers) steps only where a row emitted.
//
// State, in place: g [row][H] (the prediction network's output), h and c
// [layer][row][H]. `active` [row] is 1 while a row may still emit in the
// frame; `emitted` [row] is this symbol's emission.
#include <cuda_fp16.h>

// VOCAB is the release's, from the header the backend puts in front.
#define H 640
#define ENC 1024
#define NT 256

// enc [row][ENC][frames] as the encoder writes it, to [frame][row][ENC] for
// the encoder projection's product.
extern "C" __global__ void enc_frames(const float* enc, float* out, int rows, int frames) {
  const int r = blockIdx.x, t = blockIdx.y;
  for (int e = threadIdx.x; e < ENC; e += blockDim.x)
    out[((size_t)t * rows + r) * ENC + e] = enc[((size_t)r * ENC + e) * frames + t];
}

// The encoder's last layer's output [row][frame][ENC] in fp16, as our layers
// write it, to [frame][row][ENC]: the graph casts it to fp32 for greedy search.
extern "C" __global__ void enc_frames16(const __half* enc, float* out, int rows, int frames) {
  const int r = blockIdx.x, t = blockIdx.y;
  for (int e = threadIdx.x; e < ENC; e += blockDim.x)
    out[((size_t)t * rows + r) * ENC + e] = __half2float(enc[((size_t)r * frames + t) * ENC + e]);
}

// The prompt projector's hidden layer, in place
// over x [frame][row][width], linear_1's product with the encoder's columns:
// relu(x + w[i][prompt] + b[i]), w the prompts' columns [width][prompts] and
// prompt [row] each row's id.
extern "C" __global__ void prompt_relu(float* x, const float* w, const float* b, const unsigned* prompt,
                                       int rows, int width, int prompts, int n) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const int i = j % width, r = (j / width) % rows;
  x[j] = fmaxf(x[j] + w[(size_t)i * prompts + prompt[r]] + b[i], 0.f);
}

// The joint's hidden layer: relu(f + p), f the frame's encoder projection
// and p the prediction network's, both with their biases.
extern "C" __global__ void joint(const float* f, const float* p, float* z, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) z[i] = fmaxf(f[i] + p[i], 0.f);
}

// One block a row: the logits' argmax (the first of equal maxima, as
// ONNX's ArgMax), whether the row emits, its token for (frame, symbol), and
// the embedding of what it emits (the blank where it does not) for the first
// LSTM layer. A row still emitting at the frame's last symbol is saturated.
extern "C" __global__ void decide(const float* logits, const float* embed, unsigned char* active,
                                  unsigned char* emitted, int* tokens, unsigned char* saturated, float* x,
                                  int frames, int symbols, int t, int s, int blank) {
  const int r = blockIdx.x;
  const float* l = logits + (size_t)r * VOCAB;
  float best = __int_as_float(0xff800000);  // -inf: NVRTC has no INFINITY
  // A row of NaN logits takes no `>`: it must stay on the blank, not index past the embedding.
  int arg = blank;
  for (int v = threadIdx.x; v < VOCAB; v += NT) {
    if (l[v] > best) {
      best = l[v];
      arg = v;
    }
  }
  __shared__ float vb[NT];
  __shared__ int va[NT];
  vb[threadIdx.x] = best;
  va[threadIdx.x] = arg;
  __syncthreads();
  for (int o = NT / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      const float b2 = vb[threadIdx.x + o];
      const int a2 = va[threadIdx.x + o];
      if (b2 > vb[threadIdx.x] || (b2 == vb[threadIdx.x] && a2 < va[threadIdx.x])) {
        vb[threadIdx.x] = b2;
        va[threadIdx.x] = a2;
      }
    }
    __syncthreads();
  }
  const int y = va[0];
  const bool emit = active[r] && y != blank;
  const int tok = emit ? y : blank;
  for (int i = threadIdx.x; i < H; i += NT) x[(size_t)r * H + i] = embed[(size_t)tok * H + i];
  __syncthreads();
  if (threadIdx.x == 0) {
    tokens[((size_t)r * frames + t) * symbols + s] = tok;
    emitted[r] = emit;
    active[r] = emit;
    if (s == symbols - 1 && emit) saturated[r] = 1;
  }
}

// For the tests' near ties, a block a row: the best non-blank logit less
// the blank's at (row, frame t, symbol s), how near a token came where the
// blank won and by how much it won elsewhere.
extern "C" __global__ void margin(const float* logits, float* out, int frames, int symbols, int t, int s, int blank) {
  const int r = blockIdx.x;
  const float* l = logits + (size_t)r * VOCAB;
  float best = __int_as_float(0xff800000);
  for (int v = threadIdx.x; v < VOCAB; v += NT)
    if (v != blank) best = fmaxf(best, l[v]);
  __shared__ float vb[NT];
  vb[threadIdx.x] = best;
  __syncthreads();
  for (int o = NT / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) vb[threadIdx.x] = fmaxf(vb[threadIdx.x], vb[threadIdx.x + o]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[((size_t)r * frames + t) * symbols + s] = vb[0] - l[blank];
}

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// One LSTM layer's cell from its gates (x W^T + h R^T, ONNX's order i, o,
// f, c) and summed bias: the new h into `h_new` for every row, and h and c
// replaced in place where the row emitted. `g`, when given, takes the new h
// too there: the prediction network's output is the last layer's h.
extern "C" __global__ void lstm_cell(const float* gates, const float* b, const unsigned char* emitted,
                                     float* h, float* c, float* h_new, float* g, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * H) return;
  const int r = i / H, j = i % H;
  const float* gr = gates + (size_t)r * 4 * H;
  const float ig = sigmoid(gr[j] + b[j]);
  const float og = sigmoid(gr[H + j] + b[H + j]);
  const float fg = sigmoid(gr[2 * H + j] + b[2 * H + j]);
  const float cc = tanhf(gr[3 * H + j] + b[3 * H + j]);
  const float cn = fg * c[i] + ig * cc;
  const float hn = og * tanhf(cn);
  h_new[i] = hn;
  if (emitted[r]) {
    h[i] = hn;
    c[i] = cn;
    if (g) g[i] = hn;
  }
}

// A frame starts with every row able to emit.
extern "C" __global__ void frame_start(unsigned char* active, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) active[i] = 1;
}
