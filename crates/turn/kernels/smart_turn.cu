// Smart Turn v3.2, fp32: Whisper Tiny's encoder, attention pooling and the
// classifier, beside cuBLASLt's products. Every value is [window][frame][channel],
// a window's frames one after another. Each kernel keeps the graph's op order:
// GELU as x * (0.5 * (1 + erf(x / 1.4142135))), layer norms with epsilon 1e-5
// and fp32 statistics, 64^-0.25 on queries and on keys.

#define MELS 80
#define FRAMES 800
#define T 400
#define D 384
#define HEADS 6
#define HEAD 64
#define POOL 256
#define EPS 1e-5f
// The attention's queries a block, and keys a tile.
#define QT 128
#define KT 64

__device__ __forceinline__ float gelu(float x) {
    float t = x / 1.4142135f;
    float a = erff(t) + 1.0f;
    float m = 0.5f * a;
    return x * m;
}

// The first convolution's columns: x[w][t][c * 3 + j] = feat[w][c][t + j - 1],
// zero past either end.
extern "C" __global__ void im2col1(const float* feat, float* x, int n) {
    size_t total = (size_t)n * FRAMES * MELS * 3;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        int col = i % (MELS * 3);
        size_t row = i / (MELS * 3);
        int t = row % FRAMES, w = row / FRAMES;
        int c = col / 3, p = t + col % 3 - 1;
        x[i] = p < 0 || p >= FRAMES ? 0.0f : feat[((size_t)w * MELS + c) * FRAMES + p];
    }
}

// The second convolution's columns, stride 2: x[w][t][c * 3 + j] =
// g[w][2 t + j - 1][c], zero past either end.
extern "C" __global__ void im2col2(const float* g, float* x, int n) {
    size_t total = (size_t)n * T * D * 3;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        int col = i % (D * 3);
        size_t row = i / (D * 3);
        int t = row % T, w = row / T;
        int c = col / 3, p = 2 * t + col % 3 - 1;
        x[i] = p < 0 || p >= FRAMES ? 0.0f : g[((size_t)w * FRAMES + p) * D + c];
    }
}

// x = gelu(x + bias) in place, `cols` a row.
extern "C" __global__ void bias_gelu(float* x, const float* bias, size_t rows, int cols) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < rows * cols;
         i += (size_t)gridDim.x * blockDim.x)
        x[i] = gelu(x[i] + bias[i % cols]);
}

// x += bias in place, `cols` a row.
extern "C" __global__ void add_bias(float* x, const float* bias, size_t rows, int cols) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < rows * cols;
         i += (size_t)gridDim.x * blockDim.x)
        x[i] = x[i] + bias[i % cols];
}

// h += the stored positions, frame by frame.
extern "C" __global__ void add_positions(float* h, const float* pos, int n) {
    size_t total = (size_t)n * T * D;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x)
        h[i] = h[i] + pos[i % (T * D)];
}

// The residual: h += (d + bias), the projection's bias added before the sum
// as the graph's Add nodes order them.
extern "C" __global__ void residual(float* h, const float* d, const float* bias, int n) {
    size_t total = (size_t)n * T * D;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x)
        h[i] = h[i] + (d[i] + bias[i % D]);
}

// A sum over a block of blockDim.x threads, a fixed tree: every thread gets it.
__device__ float block_sum(float v, float* scratch) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; ++i) s += scratch[i];
    return s;
}

// Layer norm over `cols` of a row in y from x: mean, then the mean square of
// the deviations, fp32 throughout; a block a row.
__device__ void norm_row(const float* x, float* y, const float* w, const float* b, int cols,
                         float* scratch) {
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += x[c];
    float mean = block_sum(s, scratch) / cols;
    float q = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float dv = x[c] - mean;
        q = fmaf(dv, dv, q);
    }
    float var = block_sum(q, scratch) / cols;
    float inv = 1.0f / sqrtf(var + EPS);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) y[c] = fmaf((x[c] - mean) * inv, w[c], b[c]);
}

extern "C" __global__ void __launch_bounds__(128)
layer_norm(const float* x, float* y, const float* w, const float* b, int cols) {
    __shared__ float scratch[32];
    size_t r = blockIdx.x;
    norm_row(x + r * cols, y + r * cols, w, b, cols, scratch);
}

// Attention for one window, head and QT queries: scores against every key
// kept on the chip with a running softmax, then the weighted values. q and k
// are each scaled by `scale` (64^-0.25) before their product, as the graph does.
extern "C" __global__ void __launch_bounds__(QT)
attention(const float* qkv, float* out, float scale) {
    __shared__ float4 ks[KT][HEAD / 4];
    __shared__ float4 vs[KT][HEAD / 4];
    int w = blockIdx.z, h = blockIdx.y, q = blockIdx.x * QT + threadIdx.x;
    bool live = q < T;
    const float* base = qkv + (size_t)w * T * 3 * D;
    float qr[HEAD], acc[HEAD];
    for (int i = 0; i < HEAD; ++i) {
        qr[i] = live ? base[(size_t)q * 3 * D + h * HEAD + i] * scale : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -__int_as_float(0x7f800000), l = 0.0f;
    for (int k0 = 0; k0 < T; k0 += KT) {
        int nk = min(KT, T - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < nk * HEAD; i += QT) {
            int j = i / HEAD, c = i % HEAD;
            const float* row = base + (size_t)(k0 + j) * 3 * D;
            ((float*)ks[j])[c] = row[D + h * HEAD + c] * scale;
            ((float*)vs[j])[c] = row[2 * D + h * HEAD + c];
        }
        __syncthreads();
        if (!live) continue;
        for (int j = 0; j < nk; ++j) {
            float s = 0.0f;
            for (int c = 0; c < HEAD / 4; ++c) {
                float4 k = ks[j][c];
                s = fmaf(qr[4 * c], k.x, s);
                s = fmaf(qr[4 * c + 1], k.y, s);
                s = fmaf(qr[4 * c + 2], k.z, s);
                s = fmaf(qr[4 * c + 3], k.w, s);
            }
            float mn = fmaxf(m, s);
            float corr = expf(m - mn), p = expf(s - mn);
            l = fmaf(l, corr, p);
            for (int c = 0; c < HEAD / 4; ++c) {
                float4 v = vs[j][c];
                acc[4 * c] = fmaf(p, v.x, acc[4 * c] * corr);
                acc[4 * c + 1] = fmaf(p, v.y, acc[4 * c + 1] * corr);
                acc[4 * c + 2] = fmaf(p, v.z, acc[4 * c + 2] * corr);
                acc[4 * c + 3] = fmaf(p, v.w, acc[4 * c + 3] * corr);
            }
            m = mn;
        }
    }
    if (!live) return;
    float* o = out + ((size_t)w * T + q) * D + h * HEAD;
    for (int i = 0; i < HEAD; ++i) o[i] = acc[i] / l;
}

// Attention pooling for one window: from the pooling's first product p
// ([T][POOL], before its bias), tanh, the second layer, a softmax over the
// frames, and the frames' weighted sum of the final norm's output t.
extern "C" __global__ void __launch_bounds__(256)
pool(const float* t, const float* p, const float* b0, const float* w2, float b2, float* pooled) {
    __shared__ float sc[T];
    __shared__ float top, total;
    int w = blockIdx.x;
    const float* pw = p + (size_t)w * T * POOL;
    const float* tw = t + (size_t)w * T * D;
    for (int f = threadIdx.x; f < T; f += blockDim.x) {
        float s = 0.0f;
        for (int c = 0; c < POOL; ++c) s = fmaf(tanhf(pw[(size_t)f * POOL + c] + b0[c]), w2[c], s);
        sc[f] = s + b2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -__int_as_float(0x7f800000);
        for (int f = 0; f < T; ++f) mx = fmaxf(mx, sc[f]);
        top = mx;
    }
    __syncthreads();
    for (int f = threadIdx.x; f < T; f += blockDim.x) sc[f] = expf(sc[f] - top);
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int f = 0; f < T; ++f) s += sc[f];
        total = s;
    }
    __syncthreads();
    for (int f = threadIdx.x; f < T; f += blockDim.x) sc[f] = sc[f] / total;
    __syncthreads();
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float s = 0.0f;
        for (int f = 0; f < T; ++f) s = fmaf(tw[(size_t)f * D + c], sc[f], s);
        pooled[(size_t)w * D + c] = s;
    }
}

// The classifier for one window: 384 to 256 with its bias, layer norm, GELU,
// 256 to 64, GELU, 64 to 1, sigmoid.
extern "C" __global__ void __launch_bounds__(256)
classify(const float* pooled, const float* w0, const float* b0, const float* lw, const float* lb,
         const float* w4, const float* b4, const float* w6, float b6, float* out) {
    __shared__ float x[D], z[POOL], g[POOL], g2[64];
    __shared__ float scratch[32];
    int w = blockIdx.x;
    for (int c = threadIdx.x; c < D; c += blockDim.x) x[c] = pooled[(size_t)w * D + c];
    __syncthreads();
    for (int o = threadIdx.x; o < POOL; o += blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < D; ++k) s = fmaf(w0[(size_t)o * D + k], x[k], s);
        z[o] = s + b0[o];
    }
    __syncthreads();
    norm_row(z, g, lw, lb, POOL, scratch);
    __syncthreads();
    for (int o = threadIdx.x; o < POOL; o += blockDim.x) g[o] = gelu(g[o]);
    __syncthreads();
    for (int o = threadIdx.x; o < 64; o += blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < POOL; ++k) s = fmaf(w4[o * POOL + k], g[k], s);
        g2[o] = gelu(s + b4[o]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < 64; ++k) s = fmaf(w6[k], g2[k], s);
        out[w] = 1.0f / (1.0f + expf(-(s + b6)));
    }
}
