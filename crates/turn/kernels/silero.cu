// Silero VAD v6.2.3's 16 kHz branch, fp32. The header defines LANES (streams
// a block runs side by side, sharing each weight read), THREADS and the
// weights' offsets in W (W_*), each matrix stored input-major so a warp's
// reads of one input's weights are contiguous.
//
// A stream's arithmetic is the same whatever shares its block or launch: every
// sum runs in a fixed order in one thread, so its probabilities are bitwise
// the same alone or among others.

#define CTX 64
#define FRAME 512
#define WIN (CTX + FRAME)
#define PADDED (WIN + CTX)
#define NFFT 256
#define HOP 128
#define BINS 129
#define SPEC (2 * BINS)
#define STEPS 4
#define HID 128
#define GATES (4 * HID)
// A slot: h, c, then the stream's last CTX samples.
#define SLOT (2 * HID + CTX)

struct Lanes {
    float a[LANES][PADDED];
    float b[LANES][SPEC * STEPS];
    float h[LANES][HID];
    float c[LANES][HID];
    float ctx[LANES][CTX];
    float p[LANES];
};

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float relu(float x) { return x > 0.0f ? x : 0.0f; }

// Reflect padding of CTX samples on the right, the edge sample not repeated:
// a[WIN + i] = a[WIN - 2 - i].
__device__ void pad(Lanes& s) {
    for (int i = threadIdx.x; i < LANES * CTX; i += THREADS) {
        int l = i / CTX, k = i % CTX;
        s.a[l][WIN + k] = s.a[l][WIN - 2 - k];
    }
}

// The STFT as a product with the stored basis every HOP samples: b[c][t] for
// c < SPEC (BINS real rows, then BINS imaginary), t < STEPS.
__device__ void stft(Lanes& s, const float* W) {
    const float* basis = W + W_BASIS;
    for (int i = threadIdx.x; i < SPEC * STEPS; i += THREADS) {
        int t = i / SPEC, c = i % SPEC;
        float acc[LANES];
        for (int l = 0; l < LANES; ++l) acc[l] = 0.0f;
        for (int k = 0; k < NFFT; ++k) {
            float w = basis[k * SPEC + c];
            for (int l = 0; l < LANES; ++l) acc[l] = fmaf(w, s.a[l][t * HOP + k], acc[l]);
        }
        for (int l = 0; l < LANES; ++l) s.b[l][c * STEPS + t] = acc[l];
    }
}

// sqrt(re^2 + im^2), each step rounded as the graph's Pow, Add and Sqrt are.
__device__ void magnitude(Lanes& s) {
    for (int i = threadIdx.x; i < LANES * BINS * STEPS; i += THREADS) {
        int l = i / (BINS * STEPS), j = i % (BINS * STEPS);
        float re = s.b[l][j], im = s.b[l][BINS * STEPS + j];
        s.a[l][j] = sqrtf(__fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im)));
    }
}

// A convolution of width 3, padding 1, with its bias and a ReLU:
// out[o][t] = relu(bias[o] + sum over i, j of w[o][i][j] in[i][t * stride + j - 1]).
template <int IN, int OUT>
__device__ void conv(const float (*in)[IN], float (*out)[OUT], int cin, int len, int cout,
                     int stride, const float* w, const float* bias) {
    int olen = (len - 1) / stride + 1;
    for (int i = threadIdx.x; i < cout * olen; i += THREADS) {
        int o = i % cout, t = i / cout;
        float acc[LANES];
        for (int l = 0; l < LANES; ++l) acc[l] = bias[o];
        for (int ci = 0; ci < cin; ++ci) {
            for (int j = 0; j < 3; ++j) {
                int p = t * stride + j - 1;
                if (p < 0 || p >= len) continue;
                float wv = w[(ci * 3 + j) * cout + o];
                for (int l = 0; l < LANES; ++l) acc[l] = fmaf(wv, in[l][ci * len + p], acc[l]);
            }
        }
        for (int l = 0; l < LANES; ++l) out[l][o * olen + t] = relu(acc[l]);
    }
}

// The four convolutions from the magnitude in a to their last output in a,
// through b and back.
__device__ void conv0(Lanes& s, const float* W) {
    conv(s.a, s.b, BINS, STEPS, 128, 1, W + W_C0, W + W_B0);
}
__device__ void conv1(Lanes& s, const float* W) {
    conv(s.b, s.a, 128, 4, 64, 2, W + W_C1, W + W_B1);
}
__device__ void conv2(Lanes& s, const float* W) {
    conv(s.a, s.b, 64, 2, 64, 2, W + W_C2, W + W_B2);
}
__device__ void conv3(Lanes& s, const float* W) {
    conv(s.b, s.a, 64, 1, 128, 1, W + W_C3, W + W_B3);
}

// The LSTM cell in PyTorch's gate order (input, forget, cell, output), both
// biases, on x in a: gates into b, then h and c in place for the lanes in
// `live`.
__device__ void cell(Lanes& s, const float* W, const bool* live) {
    for (int g = threadIdx.x; g < GATES; g += THREADS) {
        float acc[LANES];
        float bias = W[W_BIH + g] + W[W_BHH + g];
        for (int l = 0; l < LANES; ++l) acc[l] = bias;
        for (int k = 0; k < HID; ++k) {
            float w = W[W_IH + k * GATES + g];
            for (int l = 0; l < LANES; ++l) acc[l] = fmaf(w, s.a[l][k], acc[l]);
        }
        for (int k = 0; k < HID; ++k) {
            float w = W[W_HH + k * GATES + g];
            for (int l = 0; l < LANES; ++l) acc[l] = fmaf(w, s.h[l][k], acc[l]);
        }
        for (int l = 0; l < LANES; ++l) s.b[l][g] = acc[l];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < LANES * HID; i += THREADS) {
        int l = i / HID, u = i % HID;
        if (!live[l]) continue;
        float in = sigmoid(s.b[l][u]);
        float forget = sigmoid(s.b[l][HID + u]);
        float g = tanhf(s.b[l][2 * HID + u]);
        float out = sigmoid(s.b[l][3 * HID + u]);
        float c = fmaf(forget, s.c[l][u], in * g);
        s.c[l][u] = c;
        s.h[l][u] = out * tanhf(c);
    }
}

// ReLU of h, a dot product with the decoder's weights plus its bias, a sigmoid.
__device__ void decode(Lanes& s, const float* W) {
    int l = threadIdx.x;
    if (l >= LANES) return;
    float acc = W[W_BD];
    for (int k = 0; k < HID; ++k) acc = fmaf(W[W_D + k], relu(s.h[l][k]), acc);
    s.p[l] = sigmoid(acc);
}

// Each lane a stream: lanes[3 j] its slot, lanes[3 j + 1] its first frame in
// `audio` and `out`, lanes[3 j + 2] its frame count. The block's lanes run
// their r-th frames side by side; a stream's state is read from its slot
// before its first frame and written back after its last.
extern "C" __global__ void __launch_bounds__(THREADS)
silero(const unsigned* lanes, int n, const float* audio, float* slots, float* out, const float* W) {
    __shared__ Lanes s;
    __shared__ unsigned slot[LANES], first[LANES], count[LANES];
    __shared__ bool live[LANES];
    __shared__ unsigned rounds;
    int base = blockIdx.x * LANES;
    if (threadIdx.x < LANES) {
        int j = base + threadIdx.x;
        bool here = j < n;
        slot[threadIdx.x] = here ? lanes[3 * j] : 0;
        first[threadIdx.x] = here ? lanes[3 * j + 1] : 0;
        count[threadIdx.x] = here ? lanes[3 * j + 2] : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned r = 0;
        for (int l = 0; l < LANES; ++l) r = max(r, count[l]);
        rounds = r;
    }
    for (int i = threadIdx.x; i < LANES * SLOT; i += THREADS) {
        int l = i / SLOT, k = i % SLOT;
        float v = count[l] ? slots[(size_t)slot[l] * SLOT + k] : 0.0f;
        if (k < HID) s.h[l][k] = v;
        else if (k < 2 * HID) s.c[l][k - HID] = v;
        else s.ctx[l][k - 2 * HID] = v;
    }
    __syncthreads();
    for (unsigned r = 0; r < rounds; ++r) {
        if (threadIdx.x < LANES) live[threadIdx.x] = r < count[threadIdx.x];
        for (int i = threadIdx.x; i < LANES * WIN; i += THREADS) {
            int l = i / WIN, k = i % WIN;
            float v = 0.0f;
            if (r < count[l])
                v = k < CTX ? s.ctx[l][k] : audio[(size_t)(first[l] + r) * FRAME + k - CTX];
            s.a[l][k] = v;
        }
        __syncthreads();
        pad(s);
        __syncthreads();
        stft(s, W);
        __syncthreads();
        magnitude(s);
        __syncthreads();
        conv0(s, W);
        __syncthreads();
        conv1(s, W);
        __syncthreads();
        conv2(s, W);
        __syncthreads();
        conv3(s, W);
        __syncthreads();
        cell(s, W, live);
        __syncthreads();
        decode(s, W);
        __syncthreads();
        if (threadIdx.x < LANES && live[threadIdx.x])
            out[first[threadIdx.x] + r] = s.p[threadIdx.x];
        for (int i = threadIdx.x; i < LANES * CTX; i += THREADS) {
            int l = i / CTX, k = i % CTX;
            if (r < count[l]) s.ctx[l][k] = audio[(size_t)(first[l] + r) * FRAME + FRAME - CTX + k];
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < LANES * SLOT; i += THREADS) {
        int l = i / SLOT, k = i % SLOT;
        if (!count[l]) continue;
        float v = k < HID ? s.h[l][k] : k < 2 * HID ? s.c[l][k - HID] : s.ctx[l][k - 2 * HID];
        slots[(size_t)slot[l] * SLOT + k] = v;
    }
}

// One stage alone, for its check against float64: n inputs of the stage's
// width in `in`, each a lane, its outputs in `out`. Stages: 0 the padding and
// STFT (WIN in, SPEC * STEPS out), 1 the magnitude (SPEC * STEPS, BINS *
// STEPS), 2 to 5 the convolutions (BINS * 4 to 128 * 4, 128 * 4 to 64 * 2,
// 64 * 2 to 64, 64 to 128), 6 the cell (x, h and c of HID each; h and c out),
// 7 the decoder (h; the probability).
extern "C" __global__ void __launch_bounds__(THREADS)
silero_stage(int stage, const float* in, float* out, int n, const float* W) {
    __shared__ Lanes s;
    __shared__ bool live[LANES];
    const int ins[] = {WIN, SPEC * STEPS, BINS * STEPS, 128 * 4, 64 * 2, 64, 3 * HID, HID};
    const int outs[] = {SPEC * STEPS, BINS * STEPS, 128 * 4, 64 * 2, 64, 128, 2 * HID, 1};
    int base = blockIdx.x * LANES, wi = ins[stage], wo = outs[stage];
    if (threadIdx.x < LANES) live[threadIdx.x] = base + threadIdx.x < n;
    __syncthreads();
    for (int i = threadIdx.x; i < LANES * wi; i += THREADS) {
        int l = i / wi, k = i % wi;
        float v = live[l] ? in[(size_t)(base + l) * wi + k] : 0.0f;
        switch (stage) {
        case 0: case 2: case 4: s.a[l][k] = v; break;
        case 1: case 3: case 5: s.b[l][k] = v; break;
        case 6:
            if (k < HID) s.a[l][k] = v;
            else if (k < 2 * HID) s.h[l][k - HID] = v;
            else s.c[l][k - 2 * HID] = v;
            break;
        default: s.h[l][k] = v;
        }
    }
    __syncthreads();
    switch (stage) {
    case 0: pad(s); __syncthreads(); stft(s, W); break;
    case 1: magnitude(s); break;
    case 2: conv0(s, W); break;
    case 3: conv1(s, W); break;
    case 4: conv2(s, W); break;
    case 5: conv3(s, W); break;
    case 6: cell(s, W, live); break;
    default: decode(s, W);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < LANES * wo; i += THREADS) {
        int l = i / wo, k = i % wo;
        if (!live[l]) continue;
        float v;
        switch (stage) {
        case 0: case 2: case 4: v = s.b[l][k]; break;
        case 1: case 3: case 5: v = s.a[l][k]; break;
        case 6: v = k < HID ? s.h[l][k] : s.c[l][k - HID]; break;
        default: v = s.p[l];
        }
        out[(size_t)(base + l) * wo + k] = v;
    }
}
