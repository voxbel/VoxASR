// The state slab around a step (src/state.rs): one row a stream, `row`
// bytes apart, each step row's state row given by `idx`. Padding step rows
// all point at the scratch row, whose state is never read back, so their
// writes to it may race. FRAMES, CACHED, T and CONV_SLOTS are the
// lookahead's, from the header the backend puts in front of this file
// (src/shape.rs).

// Each step row's ring heads, and its attention mask from its state row's
// cache length: a cached position older than the cache's length is masked,
// for every query frame; the new frames and the convolution's never are.
// `meta` is the heads' and length's offset in a row. One block a step row.
extern "C" __global__ void step_in(const int* idx, const unsigned char* slab, unsigned long long row,
                                   unsigned long long meta, int* head, int* chead, unsigned char* mask,
                                   unsigned char* fmask) {
  const int r = blockIdx.x;
  const int* m = (const int*)(slab + (size_t)idx[r] * row + meta);
  const int len = m[2];
  if (threadIdx.x == 0) {
    head[r] = m[0];
    chead[r] = m[1];
  }
  for (int i = threadIdx.x; i < T * FRAMES; i += blockDim.x) mask[(size_t)r * T * FRAMES + i] = i % FRAMES < CACHED - len;
  if (threadIdx.x < T) fmask[(size_t)r * T + threadIdx.x] = 0;
}

// `n` f32s at `off` in each step row's state row into dst [rows][n].
extern "C" __global__ void gather(const int* idx, const unsigned char* slab, unsigned long long row,
                                  unsigned long long off, float* dst, int n, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * n) return;
  const int r = i / n, j = i % n;
  dst[i] = ((const float*)(slab + (size_t)idx[r] * row + off))[j];
}

// src [rows][n] back to `off` in each step row's state row.
extern "C" __global__ void scatter(const int* idx, unsigned char* slab, unsigned long long row,
                                   unsigned long long off, const float* src, int n, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * n) return;
  const int r = i / n, j = i % n;
  ((float*)(slab + (size_t)idx[r] * row + off))[j] = src[i];
}

// After the step: each step row's ring heads move by T and its cache holds
// T more frames, up to CACHED.
extern "C" __global__ void step_out(const int* idx, unsigned char* slab, unsigned long long row,
                                    unsigned long long meta, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int* m = (int*)(slab + (size_t)idx[r] * row + meta);
  m[0] = (m[0] + T) % FRAMES;
  m[1] = (m[1] + T) % CONV_SLOTS;
  m[2] = min(m[2] + T, CACHED);
}
