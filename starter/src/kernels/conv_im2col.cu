// conv_im2col.cu - explicit im2col lowering followed by a naive GEMM with the fused epilogue (Tier 1 reference).
//   A[M][Kdim]  with M = B*OH*OW (one row per output pixel) and Kdim = k*k*C in (kh, kw, ci) order,
//   W[N][Kdim]  is the weight blob as stored ([co][kh][kw][ci]), so out[m][n] = sum_k A[m][k] * W[n][k].
// Both kernels are one-thread-per-element and read global memory only. The GEMM is MMULT v0 from L3;
// your SMEM-tiled / register-tiled GEMM drops in here first, and implicit GEMM (Tier 2) removes A altogether.
#include "kernels.h"

template <typename T>
__device__ __forceinline__ float gather_A(
    const ConvParams& p,
    const T* __restrict__ in,
    long long m,
    int k
) {
    
    int ox = (int)(m % p.OW);
    int oy = (int)((m / p.OW) % p.OH);
    int b = (int)(m / ((long long)p.OW * p.OH));

    
    int ci = k % p.C;
    int kw = (k / p.C) % p.k;
    int kh = k / (p.C * p.k);

   
    int iy = oy * p.s + kh - p.p;
    int ix = ox * p.s + kw - p.p;

   
    if (iy < 0 || iy >= p.H || ix < 0 || ix >= p.W)
        return 0.0f;

    
    long long idx =
        (((long long)b * p.H + iy) * p.W + ix) * p.C + ci;

    return to_f32(in[idx]);
}

template <typename T>
__device__ __forceinline__ float gather_A_rowfixed(
    const ConvParams& p,
    const T* __restrict__ in,
    int b, int iy0, int ix0, int k
) {
    // 1. Decode k into ci, kw, kh
    int ci = k % p.C;
    int kw = (k / p.C) % p.k;
    int kh = k / (p.C * p.k);

    // 2. Calculate input coordinates
    int iy = iy0 + kh;
    int ix = ix0 + kw;

    // 3. Padding check
    if (iy < 0 || iy >= p.H || ix < 0 || ix >= p.W)
        return 0.0f;

    // 4. Calculate NHWC index and return value
    long long idx =
        (((long long)b * p.H + iy) * p.W + ix) * p.C + ci;

    return to_f32(in[idx]);
}
template <typename T>
__global__ void im2col_kernel(ConvParams p, const T* __restrict__ in, T* __restrict__ A) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * Kdim) return;
    long long m = i / Kdim, kk = i % Kdim;
    int ci = (int)(kk % p.C);
    int kw = (int)((kk / p.C) % p.k);
    int kh = (int)(kk / ((long long)p.C * p.k));
    int ox = (int)(m % p.OW);
    int oy = (int)((m / p.OW) % p.OH);
    int b = (int)(m / ((long long)p.OW * p.OH));
    int iy = oy * p.s + kh - p.p, ix = ox * p.s + kw - p.p;
    bool valid = (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W);
    A[i] = valid ? in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci] : from_f32<T>(0.0f);
}

template <typename T>
__global__ void gemm_naive_epilogue_kernel(long long M, int N, long long Kdim, const T* __restrict__ A, const T* __restrict__ W,
                                           const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    int n = (int)(i % N);
    long long m = i / N;
    const T* a = A + m * Kdim;
    const T* w = W + (long long)n * Kdim;
    float acc = to_f32(bias[n]);
    for (long long kk = 0; kk < Kdim; ++kk) acc += to_f32(a[kk]) * to_f32(w[kk]);
    if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc);
}

constexpr int kTile = 16;

template <typename T>
__global__ void gemm_tiled_epilogue_kernel(long long M, int N, int Kdim, const T* __restrict__ A, const T* __restrict__ W,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    __shared__ float As[kTile][kTile + 1];
    __shared__ float Ws[kTile][kTile + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    long long m0 = (long long)blockIdx.x * kTile;
    int n0 = blockIdx.y * kTile;
    long long am = m0 + ty;
    int wn = n0 + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < Kdim; k0 += kTile) {
        int k = k0 + tx;
        As[ty][tx] = (am < M && k < Kdim) ? to_f32(A[am * Kdim + k]) : 0.0f;
        Ws[ty][tx] = (wn < N && k < Kdim) ? to_f32(W[(long long)wn * Kdim + k]) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) acc += As[ty][kk] * Ws[tx][kk];
        __syncthreads();
    }
    long long m = m0 + ty;
    int n = n0 + tx;
    if (m >= M || n >= N) return;
    long long i = m * N + n;
    acc += to_f32(bias[n]);
    if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc);
}

template <typename T>
__global__ void gemm_implicit_epilogue_kernel(ConvParams p, long long M, int N, int Kdim, const T* __restrict__ in, const T* __restrict__ W,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    __shared__ float As[kTile][kTile + 1];
    __shared__ float Ws[kTile][kTile + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    long long m0 = (long long)blockIdx.x * kTile;
    int n0 = blockIdx.y * kTile;
    long long am = m0 + ty;
    int wn = n0 + ty;
    float acc = 0.0f;
    int ox = (int)(am % p.OW);
    int oy = (int)((am / p.OW) % p.OH);
    int b = (int)(am / ((long long)p.OW * p.OH));
    int iy0 = oy * p.s - p.p;
    int ix0 = ox * p.s - p.p;

    for (int k0 = 0; k0 < Kdim; k0 += kTile) {
        int k = k0 + tx;
        As[ty][tx] = (am < M && k < Kdim) ? gather_A_rowfixed(p, in, b, iy0, ix0, k) : 0.0f;
        Ws[ty][tx] = (wn < N && k < Kdim) ? to_f32(W[(long long)wn * Kdim + k]) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) acc += As[ty][kk] * Ws[tx][kk];
        __syncthreads();
    }
    long long m = m0 + ty;
    int n = n0 + tx;
    if (m >= M || n >= N) return;
    long long i = m * N + n;
    acc += to_f32(bias[n]);
    if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc);
}

template <typename T>
void launch_conv_im2col(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    CUDA_CHECK(cudaGetLastError());
    LAUNCH(gemm_naive_epilogue_kernel<T>, grid1d(M * p.K), dim3(kDefaultBlock), M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_tiled(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    CUDA_CHECK(cudaGetLastError());
    dim3 grid((unsigned)((M + kTile - 1) / kTile), (unsigned)((p.K + kTile - 1) / kTile));
    LAUNCH(gemm_tiled_epilogue_kernel<T>, grid, dim3(kTile, kTile), M, p.K, (int)Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_implicit(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 grid((unsigned)((M + kTile - 1) / kTile), (unsigned)((p.K + kTile - 1) / kTile));
    LAUNCH(gemm_implicit_epilogue_kernel<T>, grid, dim3(kTile, kTile), p, M, p.K, (int)Kdim, in, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}

template void launch_conv_im2col<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
template void launch_conv_tiled<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
template void launch_conv_implicit<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_im2col<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
template void launch_conv_tiled<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
template void launch_conv_implicit<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif
