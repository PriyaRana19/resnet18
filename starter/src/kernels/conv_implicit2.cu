// Implicit GEMM with a division-free gather and a BM x BN tile chosen per conv shape.
#include <stdexcept>

#include "kernels.h"

template <typename T, int BM, int BN, int BK, bool Aligned>
__global__ void gemm_implicit2_kernel(ConvParams p, long long M, int N, int Kdim, const T* __restrict__ in, const T* __restrict__ W,
                                      const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    static_assert(BM * BN >= BM * BK && BM * BN >= BN * BK, "each thread loads at most one A and one W value per step");
    // padding avoids bank conflicts on Ws stores
    __shared__ float As[BM][BK];
    __shared__ float Ws[BK][BN + (BK == 32 ? 1 : 2)];

    int tx = threadIdx.x, ty = threadIdx.y;
    int t = ty * BN + tx;
    int kt = t % BK, row = t / BK;
    long long m0 = (long long)blockIdx.x * BM;
    int n0 = blockIdx.y * BN;

    long long mr = m0 + row;
    bool loadA = row < BM && mr < M;
    bool loadW = row < BN && n0 + row < N;
    int b = (int)(mr / ((long long)p.OW * p.OH));
    int iy0 = (int)((mr / p.OW) % p.OH) * p.s - p.p;
    int ix0 = (int)(mr % p.OW) * p.s - p.p;
    const T* w = W + (long long)(n0 + row) * Kdim;

    float acc = 0.0f;
    int kh = 0, kw = 0, c0 = 0;
    for (int k0 = 0; k0 < Kdim; k0 += BK) {
        int k = k0 + kt, c = c0 + kt;
        bool inK = true;
        if constexpr (!Aligned) {
            inK = k < Kdim;
            c = k % p.C;
            kw = (k / p.C) % p.k;
            kh = k / (p.C * p.k);
        }
        int iy = iy0 + kh, ix = ix0 + kw;
        bool inside = iy >= 0 && iy < p.H && ix >= 0 && ix < p.W;
        if (row < BM) As[row][kt] = (loadA && inK && inside) ? to_f32(in[(long long)((b * p.H + iy) * p.W + ix) * p.C + c]) : 0.0f;
        if (row < BN) Ws[kt][row] = (loadW && inK) ? to_f32(w[k]) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) acc += As[ty][kk] * Ws[kk][tx];
        __syncthreads();
        if constexpr (Aligned) {
            c0 += BK;
            if (c0 == p.C) {
                c0 = 0;
                if (++kw == p.k) { kw = 0; ++kh; }
            }
        }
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

template <typename T, int BM, int BN, int BK>
static void launch_tile(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    int Kdim = p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + BN - 1) / BN));
    dim3 block(BN, BM);
    if (p.C % BK == 0)
        gemm_implicit2_kernel<T, BM, BN, BK, true><<<grid, block>>>(p, M, p.K, Kdim, in, w, bias, skip, out, p.epi);
    else
        gemm_implicit2_kernel<T, BM, BN, BK, false><<<grid, block>>>(p, M, p.K, Kdim, in, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_implicit2(const ConvParams& p, ConvTile tile, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    if (tile == ConvTile{16, 16}) launch_tile<T, 16, 16, 16>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{32, 16}) launch_tile<T, 32, 16, 16>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{16, 32}) launch_tile<T, 16, 32, 16>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{32, 32}) launch_tile<T, 32, 32, 32>(p, in, w, bias, skip, out);
    else throw std::runtime_error("unsupported conv tile");
}

template void launch_conv_implicit2<float>(const ConvParams&, ConvTile, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_implicit2<half>(const ConvParams&, ConvTile, const half*, const half*, const half*, const half*, half*);
#endif
