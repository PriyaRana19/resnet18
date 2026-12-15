// Register-tiled implicit GEMM: BM x BN outputs per block, TM x TN per thread.
#include "kernels.h"

template <typename T>
__device__ __forceinline__ float regtile_gather(const ConvParams& p, const T* __restrict__ in, int b, int iy0, int ix0, int k) {
    int ci = k % p.C;
    int iy = iy0 + k / (p.C * p.k);
    int ix = ix0 + (k / p.C) % p.k;
    if (iy < 0 || iy >= p.H || ix < 0 || ix >= p.W) return 0.0f;
    return to_f32(in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci]);
}

template <typename T, int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_regtile_epilogue_kernel(ConvParams p, long long M, int N, int Kdim, const T* __restrict__ in,
                                             const T* __restrict__ W, const T* __restrict__ bias, const T* __restrict__ skip,
                                             T* __restrict__ out, Epi epi) {
    constexpr int NX = BN / TN, NY = BM / TM, NT = NX * NY;
    constexpr int LA = BM * BK / NT, LW = BN * BK / NT;
    static_assert(BM % TM == 0 && BN % TN == 0, "register tile must divide the block tile");
    static_assert(BM * BK % NT == 0 && BN * BK % NT == 0 && NT % BK == 0, "tile loads must split evenly over the threads");

    // +2 avoids bank conflicts on tile stores
    __shared__ float As[BK][BM + 2];
    __shared__ float Ws[BK][BN + 2];

    int tx = threadIdx.x, ty = threadIdx.y;
    int t = ty * NX + tx;
    int kt = t % BK;
    long long m0 = (long long)blockIdx.x * BM;
    int n0 = blockIdx.y * BN;

    int ab[LA], aiy[LA], aix[LA];
#pragma unroll
    for (int r = 0; r < LA; ++r) {
        long long m = m0 + (t + r * NT) / BK;
        ab[r] = (int)(m / ((long long)p.OW * p.OH));
        aiy[r] = (int)((m / p.OW) % p.OH) * p.s - p.p;
        aix[r] = (int)(m % p.OW) * p.s - p.p;
    }

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < Kdim; k0 += BK) {
        int k = k0 + kt;
#pragma unroll
        for (int r = 0; r < LA; ++r) {
            int row = (t + r * NT) / BK;
            As[kt][row] = (m0 + row < M && k < Kdim) ? regtile_gather(p, in, ab[r], aiy[r], aix[r], k) : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < LW; ++r) {
            int row = (t + r * NT) / BK;
            Ws[kt][row] = (n0 + row < N && k < Kdim) ? to_f32(W[(long long)(n0 + row) * Kdim + k]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], w[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[kk][ty + i * NY];
#pragma unroll
            for (int j = 0; j < TN; ++j) w[j] = Ws[kk][tx + j * NX];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * w[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        long long m = m0 + ty + i * NY;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int n = n0 + tx + j * NX;
            if (m >= M || n >= N) continue;
            long long o = m * N + n;
            float v = acc[i][j] + to_f32(bias[n]);
            if (epi == Epi::AddRelu) v += to_f32(skip[o]);
            if (epi != Epi::None) v = fmaxf(v, 0.0f);
            out[o] = from_f32<T>(v);
        }
    }
}

template <typename T, int BM, int BN, int BK, int TM, int TN>
static void launch_regtile(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    int Kdim = p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + BN - 1) / BN));
    dim3 block(BN / TN, BM / TM);
    gemm_regtile_epilogue_kernel<T, BM, BN, BK, TM, TN><<<grid, block>>>(p, M, p.K, Kdim, in, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_regtile(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    launch_regtile<T, 64, 64, 16, 4, 4>(p, in, w, bias, skip, out);
}

template void launch_conv_regtile<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_regtile<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif
