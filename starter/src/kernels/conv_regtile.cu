// Register-tiled implicit GEMM: BM x BN outputs per block, TM x TN per thread, float4 loads.
#include <cstdint>
#include <stdexcept>

#include "kernels.h"

__device__ __forceinline__ float4 load4(const float* p) { return *(const float4*)p; }
__device__ __forceinline__ float4 load4(const half* p) { return make_float4(to_f32(p[0]), to_f32(p[1]), to_f32(p[2]), to_f32(p[3])); }
__device__ __forceinline__ void store4(float* p, float4 v) { *(float4*)p = v; }
__device__ __forceinline__ void store4(half* p, float4 v) {
    p[0] = from_f32<half>(v.x); p[1] = from_f32<half>(v.y); p[2] = from_f32<half>(v.z); p[3] = from_f32<half>(v.w);
}
__device__ __forceinline__ void unpack(float4 v, float* a) { a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w; }

// Vec: C is a multiple of BK and W is 16-byte aligned, so K is walked with counters and loaded 4 values at a time
template <typename T, int BM, int BN, int BK, int TM, int TN, bool Vec>
__global__ void gemm_regtile_kernel(ConvParams p, long long M, int N, int Kdim, const T* __restrict__ in, const T* __restrict__ W,
                                    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    constexpr int NX = BN / TN, NT = NX * (BM / TM);
    constexpr int Q = BK / 4, ROWS = NT / Q;
    constexpr int LA = (BM + ROWS - 1) / ROWS, LW = (BN + ROWS - 1) / ROWS;
    static_assert(TM % 4 == 0 && TN % 4 == 0 && BM % TM == 0 && BN % TN == 0 && BK % 4 == 0 && NT % Q == 0, "bad tile");

    // K-major tiles; padding avoids bank conflicts on tile stores
    __shared__ float4 As[Q][BM + 8 / Q];
    __shared__ float4 Ws[Q][BN + 8 / Q];

    int tx = threadIdx.x, ty = threadIdx.y;
    int t = ty * NX + tx;
    int q = t % Q;
    long long m0 = (long long)blockIdx.x * BM;
    int n0 = blockIdx.y * BN;

    int ab[LA], aiy[LA], aix[LA];
#pragma unroll
    for (int r = 0; r < LA; ++r) {
        long long m = m0 + t / Q + r * ROWS;
        ab[r] = (int)(m / ((long long)p.OW * p.OH));
        aiy[r] = (int)((m / p.OW) % p.OH) * p.s - p.p;
        aix[r] = (int)(m % p.OW) * p.s - p.p;
    }

    float acc[TM][TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        int n = n0 + tx * TN + j;
        float v = n < N ? to_f32(bias[n]) : 0.0f;
#pragma unroll
        for (int i = 0; i < TM; ++i) acc[i][j] = v;
    }

    int kh = 0, kw = 0, c0 = 0;
    for (int k0 = 0; k0 < Kdim; k0 += BK) {
        int k = k0 + 4 * q;
#pragma unroll
        for (int r = 0; r < LA; ++r) {
            int row = t / Q + r * ROWS;
            if (row >= BM) continue;
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m0 + row < M) {
                if constexpr (Vec) {
                    int iy = aiy[r] + kh, ix = aix[r] + kw;
                    if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                        unpack(load4(in + (long long)((ab[r] * p.H + iy) * p.W + ix) * p.C + c0 + 4 * q), a);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int pos = (k + j) / p.C;
                        int iy = aiy[r] + pos / p.k, ix = aix[r] + pos % p.k;
                        if (k + j < Kdim && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                            a[j] = to_f32(in[(long long)((ab[r] * p.H + iy) * p.W + ix) * p.C + (k + j) % p.C]);
                    }
                }
            }
            float* s = (float*)As[q];
#pragma unroll
            for (int j = 0; j < 4; ++j) s[j * BM + row] = a[j];
        }
#pragma unroll
        for (int r = 0; r < LW; ++r) {
            int row = t / Q + r * ROWS;
            if (row >= BN) continue;
            float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (n0 + row < N) {
                const T* src = W + (long long)(n0 + row) * Kdim + k;
                if constexpr (Vec) {
                    unpack(load4(src), w);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (k + j < Kdim) w[j] = to_f32(src[j]);
                }
            }
            float* s = (float*)Ws[q];
#pragma unroll
            for (int j = 0; j < 4; ++j) s[j * BN + row] = w[j];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], w[TN];
#pragma unroll
            for (int i = 0; i < TM / 4; ++i) unpack(As[kk / 4][(kk % 4) * (BM / 4) + ty * (TM / 4) + i], a + 4 * i);
#pragma unroll
            for (int j = 0; j < TN / 4; ++j) unpack(Ws[kk / 4][(kk % 4) * (BN / 4) + tx * (TN / 4) + j], w + 4 * j);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * w[j];
        }
        __syncthreads();
        if constexpr (Vec) {
            c0 += BK;
            if (c0 == p.C) {
                c0 = 0;
                if (++kw == p.k) { kw = 0; ++kh; }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        long long m = m0 + ty * TM + i;
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int n = n0 + tx * TN + j;
            if (m >= M || n >= N) continue;
            long long o = m * N + n;
            float4 v = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
            if (epi == Epi::AddRelu) {
                float4 s = load4(skip + o);
                v = make_float4(v.x + s.x, v.y + s.y, v.z + s.z, v.w + s.w);
            }
            if (epi != Epi::None) v = make_float4(fmaxf(v.x, 0.0f), fmaxf(v.y, 0.0f), fmaxf(v.z, 0.0f), fmaxf(v.w, 0.0f));
            store4(out + o, v);
        }
    }
}

template <typename T, int BM, int BN, int BK, int TM, int TN>
static void launch_tile(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    int Kdim = p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + BN - 1) / BN));
    dim3 block(BN / TN, BM / TM);
    if (p.C % BK == 0 && (uintptr_t)w % (4 * sizeof(T)) == 0)
        gemm_regtile_kernel<T, BM, BN, BK, TM, TN, true><<<grid, block>>>(p, M, p.K, Kdim, in, w, bias, skip, out, p.epi);
    else
        gemm_regtile_kernel<T, BM, BN, BK, TM, TN, false><<<grid, block>>>(p, M, p.K, Kdim, in, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_regtile(const ConvParams& p, ConvTile tile, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    if (p.K % 4 != 0) throw std::runtime_error("regtile needs output channels in multiples of 4");
    if (tile == ConvTile{64, 64, 16}) launch_tile<T, 64, 64, 16, 4, 4>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{128, 64, 16}) launch_tile<T, 128, 64, 16, 8, 4>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{128, 128, 16}) launch_tile<T, 128, 128, 16, 8, 8>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{64, 64, 8}) launch_tile<T, 64, 64, 8, 4, 4>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{128, 64, 8}) launch_tile<T, 128, 64, 8, 8, 4>(p, in, w, bias, skip, out);
    else if (tile == ConvTile{128, 128, 8}) launch_tile<T, 128, 128, 8, 8, 8>(p, in, w, bias, skip, out);
    else throw std::runtime_error("unsupported regtile tile");
}

template void launch_conv_regtile<float>(const ConvParams&, ConvTile, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_regtile<half>(const ConvParams&, ConvTile, const half*, const half*, const half*, const half*, half*);
#endif
