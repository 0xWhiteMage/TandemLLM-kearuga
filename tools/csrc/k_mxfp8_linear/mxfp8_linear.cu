#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cstdlib>

// Shared SM121a/SM89+ bit-exact row-invariant W8A16 MXFP8 linear kernel (`tools/k_mxfp8_linear.py`).
//
// Supports BOTH decode/verify (M = 1..64, grid over N only, weights read ONCE across all M rows)
// AND prefill (M > 64, grid over (N, M/64), zero DRAM BF16 weight materialization), using the
// exact same BK=64, ks=0..3 `mma.sync.aligned.m16n8k16` reduction order across all M >= 1 ->
// strictly 0-bit row-invariant (`M=1 == M=K` for all K >= 1, both `[1,32]` and `[32,32]` scales).

namespace {

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void cp_async_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 255) return 0.0f;
    if (u == 0) return 5.877471754111438e-39f;  // 2^-127
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t decode_2fp8_scaled_bf16x2(uint16_t raw2, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_storage_t s0 = static_cast<__nv_fp8_storage_t>(raw2 & 0xFF);
    __nv_fp8_storage_t s1 = static_cast<__nv_fp8_storage_t>((raw2 >> 8) & 0xFF);
    float2 f = make_float2(
        __half2float(__nv_cvt_fp8_to_halfraw(s0, __NV_E4M3)),
        __half2float(__nv_cvt_fp8_to_halfraw(s1, __NV_E4M3))
    );
#endif
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void decode_16fp8_scaled(
    uint4 packed, float sc, uint32_t (&w_lo)[4], uint32_t (&w_hi)[4]
) {
    w_lo[0] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.x & 0xFFFFu), sc);
    w_lo[1] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.x >> 16), sc);
    w_lo[2] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.y & 0xFFFFu), sc);
    w_lo[3] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.y >> 16), sc);
    w_hi[0] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.z & 0xFFFFu), sc);
    w_hi[1] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.z >> 16), sc);
    w_hi[2] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.w & 0xFFFFu), sc);
    w_hi[3] = decode_2fp8_scaled_bf16x2(static_cast<uint16_t>(packed.w >> 16), sc);
}

// Broadcast lane `base + ks`'s 8 packed bf16x2 words (`w_lo[0..3]`, `w_hi[0..3]`) so each `t4` in 0..3 receives
// `b0 = w_lo[t4]` and `b1 = w_hi[t4]` matching `mma.sync.aligned.m16n8k16` B-fragment layout.
__device__ __forceinline__ void bcast_b16_from_lane(
    const uint32_t (&w_lo)[4], const uint32_t (&w_hi)[4],
    int src_lane, int t4, uint32_t& b0, uint32_t& b1
) {
    uint32_t l0 = __shfl_sync(0xFFFFFFFFu, w_lo[0], src_lane);
    uint32_t l1 = __shfl_sync(0xFFFFFFFFu, w_lo[1], src_lane);
    uint32_t l2 = __shfl_sync(0xFFFFFFFFu, w_lo[2], src_lane);
    uint32_t l3 = __shfl_sync(0xFFFFFFFFu, w_lo[3], src_lane);
    uint32_t h0 = __shfl_sync(0xFFFFFFFFu, w_hi[0], src_lane);
    uint32_t h1 = __shfl_sync(0xFFFFFFFFu, w_hi[1], src_lane);
    uint32_t h2 = __shfl_sync(0xFFFFFFFFu, w_hi[2], src_lane);
    uint32_t h3 = __shfl_sync(0xFFFFFFFFu, w_hi[3], src_lane);
    b0 = (t4 == 0) ? l0 : (t4 == 1) ? l1 : (t4 == 2) ? l2 : l3;
    b1 = (t4 == 0) ? h0 : (t4 == 1) ? h1 : (t4 == 2) ? h2 : h3;
}

template <int M_TILES, int WARP_NT, int N_WARPS, bool ROW_SCALE, bool HAS_BIAS, bool OUT_F32>
__global__ void __launch_bounds__(N_WARPS * 32) mxfp8_linear_reg_v3_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_WARPS * WARP_NT * 8;
    constexpr int N_TH = N_WARPS * 32;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int base = lane & ~3;

    const int m_block = (int)blockIdx.y * BM;
    const int m_rem = M - m_block;
    if (m_rem <= 0) return;
    const int n0 = (int)blockIdx.x * BN;
    const int row0 = n0 + warp * (WARP_NT * 8);
    const int s_stride = K >> 5;  // K / 32

    __shared__ __align__(128) __nv_bfloat16 smX[2][BM][64];
    const int n_steps = K >> 6;  // K / 64

    auto load_x = [&](int st, int k0) {
        constexpr int X_TOT = BM * 8;  // 8 uint4 (8 bf16 each) per row for BK=64
        for (int idx = tid; idx < X_TOT; idx += N_TH) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            int gm = m_block + r;
            cp_async_16_z(&smX[st][r][cs], X + (size_t)gm * K + k0 + c, gm < M);
        }
        cp_async_commit();
    };

    if (n_steps > 0) load_x(0, 0);

    float acc[M_TILES][WARP_NT][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

    bool ok[WARP_NT];
    const uint8_t* w_ptr[WARP_NT];
    const uint8_t* s_ptr[WARP_NT];
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int nr = row0 + ni * 8 + group;
        ok[ni] = (nr < N);
        int nr_safe = ok[ni] ? nr : 0;
        w_ptr[ni] = W + (size_t)nr_safe * K;
        int sr = ROW_SCALE ? nr_safe : (nr_safe >> 5);
        s_ptr[ni] = S + (size_t)sr * s_stride;
    }

    uint4 wp_cur[WARP_NT];
    uint8_t sc_cur[WARP_NT];
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        if (n_steps > 0 && ok[ni]) {
            wp_cur[ni] = ld_cs_u4(w_ptr[ni] + t4 * 16);
            sc_cur[ni] = s_ptr[ni][t4 >> 1];
        } else {
            wp_cur[ni] = make_uint4(0, 0, 0, 0);
            sc_cur[ni] = 255;
        }
    }

    if (n_steps > 0) {
        cp_async_wait<0>();
        __syncthreads();
    }

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int next_k0 = (step + 1) << 6;
        uint4 wp_nxt[WARP_NT];
        uint8_t sc_nxt[WARP_NT];
        if (step + 1 < n_steps) {
            load_x(cur ^ 1, next_k0);
            const int next_sb = (next_k0 >> 5) + (t4 >> 1);
#pragma unroll
            for (int ni = 0; ni < WARP_NT; ++ni) {
                if (ok[ni]) {
                    wp_nxt[ni] = ld_cs_u4(w_ptr[ni] + next_k0 + t4 * 16);
                    sc_nxt[ni] = s_ptr[ni][next_sb];
                } else {
                    wp_nxt[ni] = make_uint4(0, 0, 0, 0);
                    sc_nxt[ni] = 255;
                }
            }
        }

        uint32_t w_lo[WARP_NT][4], w_hi[WARP_NT][4];
#pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            float sc = ue8m0_to_f32(sc_cur[ni]);
            decode_16fp8_scaled(wp_cur[ni], sc, w_lo[ni], w_hi[ni]);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_lane = base + ks;
            uint32_t b0[WARP_NT], b1[WARP_NT];
#pragma unroll
            for (int ni = 0; ni < WARP_NT; ++ni) {
                bcast_b16_from_lane(w_lo[ni], w_hi[ni], src_lane, t4, b0[ni], b1[ni]);
            }

            const int kk0 = ks * 16;
            const int kk1 = kk0 + 8;
            const int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
            const int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + group;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o1]);
#pragma unroll
                for (int ni = 0; ni < WARP_NT; ++ni) {
                    mma_bf16_m16n8k16(
                        acc[mt][ni][0], acc[mt][ni][1], acc[mt][ni][2], acc[mt][ni][3],
                        a0, a1, a2, a3, b0[ni], b1[ni]
                    );
                }
            }
        }

        if (step + 1 < n_steps) {
            cp_async_wait<0>();
            __syncthreads();
#pragma unroll
            for (int ni = 0; ni < WARP_NT; ++ni) {
                wp_cur[ni] = wp_nxt[ni];
                sc_cur[ni] = sc_nxt[ni];
            }
        }
    }

    // Store outputs
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        const int c = row0 + ni * 8 + t4 * 2;
        if (c >= N) continue;
        float b0_val = 0.0f, b1_val = 0.0f;
        if constexpr (HAS_BIAS) {
            b0_val = __bfloat162float(B[c]);
            if (c + 1 < N) b1_val = __bfloat162float(B[c + 1]);
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int gm0 = m_block + mt * 16 + group;
            const int gm1 = gm0 + 8;
            if (gm0 < M) {
                float v0 = acc[mt][ni][0] + b0_val;
                float v1 = acc[mt][ni][1] + b1_val;
                if constexpr (OUT_F32) {
                    if (c + 1 < N) {
                        *reinterpret_cast<float2*>(out_f32 + (size_t)gm0 * N + c) = make_float2(v0, v1);
                    } else {
                        out_f32[(size_t)gm0 * N + c] = v0;
                    }
                } else {
                    if (c + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)gm0 * N + c) =
                            __floats2bfloat162_rn(v0, v1);
                    } else {
                        out_bf16[(size_t)gm0 * N + c] = __float2bfloat16_rn(v0);
                    }
                }
            }
            if (gm1 < M) {
                float v2 = acc[mt][ni][2] + b0_val;
                float v3 = acc[mt][ni][3] + b1_val;
                if constexpr (OUT_F32) {
                    if (c + 1 < N) {
                        *reinterpret_cast<float2*>(out_f32 + (size_t)gm1 * N + c) = make_float2(v2, v3);
                    } else {
                        out_f32[(size_t)gm1 * N + c] = v2;
                    }
                } else {
                    if (c + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)gm1 * N + c) =
                            __floats2bfloat162_rn(v2, v3);
                    } else {
                        out_bf16[(size_t)gm1 * N + c] = __float2bfloat16_rn(v2);
                    }
                }
            }
        }
    }
}

template <int M_TILES, int WARP_NT, int N_WARPS, bool ROW_SCALE, bool HAS_BIAS, bool OUT_F32>
void launch_mxfp8_linear(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* s, const __nv_bfloat16* b,
    __nv_bfloat16* out_bf16, float* out_f32, int M, int N, int K, cudaStream_t st
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_WARPS * WARP_NT * 8;
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block(N_WARPS * 32);
    mxfp8_linear_reg_v3_kernel<M_TILES, WARP_NT, N_WARPS, ROW_SCALE, HAS_BIAS, OUT_F32><<<grid, block, 0, st>>>(
        x, w, s, b, out_bf16, out_f32, M, N, K
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mxfp8_linear_reg_v3_kernel launch failed: ", cudaGetErrorString(err));
}

template <int M_TILES, int WARP_NT, int N_WARPS>
void dispatch_flags(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* s, const __nv_bfloat16* b,
    __nv_bfloat16* out_bf16, float* out_f32, int M, int N, int K,
    bool row_scale, bool has_bias, bool out_f32_flag, cudaStream_t st
) {
    if (row_scale) {
        if (has_bias) {
            if (out_f32_flag) launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, true, true, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, true, true, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        } else {
            if (out_f32_flag) launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, true, false, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, true, false, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        }
    } else {
        if (has_bias) {
            if (out_f32_flag) launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, false, true, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, false, true, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        } else {
            if (out_f32_flag) launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, false, false, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_linear<M_TILES, WARP_NT, N_WARPS, false, false, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        }
    }
}

template <int BM_WARPS, int BN_WARPS, int WARP_MT, int WARP_NT, bool ROW_SCALE, bool HAS_BIAS, bool OUT_F32>
__global__ void __launch_bounds__(BM_WARPS * BN_WARPS * 32) mxfp8_linear_prefill_smem_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    // 2D warp-tiled prefill GEMM: BM = BM_WARPS * WARP_MT * 16, BN = BN_WARPS * WARP_NT * 8, BK = 64.
    // All N_TH threads cooperatively decode [BN, 64] MXFP8 -> swizzled smW (zero shuffles, shared across M-warps!).
    // Exact same BK=64, ks=0..3 `mma_bf16_m16n8k16` order as decode -> 0-bit identical to M=1!
    constexpr int BM = BM_WARPS * WARP_MT * 16;
    constexpr int BN = BN_WARPS * WARP_NT * 8;
    constexpr int N_WARPS = BM_WARPS * BN_WARPS;
    constexpr int N_TH = N_WARPS * 32;
    constexpr int W_CHUNKS = BN * 4;  // 4 chunks of 16 K-elements per N row
    constexpr int W_PER_TH = (W_CHUNKS + N_TH - 1) / N_TH;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int m_warp = warp / BN_WARPS;
    const int n_warp = warp - m_warp * BN_WARPS;

    const int m_block = (int)blockIdx.y * BM;
    if (m_block >= M) return;
    const int n_block = (int)blockIdx.x * BN;
    const int s_stride = K >> 5;
    const int n_steps = K >> 6;

    __shared__ __align__(128) __nv_bfloat16 smX[2][BM][64];
    __shared__ __align__(128) __nv_bfloat16 smW[2][BN][64];

    auto load_x = [&](int st, int k0) {
        constexpr int X_TOT = BM * 8;
        for (int idx = tid; idx < X_TOT; idx += N_TH) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            int gm = m_block + r;
            cp_async_16_z(&smX[st][r][cs], X + (size_t)gm * K + k0 + c, gm < M);
        }
        cp_async_commit();
    };

    uint4 wp_cur[W_PER_TH];
    uint8_t sc_cur[W_PER_TH];
    auto prefetch_w = [&](int k0, uint4 (&wp)[W_PER_TH], uint8_t (&sc)[W_PER_TH]) {
        #pragma unroll
        for (int i = 0; i < W_PER_TH; ++i) {
            int idx = tid + i * N_TH;
            if (idx < W_CHUNKS) {
                int nr_local = idx >> 2;
                int kc = idx & 3;
                int nr = n_block + nr_local;
                if (nr < N) {
                    wp[i] = ld_cs_u4(W + (size_t)nr * K + k0 + kc * 16);
                    int sr = ROW_SCALE ? nr : (nr >> 5);
                    sc[i] = S[(size_t)sr * s_stride + (k0 >> 5) + (kc >> 1)];
                } else {
                    wp[i] = make_uint4(0, 0, 0, 0);
                    sc[i] = 255;
                }
            }
        }
    };

    auto decode_w_to_smem = [&](int st, const uint4 (&wp)[W_PER_TH], const uint8_t (&sc)[W_PER_TH]) {
        #pragma unroll
        for (int i = 0; i < W_PER_TH; ++i) {
            int idx = tid + i * N_TH;
            if (idx < W_CHUNKS) {
                int nr_local = idx >> 2;
                int kc = idx & 3;
                float sf = ue8m0_to_f32(sc[i]);
                uint32_t w_lo[4], w_hi[4];
                decode_16fp8_scaled(wp[i], sf, w_lo, w_hi);
                int c0 = (kc * 16) ^ ((nr_local & 7) << 3);
                int c1 = (kc * 16 + 8) ^ ((nr_local & 7) << 3);
                *reinterpret_cast<uint4*>(&smW[st][nr_local][c0]) = make_uint4(w_lo[0], w_lo[1], w_lo[2], w_lo[3]);
                *reinterpret_cast<uint4*>(&smW[st][nr_local][c1]) = make_uint4(w_hi[0], w_hi[1], w_hi[2], w_hi[3]);
            }
        }
    };

    if (n_steps > 0) {
        load_x(0, 0);
        prefetch_w(0, wp_cur, sc_cur);
        decode_w_to_smem(0, wp_cur, sc_cur);
        cp_async_wait<0>();
        __syncthreads();
    }

    float acc[WARP_MT][WARP_NT][4];
#pragma unroll
    for (int mt = 0; mt < WARP_MT; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

    const int w_m0 = m_warp * (WARP_MT * 16);
    const int w_n0 = n_warp * (WARP_NT * 8);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        uint4 wp_nxt[W_PER_TH];
        uint8_t sc_nxt[W_PER_TH];
        if (step + 1 < n_steps) {
            const int next_k0 = (step + 1) << 6;
            load_x(nxt, next_k0);
            prefetch_w(next_k0, wp_nxt, sc_nxt);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kk0 = ks * 16;
            const int kk1 = kk0 + 8;
            const int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
            const int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;

            uint32_t b0[WARP_NT], b1[WARP_NT];
#pragma unroll
            for (int ni = 0; ni < WARP_NT; ++ni) {
                const int nw = w_n0 + ni * 8 + group;
                b0[ni] = *reinterpret_cast<const uint32_t*>(&smW[cur][nw][o0]);
                b1[ni] = *reinterpret_cast<const uint32_t*>(&smW[cur][nw][o1]);
            }

#pragma unroll
            for (int mt = 0; mt < WARP_MT; ++mt) {
                const int r0 = w_m0 + mt * 16 + group;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o1]);
#pragma unroll
                for (int ni = 0; ni < WARP_NT; ++ni) {
                    mma_bf16_m16n8k16(
                        acc[mt][ni][0], acc[mt][ni][1], acc[mt][ni][2], acc[mt][ni][3],
                        a0, a1, a2, a3, b0[ni], b1[ni]
                    );
                }
            }
        }

        if (step + 1 < n_steps) {
            decode_w_to_smem(nxt, wp_nxt, sc_nxt);
            cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        const int c = n_block + w_n0 + ni * 8 + t4 * 2;
        if (c >= N) continue;
        float b0_val = 0.0f, b1_val = 0.0f;
        if constexpr (HAS_BIAS) {
            b0_val = __bfloat162float(B[c]);
            if (c + 1 < N) b1_val = __bfloat162float(B[c + 1]);
        }
#pragma unroll
        for (int mt = 0; mt < WARP_MT; ++mt) {
            const int gm0 = m_block + w_m0 + mt * 16 + group;
            const int gm1 = gm0 + 8;
            if (gm0 < M) {
                float v0 = acc[mt][ni][0] + b0_val;
                float v1 = acc[mt][ni][1] + b1_val;
                if constexpr (OUT_F32) {
                    if (c + 1 < N) *reinterpret_cast<float2*>(out_f32 + (size_t)gm0 * N + c) = make_float2(v0, v1);
                    else out_f32[(size_t)gm0 * N + c] = v0;
                } else {
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)gm0 * N + c) = __floats2bfloat162_rn(v0, v1);
                    else out_bf16[(size_t)gm0 * N + c] = __float2bfloat16_rn(v0);
                }
            }
            if (gm1 < M) {
                float v2 = acc[mt][ni][2] + b0_val;
                float v3 = acc[mt][ni][3] + b1_val;
                if constexpr (OUT_F32) {
                    if (c + 1 < N) *reinterpret_cast<float2*>(out_f32 + (size_t)gm1 * N + c) = make_float2(v2, v3);
                    else out_f32[(size_t)gm1 * N + c] = v2;
                } else {
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)gm1 * N + c) = __floats2bfloat162_rn(v2, v3);
                    else out_bf16[(size_t)gm1 * N + c] = __float2bfloat16_rn(v2);
                }
            }
        }
    }
}

template <int BM_WARPS, int BN_WARPS, int WARP_MT, int WARP_NT, bool ROW_SCALE, bool HAS_BIAS, bool OUT_F32>
void launch_mxfp8_prefill(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* s, const __nv_bfloat16* b,
    __nv_bfloat16* out_bf16, float* out_f32, int M, int N, int K, cudaStream_t st
) {
    constexpr int BM = BM_WARPS * WARP_MT * 16;
    constexpr int BN = BN_WARPS * WARP_NT * 8;
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block(BM_WARPS * BN_WARPS * 32);
    mxfp8_linear_prefill_smem_kernel<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, ROW_SCALE, HAS_BIAS, OUT_F32><<<grid, block, 0, st>>>(
        x, w, s, b, out_bf16, out_f32, M, N, K
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mxfp8_linear_prefill_smem launch failed: ", cudaGetErrorString(err));
}

template <int BM_WARPS, int BN_WARPS, int WARP_MT, int WARP_NT>
void dispatch_prefill_flags(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* s, const __nv_bfloat16* b,
    __nv_bfloat16* out_bf16, float* out_f32, int M, int N, int K,
    bool row_scale, bool has_bias, bool out_f32_flag, cudaStream_t st
) {
    if (row_scale) {
        if (has_bias) {
            if (out_f32_flag) launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, true, true, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, true, true, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        } else {
            if (out_f32_flag) launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, true, false, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, true, false, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        }
    } else {
        if (has_bias) {
            if (out_f32_flag) launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, false, true, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, false, true, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        } else {
            if (out_f32_flag) launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, false, false, true>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
            else launch_mxfp8_prefill<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, false, false, false>(x, w, s, b, out_bf16, out_f32, M, N, K, st);
        }
    }
}

template <bool ROW_SCALE>
__global__ void mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    // 1 thread decodes 16 contiguous E4M3 bytes (half of one 32-element scale block) -> 16 BF16 values!
    const int s_stride = K >> 5;
    const int chunks_per_row = K >> 4;  // K / 16
    const int64_t total = (int64_t)N * chunks_per_row;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int n = (int)(idx / chunks_per_row);
    const int kc = (int)(idx - (int64_t)n * chunks_per_row);
    const int sr = ROW_SCALE ? n : (n >> 5);
    const float sc = ue8m0_to_f32(S[(size_t)sr * s_stride + (kc >> 1)]);
    const uint4 packed = ld_cs_u4(W + ((size_t)n * K) + (size_t)kc * 16);
    uint32_t w_lo[4], w_hi[4];
    decode_16fp8_scaled(packed, sc, w_lo, w_hi);
    __nv_bfloat16* dst = out + ((size_t)n * K) + (size_t)kc * 16;
    *reinterpret_cast<uint4*>(dst) = make_uint4(w_lo[0], w_lo[1], w_lo[2], w_lo[3]);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(w_hi[0], w_hi[1], w_hi[2], w_hi[3]);
}

}  // namespace

void mxfp8_dequant_bf16_cuda(
    torch::Tensor weight,
    torch::Tensor scale_u8,
    torch::Tensor out_bf16,
    bool row_scale
) {
    const at::cuda::OptionalCUDAGuard guard(weight.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int N = (int)weight.size(0);
    const int K = (int)weight.size(1);
    TORCH_CHECK((K % 32) == 0 && weight.is_contiguous() && out_bf16.is_contiguous(), "contiguous K%32 required");
    const int64_t total = (int64_t)N * (K >> 4);
    if (total == 0) return;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    const auto* w_ptr = reinterpret_cast<const uint8_t*>(weight.data_ptr());
    const uint8_t* s_ptr = scale_u8.data_ptr<uint8_t>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>());
    if (row_scale) {
        mxfp8_dequant_bf16_kernel<true><<<blocks, threads, 0, st>>>(w_ptr, s_ptr, o_ptr, N, K);
    } else {
        mxfp8_dequant_bf16_kernel<false><<<blocks, threads, 0, st>>>(w_ptr, s_ptr, o_ptr, N, K);
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mxfp8_dequant_bf16_kernel launch failed: ", cudaGetErrorString(err));
}

void mxfp8_linear_sm121_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor scale_u8,
    c10::optional<torch::Tensor> bias,
    torch::Tensor out,
    bool row_scale
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2,
                "x must be contiguous CUDA bf16 [M, K]");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 2,
                "weight must be contiguous CUDA [N, K]");
    TORCH_CHECK(scale_u8.is_cuda() && scale_u8.dtype() == torch::kUInt8 && scale_u8.is_contiguous(),
                "scale_u8 must be contiguous CUDA uint8");
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)weight.size(0);
    TORCH_CHECK((int)weight.size(1) == K && (K % 64) == 0, "K must match and be divisible by 64");
    if (M == 0 || N == 0) return;

    const bool out_f32 = (out.dtype() == torch::kFloat32);
    TORCH_CHECK(out_f32 || out.dtype() == torch::kBFloat16, "out must be bf16 or fp32");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.size(0) == M && out.size(1) == N,
                "out shape/contiguity mismatch");

    const bool has_bias = bias.has_value() && bias.value().defined();
    const __nv_bfloat16* b_ptr = nullptr;
    if (has_bias) {
        const auto& b = bias.value();
        TORCH_CHECK(b.is_cuda() && b.dtype() == torch::kBFloat16 && b.is_contiguous() && b.numel() == N,
                    "bias must be contiguous CUDA bf16 [N]");
        b_ptr = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>());
    }

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto* w_ptr = reinterpret_cast<const uint8_t*>(weight.data_ptr());
    const uint8_t* s_ptr = scale_u8.data_ptr<uint8_t>();
    auto* o_bf16 = out_f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float* o_f32 = out_f32 ? out.data_ptr<float>() : nullptr;

    // Identical BK=64, ks=0..3 `mma_bf16_m16n8k16` reduction order across all M >= 1 -> 0-bit row invariant!
    static int m16_cfg = []() {
        const char* env = std::getenv("QWEN38_MXFP8_M16_CFG");
        return (env && *env) ? std::atoi(env) : 1;
    }();
    if (M <= 16) {
        if (N <= 768) {
            if (m16_cfg == 1)      dispatch_flags<1, 1, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else if (m16_cfg == 2) dispatch_flags<1, 2, 1>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else if (m16_cfg == 3) dispatch_flags<1, 2, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else                   dispatch_flags<1, 1, 1>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
        } else {
            if (m16_cfg == 1)      dispatch_flags<1, 1, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else if (m16_cfg == 2) dispatch_flags<1, 2, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else if (m16_cfg == 3) dispatch_flags<1, 2, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else if (m16_cfg == 4) dispatch_flags<1, 4, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else if (m16_cfg == 5) dispatch_flags<1, 4, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
            else                   dispatch_flags<1, 1, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
        }
    } else if (M <= 32) {
        dispatch_flags<2, 1, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
    } else if (M <= 48) {
        dispatch_flags<3, 2, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
    } else if (M <= 64) {
        dispatch_flags<4, 2, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
    } else {
        // Prefill (M > 64): 8-warp 2D SMEM-shared W8A16 GEMM (BM=64, BN=128, BK=64, zero shuffles!)
        dispatch_prefill_flags<2, 4, 2, 4>(x_ptr, w_ptr, s_ptr, b_ptr, o_bf16, o_f32, M, N, K, row_scale, has_bias, out_f32, st);
    }
}
