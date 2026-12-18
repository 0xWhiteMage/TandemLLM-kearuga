#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

// Shared CUDA persistent sequential prefill kernel for generalized K_h-step Gated DeltaProduct (tools/k_gdp.py).
//
// Keeps the FP32 recurrent state S [H, Dv, Dk] register-resident across the entire prompt chunk [T] so S is read
// once and written once per chunk (zero DRAM traffic for intermediate states, zero workspace memory, exact FP32
// Householder recurrence with zero long-context drift up to 256k-1M tokens).
//
// Layout matches MixGDP (`engine/methods/ops/mix_gdp.py`):
//   y    : [T, q_dim + k_dim + v_dim] bf16, contiguous
//          q at [0 : H*DK]           view [T, H, DK]
//          k at [q_dim : +H*KH*DK]   view [T, H, KH, DK]
//          v at [q+k : +H*KH*DV]     view [T, H, KH, DV]
//   g    : [T, H] fp32 (log decay <= 0, applied once per token before Householder step 0)
//   beta : [T, H, KH] fp32
//   S    : [1, H, DV, DK] fp32 (updated in place)
//   out  : [T, H, DV] bf16

namespace {

constexpr int DK = 128;

__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int N>
__device__ __forceinline__ void warp_sum_vec(float (&v)[N]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
    }
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* __restrict__ ptr, float (&dst)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    dst[0] = fa.x; dst[1] = fa.y; dst[2] = fb.x; dst[3] = fb.y;
}

template <int KH, int BV, int TILE_T>
__global__ void __launch_bounds__(128) gdp_seq_prefill_kernel(
    const __nv_bfloat16* __restrict__ Y,
    int64_t ldy,
    const float* __restrict__ G,
    const float* __restrict__ BETA,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ OUT,
    int T,
    int H,
    int DV,
    int q_dim,
    int k_dim
) {
    // Grid: (H, DV / BV), Block: 128 threads (4 warps).
    // Each warp owns ROWS_PER_WARP = BV / 4 value coordinates and all DK=128 key coordinates (4 contiguous keys/lane).
    constexpr int ROWS_PER_WARP = BV / 4;
    static_assert(BV == 8 || BV == 16, "BV must be 8 or 16");

    const int h = (int)blockIdx.x;
    const int vb = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v0 = vb * BV + warp * ROWS_PER_WARP;
    const int k_lane = lane * 4;

    // Shared memory staging for TILE_T tokens of normalized Q and K[0..KH-1], plus decay/beta and V for this BV tile.
    // For TILE_T=8, KH=3: sh_qk = 8 * 4 * 128 * 4B = 16 KiB; sh_v = 8 * 3 * 16 * 4B = 1.5 KiB. Total < 18 KiB!
    __shared__ float sh_qk[TILE_T][KH + 1][DK];
    __shared__ float sh_v[TILE_T][KH][BV];
    __shared__ float sh_eg[TILE_T];
    __shared__ float sh_beta[TILE_T][KH];

    // Load persistent FP32 state S[h, v0 + c, k_lane .. k_lane+3] into registers once!
    float s[ROWS_PER_WARP][4];
    float* s_head = S + ((int64_t)h * DV + v0) * DK;
#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * DK + k_lane);
        s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
    }

    const int64_t q_head_off = (int64_t)h * DK;
    const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
    const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV + (int64_t)vb * BV;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;  // 1 / sqrt(128)

    for (int t0 = 0; t0 < T; t0 += TILE_T) {
        const int n_tok = (t0 + TILE_T <= T) ? TILE_T : (T - t0);

        // Cooperatively load & L2-normalize Q and K[0..KH-1] across the 4 warps!
        // Assign vector index (t * (KH + 1) + slot) across the 4 warps so all warps stay busy for any KH >= 1.
        const int total_vecs = n_tok * (KH + 1);
        for (int vid = warp; vid < total_vecs; vid += 4) {
            const int lt = vid / (KH + 1);
            const int slot = vid - lt * (KH + 1);
            const __nv_bfloat16* row = Y + (int64_t)(t0 + lt) * ldy;
            const __nv_bfloat16* src = (slot == 0)
                ? (row + q_head_off + k_lane)
                : (row + k_head_off + (int64_t)(slot - 1) * DK + k_lane);
            float vec[4];
            load_bf16x4(src, vec);
            float sq = fmaf(vec[0], vec[0], fmaf(vec[1], vec[1], fmaf(vec[2], vec[2], vec[3] * vec[3])));
            float inv = rsqrtf(warp_sum(sq) + 1e-6f);
            if (slot == 0) inv *= INV_SQRT_DK;
            *reinterpret_cast<float4*>(&sh_qk[lt][slot][k_lane]) =
                make_float4(vec[0] * inv, vec[1] * inv, vec[2] * inv, vec[3] * inv);
        }

        // Cooperatively load V tile [n_tok, KH, BV], exp(g), and beta into SMEM.
        const int total_v = n_tok * KH * BV;
        for (int idx = threadIdx.x; idx < total_v; idx += 128) {
            const int lt = idx / (KH * BV);
            const int rem = idx - lt * (KH * BV);
            const int kh = rem / BV;
            const int vc = rem - kh * BV;
            const __nv_bfloat16* row = Y + (int64_t)(t0 + lt) * ldy;
            sh_v[lt][kh][vc] = b2f(row[v_head_off + (int64_t)kh * DV + vc]);
        }
        if (threadIdx.x < n_tok) {
            const int lt = threadIdx.x;
            sh_eg[lt] = ::expf(G[(int64_t)(t0 + lt) * H + h]);
#pragma unroll
            for (int kh = 0; kh < KH; ++kh) {
                sh_beta[lt][kh] = BETA[((int64_t)(t0 + lt) * H + h) * KH + kh];
            }
        }
        __syncthreads();

        // Advance persistent register state s[ROWS_PER_WARP][4] through the TILE_T tokens!
        for (int lt = 0; lt < n_tok; ++lt) {
            const float eg = sh_eg[lt];
            // Apply per-token scalar decay ONCE before Householder step 0.
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                s[c][0] *= eg; s[c][1] *= eg; s[c][2] *= eg; s[c][3] *= eg;
            }

            // KH sequential Householder delta updates (batched warp_sum_vec hides shuffle latency).
#pragma unroll
            for (int kh = 0; kh < KH; ++kh) {
                const float4 kf = *reinterpret_cast<const float4*>(&sh_qk[lt][kh + 1][k_lane]);
                const float beta_k = sh_beta[lt][kh];
                float dots[ROWS_PER_WARP];
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) {
                    dots[c] = fmaf(s[c][0], kf.x, fmaf(s[c][1], kf.y, fmaf(s[c][2], kf.z, s[c][3] * kf.w)));
                }
                warp_sum_vec(dots);
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) {
                    const float v_val = sh_v[lt][kh][warp * ROWS_PER_WARP + c];
                    const float delta = (v_val - dots[c]) * beta_k;
                    s[c][0] = fmaf(kf.x, delta, s[c][0]);
                    s[c][1] = fmaf(kf.y, delta, s[c][1]);
                    s[c][2] = fmaf(kf.z, delta, s[c][2]);
                    s[c][3] = fmaf(kf.w, delta, s[c][3]);
                }
            }

            // Output read after final Householder update: o = S @ q.
            const float4 qf = *reinterpret_cast<const float4*>(&sh_qk[lt][0][k_lane]);
            float out_r[ROWS_PER_WARP];
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                out_r[c] = fmaf(s[c][0], qf.x, fmaf(s[c][1], qf.y, fmaf(s[c][2], qf.z, s[c][3] * qf.w)));
            }
            warp_sum_vec(out_r);
            if (lane == 0) {
                __nv_bfloat16* dst = OUT + ((int64_t)(t0 + lt) * H + h) * DV + v0;
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) {
                    dst[c] = __float2bfloat16_rn(out_r[c]);
                }
            }
        }
        __syncthreads();
    }

    // Write persistent FP32 state back once at the end of the chunk!
#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        *reinterpret_cast<float4*>(s_head + (int64_t)c * DK + k_lane) =
            make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
    }
}

template <int KH, int BV>
void launch_gdp_seq(
    const __nv_bfloat16* y, int64_t ldy, const float* g, const float* beta,
    float* S, __nv_bfloat16* out, int T, int H, int DV, int q_dim, int k_dim, cudaStream_t st
) {
    dim3 grid(H, DV / BV);
    dim3 block(128);
    gdp_seq_prefill_kernel<KH, BV, 16><<<grid, block, 0, st>>>(
        y, ldy, g, beta, S, out, T, H, DV, q_dim, k_dim
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_seq_prefill_kernel launch failed: ", cudaGetErrorString(err));
}

// ---------------------------------------------------------------------------
// Compensated BF16 Tensor-Core WY Chunked Prefill (`C = 16`, `KH in 1..4`, `DK = 128`, `BV = 16`).
//
// Two-stage algorithm:
//   Stage 1 (`gdp_wy_prep_kernel`, grid `(N_chunks, H)`):
//     Computes raw BF16 Tensor-Core Gram matrices `K_raw @ K_raw^T` and `Q_raw @ K_raw^T`, scales in FP32 by
//     normalization factors, causal decay, and beta, and inverts `(I + L)` in place in SMEM to emit `T_beta`,
//     intra-chunk attention `A`, and per-chunk decay/norm factors.
//   Stage 2 (`gdp_wy_state_kernel`, persistent grid `(H, DV / 16)`):
//     Keeps persistent FP32 state `S[16, 128]` in registers (`s[4][4]`) across all chunks, executing
//     compensated BF16 Tensor-Core products (`X_h Y_h + X_h Y_l + X_l Y_h`, 2-term when an operand is raw BF16)
//     for `K S^T`, `Q S^T`, `D = T_beta R`, `O = e^{Gp} Q S^T + A D`, and `S = e^{G_end} S + D_dec^T K`.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_bf16_m16n8k16_gdp(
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

__device__ __forceinline__ void split_bf16(float v, __nv_bfloat16& hi, __nv_bfloat16& lo) {
    hi = __float2bfloat16_rn(v);
    lo = __float2bfloat16_rn(v - __bfloat162float(hi));
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 p = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <int KH>
struct PrepSmem {
    static constexpr int C = 16;
    static constexpr int J_MAX = C * KH;
    __nv_bfloat16 Q[C][136];
    __nv_bfloat16 K[J_MAX][136];
    float L[J_MAX][J_MAX];
    float T[J_MAX][J_MAX];
    float rq[C];
    float rk[J_MAX];
    float g[J_MAX];
    float beta[J_MAX];
};

template <int KH>
__global__ void __launch_bounds__(128) gdp_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ Y,
    int64_t ldy,
    const float* __restrict__ G,
    const float* __restrict__ BETA,
    float* __restrict__ T_beta_out,   // [H, N_chunks, J_MAX, J_MAX]
    float* __restrict__ A_out,        // [H, N_chunks, 16, J_MAX]
    float* __restrict__ Eq_rq_out,    // [H, N_chunks, 16]
    float* __restrict__ Ek_rk_out,    // [H, N_chunks, J_MAX]
    float* __restrict__ Dk_rk_out,    // [H, N_chunks, J_MAX]
    float* __restrict__ Eg_end_out,   // [H, N_chunks]
    int T,
    int H,
    int N_chunks,
    int q_dim
) {
    constexpr int C = 16;
    constexpr int J_MAX = C * KH;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    extern __shared__ unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<PrepSmem<KH>*>(raw_smem);

    const int cid = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int t0 = cid * C;
    const int B = (t0 + C <= T) ? C : (T - t0);
    const int J = B * KH;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int k_lane = lane * 4;

    const int64_t q_head_off = (int64_t)h * DK;
    const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;

    // 1. Load raw BF16 Q[C, 128] & K[J_MAX, 128] and compute exact FP32 inverse L2 norms.
    for (int t = warp; t < C; t += 4) {
        if (t < B) {
            const __nv_bfloat16* src = Y + (int64_t)(t0 + t) * ldy + q_head_off + k_lane;
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            *reinterpret_cast<uint2*>(&sm.Q[t][k_lane]) = raw;
            float vec[4];
            const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            vec[0] = fa.x; vec[1] = fa.y; vec[2] = fb.x; vec[3] = fb.y;
            float sq = fmaf(vec[0], vec[0], fmaf(vec[1], vec[1], fmaf(vec[2], vec[2], vec[3] * vec[3])));
            float inv = rsqrtf(warp_sum(sq) + 1e-6f) * INV_SQRT_DK;
            if (lane == 0) sm.rq[t] = inv;
        } else {
            *reinterpret_cast<uint2*>(&sm.Q[t][k_lane]) = make_uint2(0, 0);
            if (lane == 0) sm.rq[t] = 0.0f;
        }
    }
    for (int i = warp; i < J_MAX; i += 4) {
        if (i < J) {
            const int lt = i / KH;
            const int kh = i - lt * KH;
            const __nv_bfloat16* src = Y + (int64_t)(t0 + lt) * ldy + k_head_off + (int64_t)kh * DK + k_lane;
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            *reinterpret_cast<uint2*>(&sm.K[i][k_lane]) = raw;
            const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float sq = fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fb.y * fb.y)));
            float inv = rsqrtf(warp_sum(sq) + 1e-6f);
            if (lane == 0) sm.rk[i] = inv;
        } else {
            *reinterpret_cast<uint2*>(&sm.K[i][k_lane]) = make_uint2(0, 0);
            if (lane == 0) sm.rk[i] = 0.0f;
        }
    }
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int t = 0; t < C; ++t) {
            float gt = (t < B) ? G[(int64_t)(t0 + t) * H + h] : 0.0f;
            acc_g += gt;
            for (int kh = 0; kh < KH; ++kh) {
                int i = t * KH + kh;
                sm.g[i] = acc_g;
                sm.beta[i] = (t < B) ? BETA[((int64_t)(t0 + t) * H + h) * KH + kh] : 0.0f;
            }
        }
    }
    __syncthreads();

    // 2. Raw BF16 Tensor-Core Gram K @ K^T -> scaled strictly lower-triangular L[J_MAX, J_MAX].
    constexpr int M_TILES_K = J_MAX / 16;
    constexpr int N_TILES_K = J_MAX / 8;
    constexpr int TOT_KK = M_TILES_K * N_TILES_K;
    for (int tile = warp; tile < TOT_KK; tile += 4) {
        const int mt = tile / N_TILES_K;
        const int nt = tile - mt * N_TILES_K;
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        const int c0 = nt * 8 + t4 * 2;
        const int c1 = c0 + 1;
        const int nc = nt * 8 + group;

        // Only compute tiles overlapping strictly lower triangle (min_row = mt*16+15, min_col = nt*8).
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        if (nt * 8 < mt * 16 + 15) {
            for (int k0 = 0; k0 < DK; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + 8 + t4 * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + 8 + t4 * 2]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        auto store_l = [&](int r, int c, float dot) {
            if (r < J && c < r) {
                sm.L[r][c] = sm.beta[r] * ::expf(sm.g[r] - sm.g[c]) * sm.rk[r] * sm.rk[c] * dot;
            } else {
                sm.L[r][c] = 0.0f;
            }
            sm.T[r][c] = (r == c && r < J) ? 1.0f : 0.0f;
        };
        store_l(r0, c0, d0);
        store_l(r0, c1, d1);
        store_l(r1, c0, d2);
        store_l(r1, c1, d3);
    }

    // 3. Raw BF16 Tensor-Core Gram Q @ K^T -> causal scaled A_out[h, cid, 16, J_MAX].
    float* a_dst = A_out + (((int64_t)h * N_chunks + cid) * C) * J_MAX;
    for (int nt = warp; nt < N_TILES_K; nt += 4) {
        const int r0 = group;
        const int r1 = group + 8;
        const int c0 = nt * 8 + t4 * 2;
        const int c1 = c0 + 1;
        const int nc = nt * 8 + group;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        for (int k0 = 0; k0 < DK; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + 8 + t4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + 8 + t4 * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + t4 * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + 8 + t4 * 2]);
            mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        auto store_a = [&](int r, int c, float dot) {
            int p_r = (r + 1) * KH - 1;
            float val = (r < B && c <= p_r && c < J)
                ? (::expf(sm.g[p_r] - sm.g[c]) * sm.rq[r] * sm.rk[c] * dot)
                : 0.0f;
            a_dst[r * J_MAX + c] = val;
        };
        store_a(r0, c0, d0);
        store_a(r0, c1, d1);
        store_a(r1, c0, d2);
        store_a(r1, c1, d3);
    }
    __syncthreads();

    // 4. Invert unit lower-triangular (I + L) -> T in FP32 inside SMEM (`J <= 64`, 1 sync/row).
    for (int i = 1; i < J; ++i) {
        if (tid < i) {
            float sum = -sm.L[i][tid];
            for (int m = tid + 1; m < i; ++m) {
                sum = fmaf(-sm.L[i][m], sm.T[m][tid], sum);
            }
            sm.T[i][tid] = sum;
        }
        __syncthreads();
    }

    // 5. Write T_beta[h, cid, i, j] = T[i, j] * beta[j] and per-chunk scalar arrays.
    float* t_dst = T_beta_out + (((int64_t)h * N_chunks + cid) * J_MAX) * J_MAX;
    constexpr int TTOT = J_MAX * J_MAX;
    for (int idx = tid; idx < TTOT; idx += 128) {
        int i = idx / J_MAX;
        int j = idx - i * J_MAX;
        t_dst[idx] = (i < J && j <= i) ? (sm.T[i][j] * sm.beta[j]) : 0.0f;
    }

    const int64_t hc = (int64_t)h * N_chunks + cid;
    const float g_end = (J > 0) ? sm.g[J - 1] : 0.0f;
    if (tid < C) {
        int p_t = (tid + 1) * KH - 1;
        Eq_rq_out[hc * C + tid] = (tid < B) ? (::expf(sm.g[p_t]) * sm.rq[tid]) : 0.0f;
    }
    if (tid < J_MAX) {
        Ek_rk_out[hc * J_MAX + tid] = (tid < J) ? (::expf(sm.g[tid]) * sm.rk[tid]) : 0.0f;
        Dk_rk_out[hc * J_MAX + tid] = (tid < J) ? (::expf(g_end - sm.g[tid]) * sm.rk[tid]) : 0.0f;
    }
    if (tid == 0) {
        Eg_end_out[hc] = ::expf(g_end);
    }
}

template <int KH>
struct StateSmem {
    static constexpr int C = 16;
    static constexpr int J_MAX = C * KH;
    __nv_bfloat16 Sh[16][136];
    __nv_bfloat16 Sl[16][136];
    __nv_bfloat16 K[J_MAX][136];
    __nv_bfloat16 Q[C][136];
    union {
        struct {
            __nv_bfloat16 Mh[J_MAX][J_MAX];
            __nv_bfloat16 Ml[J_MAX][J_MAX];
        };
        struct {
            __nv_bfloat16 Ah[C][J_MAX];
            __nv_bfloat16 Al[C][J_MAX];
        };
    };
    union {
        float V[J_MAX][16];
        struct {
            __nv_bfloat16 Dh[J_MAX][16];
            __nv_bfloat16 Dl[J_MAX][16];
        };
    };
    __nv_bfloat16 Rh[J_MAX][16];
    __nv_bfloat16 Rl[J_MAX][16];
    __nv_bfloat16 Ddh[16][J_MAX];
    __nv_bfloat16 Ddl[16][J_MAX];
    float O[C][16];
    float eq_rq[C];
    float ek_rk[J_MAX];
    float dk_rk[J_MAX];
};

template <int KH>
__global__ void __launch_bounds__(128) gdp_wy_state_kernel(
    const __nv_bfloat16* __restrict__ Y,
    int64_t ldy,
    const float* __restrict__ T_beta_in,
    const float* __restrict__ A_in,
    const float* __restrict__ Eq_rq_in,
    const float* __restrict__ Ek_rk_in,
    const float* __restrict__ Dk_rk_in,
    const float* __restrict__ Eg_end_in,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ OUT,
    int T,
    int H,
    int DV,
    int N_chunks,
    int q_dim,
    int k_dim
) {
    constexpr int C = 16;
    constexpr int BV = 16;
    constexpr int J_MAX = C * KH;

    extern __shared__ unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<StateSmem<KH>*>(raw_smem);

    const int h = (int)blockIdx.x;
    const int vb = (int)blockIdx.y;
    const int v0 = vb * BV;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int k_lane = lane * 4;

    // Load persistent FP32 state S[h, v0..v0+15, 0..127] directly in m16n8k16 register layout!
    // Warp w owns 4 N-tiles (32 key columns: k = w*32 + ti*8 + t4*2 .. +1) across all 16 value rows.
    float s[4][4];
    float* s_head = S + ((int64_t)h * DV + v0) * DK;
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int col = warp * 32 + ti * 8 + t4 * 2;
        const float2 r0 = *reinterpret_cast<const float2*>(s_head + (int64_t)group * DK + col);
        const float2 r1 = *reinterpret_cast<const float2*>(s_head + (int64_t)(group + 8) * DK + col);
        s[ti][0] = r0.x; s[ti][1] = r0.y;
        s[ti][2] = r1.x; s[ti][3] = r1.y;
    }

    const int64_t q_head_off = (int64_t)h * DK;
    const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
    const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV + v0;

    for (int cid = 0; cid < N_chunks; ++cid) {
        const int t0 = cid * C;
        const int B = (t0 + C <= T) ? C : (T - t0);
        const int J = B * KH;
        const int64_t hc = (int64_t)h * N_chunks + cid;

        // 1. Split persistent FP32 state s[4][4] into (Sh, Sl) BF16 pairs in SMEM.
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int col = warp * 32 + ti * 8 + t4 * 2;
            __nv_bfloat16 h0, l0, h1, l1, h2, l2, h3, l3;
            split_bf16(s[ti][0], h0, l0);
            split_bf16(s[ti][1], h1, l1);
            split_bf16(s[ti][2], h2, l2);
            split_bf16(s[ti][3], h3, l3);
            *reinterpret_cast<uint32_t*>(&sm.Sh[group][col]) = pack_bf16x2(h0, h1);
            *reinterpret_cast<uint32_t*>(&sm.Sl[group][col]) = pack_bf16x2(l0, l1);
            *reinterpret_cast<uint32_t*>(&sm.Sh[group + 8][col]) = pack_bf16x2(h2, h3);
            *reinterpret_cast<uint32_t*>(&sm.Sl[group + 8][col]) = pack_bf16x2(l2, l3);
        }

        // Load raw BF16 Q, K, V, and precomputed scalars + T_beta into SMEM.
        for (int t = warp; t < C; t += 4) {
            if (t < B) {
                const __nv_bfloat16* src = Y + (int64_t)(t0 + t) * ldy + q_head_off + k_lane;
                *reinterpret_cast<uint2*>(&sm.Q[t][k_lane]) = *reinterpret_cast<const uint2*>(src);
            } else {
                *reinterpret_cast<uint2*>(&sm.Q[t][k_lane]) = make_uint2(0, 0);
            }
        }
        for (int i = warp; i < J_MAX; i += 4) {
            if (i < J) {
                const int lt = i / KH;
                const int kh = i - lt * KH;
                const __nv_bfloat16* src = Y + (int64_t)(t0 + lt) * ldy + k_head_off + (int64_t)kh * DK + k_lane;
                *reinterpret_cast<uint2*>(&sm.K[i][k_lane]) = *reinterpret_cast<const uint2*>(src);
            } else {
                *reinterpret_cast<uint2*>(&sm.K[i][k_lane]) = make_uint2(0, 0);
            }
        }
        for (int idx = tid; idx < J_MAX * BV; idx += 128) {
            int i = idx / BV;
            int vc = idx - i * BV;
            if (i < J) {
                const int lt = i / KH;
                const int kh = i - lt * KH;
                const __nv_bfloat16* row = Y + (int64_t)(t0 + lt) * ldy;
                sm.V[i][vc] = b2f(row[v_head_off + (int64_t)kh * DV + vc]);
            } else {
                sm.V[i][vc] = 0.0f;
            }
        }
        if (tid < C) sm.eq_rq[tid] = Eq_rq_in[hc * C + tid];
        if (tid < J_MAX) {
            sm.ek_rk[tid] = Ek_rk_in[hc * J_MAX + tid];
            sm.dk_rk[tid] = Dk_rk_in[hc * J_MAX + tid];
        }
        const float eg_end = Eg_end_in[hc];

        // Load T_beta into (Mh, Ml) BF16 pair in SMEM.
        const float* t_src = T_beta_in + (hc * J_MAX) * J_MAX;
        constexpr int TTOT = J_MAX * J_MAX;
        for (int idx = tid; idx < TTOT; idx += 128) {
            int i = idx / J_MAX;
            int j = idx - i * J_MAX;
            __nv_bfloat16 mh, ml;
            split_bf16(t_src[idx], mh, ml);
            sm.Mh[i][j] = mh;
            sm.Ml[i][j] = ml;
        }
        __syncthreads();

        // 2A. Compensated KS = K_raw @ S^T ([J_MAX, 16]) -> R = V - ek_rk * KS -> split into (Rh, Rl).
        constexpr int TOT_RV = (J_MAX / 16) * 2;
        for (int tile = warp; tile < TOT_RV; tile += 4) {
            const int mt = tile >> 1;
            const int nt = tile & 1;
            const int r0 = mt * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int k0 = 0; k0 < DK; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + 8 + t4 * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + t4 * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + 8 + t4 * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + t4 * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + 8 + t4 * 2]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bl0, bl1);
            }
            auto store_r = [&](int r, int c, float ks) {
                float val = (r < J) ? (sm.V[r][c] - sm.ek_rk[r] * ks) : 0.0f;
                __nv_bfloat16 rh, rl;
                split_bf16(val, rh, rl);
                sm.Rh[r][c] = rh;
                sm.Rl[r][c] = rl;
            };
            store_r(r0, c0, d0);
            store_r(r0, c1, d1);
            store_r(r1, c0, d2);
            store_r(r1, c1, d3);
        }

        // 2B. Compensated QS = Q_raw @ S^T ([16, 16]) -> O_inter = eq_rq * QS into sm.O[16][16].
        if (warp < 2) {
            const int nt = warp;
            const int r0 = group;
            const int r1 = group + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int k0 = 0; k0 < DK; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + 8 + t4 * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + t4 * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + 8 + t4 * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + t4 * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + 8 + t4 * 2]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bl0, bl1);
            }
            sm.O[r0][c0] = sm.eq_rq[r0] * d0;
            sm.O[r0][c1] = sm.eq_rq[r0] * d1;
            sm.O[r1][c0] = sm.eq_rq[r1] * d2;
            sm.O[r1][c1] = sm.eq_rq[r1] * d3;
        }
        __syncthreads();

        // 2C. 3-term compensated D = T_beta @ R ([J_MAX, 16]) -> store (Dh, Dl) [union V] & transposed (Ddh, Ddl).
        for (int tile = warp; tile < TOT_RV; tile += 4) {
            const int mt = tile >> 1;
            const int nt = tile & 1;
            const int r0 = mt * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int k0 = 0; k0 < J_MAX; k0 += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.Mh[r0][k0 + t4 * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.Mh[r1][k0 + t4 * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sm.Mh[r0][k0 + 8 + t4 * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sm.Mh[r1][k0 + 8 + t4 * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sm.Ml[r0][k0 + t4 * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sm.Ml[r1][k0 + t4 * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sm.Ml[r0][k0 + 8 + t4 * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sm.Ml[r1][k0 + 8 + t4 * 2]);
                const int kb = k0 + t4 * 2;
                const uint32_t bh0 = pack_bf16x2(sm.Rh[kb][nv], sm.Rh[kb + 1][nv]);
                const uint32_t bh1 = pack_bf16x2(sm.Rh[kb + 8][nv], sm.Rh[kb + 9][nv]);
                const uint32_t bl0 = pack_bf16x2(sm.Rl[kb][nv], sm.Rl[kb + 1][nv]);
                const uint32_t bl1 = pack_bf16x2(sm.Rl[kb + 8][nv], sm.Rl[kb + 9][nv]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            auto store_d = [&](int r, int c, float dv) {
                float val = (r < J) ? dv : 0.0f;
                __nv_bfloat16 dh, dl, ddh, ddl;
                split_bf16(val, dh, dl);
                sm.Dh[r][c] = dh;
                sm.Dl[r][c] = dl;
                split_bf16(val * sm.dk_rk[r], ddh, ddl);
                sm.Ddh[c][r] = ddh;
                sm.Ddl[c][r] = ddl;
            };
            store_d(r0, c0, d0);
            store_d(r0, c1, d1);
            store_d(r1, c0, d2);
            store_d(r1, c1, d3);
        }
        __syncthreads();

        // Load A_in[h, cid, 16, J_MAX] into (Ah, Al) [union Mh/Ml] now that Step 2C finished Mh/Ml!
        const float* a_src = A_in + (hc * C) * J_MAX;
        for (int idx = tid; idx < C * J_MAX; idx += 128) {
            int r = idx / J_MAX;
            int c = idx - r * J_MAX;
            __nv_bfloat16 ah, al;
            split_bf16(a_src[idx], ah, al);
            sm.Ah[r][c] = ah;
            sm.Al[r][c] = al;
        }
        __syncthreads();

        // 2D. 3-term compensated O = O_inter + A @ D ([16, 16]) -> write BF16 OUT[t0..t0+B-1, h, v0..v0+15].
        if (warp < 2) {
            const int nt = warp;
            const int r0 = group;
            const int r1 = group + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = sm.O[r0][c0];
            float d1 = sm.O[r0][c1];
            float d2 = sm.O[r1][c0];
            float d3 = sm.O[r1][c1];
            for (int k0 = 0; k0 < J_MAX; k0 += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r0][k0 + t4 * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r1][k0 + t4 * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r0][k0 + 8 + t4 * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r1][k0 + 8 + t4 * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sm.Al[r0][k0 + t4 * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sm.Al[r1][k0 + t4 * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sm.Al[r0][k0 + 8 + t4 * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sm.Al[r1][k0 + 8 + t4 * 2]);
                const int kb = k0 + t4 * 2;
                const uint32_t bh0 = pack_bf16x2(sm.Dh[kb][nv], sm.Dh[kb + 1][nv]);
                const uint32_t bh1 = pack_bf16x2(sm.Dh[kb + 8][nv], sm.Dh[kb + 9][nv]);
                const uint32_t bl0 = pack_bf16x2(sm.Dl[kb][nv], sm.Dl[kb + 1][nv]);
                const uint32_t bl1 = pack_bf16x2(sm.Dl[kb + 8][nv], sm.Dl[kb + 9][nv]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            if (r0 < B) {
                __nv_bfloat16* dst0 = OUT + ((int64_t)(t0 + r0) * H + h) * DV + v0 + c0;
                *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(d0, d1);
            }
            if (r1 < B) {
                __nv_bfloat16* dst1 = OUT + ((int64_t)(t0 + r1) * H + h) * DV + v0 + c0;
                *reinterpret_cast<__nv_bfloat162*>(dst1) = __floats2bfloat162_rn(d2, d3);
            }
        }

        // 2E. 2-term compensated S = eg_end * S + D_dec^T @ K_raw ([16, 128]) directly in persistent regs s[4][4]!
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            s[ti][0] *= eg_end; s[ti][1] *= eg_end;
            s[ti][2] *= eg_end; s[ti][3] *= eg_end;
        }
        for (int k0 = 0; k0 < J_MAX; k0 += 16) {
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[group][k0 + t4 * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[group + 8][k0 + t4 * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[group][k0 + 8 + t4 * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[group + 8][k0 + 8 + t4 * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[group][k0 + t4 * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[group + 8][k0 + t4 * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[group][k0 + 8 + t4 * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[group + 8][k0 + 8 + t4 * 2]);
            const int kb = k0 + t4 * 2;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int n_col = warp * 32 + ti * 8 + group;
                const uint32_t b0 = pack_bf16x2(sm.K[kb][n_col], sm.K[kb + 1][n_col]);
                const uint32_t b1 = pack_bf16x2(sm.K[kb + 8][n_col], sm.K[kb + 9][n_col]);
                mma_bf16_m16n8k16_gdp(s[ti][0], s[ti][1], s[ti][2], s[ti][3], ah0, ah1, ah2, ah3, b0, b1);
                mma_bf16_m16n8k16_gdp(s[ti][0], s[ti][1], s[ti][2], s[ti][3], al0, al1, al2, al3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Write persistent FP32 state S[h, v0..v0+15, 0..127] back once!
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int col = warp * 32 + ti * 8 + t4 * 2;
        *reinterpret_cast<float2*>(s_head + (int64_t)group * DK + col) = make_float2(s[ti][0], s[ti][1]);
        *reinterpret_cast<float2*>(s_head + (int64_t)(group + 8) * DK + col) = make_float2(s[ti][2], s[ti][3]);
    }
}

template <int KH>
struct FusedWySmem {
    static constexpr int C = 16;
    static constexpr int BV = 32;
    static constexpr int J_MAX = C * KH;
    __nv_bfloat16 K[J_MAX][136];
    __nv_bfloat16 Q[C][136];
    __nv_bfloat16 Th[J_MAX][J_MAX];
    __nv_bfloat16 Tl[J_MAX][J_MAX];
    __nv_bfloat16 Ah[C][J_MAX];
    __nv_bfloat16 Al[C][J_MAX];
    union {
        struct {
            float L[J_MAX][J_MAX];
            float T[J_MAX][J_MAX];
        };
        struct {
            __nv_bfloat16 Sh[BV][136];
            __nv_bfloat16 Sl[BV][136];
        };
    };
    union {
        float V[J_MAX][BV];
        struct {
            __nv_bfloat16 Dh[J_MAX][BV];
            __nv_bfloat16 Dl[J_MAX][BV];
        };
    };
    __nv_bfloat16 Rh[J_MAX][BV];
    __nv_bfloat16 Rl[J_MAX][BV];
    __nv_bfloat16 Ddh[BV][J_MAX];
    __nv_bfloat16 Ddl[BV][J_MAX];
    float O[C][BV];
    float rq[C];
    float rk[J_MAX];
    float g[J_MAX];
    float beta[J_MAX];
    float eq_rq[C];
    float ek_rk[J_MAX];
    float dk_rk[J_MAX];
};

// Single-pass fused compensated Tensor-Core WY kernel (`C = 16`, `BV = 32`, 8 warps = 256 threads).
// Zero global intermediate tensors (`T_beta`, `A` stay 100% in SMEM!), persistent FP32 state S[32, 128]
// held in registers (`s[4][4]`, 16 FP32 regs/thread) across all chunks!
template <int KH>
__global__ void __launch_bounds__(256) gdp_wy_fused_kernel(
    const __nv_bfloat16* __restrict__ Y,
    int64_t ldy,
    const float* __restrict__ G,
    const float* __restrict__ BETA,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ OUT,
    int T,
    int H,
    int DV,
    int N_chunks,
    int q_dim,
    int k_dim
) {
    constexpr int C = 16;
    constexpr int BV = 32;
    constexpr int J_MAX = C * KH;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    extern __shared__ unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<FusedWySmem<KH>*>(raw_smem);

    const int h = (int)blockIdx.x;
    const int vb = (int)blockIdx.y;
    const int v0 = vb * BV;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int k_lane = lane * 4;

    // 8 warps partition persistent S[32, 128] = 2 M-tiles (vm=0..1) x 16 N-tiles:
    // warp_m = warp >> 2 (0..1), warp_n = warp & 3 (0..3) -> each warp owns 16 rows x 32 cols (4 N-tiles of 8)!
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int sm_r0 = warp_m * 16 + group;
    const int sm_r1 = sm_r0 + 8;

    float s[4][4];
    float* s_head = S + ((int64_t)h * DV + v0) * DK;
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int col = warp_n * 32 + ti * 8 + t4 * 2;
        const float2 r0 = *reinterpret_cast<const float2*>(s_head + (int64_t)sm_r0 * DK + col);
        const float2 r1 = *reinterpret_cast<const float2*>(s_head + (int64_t)sm_r1 * DK + col);
        s[ti][0] = r0.x; s[ti][1] = r0.y;
        s[ti][2] = r1.x; s[ti][3] = r1.y;
    }

    const int64_t q_head_off = (int64_t)h * DK;
    const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
    const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV + v0;

    for (int cid = 0; cid < N_chunks; ++cid) {
        const int t0 = cid * C;
        const int B = (t0 + C <= T) ? C : (T - t0);
        const int J = B * KH;

        // ---- Phase 1: Load raw BF16 Q, K, V + compute exact FP32 norms, G_cum, Gram matrices, and T_beta/A ----
        for (int t = warp; t < C; t += 8) {
            if (t < B) {
                const __nv_bfloat16* src = Y + (int64_t)(t0 + t) * ldy + q_head_off + k_lane;
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                *reinterpret_cast<uint2*>(&sm.Q[t][k_lane]) = raw;
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float sq = fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fb.y * fb.y)));
                float inv = rsqrtf(warp_sum(sq) + 1e-6f) * INV_SQRT_DK;
                if (lane == 0) sm.rq[t] = inv;
            } else {
                *reinterpret_cast<uint2*>(&sm.Q[t][k_lane]) = make_uint2(0, 0);
                if (lane == 0) sm.rq[t] = 0.0f;
            }
        }
        for (int i = warp; i < J_MAX; i += 8) {
            if (i < J) {
                const int lt = i / KH;
                const int kh = i - lt * KH;
                const __nv_bfloat16* src = Y + (int64_t)(t0 + lt) * ldy + k_head_off + (int64_t)kh * DK + k_lane;
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                *reinterpret_cast<uint2*>(&sm.K[i][k_lane]) = raw;
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float sq = fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fb.y * fb.y)));
                float inv = rsqrtf(warp_sum(sq) + 1e-6f);
                if (lane == 0) sm.rk[i] = inv;
            } else {
                *reinterpret_cast<uint2*>(&sm.K[i][k_lane]) = make_uint2(0, 0);
                if (lane == 0) sm.rk[i] = 0.0f;
            }
        }
        for (int idx = tid; idx < J_MAX * BV; idx += 256) {
            const int i = idx / BV;
            const int vc = idx - i * BV;
            if (i < J) {
                const int lt = i / KH;
                const int kh = i - lt * KH;
                const __nv_bfloat16* row = Y + (int64_t)(t0 + lt) * ldy;
                sm.V[i][vc] = b2f(row[v_head_off + (int64_t)kh * DV + vc]);
            } else {
                sm.V[i][vc] = 0.0f;
            }
        }
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int t = 0; t < C; ++t) {
                float gt = (t < B) ? G[(int64_t)(t0 + t) * H + h] : 0.0f;
                acc_g += gt;
                for (int kh = 0; kh < KH; ++kh) {
                    int i = t * KH + kh;
                    sm.g[i] = acc_g;
                    sm.beta[i] = (t < B) ? BETA[((int64_t)(t0 + t) * H + h) * KH + kh] : 0.0f;
                }
            }
        }
        __syncthreads();

        // Compute K @ K^T -> sm.L & init sm.T, and Q @ K^T -> (sm.Ah, sm.Al) in parallel across 8 warps!
        constexpr int M_TILES_K = J_MAX / 16;
        constexpr int N_TILES_K = J_MAX / 8;
        constexpr int TOT_KK = M_TILES_K * N_TILES_K;
        for (int tile = warp; tile < TOT_KK; tile += 8) {
            const int mt = tile / N_TILES_K;
            const int nt = tile - mt * N_TILES_K;
            const int r0 = mt * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nc = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            if (nt * 8 < mt * 16 + 15) {
                for (int k0 = 0; k0 < DK; k0 += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + 8 + t4 * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + t4 * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + 8 + t4 * 2]);
                    mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            auto store_l = [&](int r, int c, float dot) {
                sm.L[r][c] = (r < J && c < r)
                    ? (sm.beta[r] * ::expf(sm.g[r] - sm.g[c]) * sm.rk[r] * sm.rk[c] * dot)
                    : 0.0f;
                sm.T[r][c] = (r == c && r < J) ? 1.0f : 0.0f;
            };
            store_l(r0, c0, d0);
            store_l(r0, c1, d1);
            store_l(r1, c0, d2);
            store_l(r1, c1, d3);
        }

        for (int nt = warp; nt < N_TILES_K; nt += 8) {
            const int r0 = group;
            const int r1 = group + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nc = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int k0 = 0; k0 < DK; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + 8 + t4 * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.K[nc][k0 + 8 + t4 * 2]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            auto store_a = [&](int r, int c, float dot) {
                int p_r = (r + 1) * KH - 1;
                float val = (r < B && c <= p_r && c < J)
                    ? (::expf(sm.g[p_r] - sm.g[c]) * sm.rq[r] * sm.rk[c] * dot)
                    : 0.0f;
                __nv_bfloat16 ah, al;
                split_bf16(val, ah, al);
                sm.Ah[r][c] = ah;
                sm.Al[r][c] = al;
            };
            store_a(r0, c0, d0);
            store_a(r0, c1, d1);
            store_a(r1, c0, d2);
            store_a(r1, c1, d3);
        }
        __syncthreads();

        // Invert (I + L) -> sm.T in FP32 inside SMEM!
        for (int i = 1; i < J; ++i) {
            if (tid < i) {
                float sum = -sm.L[i][tid];
                for (int m = tid + 1; m < i; ++m) {
                    sum = fmaf(-sm.L[i][m], sm.T[m][tid], sum);
                }
                sm.T[i][tid] = sum;
            }
            __syncthreads();
        }

        // Convert sm.T * beta -> (sm.Th, sm.Tl) + compute per-chunk decay/norm scalars!
        constexpr int TTOT = J_MAX * J_MAX;
        for (int idx = tid; idx < TTOT; idx += 256) {
            const int i = idx / J_MAX;
            const int j = idx - i * J_MAX;
            float val = (i < J && j <= i) ? (sm.T[i][j] * sm.beta[j]) : 0.0f;
            __nv_bfloat16 th, tl;
            split_bf16(val, th, tl);
            sm.Th[i][j] = th;
            sm.Tl[i][j] = tl;
        }
        const float g_end = (J > 0) ? sm.g[J - 1] : 0.0f;
        const float eg_end = ::expf(g_end);
        if (tid < C) {
            int p_t = (tid + 1) * KH - 1;
            sm.eq_rq[tid] = (tid < B) ? (::expf(sm.g[p_t]) * sm.rq[tid]) : 0.0f;
        }
        if (tid < J_MAX) {
            sm.ek_rk[tid] = (tid < J) ? (::expf(sm.g[tid]) * sm.rk[tid]) : 0.0f;
            sm.dk_rk[tid] = (tid < J) ? (::expf(g_end - sm.g[tid]) * sm.rk[tid]) : 0.0f;
        }
        __syncthreads();

        // ---- Phase 2: Now sm.L / sm.T are dead -> reuse union for (sm.Sh, sm.Sl)! ----
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int col = warp_n * 32 + ti * 8 + t4 * 2;
            __nv_bfloat16 h0, l0, h1, l1, h2, l2, h3, l3;
            split_bf16(s[ti][0], h0, l0);
            split_bf16(s[ti][1], h1, l1);
            split_bf16(s[ti][2], h2, l2);
            split_bf16(s[ti][3], h3, l3);
            *reinterpret_cast<uint32_t*>(&sm.Sh[sm_r0][col]) = pack_bf16x2(h0, h1);
            *reinterpret_cast<uint32_t*>(&sm.Sl[sm_r0][col]) = pack_bf16x2(l0, l1);
            *reinterpret_cast<uint32_t*>(&sm.Sh[sm_r1][col]) = pack_bf16x2(h2, h3);
            *reinterpret_cast<uint32_t*>(&sm.Sl[sm_r1][col]) = pack_bf16x2(l2, l3);
        }
        __syncthreads();

        // 2A. 2-term compensated KS = K_raw @ S^T ([J_MAX, 32]) -> R = V - ek_rk * KS -> (Rh, Rl).
        constexpr int N_TILES_V = BV / 8;  // 4
        constexpr int TOT_RV = (J_MAX / 16) * N_TILES_V;  // 12 for KH=3
        for (int tile = warp; tile < TOT_RV; tile += 8) {
            const int mt = tile / N_TILES_V;
            const int nt = tile - mt * N_TILES_V;
            const int r0 = mt * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int k0 = 0; k0 < DK; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.K[r0][k0 + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.K[r1][k0 + 8 + t4 * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + t4 * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + 8 + t4 * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + t4 * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + 8 + t4 * 2]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bl0, bl1);
            }
            auto store_r = [&](int r, int c, float ks) {
                float val = (r < J) ? (sm.V[r][c] - sm.ek_rk[r] * ks) : 0.0f;
                __nv_bfloat16 rh, rl;
                split_bf16(val, rh, rl);
                sm.Rh[r][c] = rh;
                sm.Rl[r][c] = rl;
            };
            store_r(r0, c0, d0);
            store_r(r0, c1, d1);
            store_r(r1, c0, d2);
            store_r(r1, c1, d3);
        }

        // 2B. 2-term compensated QS = Q_raw @ S^T ([16, 32]) -> sm.O = eq_rq * QS!
        if (warp < N_TILES_V) {
            const int nt = warp;
            const int r0 = group;
            const int r1 = group + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int k0 = 0; k0 < DK; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.Q[r0][k0 + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.Q[r1][k0 + 8 + t4 * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + t4 * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sm.Sh[nv][k0 + 8 + t4 * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + t4 * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sm.Sl[nv][k0 + 8 + t4 * 2]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, a0, a1, a2, a3, bl0, bl1);
            }
            sm.O[r0][c0] = sm.eq_rq[r0] * d0;
            sm.O[r0][c1] = sm.eq_rq[r0] * d1;
            sm.O[r1][c0] = sm.eq_rq[r1] * d2;
            sm.O[r1][c1] = sm.eq_rq[r1] * d3;
        }
        __syncthreads();

        // 2C. 3-term compensated D = T_beta @ R ([J_MAX, 32]) -> (Dh, Dl) [union V] & (Ddh, Ddl) transposed!
        for (int tile = warp; tile < TOT_RV; tile += 8) {
            const int mt = tile / N_TILES_V;
            const int nt = tile - mt * N_TILES_V;
            const int r0 = mt * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            // T_beta is lower-triangular -> only k0 <= mt * 16!
            const int k_lim = (mt + 1) * 16;
            for (int k0 = 0; k0 < k_lim; k0 += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.Th[r0][k0 + t4 * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.Th[r1][k0 + t4 * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sm.Th[r0][k0 + 8 + t4 * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sm.Th[r1][k0 + 8 + t4 * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sm.Tl[r0][k0 + t4 * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sm.Tl[r1][k0 + t4 * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sm.Tl[r0][k0 + 8 + t4 * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sm.Tl[r1][k0 + 8 + t4 * 2]);
                const int kb = k0 + t4 * 2;
                const uint32_t bh0 = pack_bf16x2(sm.Rh[kb][nv], sm.Rh[kb + 1][nv]);
                const uint32_t bh1 = pack_bf16x2(sm.Rh[kb + 8][nv], sm.Rh[kb + 9][nv]);
                const uint32_t bl0 = pack_bf16x2(sm.Rl[kb][nv], sm.Rl[kb + 1][nv]);
                const uint32_t bl1 = pack_bf16x2(sm.Rl[kb + 8][nv], sm.Rl[kb + 9][nv]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            auto store_d = [&](int r, int c, float dv) {
                float val = (r < J) ? dv : 0.0f;
                __nv_bfloat16 dh, dl, ddh, ddl;
                split_bf16(val, dh, dl);
                sm.Dh[r][c] = dh;
                sm.Dl[r][c] = dl;
                split_bf16(val * sm.dk_rk[r], ddh, ddl);
                sm.Ddh[c][r] = ddh;
                sm.Ddl[c][r] = ddl;
            };
            store_d(r0, c0, d0);
            store_d(r0, c1, d1);
            store_d(r1, c0, d2);
            store_d(r1, c1, d3);
        }
        __syncthreads();

        // 2D. 3-term compensated O = O_inter + A @ D ([16, 32]) -> write BF16 OUT[t0..t0+B-1, h, v0..v0+31].
        if (warp < N_TILES_V) {
            const int nt = warp;
            const int r0 = group;
            const int r1 = group + 8;
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const int nv = nt * 8 + group;
            float d0 = sm.O[r0][c0];
            float d1 = sm.O[r0][c1];
            float d2 = sm.O[r1][c0];
            float d3 = sm.O[r1][c1];
            for (int k0 = 0; k0 < J_MAX; k0 += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r0][k0 + t4 * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r1][k0 + t4 * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r0][k0 + 8 + t4 * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sm.Ah[r1][k0 + 8 + t4 * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sm.Al[r0][k0 + t4 * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sm.Al[r1][k0 + t4 * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sm.Al[r0][k0 + 8 + t4 * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sm.Al[r1][k0 + 8 + t4 * 2]);
                const int kb = k0 + t4 * 2;
                const uint32_t bh0 = pack_bf16x2(sm.Dh[kb][nv], sm.Dh[kb + 1][nv]);
                const uint32_t bh1 = pack_bf16x2(sm.Dh[kb + 8][nv], sm.Dh[kb + 9][nv]);
                const uint32_t bl0 = pack_bf16x2(sm.Dl[kb][nv], sm.Dl[kb + 1][nv]);
                const uint32_t bl1 = pack_bf16x2(sm.Dl[kb + 8][nv], sm.Dl[kb + 9][nv]);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_bf16_m16n8k16_gdp(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            if (r0 < B) {
                __nv_bfloat16* dst0 = OUT + ((int64_t)(t0 + r0) * H + h) * DV + v0 + c0;
                *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(d0, d1);
            }
            if (r1 < B) {
                __nv_bfloat16* dst1 = OUT + ((int64_t)(t0 + r1) * H + h) * DV + v0 + c0;
                *reinterpret_cast<__nv_bfloat162*>(dst1) = __floats2bfloat162_rn(d2, d3);
            }
        }

        // 2E. 2-term compensated S = eg_end * S + D_dec^T @ K_raw ([32, 128]) directly in persistent regs s[4][4]!
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            s[ti][0] *= eg_end; s[ti][1] *= eg_end;
            s[ti][2] *= eg_end; s[ti][3] *= eg_end;
        }
        for (int k0 = 0; k0 < J_MAX; k0 += 16) {
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[sm_r0][k0 + t4 * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[sm_r1][k0 + t4 * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[sm_r0][k0 + 8 + t4 * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sm.Ddh[sm_r1][k0 + 8 + t4 * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[sm_r0][k0 + t4 * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[sm_r1][k0 + t4 * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[sm_r0][k0 + 8 + t4 * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sm.Ddl[sm_r1][k0 + 8 + t4 * 2]);
            const int kb = k0 + t4 * 2;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int n_col = warp_n * 32 + ti * 8 + group;
                const uint32_t b0 = pack_bf16x2(sm.K[kb][n_col], sm.K[kb + 1][n_col]);
                const uint32_t b1 = pack_bf16x2(sm.K[kb + 8][n_col], sm.K[kb + 9][n_col]);
                mma_bf16_m16n8k16_gdp(s[ti][0], s[ti][1], s[ti][2], s[ti][3], ah0, ah1, ah2, ah3, b0, b1);
                mma_bf16_m16n8k16_gdp(s[ti][0], s[ti][1], s[ti][2], s[ti][3], al0, al1, al2, al3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Write persistent FP32 state S[h, v0..v0+31, 0..127] back once!
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int col = warp_n * 32 + ti * 8 + t4 * 2;
        *reinterpret_cast<float2*>(s_head + (int64_t)sm_r0 * DK + col) = make_float2(s[ti][0], s[ti][1]);
        *reinterpret_cast<float2*>(s_head + (int64_t)sm_r1 * DK + col) = make_float2(s[ti][2], s[ti][3]);
    }
}

template <int KH>
void launch_gdp_wy_fused(
    const __nv_bfloat16* y, int64_t ldy, const float* g, const float* beta,
    float* S, __nv_bfloat16* out, int T, int H, int DV, int N_chunks, int q_dim, int k_dim, cudaStream_t st
) {
    const size_t smem = sizeof(FusedWySmem<KH>);
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(gdp_wy_fused_kernel<KH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    gdp_wy_fused_kernel<KH><<<dim3(H, DV / 32), dim3(256), smem, st>>>(
        y, ldy, g, beta, S, out, T, H, DV, N_chunks, q_dim, k_dim
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_wy_fused_kernel launch failed: ", cudaGetErrorString(err));
}

template <int KH>
void launch_gdp_wy(
    const __nv_bfloat16* y, int64_t ldy, const float* g, const float* beta,
    float* t_beta, float* a_mat, float* eq_rq, float* ek_rk, float* dk_rk, float* eg_end,
    float* S, __nv_bfloat16* out, int T, int H, int DV, int N_chunks, int q_dim, int k_dim, cudaStream_t st
) {
    const size_t smem_prep = sizeof(PrepSmem<KH>);
    const size_t smem_state = sizeof(StateSmem<KH>);
    if (smem_prep > 48 * 1024) {
        cudaFuncSetAttribute(gdp_wy_prep_kernel<KH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_prep);
    }
    if (smem_state > 48 * 1024) {
        cudaFuncSetAttribute(gdp_wy_state_kernel<KH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_state);
    }
    gdp_wy_prep_kernel<KH><<<dim3(N_chunks, H), dim3(128), smem_prep, st>>>(
        y, ldy, g, beta, t_beta, a_mat, eq_rq, ek_rk, dk_rk, eg_end, T, H, N_chunks, q_dim
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_wy_prep_kernel launch failed: ", cudaGetErrorString(err));

    gdp_wy_state_kernel<KH><<<dim3(H, DV / 16), dim3(128), smem_state, st>>>(
        y, ldy, t_beta, a_mat, eq_rq, ek_rk, dk_rk, eg_end, S, out, T, H, DV, N_chunks, q_dim, k_dim
    );
    err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_wy_state_kernel launch failed: ", cudaGetErrorString(err));
}

}  // namespace

torch::Tensor gdp_seq_prefill_cuda(
    torch::Tensor y,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor S,
    int64_t num_householder,
    int64_t bv
) {
    const at::cuda::OptionalCUDAGuard guard(y.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kBFloat16 && y.dim() == 2 && y.stride(1) == 1,
                "y must be CUDA bf16 [T, C] with unit inner stride");
    TORCH_CHECK(g.is_cuda() && g.dtype() == torch::kFloat32 && g.is_contiguous(),
                "g must be contiguous CUDA fp32 [T, H]");
    TORCH_CHECK(beta.is_cuda() && beta.dtype() == torch::kFloat32 && beta.is_contiguous(),
                "beta must be contiguous CUDA fp32 [T, H, KH]");
    TORCH_CHECK(S.is_cuda() && S.dtype() == torch::kFloat32 && S.is_contiguous() && S.dim() == 4,
                "S must be contiguous CUDA fp32 [1, H, DV, DK]");

    const int T = (int)y.size(0);
    const int H = (int)S.size(1);
    const int DV = (int)S.size(2);
    const int Dk = (int)S.size(3);
    const int KH = (int)num_householder;
    TORCH_CHECK(Dk == DK, "gdp_seq_prefill_cuda requires DK == 128, got ", Dk);
    TORCH_CHECK(KH >= 1 && KH <= 4, "gdp_seq_prefill_cuda supports KH in 1..4, got ", KH);
    TORCH_CHECK(bv == 8 || bv == 16, "bv must be 8 or 16");
    TORCH_CHECK((DV % bv) == 0, "DV must be divisible by bv");

    auto out = torch::empty({T, H, DV}, y.options());
    if (T == 0) return out;

    const int q_dim = H * DK;
    const int k_dim = H * KH * DK;
    TORCH_CHECK(y.size(1) >= q_dim + k_dim + H * KH * DV, "y width too small");

    const auto* y_ptr = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    const float* g_ptr = g.data_ptr<float>();
    const float* b_ptr = beta.data_ptr<float>();
    float* s_ptr = S.data_ptr<float>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const int64_t ldy = y.stride(0);

    if (bv == 8) {
        switch (KH) {
            case 1: launch_gdp_seq<1, 8>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
            case 2: launch_gdp_seq<2, 8>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
            case 3: launch_gdp_seq<3, 8>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
            case 4: launch_gdp_seq<4, 8>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
        }
    } else {
        switch (KH) {
            case 1: launch_gdp_seq<1, 16>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
            case 2: launch_gdp_seq<2, 16>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
            case 3: launch_gdp_seq<3, 16>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
            case 4: launch_gdp_seq<4, 16>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, q_dim, k_dim, st); break;
        }
    }
    return out;
}

torch::Tensor gdp_wy_prefill_cuda(
    torch::Tensor y,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor S,
    int64_t num_householder
) {
    const at::cuda::OptionalCUDAGuard guard(y.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kBFloat16 && y.dim() == 2 && y.stride(1) == 1 && (y.stride(0) % 4) == 0,
                "y must be CUDA bf16 [T, C] with unit inner stride and stride(0) % 4 == 0");
    TORCH_CHECK(g.is_cuda() && g.dtype() == torch::kFloat32 && g.is_contiguous(),
                "g must be contiguous CUDA fp32 [T, H]");
    TORCH_CHECK(beta.is_cuda() && beta.dtype() == torch::kFloat32 && beta.is_contiguous(),
                "beta must be contiguous CUDA fp32 [T, H, KH]");
    TORCH_CHECK(S.is_cuda() && S.dtype() == torch::kFloat32 && S.is_contiguous() && S.dim() == 4,
                "S must be contiguous CUDA fp32 [1, H, DV, DK]");

    const int T = (int)y.size(0);
    const int H = (int)S.size(1);
    const int DV = (int)S.size(2);
    const int Dk = (int)S.size(3);
    const int KH = (int)num_householder;
    TORCH_CHECK(Dk == DK, "gdp_wy_prefill_cuda requires DK == 128, got ", Dk);
    TORCH_CHECK(KH >= 1 && KH <= 4, "gdp_wy_prefill_cuda supports KH in 1..4, got ", KH);
    TORCH_CHECK((DV % 16) == 0, "gdp_wy_prefill_cuda requires DV % 16 == 0, got ", DV);

    auto out = torch::empty({T, H, DV}, y.options());
    if (T == 0) return out;

    const int q_dim = H * DK;
    const int k_dim = H * KH * DK;
    TORCH_CHECK(y.size(1) >= q_dim + k_dim + H * KH * DV, "y width too small");

    constexpr int C = 16;
    const int N_chunks = (T + C - 1) / C;
    const auto* y_ptr = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    const float* g_ptr = g.data_ptr<float>();
    const float* b_ptr = beta.data_ptr<float>();
    float* s_ptr = S.data_ptr<float>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const int64_t ldy = y.stride(0);

    // Prefer single-pass fused SMEM WY kernel (`BV=32`, zero global intermediate traffic!) for KH<=3 & DV%32==0.
    if (KH <= 3 && (DV % 32) == 0) {
        switch (KH) {
            case 1: launch_gdp_wy_fused<1>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st); break;
            case 2: launch_gdp_wy_fused<2>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st); break;
            case 3: launch_gdp_wy_fused<3>(y_ptr, ldy, g_ptr, b_ptr, s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st); break;
        }
        return out;
    }

    const int J_MAX = C * KH;
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(y.device());
    auto t_beta = torch::empty({H, N_chunks, J_MAX, J_MAX}, fopt);
    auto a_mat = torch::empty({H, N_chunks, C, J_MAX}, fopt);
    auto eq_rq = torch::empty({H, N_chunks, C}, fopt);
    auto ek_rk = torch::empty({H, N_chunks, J_MAX}, fopt);
    auto dk_rk = torch::empty({H, N_chunks, J_MAX}, fopt);
    auto eg_end = torch::empty({H, N_chunks}, fopt);

    switch (KH) {
        case 1:
            launch_gdp_wy<1>(y_ptr, ldy, g_ptr, b_ptr, t_beta.data_ptr<float>(), a_mat.data_ptr<float>(),
                             eq_rq.data_ptr<float>(), ek_rk.data_ptr<float>(), dk_rk.data_ptr<float>(),
                             eg_end.data_ptr<float>(), s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st);
            break;
        case 2:
            launch_gdp_wy<2>(y_ptr, ldy, g_ptr, b_ptr, t_beta.data_ptr<float>(), a_mat.data_ptr<float>(),
                             eq_rq.data_ptr<float>(), ek_rk.data_ptr<float>(), dk_rk.data_ptr<float>(),
                             eg_end.data_ptr<float>(), s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st);
            break;
        case 3:
            launch_gdp_wy<3>(y_ptr, ldy, g_ptr, b_ptr, t_beta.data_ptr<float>(), a_mat.data_ptr<float>(),
                             eq_rq.data_ptr<float>(), ek_rk.data_ptr<float>(), dk_rk.data_ptr<float>(),
                             eg_end.data_ptr<float>(), s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st);
            break;
        case 4:
            launch_gdp_wy<4>(y_ptr, ldy, g_ptr, b_ptr, t_beta.data_ptr<float>(), a_mat.data_ptr<float>(),
                             eq_rq.data_ptr<float>(), ek_rk.data_ptr<float>(), dk_rk.data_ptr<float>(),
                             eg_end.data_ptr<float>(), s_ptr, o_ptr, T, H, DV, N_chunks, q_dim, k_dim, st);
            break;
    }
    return out;
}

// ===========================================================================
// Native C++ Ptr8 multi-lane verify, single-lane indexed commit, and batched
// multi-layer multi-lane commit (by-value kernel args: zero device pointer
// tables, zero H2D staging copies, 100% CUDA-Graph safe, 0-bit identical
// Householder arithmetic across E=1..8 and verify/commit).
// ===========================================================================

namespace {

template <typename T>
struct Ptr8 {
    T* p0; T* p1; T* p2; T* p3;
    T* p4; T* p5; T* p6; T* p7;
    __host__ void set(int i, T* v) {
        switch (i) {
            case 0: p0 = v; break; case 1: p1 = v; break;
            case 2: p2 = v; break; case 3: p3 = v; break;
            case 4: p4 = v; break; case 5: p5 = v; break;
            case 6: p6 = v; break; default: p7 = v; break;
        }
    }
    __device__ __forceinline__ T* get(int e) const {
        switch (e) {
            case 0: return p0; case 1: return p1;
            case 2: return p2; case 3: return p3;
            case 4: return p4; case 5: return p5;
            case 6: return p6; default: return p7;
        }
    }
};

struct Int8 {
    int32_t v0, v1, v2, v3, v4, v5, v6, v7;
    __host__ void set(int i, int32_t v) {
        switch (i) {
            case 0: v0 = v; break; case 1: v1 = v; break;
            case 2: v2 = v; break; case 3: v3 = v; break;
            case 4: v4 = v; break; case 5: v5 = v; break;
            case 6: v6 = v; break; default: v7 = v; break;
        }
    }
    __device__ __forceinline__ int32_t get(int e) const {
        switch (e) {
            case 0: return v0; case 1: return v1;
            case 2: return v2; case 3: return v3;
            case 4: return v4; case 5: return v5;
            case 6: return v6; default: return v7;
        }
    }
};

// Up to 32 uint8 row indices per lane packed into 4 x uint64 (ulonglong4) with scalar fields -> STACK: 0!
struct LanePath32 {
    uint64_t w0, w1, w2, w3;
    __device__ __forceinline__ int get(int i) const {
        const uint64_t w = (i < 8) ? w0 : ((i < 16) ? w1 : ((i < 24) ? w2 : w3));
        return (int)((w >> ((i & 7) * 8)) & 0xFFull);
    }
};

struct Path8x32 {
    LanePath32 l0, l1, l2, l3, l4, l5, l6, l7;
    __host__ void set(int e, int i, uint8_t val) {
        LanePath32* lp = nullptr;
        switch (e) {
            case 0: lp = &l0; break; case 1: lp = &l1; break;
            case 2: lp = &l2; break; case 3: lp = &l3; break;
            case 4: lp = &l4; break; case 5: lp = &l5; break;
            case 6: lp = &l6; break; default: lp = &l7; break;
        }
        const uint64_t sh = (uint64_t)(i & 7) * 8ull;
        const uint64_t m = ~(0xFFull << sh);
        const uint64_t v = ((uint64_t)val) << sh;
        if (i < 8)       lp->w0 = (lp->w0 & m) | v;
        else if (i < 16) lp->w1 = (lp->w1 & m) | v;
        else if (i < 24) lp->w2 = (lp->w2 & m) | v;
        else             lp->w3 = (lp->w3 & m) | v;
    }
    __device__ __forceinline__ LanePath32 get_lane(int e) const {
        switch (e) {
            case 0: return l0; case 1: return l1;
            case 2: return l2; case 3: return l3;
            case 4: return l4; case 5: return l5;
            case 6: return l6; default: return l7;
        }
    }
};

constexpr float GDP_INV_SQRT_DK = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ float gdp_silu(float x) {
    return x * (1.0f / (1.0f + ::expf(-x)));
}

template <int KH, int ROWS_PER_WARP>
__device__ __forceinline__ void gdp_step_registers(
    float (&s)[ROWS_PER_WARP][4],
    const __nv_bfloat16* __restrict__ y_row,
    float g_val,
    const float* __restrict__ beta_row,
    int64_t k_head_off,
    int64_t v_head_off,
    int DV,
    int v0,
    int k_lane
) {
    const float eg = ::expf(g_val);
#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        s[c][0] *= eg; s[c][1] *= eg; s[c][2] *= eg; s[c][3] *= eg;
    }

#pragma unroll
    for (int kh = 0; kh < KH; ++kh) {
        float kv[4];
        load_bf16x4(y_row + k_head_off + (int64_t)kh * DK + k_lane, kv);
        const float ksq = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
        const float kinv = rsqrtf(warp_sum(ksq) + 1e-6f);
        const float kx = kv[0] * kinv;
        const float ky = kv[1] * kinv;
        const float kz = kv[2] * kinv;
        const float kw = kv[3] * kinv;

        float dots[ROWS_PER_WARP];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            dots[c] = fmaf(s[c][0], kx, fmaf(s[c][1], ky, fmaf(s[c][2], kz, s[c][3] * kw)));
        }
        warp_sum_vec(dots);

        const float beta_k = beta_row[kh];
        const __nv_bfloat16* v_ptr = y_row + v_head_off + (int64_t)kh * DV + v0;
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            const float v_val = b2f(v_ptr[c]);
            const float delta = (v_val - dots[c]) * beta_k;
            s[c][0] = fmaf(kx, delta, s[c][0]);
            s[c][1] = fmaf(ky, delta, s[c][1]);
            s[c][2] = fmaf(kz, delta, s[c][2]);
            s[c][3] = fmaf(kw, delta, s[c][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Causal conv1d + SiLU (+ optional rec_x save, optional in-place conv shift)
// ---------------------------------------------------------------------------

template <int S_TAPS, bool SAVE_X>
__global__ void __launch_bounds__(256) gdp_conv_silu_noshift_multi_kernel(
    const __nv_bfloat16* __restrict__ X_all,
    const __nv_bfloat16* __restrict__ WC,
    Ptr8<const __nv_bfloat16> ST_ptrs,
    Ptr8<const int32_t> SRC_ptrs,
    Ptr8<__nv_bfloat16> OY_ptrs,
    Ptr8<__nv_bfloat16> OX_ptrs,
    int64_t ldx,
    int64_t stride_st_c,
    int64_t stride_wc_c,
    int64_t stride_src_m,
    int64_t ldy,
    int64_t ldox,
    int M,
    int C
) {
    const int row = (int)blockIdx.x;
    const int c = (int)blockIdx.y * 256 + (int)threadIdx.x;
    const int e = (int)blockIdx.z;
    if (c >= C) return;

    const __nv_bfloat16* x_lane = X_all + (int64_t)(e * M) * ldx;
    const __nv_bfloat16* st_e = ST_ptrs.get(e);
    const int32_t* src_row = SRC_ptrs.get(e) + (int64_t)row * stride_src_m;
    const __nv_bfloat16* wc_c = WC + (int64_t)c * stride_wc_c;
    __nv_bfloat16* oy_e = OY_ptrs.get(e);
    __nv_bfloat16* ox_e = SAVE_X ? OX_ptrs.get(e) : nullptr;

    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < S_TAPS; ++j) {
        const int s_idx = src_row[j];
        const float w_j = b2f(wc_c[j]);
        const float v = (s_idx >= 0)
            ? b2f(x_lane[(int64_t)s_idx * ldx + c])
            : b2f(st_e[(int64_t)c * stride_st_c + (-1 - s_idx)]);
        acc = fmaf(w_j, v, acc);
    }
    const __nv_bfloat16 x_raw = x_lane[(int64_t)row * ldx + c];
    if constexpr (SAVE_X) {
        ox_e[(int64_t)row * ldox + c] = x_raw;
    }
    acc = fmaf(b2f(wc_c[S_TAPS]), b2f(x_raw), acc);
    oy_e[(int64_t)row * ldy + c] = __float2bfloat16_rn(gdp_silu(acc));
}

template <int S_TAPS, bool SAVE_X>
__global__ void __launch_bounds__(256) gdp_conv_silu_shift_multi_kernel(
    const __nv_bfloat16* __restrict__ X_all,
    const __nv_bfloat16* __restrict__ WC,
    Ptr8<__nv_bfloat16> ST_ptrs,
    Ptr8<const int32_t> SRC_ptrs,
    Ptr8<__nv_bfloat16> OY_ptrs,
    Ptr8<__nv_bfloat16> OX_ptrs,
    int64_t ldx,
    int64_t stride_st_c,
    int64_t stride_wc_c,
    int64_t stride_src_m,
    int64_t ldy,
    int64_t ldox,
    int M,
    int C
) {
    // Grid: (cdiv(C, 256), E). Single CTA per channel tile so in-place conv state shift has zero race!
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int e = (int)blockIdx.y;
    if (c >= C) return;

    const __nv_bfloat16* x_lane = X_all + (int64_t)(e * M) * ldx;
    __nv_bfloat16* st_e = ST_ptrs.get(e) + (int64_t)c * stride_st_c;
    const int32_t* src_e = SRC_ptrs.get(e);
    const __nv_bfloat16* wc_c = WC + (int64_t)c * stride_wc_c;
    __nv_bfloat16* oy_e = OY_ptrs.get(e);
    __nv_bfloat16* ox_e = SAVE_X ? OX_ptrs.get(e) : nullptr;

    __nv_bfloat16 st_bf[S_TAPS > 0 ? S_TAPS : 1];
    float st_f[S_TAPS > 0 ? S_TAPS : 1];
    float w_f[S_TAPS + 1];
#pragma unroll
    for (int j = 0; j < S_TAPS; ++j) {
        st_bf[j] = st_e[j];
        st_f[j] = b2f(st_bf[j]);
        w_f[j] = b2f(wc_c[j]);
    }
    w_f[S_TAPS] = b2f(wc_c[S_TAPS]);

    for (int row = 0; row < M; ++row) {
        const int32_t* src_row = src_e + (int64_t)row * stride_src_m;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < S_TAPS; ++j) {
            const int s_idx = src_row[j];
            const float v = (s_idx >= 0) ? b2f(x_lane[(int64_t)s_idx * ldx + c]) : st_f[-1 - s_idx];
            acc = fmaf(w_f[j], v, acc);
        }
        const __nv_bfloat16 x_raw = x_lane[(int64_t)row * ldx + c];
        if constexpr (SAVE_X) {
            ox_e[(int64_t)row * ldox + c] = x_raw;
        }
        acc = fmaf(w_f[S_TAPS], b2f(x_raw), acc);
        oy_e[(int64_t)row * ldy + c] = __float2bfloat16_rn(gdp_silu(acc));
    }

    // Shift state in place using register snapshot st_bf (matches state[:, M:] ++ x[-min(M, S_TAPS):])
#pragma unroll
    for (int s = 0; s < S_TAPS; ++s) {
        const int pos = s + M;
        st_e[s] = (pos < S_TAPS) ? st_bf[pos] : x_lane[(int64_t)(pos - S_TAPS) * ldx + c];
    }
}

template <int S_TAPS>
void launch_gdp_conv_multi(
    const __nv_bfloat16* x_all, const __nv_bfloat16* wc,
    Ptr8<__nv_bfloat16> st_ptrs, Ptr8<const int32_t> src_ptrs,
    Ptr8<__nv_bfloat16> oy_ptrs, Ptr8<__nv_bfloat16> ox_ptrs,
    int64_t ldx, int64_t stride_st_c, int64_t stride_wc_c, int64_t stride_src_m,
    int64_t ldy, int64_t ldox, int M, int C, int E, bool save_x, bool shift, cudaStream_t st
) {
    const int c_blocks = (C + 255) / 256;
    if (shift) {
        dim3 grid(c_blocks, E);
        if (save_x) {
            gdp_conv_silu_shift_multi_kernel<S_TAPS, true><<<grid, 256, 0, st>>>(
                x_all, wc, st_ptrs, src_ptrs, oy_ptrs, ox_ptrs,
                ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, M, C
            );
        } else {
            gdp_conv_silu_shift_multi_kernel<S_TAPS, false><<<grid, 256, 0, st>>>(
                x_all, wc, st_ptrs, src_ptrs, oy_ptrs, ox_ptrs,
                ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, M, C
            );
        }
    } else {
        Ptr8<const __nv_bfloat16> st_c{
            st_ptrs.p0, st_ptrs.p1, st_ptrs.p2, st_ptrs.p3,
            st_ptrs.p4, st_ptrs.p5, st_ptrs.p6, st_ptrs.p7
        };
        dim3 grid(M, c_blocks, E);
        if (save_x) {
            gdp_conv_silu_noshift_multi_kernel<S_TAPS, true><<<grid, 256, 0, st>>>(
                x_all, wc, st_c, src_ptrs, oy_ptrs, ox_ptrs,
                ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, M, C
            );
        } else {
            gdp_conv_silu_noshift_multi_kernel<S_TAPS, false><<<grid, 256, 0, st>>>(
                x_all, wc, st_c, src_ptrs, oy_ptrs, ox_ptrs,
                ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, M, C
            );
        }
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_conv_silu_multi launch failed: ", cudaGetErrorString(err));
}

// ---------------------------------------------------------------------------
// 2. Multi-lane GDP recurrence rows kernel (E=1..8, SAVE_GB, WRITE_FINAL)
// ---------------------------------------------------------------------------

template <int KH, int BV, bool SAVE_GB, bool WRITE_FINAL>
__global__ void __launch_bounds__(128) gdp_rows_multi_kernel(
    Ptr8<const __nv_bfloat16> Y_ptrs,
    const float* __restrict__ G_all,
    const float* __restrict__ B_all,
    Ptr8<float> S_ptrs,
    Ptr8<float> T_ptrs,
    Ptr8<const int32_t> CTL_ptrs,
    Ptr8<float> RG_ptrs,
    Ptr8<float> RB_ptrs,
    __nv_bfloat16* __restrict__ OUT_all,
    int64_t ldy,
    int64_t stride_rg,
    int64_t stride_rb,
    int M,
    int H,
    int DV,
    int q_dim,
    int k_dim
) {
    constexpr int ROWS_PER_WARP = BV / 4;
    static_assert(BV == 8 || BV == 16, "BV must be 8 or 16");

    const int h = (int)blockIdx.x;
    const int vb = (int)blockIdx.y;
    const int e = (int)blockIdx.z;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int v0 = vb * BV + warp * ROWS_PER_WARP;
    const int k_lane = lane * 4;

    const __nv_bfloat16* Y_e = Y_ptrs.get(e);
    const float* g_lane = G_all + (int64_t)(e * M) * H;
    const float* b_lane = B_all + (int64_t)(e * M) * H * KH;
    float* S_e = S_ptrs.get(e);
    float* T_e = T_ptrs.get(e);
    const int32_t* ctl_e = CTL_ptrs.get(e);
    __nv_bfloat16* o_lane = OUT_all + (int64_t)(e * M) * H * DV;

    if constexpr (SAVE_GB) {
        if (vb == 0) {
            float* rg_e = RG_ptrs.get(e);
            float* rb_e = RB_ptrs.get(e);
            for (int m_s = (int)threadIdx.x; m_s < M; m_s += 128) {
                rg_e[(int64_t)m_s * stride_rg + h] = g_lane[(int64_t)m_s * H + h];
                const float* b_src = b_lane + ((int64_t)m_s * H + h) * KH;
                float* b_dst = rb_e + (int64_t)m_s * stride_rb + (int64_t)h * KH;
#pragma unroll
                for (int j_s = 0; j_s < KH; ++j_s) {
                    b_dst[j_s] = b_src[j_s];
                }
            }
        }
    }

    float s[ROWS_PER_WARP][4];
#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        s[c][0] = 0.0f; s[c][1] = 0.0f; s[c][2] = 0.0f; s[c][3] = 0.0f;
    }

    float* s_head = S_e + ((int64_t)h * DV + v0) * DK;
    const int64_t q_head_off = (int64_t)h * DK;
    const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
    const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV;

    for (int m = 0; m < M; ++m) {
        const int ld = ctl_e[m * 2];
        const int sv = ctl_e[m * 2 + 1];

        if (ld == -2) {
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * DK + k_lane);
                s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
            }
        } else if (ld >= 0) {
            const float* t_head = T_e + (((int64_t)ld * H + h) * DV + v0) * DK;
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                const float4 st = *reinterpret_cast<const float4*>(t_head + (int64_t)c * DK + k_lane);
                s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
            }
        }

        const __nv_bfloat16* y_row = Y_e + (int64_t)m * ldy;
        const float g_val = g_lane[(int64_t)m * H + h];
        const float* b_row = b_lane + ((int64_t)m * H + h) * KH;

        gdp_step_registers<KH, ROWS_PER_WARP>(
            s, y_row, g_val, b_row, k_head_off, v_head_off, DV, v0, k_lane
        );

        // Output read: o = S @ q (exact same reduction as prefill kernel!)
        float qv[4];
        load_bf16x4(y_row + q_head_off + k_lane, qv);
        const float qsq = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
        const float qinv = rsqrtf(warp_sum(qsq) + 1e-6f) * GDP_INV_SQRT_DK;
        const float qx = qv[0] * qinv;
        const float qy = qv[1] * qinv;
        const float qz = qv[2] * qinv;
        const float qw = qv[3] * qinv;

        float out_r[ROWS_PER_WARP];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            out_r[c] = fmaf(s[c][0], qx, fmaf(s[c][1], qy, fmaf(s[c][2], qz, s[c][3] * qw)));
        }
        warp_sum_vec(out_r);
        if (lane == 0) {
            __nv_bfloat16* o_dst = o_lane + ((int64_t)m * H + h) * DV + v0;
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                o_dst[c] = __float2bfloat16_rn(out_r[c]);
            }
        }

        if (sv >= 0) {
            float* t_head = T_e + (((int64_t)sv * H + h) * DV + v0) * DK;
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                *reinterpret_cast<float4*>(t_head + (int64_t)c * DK + k_lane) =
                    make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
            }
        }
    }

    if constexpr (WRITE_FINAL) {
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            *reinterpret_cast<float4*>(s_head + (int64_t)c * DK + k_lane) =
                make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        }
    }
}

template <int KH, int BV>
void launch_gdp_rows_multi(
    Ptr8<const __nv_bfloat16> y_ptrs, const float* g_all, const float* b_all,
    Ptr8<float> s_ptrs, Ptr8<float> t_ptrs, Ptr8<const int32_t> ctl_ptrs,
    Ptr8<float> rg_ptrs, Ptr8<float> rb_ptrs, __nv_bfloat16* out_all,
    int64_t ldy, int64_t stride_rg, int64_t stride_rb,
    int M, int H, int DV, int E, int q_dim, int k_dim,
    bool save_gb, bool write_final, cudaStream_t st
) {
    dim3 grid(H, DV / BV, E);
    dim3 block(128);
    if (save_gb && !write_final) {
        gdp_rows_multi_kernel<KH, BV, true, false><<<grid, block, 0, st>>>(
            y_ptrs, g_all, b_all, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, out_all,
            ldy, stride_rg, stride_rb, M, H, DV, q_dim, k_dim
        );
    } else if (!save_gb && write_final) {
        gdp_rows_multi_kernel<KH, BV, false, true><<<grid, block, 0, st>>>(
            y_ptrs, g_all, b_all, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, out_all,
            ldy, stride_rg, stride_rb, M, H, DV, q_dim, k_dim
        );
    } else if (!save_gb && !write_final) {
        gdp_rows_multi_kernel<KH, BV, false, false><<<grid, block, 0, st>>>(
            y_ptrs, g_all, b_all, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, out_all,
            ldy, stride_rg, stride_rb, M, H, DV, q_dim, k_dim
        );
    } else {
        gdp_rows_multi_kernel<KH, BV, true, true><<<grid, block, 0, st>>>(
            y_ptrs, g_all, b_all, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, out_all,
            ldy, stride_rg, stride_rb, M, H, DV, q_dim, k_dim
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_rows_multi_kernel launch failed: ", cudaGetErrorString(err));
}

// ---------------------------------------------------------------------------
// 3. Single-lane CUDA-Graph-safe indexed commit (fused S + conv in ONE launch!)
// ---------------------------------------------------------------------------

template <int KH, int BV, int S_TAPS>
__global__ void __launch_bounds__(128) gdp_commit_indexed_fused_kernel(
    const __nv_bfloat16* __restrict__ RY,
    const float* __restrict__ RG,
    const float* __restrict__ RB,
    const __nv_bfloat16* __restrict__ RX,
    const int64_t* __restrict__ IDX,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ CONV,
    int64_t ldy,
    int64_t stride_rg,
    int64_t stride_rb,
    int64_t ldx,
    int64_t stride_cc,
    int H,
    int DV,
    int C,
    int q_dim,
    int k_dim,
    int s_blocks,
    int n
) {
    constexpr int ROWS_PER_WARP = BV / 4;
    const int bx = (int)blockIdx.x;
    if (bx < s_blocks) {
        const int v_blocks = DV / BV;
        const int h = bx / v_blocks;
        const int vb = bx - h * v_blocks;
        const int warp = (int)threadIdx.x >> 5;
        const int lane = (int)threadIdx.x & 31;
        const int v0 = vb * BV + warp * ROWS_PER_WARP;
        const int k_lane = lane * 4;

        float* s_head = S + ((int64_t)h * DV + v0) * DK;
        float s[ROWS_PER_WARP][4];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * DK + k_lane);
            s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
        }

        const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
        const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV;

        for (int i = 0; i < n; ++i) {
            const int64_t r = IDX[i];
            const __nv_bfloat16* y_row = RY + r * ldy;
            const float g_val = RG[r * stride_rg + h];
            const float* b_row = RB + r * stride_rb + (int64_t)h * KH;
            gdp_step_registers<KH, ROWS_PER_WARP>(
                s, y_row, g_val, b_row, k_head_off, v_head_off, DV, v0, k_lane
            );
        }

#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            *reinterpret_cast<float4*>(s_head + (int64_t)c * DK + k_lane) =
                make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        }
    } else {
        // Conv ring shift: 1024 channels per CTA (8 channels per thread)
        const int cb = bx - s_blocks;
        const int c_base = cb * 1024 + (int)threadIdx.x;
        int64_t idx_tail[S_TAPS > 0 ? S_TAPS : 1];
#pragma unroll
        for (int s = 0; s < S_TAPS; ++s) {
            const int pos = s + n;
            idx_tail[s] = (pos >= S_TAPS) ? IDX[pos - S_TAPS] : -1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = c_base + k * 128;
            if (c < C) {
                __nv_bfloat16* conv_c = CONV + (int64_t)c * stride_cc;
                __nv_bfloat16 old_v[S_TAPS > 0 ? S_TAPS : 1];
#pragma unroll
                for (int s = 0; s < S_TAPS; ++s) old_v[s] = conv_c[s];
#pragma unroll
                for (int s = 0; s < S_TAPS; ++s) {
                    const int pos = s + n;
                    conv_c[s] = (pos < S_TAPS) ? old_v[pos] : RX[idx_tail[s] * ldx + c];
                }
            }
        }
    }
}

template <int KH, int BV, int S_TAPS>
void launch_gdp_commit_indexed(
    const __nv_bfloat16* ry, const float* rg, const float* rb, const __nv_bfloat16* rx,
    const int64_t* idx, float* S, __nv_bfloat16* conv,
    int64_t ldy, int64_t stride_rg, int64_t stride_rb, int64_t ldx, int64_t stride_cc,
    int H, int DV, int C, int q_dim, int k_dim, int n, cudaStream_t st
) {
    const int s_blocks = H * (DV / BV);
    const int c_blocks = (C + 1023) / 1024;
    gdp_commit_indexed_fused_kernel<KH, BV, S_TAPS><<<dim3(s_blocks + c_blocks), dim3(128), 0, st>>>(
        ry, rg, rb, rx, idx, S, conv, ldy, stride_rg, stride_rb, ldx, stride_cc,
        H, DV, C, q_dim, k_dim, s_blocks, n
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_commit_indexed_fused_kernel launch failed: ", cudaGetErrorString(err));
}

// ---------------------------------------------------------------------------
// 4. Multi-lane fused S + conv commit (Ptr8 + Int8 + Path8x32 by value!)
// ---------------------------------------------------------------------------

template <int KH, int BV, int S_TAPS>
__global__ void __launch_bounds__(128) gdp_commit_fused_multi_kernel(
    Ptr8<const __nv_bfloat16> RY_ptrs,
    Ptr8<const float> RG_ptrs,
    Ptr8<const float> RB_ptrs,
    Ptr8<const __nv_bfloat16> RX_ptrs,
    Ptr8<float> S_ptrs,
    Ptr8<__nv_bfloat16> CONV_ptrs,
    Int8 n_arr,
    Path8x32 paths,
    int64_t ldy,
    int64_t stride_rg,
    int64_t stride_rb,
    int64_t ldx,
    int64_t stride_cc,
    int H,
    int DV,
    int C,
    int q_dim,
    int k_dim,
    int s_blocks
) {
    constexpr int ROWS_PER_WARP = BV / 4;
    const int bx = (int)blockIdx.x;
    const int e = (int)blockIdx.y;
    const int n = n_arr.get(e);
    if (n <= 0) return;
    const LanePath32 lp = paths.get_lane(e);

    if (bx < s_blocks) {
        const int v_blocks = DV / BV;
        const int h = bx / v_blocks;
        const int vb = bx - h * v_blocks;
        const int warp = (int)threadIdx.x >> 5;
        const int lane = (int)threadIdx.x & 31;
        const int v0 = vb * BV + warp * ROWS_PER_WARP;
        const int k_lane = lane * 4;

        const __nv_bfloat16* RY_e = RY_ptrs.get(e);
        const float* RG_e = RG_ptrs.get(e);
        const float* RB_e = RB_ptrs.get(e);
        float* s_head = S_ptrs.get(e) + ((int64_t)h * DV + v0) * DK;

        float s[ROWS_PER_WARP][4];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * DK + k_lane);
            s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
        }

        const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
        const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV;

        for (int i = 0; i < n; ++i) {
            const int64_t r = (int64_t)lp.get(i);
            const __nv_bfloat16* y_row = RY_e + r * ldy;
            const float g_val = RG_e[r * stride_rg + h];
            const float* b_row = RB_e + r * stride_rb + (int64_t)h * KH;
            gdp_step_registers<KH, ROWS_PER_WARP>(
                s, y_row, g_val, b_row, k_head_off, v_head_off, DV, v0, k_lane
            );
        }

#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            *reinterpret_cast<float4*>(s_head + (int64_t)c * DK + k_lane) =
                make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        }
    } else {
        const int cb = bx - s_blocks;
        const int c_base = cb * 1024 + (int)threadIdx.x;
        const __nv_bfloat16* RX_e = RX_ptrs.get(e);
        __nv_bfloat16* CONV_e = CONV_ptrs.get(e);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = c_base + k * 128;
            if (c < C) {
                __nv_bfloat16* conv_c = CONV_e + (int64_t)c * stride_cc;
                __nv_bfloat16 old_v[S_TAPS > 0 ? S_TAPS : 1];
#pragma unroll
                for (int s = 0; s < S_TAPS; ++s) old_v[s] = conv_c[s];
#pragma unroll
                for (int s = 0; s < S_TAPS; ++s) {
                    const int pos = s + n;
                    if (pos < S_TAPS) {
                        conv_c[s] = old_v[pos];
                    } else {
                        const int64_t r = (int64_t)lp.get(pos - S_TAPS);
                        conv_c[s] = RX_e[r * ldx + c];
                    }
                }
            }
        }
    }
}

template <int KH, int BV, int S_TAPS>
void launch_gdp_commit_multi_one(
    Ptr8<const __nv_bfloat16> ry, Ptr8<const float> rg, Ptr8<const float> rb,
    Ptr8<const __nv_bfloat16> rx, Ptr8<float> S, Ptr8<__nv_bfloat16> conv,
    Int8 n_arr, Path8x32 paths,
    int64_t ldy, int64_t stride_rg, int64_t stride_rb, int64_t ldx, int64_t stride_cc,
    int H, int DV, int C, int E, int q_dim, int k_dim, cudaStream_t st
) {
    const int s_blocks = H * (DV / BV);
    const int c_blocks = (C + 1023) / 1024;
    gdp_commit_fused_multi_kernel<KH, BV, S_TAPS><<<dim3(s_blocks + c_blocks, E), dim3(128), 0, st>>>(
        ry, rg, rb, rx, S, conv, n_arr, paths,
        ldy, stride_rg, stride_rb, ldx, stride_cc,
        H, DV, C, q_dim, k_dim, s_blocks
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gdp_commit_fused_multi_kernel launch failed: ", cudaGetErrorString(err));
}

template <int KH, int BV>
void dispatch_commit_indexed_staps(
    int S_taps, const __nv_bfloat16* ry, const float* rg, const float* rb, const __nv_bfloat16* rx,
    const int64_t* idx, float* S, __nv_bfloat16* conv,
    int64_t ldy, int64_t stride_rg, int64_t stride_rb, int64_t ldx, int64_t stride_cc,
    int H, int DV, int C, int q_dim, int k_dim, int n, cudaStream_t st
) {
    switch (S_taps) {
        case 1: launch_gdp_commit_indexed<KH, BV, 1>(ry, rg, rb, rx, idx, S, conv, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, n, st); break;
        case 2: launch_gdp_commit_indexed<KH, BV, 2>(ry, rg, rb, rx, idx, S, conv, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, n, st); break;
        case 3: launch_gdp_commit_indexed<KH, BV, 3>(ry, rg, rb, rx, idx, S, conv, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, n, st); break;
        case 4: launch_gdp_commit_indexed<KH, BV, 4>(ry, rg, rb, rx, idx, S, conv, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, n, st); break;
        default: TORCH_CHECK(false, "gdp_commit_indexed_cuda supports S_taps in 1..4, got ", S_taps);
    }
}

template <int KH, int BV>
void dispatch_commit_multi_staps(
    int S_taps, Ptr8<const __nv_bfloat16> ry, Ptr8<const float> rg, Ptr8<const float> rb,
    Ptr8<const __nv_bfloat16> rx, Ptr8<float> S, Ptr8<__nv_bfloat16> conv,
    Int8 n_arr, Path8x32 paths,
    int64_t ldy, int64_t stride_rg, int64_t stride_rb, int64_t ldx, int64_t stride_cc,
    int H, int DV, int C, int E, int q_dim, int k_dim, cudaStream_t st
) {
    switch (S_taps) {
        case 1: launch_gdp_commit_multi_one<KH, BV, 1>(ry, rg, rb, rx, S, conv, n_arr, paths, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, E, q_dim, k_dim, st); break;
        case 2: launch_gdp_commit_multi_one<KH, BV, 2>(ry, rg, rb, rx, S, conv, n_arr, paths, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, E, q_dim, k_dim, st); break;
        case 3: launch_gdp_commit_multi_one<KH, BV, 3>(ry, rg, rb, rx, S, conv, n_arr, paths, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, E, q_dim, k_dim, st); break;
        case 4: launch_gdp_commit_multi_one<KH, BV, 4>(ry, rg, rb, rx, S, conv, n_arr, paths, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, E, q_dim, k_dim, st); break;
        default: TORCH_CHECK(false, "gdp_commit_layers_multi_cuda supports S_taps in 1..4, got ", S_taps);
    }
}

}  // namespace

void gdp_conv_silu_multi_cuda(
    torch::Tensor x_all,
    torch::Tensor wc,
    std::vector<torch::Tensor> states,
    std::vector<torch::Tensor> srcs,
    std::vector<torch::Tensor> out_ys,
    std::vector<torch::Tensor> out_xs,
    int64_t M,
    bool save_x,
    bool shift
) {
    const int E = (int)states.size();
    TORCH_CHECK(E >= 1 && E <= 8, "gdp_conv_silu_multi_cuda requires 1 <= E <= 8, got ", E);
    if (M <= 0) return;

    const at::cuda::OptionalCUDAGuard guard(x_all.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x_all.is_cuda() && x_all.dtype() == torch::kBFloat16 && x_all.stride(1) == 1,
                "x_all must be CUDA bf16 with unit inner stride");
    TORCH_CHECK(wc.is_cuda() && wc.dtype() == torch::kBFloat16 && wc.is_contiguous(),
                "wc must be contiguous CUDA bf16 [C, S_taps + 1]");
    const int C = (int)wc.size(0);
    const int S_taps = (int)wc.size(1) - 1;
    TORCH_CHECK(S_taps >= 1 && S_taps <= 4, "gdp_conv_silu_multi_cuda supports S_taps in 1..4, got ", S_taps);

    const int64_t ldx = x_all.stride(0);
    const int64_t stride_wc_c = wc.stride(0);
    const int64_t stride_st_c = states[0].stride(1);
    const int64_t stride_src_m = srcs[0].stride(0);
    const int64_t ldy = out_ys[0].stride(0);
    const int64_t ldox = save_x ? out_xs[0].stride(0) : ldy;

    Ptr8<__nv_bfloat16> st_ptrs{};
    Ptr8<const int32_t> src_ptrs{};
    Ptr8<__nv_bfloat16> oy_ptrs{};
    Ptr8<__nv_bfloat16> ox_ptrs{};
    for (int e = 0; e < E; ++e) {
        TORCH_CHECK(states[e].is_cuda() && states[e].dtype() == torch::kBFloat16 && states[e].stride(2) == 1 && states[e].stride(1) == stride_st_c,
                    "conv state layout mismatch");
        TORCH_CHECK(srcs[e].is_cuda() && srcs[e].dtype() == torch::kInt32 && srcs[e].stride(1) == 1 && srcs[e].stride(0) == stride_src_m,
                    "src layout mismatch");
        TORCH_CHECK(out_ys[e].is_cuda() && out_ys[e].dtype() == torch::kBFloat16 && out_ys[e].stride(1) == 1 && out_ys[e].stride(0) == ldy,
                    "out_y layout mismatch");
        st_ptrs.set(e, reinterpret_cast<__nv_bfloat16*>(states[e].data_ptr<at::BFloat16>()));
        src_ptrs.set(e, srcs[e].data_ptr<int32_t>());
        oy_ptrs.set(e, reinterpret_cast<__nv_bfloat16*>(out_ys[e].data_ptr<at::BFloat16>()));
        if (save_x) {
            TORCH_CHECK(out_xs[e].is_cuda() && out_xs[e].dtype() == torch::kBFloat16 && out_xs[e].stride(1) == 1 && out_xs[e].stride(0) == ldox,
                        "out_x layout mismatch");
            ox_ptrs.set(e, reinterpret_cast<__nv_bfloat16*>(out_xs[e].data_ptr<at::BFloat16>()));
        }
    }

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_all.data_ptr<at::BFloat16>());
    const auto* wc_ptr = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>());
    switch (S_taps) {
        case 1: launch_gdp_conv_multi<1>(x_ptr, wc_ptr, st_ptrs, src_ptrs, oy_ptrs, ox_ptrs, ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, (int)M, C, E, save_x, shift, st); break;
        case 2: launch_gdp_conv_multi<2>(x_ptr, wc_ptr, st_ptrs, src_ptrs, oy_ptrs, ox_ptrs, ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, (int)M, C, E, save_x, shift, st); break;
        case 3: launch_gdp_conv_multi<3>(x_ptr, wc_ptr, st_ptrs, src_ptrs, oy_ptrs, ox_ptrs, ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, (int)M, C, E, save_x, shift, st); break;
        case 4: launch_gdp_conv_multi<4>(x_ptr, wc_ptr, st_ptrs, src_ptrs, oy_ptrs, ox_ptrs, ldx, stride_st_c, stride_wc_c, stride_src_m, ldy, ldox, (int)M, C, E, save_x, shift, st); break;
    }
}

void gdp_rows_multi_cuda(
    std::vector<torch::Tensor> ys,
    torch::Tensor g_all,
    torch::Tensor beta_all,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> tiles,
    std::vector<torch::Tensor> ctls,
    std::vector<torch::Tensor> rec_gs,
    std::vector<torch::Tensor> rec_bs,
    torch::Tensor out_all,
    int64_t M,
    int64_t num_householder,
    bool save_gb,
    bool write_final
) {
    const int E = (int)ys.size();
    TORCH_CHECK(E >= 1 && E <= 8, "gdp_rows_multi_cuda requires 1 <= E <= 8, got ", E);
    if (M <= 0) return;

    const at::cuda::OptionalCUDAGuard guard(g_all.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)Ss[0].size(1);
    const int DV = (int)Ss[0].size(2);
    const int Dk = (int)Ss[0].size(3);
    const int KH = (int)num_householder;
    TORCH_CHECK(Dk == DK, "gdp_rows_multi_cuda requires DK == 128, got ", Dk);
    TORCH_CHECK(KH >= 1 && KH <= 4, "gdp_rows_multi_cuda supports KH in 1..4, got ", KH);
    TORCH_CHECK((DV % 8) == 0, "gdp_rows_multi_cuda requires DV % 8 == 0, got ", DV);
    TORCH_CHECK(g_all.is_cuda() && g_all.dtype() == torch::kFloat32 && g_all.is_contiguous(), "g_all must be contiguous fp32");
    TORCH_CHECK(beta_all.is_cuda() && beta_all.dtype() == torch::kFloat32 && beta_all.is_contiguous(), "beta_all must be contiguous fp32");
    TORCH_CHECK(out_all.is_cuda() && out_all.dtype() == torch::kBFloat16 && out_all.is_contiguous(), "out_all must be contiguous bf16");

    const int64_t ldy = ys[0].stride(0);
    TORCH_CHECK((ldy % 4) == 0, "y stride(0) must be divisible by 4");
    const int64_t stride_rg = save_gb ? rec_gs[0].stride(0) : 0;
    const int64_t stride_rb = save_gb ? (rec_bs[0].dim() == 3 ? rec_bs[0].stride(0) : rec_bs[0].stride(0)) : 0;

    Ptr8<const __nv_bfloat16> y_ptrs{};
    Ptr8<float> s_ptrs{};
    Ptr8<float> t_ptrs{};
    Ptr8<const int32_t> ctl_ptrs{};
    Ptr8<float> rg_ptrs{};
    Ptr8<float> rb_ptrs{};
    for (int e = 0; e < E; ++e) {
        TORCH_CHECK(ys[e].is_cuda() && ys[e].dtype() == torch::kBFloat16 && ys[e].stride(1) == 1 && ys[e].stride(0) == ldy, "y layout mismatch");
        TORCH_CHECK(Ss[e].is_cuda() && Ss[e].dtype() == torch::kFloat32 && Ss[e].is_contiguous(), "S must be contiguous fp32");
        TORCH_CHECK(tiles[e].is_cuda() && tiles[e].dtype() == torch::kFloat32 && tiles[e].is_contiguous(), "tiles must be contiguous fp32");
        TORCH_CHECK(ctls[e].is_cuda() && ctls[e].dtype() == torch::kInt32 && ctls[e].is_contiguous(), "ctl must be contiguous int32");
        y_ptrs.set(e, reinterpret_cast<const __nv_bfloat16*>(ys[e].data_ptr<at::BFloat16>()));
        s_ptrs.set(e, Ss[e].data_ptr<float>());
        t_ptrs.set(e, tiles[e].data_ptr<float>());
        ctl_ptrs.set(e, ctls[e].data_ptr<int32_t>());
        if (save_gb) {
            TORCH_CHECK(rec_gs[e].is_cuda() && rec_gs[e].dtype() == torch::kFloat32 && rec_gs[e].stride(0) == stride_rg && rec_gs[e].stride(1) == 1, "rec_g layout mismatch");
            TORCH_CHECK(rec_bs[e].is_cuda() && rec_bs[e].dtype() == torch::kFloat32 && rec_bs[e].is_contiguous() && rec_bs[e].stride(0) == stride_rb, "rec_b layout mismatch");
            rg_ptrs.set(e, rec_gs[e].data_ptr<float>());
            rb_ptrs.set(e, rec_bs[e].data_ptr<float>());
        }
    }

    const int q_dim = H * DK;
    const int k_dim = H * KH * DK;
    const float* g_ptr = g_all.data_ptr<float>();
    const float* b_ptr = beta_all.data_ptr<float>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out_all.data_ptr<at::BFloat16>());

    if ((DV % 16) == 0) {
        switch (KH) {
            case 1: launch_gdp_rows_multi<1, 16>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
            case 2: launch_gdp_rows_multi<2, 16>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
            case 3: launch_gdp_rows_multi<3, 16>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
            case 4: launch_gdp_rows_multi<4, 16>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
        }
    } else {
        switch (KH) {
            case 1: launch_gdp_rows_multi<1, 8>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
            case 2: launch_gdp_rows_multi<2, 8>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
            case 3: launch_gdp_rows_multi<3, 8>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
            case 4: launch_gdp_rows_multi<4, 8>(y_ptrs, g_ptr, b_ptr, s_ptrs, t_ptrs, ctl_ptrs, rg_ptrs, rb_ptrs, o_ptr, ldy, stride_rg, stride_rb, (int)M, H, DV, E, q_dim, k_dim, save_gb, write_final, st); break;
        }
    }
}

void gdp_commit_indexed_cuda(
    torch::Tensor rec_y,
    torch::Tensor rec_g,
    torch::Tensor rec_b,
    torch::Tensor rec_x,
    torch::Tensor idx,
    torch::Tensor S,
    torch::Tensor conv_st,
    int64_t num_householder,
    int64_t n
) {
    if (n <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(S.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)S.size(1);
    const int DV = (int)S.size(2);
    const int Dk = (int)S.size(3);
    const int KH = (int)num_householder;
    const int C = (int)conv_st.size(1);
    const int S_taps = (int)conv_st.size(2);
    TORCH_CHECK(Dk == DK && KH >= 1 && KH <= 4 && (DV % 8) == 0 && S_taps >= 1 && S_taps <= 4,
                "gdp_commit_indexed_cuda unsupported geometry");
    TORCH_CHECK(rec_y.is_cuda() && rec_y.dtype() == torch::kBFloat16 && rec_y.stride(1) == 1 && (rec_y.stride(0) % 4) == 0, "rec_y layout mismatch");
    TORCH_CHECK(rec_x.is_cuda() && rec_x.dtype() == torch::kBFloat16 && rec_x.stride(1) == 1, "rec_x layout mismatch");
    TORCH_CHECK(rec_g.is_cuda() && rec_g.dtype() == torch::kFloat32 && rec_g.stride(1) == 1, "rec_g layout mismatch");
    TORCH_CHECK(rec_b.is_cuda() && rec_b.dtype() == torch::kFloat32 && rec_b.is_contiguous(), "rec_b must be contiguous fp32");
    TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt64 && idx.is_contiguous(), "idx must be contiguous int64");
    TORCH_CHECK(S.is_cuda() && S.dtype() == torch::kFloat32 && S.is_contiguous(), "S must be contiguous fp32");
    TORCH_CHECK(conv_st.is_cuda() && conv_st.dtype() == torch::kBFloat16 && conv_st.stride(2) == 1, "conv_st layout mismatch");

    const auto* ry = reinterpret_cast<const __nv_bfloat16*>(rec_y.data_ptr<at::BFloat16>());
    const float* rg = rec_g.data_ptr<float>();
    const float* rb = rec_b.data_ptr<float>();
    const auto* rx = reinterpret_cast<const __nv_bfloat16*>(rec_x.data_ptr<at::BFloat16>());
    const int64_t* idx_p = idx.data_ptr<int64_t>();
    float* s_p = S.data_ptr<float>();
    auto* c_p = reinterpret_cast<__nv_bfloat16*>(conv_st.data_ptr<at::BFloat16>());

    const int64_t ldy = rec_y.stride(0);
    const int64_t stride_rg = rec_g.stride(0);
    const int64_t stride_rb = rec_b.stride(0);
    const int64_t ldx = rec_x.stride(0);
    const int64_t stride_cc = conv_st.stride(1);
    const int q_dim = H * DK;
    const int k_dim = H * KH * DK;

    if ((DV % 16) == 0) {
        switch (KH) {
            case 1: dispatch_commit_indexed_staps<1, 16>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
            case 2: dispatch_commit_indexed_staps<2, 16>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
            case 3: dispatch_commit_indexed_staps<3, 16>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
            case 4: dispatch_commit_indexed_staps<4, 16>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
        }
    } else {
        switch (KH) {
            case 1: dispatch_commit_indexed_staps<1, 8>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
            case 2: dispatch_commit_indexed_staps<2, 8>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
            case 3: dispatch_commit_indexed_staps<3, 8>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
            case 4: dispatch_commit_indexed_staps<4, 8>(S_taps, ry, rg, rb, rx, idx_p, s_p, c_p, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, q_dim, k_dim, (int)n, st); break;
        }
    }
}

void gdp_commit_layers_multi_cuda(
    std::vector<torch::Tensor> rec_ys,
    std::vector<torch::Tensor> rec_gs,
    std::vector<torch::Tensor> rec_bs,
    std::vector<torch::Tensor> rec_xs,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> convs,
    std::vector<std::vector<int64_t>> paths,
    int64_t L,
    int64_t E,
    int64_t num_householder
) {
    TORCH_CHECK(L >= 1 && E >= 1 && E <= 8, "gdp_commit_layers_multi_cuda requires L >= 1 and 1 <= E <= 8");
    TORCH_CHECK((int64_t)rec_ys.size() == L * E && (int64_t)Ss.size() == L * E && (int64_t)convs.size() == L * E,
                "tensor vector length must equal L * E");
    TORCH_CHECK((int64_t)paths.size() == E, "paths length must equal E");

    Int8 n_arr{};
    Path8x32 p_arr{};
    bool any_active = false;
    for (int e = 0; e < (int)E; ++e) {
        const int ne = (int)paths[e].size();
        TORCH_CHECK(ne >= 0 && ne <= 32, "path length must be <= 32");
        n_arr.set(e, ne);
        if (ne > 0) any_active = true;
        for (int i = 0; i < ne; ++i) {
            const int64_t r = paths[e][i];
            TORCH_CHECK(r >= 0 && r < 256, "path row index out of uint8 range");
            p_arr.set(e, i, (uint8_t)r);
        }
    }
    if (!any_active) return;

    const at::cuda::OptionalCUDAGuard guard(Ss[0].device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)Ss[0].size(1);
    const int DV = (int)Ss[0].size(2);
    const int Dk = (int)Ss[0].size(3);
    const int KH = (int)num_householder;
    const int C = (int)convs[0].size(1);
    const int S_taps = (int)convs[0].size(2);
    TORCH_CHECK(Dk == DK && KH >= 1 && KH <= 4 && (DV % 8) == 0 && S_taps >= 1 && S_taps <= 4,
                "gdp_commit_layers_multi_cuda unsupported geometry");

    const int64_t ldy = rec_ys[0].stride(0);
    const int64_t stride_rg = rec_gs[0].stride(0);
    const int64_t stride_rb = rec_bs[0].stride(0);
    const int64_t ldx = rec_xs[0].stride(0);
    const int64_t stride_cc = convs[0].stride(1);
    const int q_dim = H * DK;
    const int k_dim = H * KH * DK;

    for (int l = 0; l < (int)L; ++l) {
        Ptr8<const __nv_bfloat16> ry_p{};
        Ptr8<const float> rg_p{};
        Ptr8<const float> rb_p{};
        Ptr8<const __nv_bfloat16> rx_p{};
        Ptr8<float> s_p{};
        Ptr8<__nv_bfloat16> c_p{};
        const int base = l * (int)E;
        for (int e = 0; e < (int)E; ++e) {
            const int idx = base + e;
            ry_p.set(e, reinterpret_cast<const __nv_bfloat16*>(rec_ys[idx].data_ptr<at::BFloat16>()));
            rg_p.set(e, rec_gs[idx].data_ptr<float>());
            rb_p.set(e, rec_bs[idx].data_ptr<float>());
            rx_p.set(e, reinterpret_cast<const __nv_bfloat16*>(rec_xs[idx].data_ptr<at::BFloat16>()));
            s_p.set(e, Ss[idx].data_ptr<float>());
            c_p.set(e, reinterpret_cast<__nv_bfloat16*>(convs[idx].data_ptr<at::BFloat16>()));
        }
        if ((DV % 16) == 0) {
            switch (KH) {
                case 1: dispatch_commit_multi_staps<1, 16>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
                case 2: dispatch_commit_multi_staps<2, 16>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
                case 3: dispatch_commit_multi_staps<3, 16>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
                case 4: dispatch_commit_multi_staps<4, 16>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
            }
        } else {
            switch (KH) {
                case 1: dispatch_commit_multi_staps<1, 8>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
                case 2: dispatch_commit_multi_staps<2, 8>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
                case 3: dispatch_commit_multi_staps<3, 8>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
                case 4: dispatch_commit_multi_staps<4, 8>(S_taps, ry_p, rg_p, rb_p, rx_p, s_p, c_p, n_arr, p_arr, ldy, stride_rg, stride_rb, ldx, stride_cc, H, DV, C, (int)E, q_dim, k_dim, st); break;
            }
        }
    }
}
