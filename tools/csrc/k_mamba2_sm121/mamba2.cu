// ---------------------------------------------------------------------------------------------
// SM121a Mamba-2 selective state-space kernels for Cascade-3:
//   1. `mamba2_conv_dyn_multi_cuda`: 1-launch packed Ptr8 causal conv1d + bias + SiLU + FP32 dt
//      across E=1..8 lanes (in-place register-snapshot conv_state shift or verify record capture).
//   2. `mamba2_ssm_walk_multi_cuda`: persistent register-resident FP32 selective SSM walk
//      (N=128 in registers, BD=16/8, grid=(H, D/BD, E), 0-bit row-invariant across M=1..64).
//   3. `mamba2_commit_layers_multi_cuda`: TRUE 1-launch multi-layer (L<=32) x multi-lane (E<=8)
//      fused S + conv_state commit via by-value M2Layers32/Ptr8/Int8/Path8x32 (0-bit identical
//      to verify) + `mamba2_commit_indexed_cuda` for CUDA-Graph-safe single-lane commit.
//   4. Chunked SSD prefill CUDA kernels (fused tiled conv+bias+SiLU+dt+tail zeroing, FP32 chunk
//      prefix decay prep, zero-repeat_interleave masked CB, persistent FP32 state scan, epilogue).
//   5. `mamba2_gated_rmsnorm_cuda`: dedicated 512-ch grouped gate-before-RMSNorm (2 elems/thread
//      in FP32 registers, zero-copy strided `z` reads, M=1..64 bitwise invariant).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <math.h>
#include <stdint.h>
#include <vector>

namespace {

constexpr int M2_N = 128;

// ---------------------------------------------------------------------------
// By-value multi-lane / multi-layer kernel parameter structs (zero H2D tables)
// ---------------------------------------------------------------------------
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

struct M2LayerPtr8 {
    Ptr8<const __nv_bfloat16> ry;
    Ptr8<const float> rdt;
    Ptr8<const __nv_bfloat16> rx;
    Ptr8<float> s;
    Ptr8<__nv_bfloat16> conv;
    const float* A;
};

constexpr int M2_MAX_COMMIT_LAYERS = 32;

struct M2Layers32 {
    M2LayerPtr8 item[M2_MAX_COMMIT_LAYERS];
};

static_assert(sizeof(M2Layers32) <= 16384, "M2Layers32 must fit within 16 KiB parameter budget");

// ---------------------------------------------------------------------------
// Device math & load helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float m2_silu(float x) {
    return x * (1.0f / (1.0f + ::expf(-x)));
}

__device__ __forceinline__ float m2_softplus_clamp(float x, float dt_min, float dt_max, int clamp_flags) {
    float dt = (x > 20.0f) ? x : ::log1pf(::expf(x));
    if ((clamp_flags & 1) && dt < dt_min) dt = dt_min;
    if ((clamp_flags & 2) && dt > dt_max) dt = dt_max;
    return dt;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int K>
__device__ __forceinline__ void warp_sum_vec(float (&v)[K]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < K; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
    }
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* __restrict__ ptr, float (&dst)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    dst[0] = fa.x; dst[1] = fa.y; dst[2] = fb.x; dst[3] = fb.y;
}

__device__ __forceinline__ uint2 pack_f4_to_bf16x4(float a, float b, float c, float d) {
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(c, d);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    return out;
}

__device__ __forceinline__ uint4 pack_f8_to_bf16x8(const float4& a, const float4& b) {
    const uint2 lo = pack_f4_to_bf16x4(a.x, a.y, a.z, a.w);
    const uint2 hi = pack_f4_to_bf16x4(b.x, b.y, b.z, b.w);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float4& a, float4& b) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ void load_bf16_rows(const __nv_bfloat16* __restrict__ ptr, float (&dst)[4]) {
    load_bf16x4(ptr, dst);
}

__device__ __forceinline__ void load_bf16_rows(const __nv_bfloat16* __restrict__ ptr, float (&dst)[2]) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ptr));
    dst[0] = f.x; dst[1] = f.y;
}

// Exact shared selective SSM state update in registers (used identically by verify & commit -> 0-bit match!).
template <int ROWS_PER_WARP>
__device__ __forceinline__ void m2_state_update_regs(
    float (&s)[ROWS_PER_WARP][4],
    float (&xv)[ROWS_PER_WARP],
    const __nv_bfloat16* __restrict__ y_row,
    float dt_val,
    float A_val,
    int h,
    int g,
    int D,
    int I,
    int d0,
    int n_lane
) {
    const float dA = ::expf(dt_val * A_val);
    float bv[4];
    load_bf16x4(y_row + (int64_t)I + (int64_t)g * M2_N + n_lane, bv);

    const __nv_bfloat16* x_ptr = y_row + (int64_t)h * D + d0;
    load_bf16_rows(x_ptr, xv);

#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        const float dx = dt_val * xv[c];
        s[c][0] = fmaf(dx, bv[0], s[c][0] * dA);
        s[c][1] = fmaf(dx, bv[1], s[c][1] * dA);
        s[c][2] = fmaf(dx, bv[2], s[c][2] * dA);
        s[c][3] = fmaf(dx, bv[3], s[c][3] * dA);
    }
}

// ===========================================================================
// Kernel 1: Multi-lane causal conv1d + bias + SiLU + FP32 dt (1 launch)
// ===========================================================================

template <int S_TAPS, bool SAVE_X>
__global__ void __launch_bounds__(256) mamba2_conv_dyn_noshift_multi_kernel(
    const __nv_bfloat16* __restrict__ XBC_all,
    const __nv_bfloat16* __restrict__ DT_RAW_all,
    const __nv_bfloat16* __restrict__ WC,
    const __nv_bfloat16* __restrict__ CB,
    const float* __restrict__ DT_BIAS,
    Ptr8<const __nv_bfloat16> ST_ptrs,
    Ptr8<const int32_t> SRC_ptrs,
    Ptr8<__nv_bfloat16> OY_ptrs,
    Ptr8<float> ODT_ptrs,
    Ptr8<__nv_bfloat16> OX_ptrs,
    int64_t ld_xbc,
    int64_t ld_dt_raw,
    int64_t stride_st_c,
    int64_t stride_wc_c,
    int64_t stride_src_m,
    int64_t ldy,
    int64_t ld_odt,
    int64_t ldox,
    int M,
    int C,
    int H,
    int c_blocks,
    float dt_min,
    float dt_max,
    int clamp_flags
) {
    // Grid: (M, c_blocks + 1, E). Last block along y computes FP32 dt for all H heads.
    const int row = (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int e = (int)blockIdx.z;

    if (by == c_blocks) {
        const __nv_bfloat16* dt_lane = DT_RAW_all + (int64_t)(e * M + row) * ld_dt_raw;
        float* odt_row = ODT_ptrs.get(e) + (int64_t)row * ld_odt;
        for (int h = (int)threadIdx.x; h < H; h += 256) {
            const float raw = b2f(dt_lane[h]);
            odt_row[h] = m2_softplus_clamp(raw + DT_BIAS[h], dt_min, dt_max, clamp_flags);
        }
        return;
    }

    const int c = by * 256 + (int)threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* x_lane = XBC_all + (int64_t)(e * M) * ld_xbc;
    const __nv_bfloat16* st_e = ST_ptrs.get(e);
    const int32_t* src_row = SRC_ptrs.get(e) + (int64_t)row * stride_src_m;
    const __nv_bfloat16* wc_c = WC + (int64_t)c * stride_wc_c;
    __nv_bfloat16* oy_e = OY_ptrs.get(e);
    __nv_bfloat16* ox_e = SAVE_X ? OX_ptrs.get(e) : nullptr;

    float acc = b2f(CB[c]);
#pragma unroll
    for (int j = 0; j < S_TAPS; ++j) {
        const int s_idx = src_row[j];
        const float w_j = b2f(wc_c[j]);
        const float v = (s_idx >= 0)
            ? b2f(x_lane[(int64_t)s_idx * ld_xbc + c])
            : b2f(st_e[(int64_t)c * stride_st_c + (-1 - s_idx)]);
        acc = fmaf(v, w_j, acc);
    }
    const __nv_bfloat16 x_raw = x_lane[(int64_t)row * ld_xbc + c];
    if constexpr (SAVE_X) {
        ox_e[(int64_t)row * ldox + c] = x_raw;
    }
    acc = fmaf(b2f(x_raw), b2f(wc_c[S_TAPS]), acc);
    oy_e[(int64_t)row * ldy + c] = __float2bfloat16_rn(m2_silu(acc));
}

template <int S_TAPS, bool SAVE_X>
__global__ void __launch_bounds__(256) mamba2_conv_dyn_shift_multi_kernel(
    const __nv_bfloat16* __restrict__ XBC_all,
    const __nv_bfloat16* __restrict__ DT_RAW_all,
    const __nv_bfloat16* __restrict__ WC,
    const __nv_bfloat16* __restrict__ CB,
    const float* __restrict__ DT_BIAS,
    Ptr8<__nv_bfloat16> ST_ptrs,
    Ptr8<const int32_t> SRC_ptrs,
    Ptr8<__nv_bfloat16> OY_ptrs,
    Ptr8<float> ODT_ptrs,
    Ptr8<__nv_bfloat16> OX_ptrs,
    int64_t ld_xbc,
    int64_t ld_dt_raw,
    int64_t stride_st_c,
    int64_t stride_wc_c,
    int64_t stride_src_m,
    int64_t ldy,
    int64_t ld_odt,
    int64_t ldox,
    int M,
    int C,
    int H,
    int c_blocks,
    float dt_min,
    float dt_max,
    int clamp_flags
) {
    // Grid: (c_blocks + 1, E). Single CTA per channel tile -> race-free in-place conv_state shift!
    const int bx = (int)blockIdx.x;
    const int e = (int)blockIdx.y;

    if (bx == c_blocks) {
        const __nv_bfloat16* dt_lane = DT_RAW_all + (int64_t)(e * M) * ld_dt_raw;
        float* odt_e = ODT_ptrs.get(e);
        const int tot = M * H;
        for (int idx = (int)threadIdx.x; idx < tot; idx += 256) {
            const int row = idx / H;
            const int h = idx - row * H;
            const float raw = b2f(dt_lane[(int64_t)row * ld_dt_raw + h]);
            odt_e[(int64_t)row * ld_odt + h] = m2_softplus_clamp(raw + DT_BIAS[h], dt_min, dt_max, clamp_flags);
        }
        return;
    }

    const int c = bx * 256 + (int)threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* x_lane = XBC_all + (int64_t)(e * M) * ld_xbc;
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
    const float cb_f = b2f(CB[c]);

    for (int row = 0; row < M; ++row) {
        const int32_t* src_row = src_e + (int64_t)row * stride_src_m;
        float acc = cb_f;
#pragma unroll
        for (int j = 0; j < S_TAPS; ++j) {
            const int s_idx = src_row[j];
            const float v = (s_idx >= 0) ? b2f(x_lane[(int64_t)s_idx * ld_xbc + c]) : st_f[-1 - s_idx];
            acc = fmaf(v, w_f[j], acc);
        }
        const __nv_bfloat16 x_raw = x_lane[(int64_t)row * ld_xbc + c];
        if constexpr (SAVE_X) {
            ox_e[(int64_t)row * ldox + c] = x_raw;
        }
        acc = fmaf(b2f(x_raw), w_f[S_TAPS], acc);
        oy_e[(int64_t)row * ldy + c] = __float2bfloat16_rn(m2_silu(acc));
    }

    // Shift state in place using register snapshot st_bf.
#pragma unroll
    for (int s = 0; s < S_TAPS; ++s) {
        const int pos = s + M;
        st_e[s] = (pos < S_TAPS) ? st_bf[pos] : x_lane[(int64_t)(pos - S_TAPS) * ld_xbc + c];
    }
}

template <int S_TAPS>
void launch_m2_conv_dyn_multi(
    const __nv_bfloat16* xbc_all, const __nv_bfloat16* dt_raw_all,
    const __nv_bfloat16* wc, const __nv_bfloat16* cb, const float* dt_bias,
    Ptr8<__nv_bfloat16> st_ptrs, Ptr8<const int32_t> src_ptrs,
    Ptr8<__nv_bfloat16> oy_ptrs, Ptr8<float> odt_ptrs, Ptr8<__nv_bfloat16> ox_ptrs,
    int64_t ld_xbc, int64_t ld_dt_raw, int64_t stride_st_c, int64_t stride_wc_c,
    int64_t stride_src_m, int64_t ldy, int64_t ld_odt, int64_t ldox,
    int M, int C, int H, int E, float dt_min, float dt_max, int clamp_flags,
    bool save_x, bool write_shift, cudaStream_t st
) {
    const int c_blocks = (C + 255) / 256;
    if (write_shift) {
        dim3 grid(c_blocks + 1, E);
        if (save_x) {
            mamba2_conv_dyn_shift_multi_kernel<S_TAPS, true><<<grid, 256, 0, st>>>(
                xbc_all, dt_raw_all, wc, cb, dt_bias, st_ptrs, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs,
                ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox,
                M, C, H, c_blocks, dt_min, dt_max, clamp_flags
            );
        } else {
            mamba2_conv_dyn_shift_multi_kernel<S_TAPS, false><<<grid, 256, 0, st>>>(
                xbc_all, dt_raw_all, wc, cb, dt_bias, st_ptrs, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs,
                ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox,
                M, C, H, c_blocks, dt_min, dt_max, clamp_flags
            );
        }
    } else {
        Ptr8<const __nv_bfloat16> st_c{
            st_ptrs.p0, st_ptrs.p1, st_ptrs.p2, st_ptrs.p3,
            st_ptrs.p4, st_ptrs.p5, st_ptrs.p6, st_ptrs.p7
        };
        dim3 grid(M, c_blocks + 1, E);
        if (save_x) {
            mamba2_conv_dyn_noshift_multi_kernel<S_TAPS, true><<<grid, 256, 0, st>>>(
                xbc_all, dt_raw_all, wc, cb, dt_bias, st_c, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs,
                ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox,
                M, C, H, c_blocks, dt_min, dt_max, clamp_flags
            );
        } else {
            mamba2_conv_dyn_noshift_multi_kernel<S_TAPS, false><<<grid, 256, 0, st>>>(
                xbc_all, dt_raw_all, wc, cb, dt_bias, st_c, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs,
                ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox,
                M, C, H, c_blocks, dt_min, dt_max, clamp_flags
            );
        }
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_conv_dyn_multi launch failed: ", cudaGetErrorString(err));
}

// ===========================================================================
// Kernel 2: Persistent register-resident selective SSM walk (E=1..8 lanes)
// ===========================================================================

template <int BD, bool WRITE_FINAL>
__global__ void __launch_bounds__(128) mamba2_ssm_walk_multi_kernel(
    Ptr8<const __nv_bfloat16> Y_ptrs,
    Ptr8<const float> DT_ptrs,
    const float* __restrict__ A,
    const float* __restrict__ D_SKIP,
    Ptr8<float> S_ptrs,
    Ptr8<float> T_ptrs,
    Ptr8<const int32_t> CTL_ptrs,
    __nv_bfloat16* __restrict__ OUT_all,
    int64_t ldy,
    int64_t ld_dt,
    int64_t ld_out,
    int M,
    int H,
    int D,
    int G
) {
    constexpr int ROWS_PER_WARP = BD / 4;
    static_assert(BD == 8 || BD == 16, "BD must be 8 or 16");

    const int h = (int)blockIdx.x;
    const int db = (int)blockIdx.y;
    const int e = (int)blockIdx.z;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int d0 = db * BD + warp * ROWS_PER_WARP;
    const int n_lane = lane * 4;
    const int rep = H / G;
    const int g = h / rep;
    const int I = H * D;
    const int64_t c_grp_off = (int64_t)I + (int64_t)(G + g) * M2_N;

    const __nv_bfloat16* Y_e = Y_ptrs.get(e);
    const float* DT_e = DT_ptrs.get(e);
    float* S_e = S_ptrs.get(e);
    float* T_e = T_ptrs.get(e);
    const int32_t* ctl_e = CTL_ptrs.get(e);
    __nv_bfloat16* o_lane = OUT_all + (int64_t)(e * M) * ld_out;

    const float A_val = A[h];
    const float D_skip_val = D_SKIP[h];

    float s[ROWS_PER_WARP][4];
#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        s[c][0] = 0.0f; s[c][1] = 0.0f; s[c][2] = 0.0f; s[c][3] = 0.0f;
    }

    float* s_head = S_e + ((int64_t)h * D + d0) * M2_N;

    for (int m = 0; m < M; ++m) {
        const int ld = ctl_e[m * 2];
        const int sv = ctl_e[m * 2 + 1];

        if (ld == -2) {
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * M2_N + n_lane);
                s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
            }
        } else if (ld >= 0) {
            const float* t_head = T_e + (((int64_t)ld * H + h) * D + d0) * M2_N;
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                const float4 st = *reinterpret_cast<const float4*>(t_head + (int64_t)c * M2_N + n_lane);
                s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
            }
        }

        const __nv_bfloat16* y_row = Y_e + (int64_t)m * ldy;
        const float dt_val = DT_e[(int64_t)m * ld_dt + h];

        float xv[ROWS_PER_WARP];
        m2_state_update_regs<ROWS_PER_WARP>(s, xv, y_row, dt_val, A_val, h, g, D, I, d0, n_lane);

        float cv[4];
        load_bf16x4(y_row + c_grp_off + n_lane, cv);

        float out_r[ROWS_PER_WARP];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            out_r[c] = fmaf(s[c][0], cv[0], fmaf(s[c][1], cv[1], fmaf(s[c][2], cv[2], s[c][3] * cv[3])));
        }
        warp_sum_vec(out_r);

        if (lane == 0) {
            __nv_bfloat16* o_dst = o_lane + (int64_t)m * ld_out + (int64_t)h * D + d0;
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                o_dst[c] = __float2bfloat16_rn(fmaf(D_skip_val, xv[c], out_r[c]));
            }
        }

        if (sv >= 0) {
            float* t_head = T_e + (((int64_t)sv * H + h) * D + d0) * M2_N;
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                *reinterpret_cast<float4*>(t_head + (int64_t)c * M2_N + n_lane) =
                    make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
            }
        }
    }

    if constexpr (WRITE_FINAL) {
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            *reinterpret_cast<float4*>(s_head + (int64_t)c * M2_N + n_lane) =
                make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        }
    }
}

template <int BD>
void launch_m2_ssm_walk_multi(
    Ptr8<const __nv_bfloat16> y_ptrs, Ptr8<const float> dt_ptrs,
    const float* A, const float* d_skip,
    Ptr8<float> s_ptrs, Ptr8<float> t_ptrs, Ptr8<const int32_t> ctl_ptrs,
    __nv_bfloat16* out_all, int64_t ldy, int64_t ld_dt, int64_t ld_out,
    int M, int H, int D, int G, int E, bool write_final, cudaStream_t st
) {
    dim3 grid(H, D / BD, E);
    dim3 block(128);
    if (write_final) {
        mamba2_ssm_walk_multi_kernel<BD, true><<<grid, block, 0, st>>>(
            y_ptrs, dt_ptrs, A, d_skip, s_ptrs, t_ptrs, ctl_ptrs, out_all,
            ldy, ld_dt, ld_out, M, H, D, G
        );
    } else {
        mamba2_ssm_walk_multi_kernel<BD, false><<<grid, block, 0, st>>>(
            y_ptrs, dt_ptrs, A, d_skip, s_ptrs, t_ptrs, ctl_ptrs, out_all,
            ldy, ld_dt, ld_out, M, H, D, G
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssm_walk_multi launch failed: ", cudaGetErrorString(err));
}

// ===========================================================================
// Kernel 3A: Single-lane CUDA-Graph-safe indexed commit (S + conv in 1 launch)
// ===========================================================================

template <int BD, int S_TAPS>
__global__ void __launch_bounds__(128) mamba2_commit_indexed_kernel(
    const __nv_bfloat16* __restrict__ RX,
    const __nv_bfloat16* __restrict__ RY,
    const float* __restrict__ RDT,
    const int64_t* __restrict__ IDX,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ CONV,
    const float* __restrict__ A,
    int64_t ldx,
    int64_t ldy,
    int64_t ld_dt,
    int64_t stride_cc,
    int H,
    int D,
    int G,
    int C,
    int s_blocks,
    int n,
    int n_tok
) {
    constexpr int ROWS_PER_WARP = BD / 4;
    const int bx = (int)blockIdx.x;
    if (bx < s_blocks) {
        const int d_blocks = D / BD;
        const int h = bx / d_blocks;
        const int db = bx - h * d_blocks;
        const int warp = (int)threadIdx.x >> 5;
        const int lane = (int)threadIdx.x & 31;
        const int d0 = db * BD + warp * ROWS_PER_WARP;
        const int n_lane = lane * 4;
        const int rep = H / G;
        const int g = h / rep;
        const int I = H * D;
        const float A_val = A[h];

        float* s_head = S + ((int64_t)h * D + d0) * M2_N;
        float s[ROWS_PER_WARP][4];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * M2_N + n_lane);
            s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
        }

        float xv[ROWS_PER_WARP];
        for (int i = 0; i < n; ++i) {
            const int64_t r = IDX[i];
            if (r < 0 || r >= (int64_t)n_tok) continue;
            const __nv_bfloat16* y_row = RY + r * ldy;
            const float dt_val = RDT[r * ld_dt + h];
            m2_state_update_regs<ROWS_PER_WARP>(s, xv, y_row, dt_val, A_val, h, g, D, I, d0, n_lane);
        }

#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            *reinterpret_cast<float4*>(s_head + (int64_t)c * M2_N + n_lane) =
                make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        }
    } else {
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
                    if (pos < S_TAPS) {
                        conv_c[s] = old_v[pos];
                    } else {
                        const int64_t r = idx_tail[s];
                        if (r >= 0 && r < (int64_t)n_tok) {
                            conv_c[s] = RX[r * ldx + c];
                        }
                    }
                }
            }
        }
    }
}

template <int BD, int S_TAPS>
void launch_m2_commit_indexed(
    const __nv_bfloat16* rx, const __nv_bfloat16* ry, const float* rdt, const int64_t* idx,
    float* S, __nv_bfloat16* conv, const float* A,
    int64_t ldx, int64_t ldy, int64_t ld_dt, int64_t stride_cc,
    int H, int D, int G, int C, int n, int n_tok, cudaStream_t st
) {
    const int s_blocks = H * (D / BD);
    const int c_blocks = (C + 1023) / 1024;
    mamba2_commit_indexed_kernel<BD, S_TAPS><<<dim3(s_blocks + c_blocks), dim3(128), 0, st>>>(
        rx, ry, rdt, idx, S, conv, A, ldx, ldy, ld_dt, stride_cc, H, D, G, C, s_blocks, n, n_tok
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_commit_indexed launch failed: ", cudaGetErrorString(err));
}

// ===========================================================================
// Kernel 3B: TRUE 1-launch multi-layer (L<=32) x multi-lane (E<=8) commit!
// ===========================================================================

template <int BD, int S_TAPS>
__global__ void __launch_bounds__(128) mamba2_commit_layers_multi_kernel(
    M2Layers32 layers,
    Int8 n_arr,
    Path8x32 paths,
    int64_t ldy,
    int64_t ld_dt,
    int64_t ldx,
    int64_t stride_cc,
    int H,
    int D,
    int G,
    int C,
    int s_blocks,
    Int8 n_tok_arr
) {
    // Grid: (s_blocks + c_blocks, L_chunk, E), Block: (128).
    constexpr int ROWS_PER_WARP = BD / 4;
    const int bx = (int)blockIdx.x;
    const int l = (int)blockIdx.y;
    const int e = (int)blockIdx.z;

    const int n = n_arr.get(e);
    if (n <= 0) return;
    const int64_t n_tok = (int64_t)n_tok_arr.get(e);

    const LanePath32 lp = paths.get_lane(e);
    const M2LayerPtr8& ly = layers.item[l];

    if (bx < s_blocks) {
        const int d_blocks = D / BD;
        const int h = bx / d_blocks;
        const int db = bx - h * d_blocks;
        const int warp = (int)threadIdx.x >> 5;
        const int lane = (int)threadIdx.x & 31;
        const int d0 = db * BD + warp * ROWS_PER_WARP;
        const int n_lane = lane * 4;
        const int rep = H / G;
        const int g = h / rep;
        const int I = H * D;

        const __nv_bfloat16* RY_e = ly.ry.get(e);
        const float* RDT_e = ly.rdt.get(e);
        float* s_head = ly.s.get(e) + ((int64_t)h * D + d0) * M2_N;
        const float A_val = ly.A[h];

        float s[ROWS_PER_WARP][4];
#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * M2_N + n_lane);
            s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
        }

        float xv[ROWS_PER_WARP];
        for (int i = 0; i < n; ++i) {
            const int64_t r = (int64_t)lp.get(i);
            if (r < 0 || r >= n_tok) continue;
            const __nv_bfloat16* y_row = RY_e + r * ldy;
            const float dt_val = RDT_e[r * ld_dt + h];
            m2_state_update_regs<ROWS_PER_WARP>(s, xv, y_row, dt_val, A_val, h, g, D, I, d0, n_lane);
        }

#pragma unroll
        for (int c = 0; c < ROWS_PER_WARP; ++c) {
            *reinterpret_cast<float4*>(s_head + (int64_t)c * M2_N + n_lane) =
                make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        }
    } else {
        const int cb = bx - s_blocks;
        const int c_base = cb * 1024 + (int)threadIdx.x;
        const __nv_bfloat16* RX_e = ly.rx.get(e);
        __nv_bfloat16* CONV_e = ly.conv.get(e);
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
                        if (r >= 0 && r < n_tok) {
                            conv_c[s] = RX_e[r * ldx + c];
                        }
                    }
                }
            }
        }
    }
}

template <int BD, int S_TAPS>
void launch_m2_commit_layers_multi(
    const M2Layers32& layers, Int8 n_arr, Path8x32 paths,
    int64_t ldy, int64_t ld_dt, int64_t ldx, int64_t stride_cc,
    int H, int D, int G, int C, int L_chunk, int E, Int8 n_tok_arr, cudaStream_t st
) {
    const int s_blocks = H * (D / BD);
    const int c_blocks = (C + 1023) / 1024;
    dim3 grid(s_blocks + c_blocks, L_chunk, E);
    mamba2_commit_layers_multi_kernel<BD, S_TAPS><<<grid, dim3(128), 0, st>>>(
        layers, n_arr, paths, ldy, ld_dt, ldx, stride_cc, H, D, G, C, s_blocks, n_tok_arr
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_commit_layers_multi launch failed: ", cudaGetErrorString(err));
}

// ===========================================================================
// Kernel 4: Chunked SSD prefill kernels (conv+dt, prep, pack_bc, mask_cb, scan, epilogue)
// ===========================================================================

template <int S_TAPS, int BT, bool BC_BF16>
__global__ void __launch_bounds__(256) mamba2_chunk_conv_dyn_kernel(
    const __nv_bfloat16* __restrict__ XBC_RAW,
    const __nv_bfloat16* __restrict__ DT_RAW,
    const __nv_bfloat16* __restrict__ CONV_ST,
    const __nv_bfloat16* __restrict__ WC,
    const __nv_bfloat16* __restrict__ CB,
    const float* __restrict__ DT_BIAS,
    __nv_bfloat16* __restrict__ X_OUT,
    void* __restrict__ B_PACK_void,
    void* __restrict__ C_PACK_void,
    float* __restrict__ DT_OUT,
    int64_t ld_xbc,
    int64_t ld_dt_raw,
    int64_t stride_st_c,
    int64_t stride_wc_c,
    int T,
    int T_pad,
    int H,
    int I,
    int GN,
    int N,
    int G,
    int CD,
    int Q,
    int c_blocks,
    float dt_min,
    float dt_max,
    int clamp_flags
) {
    const int t0 = (int)blockIdx.x * BT;
    const int by = (int)blockIdx.y;

    if (by == c_blocks) {
        if (t0 >= T) return;
        for (int dt_i = 0; dt_i < BT; ++dt_i) {
            const int t = t0 + dt_i;
            if (t >= T) break;
            const __nv_bfloat16* dt_row = DT_RAW + (int64_t)t * ld_dt_raw;
            float* dst = DT_OUT + (int64_t)t * H;
            for (int h = (int)threadIdx.x; h < H; h += 256) {
                dst[h] = m2_softplus_clamp(b2f(dt_row[h]) + DT_BIAS[h], dt_min, dt_max, clamp_flags);
            }
        }
        return;
    }

    const int c = by * 256 + (int)threadIdx.x;
    if (c >= CD) return;

    if (t0 >= T) {
        // Tail padding zone [T, T_pad): zero-pad B_pack and C_pack strictly.
        if (c < I) return;
        const bool is_b = (c < I + GN);
        const int off = is_b ? (c - I) : (c - I - GN);
        const int g = off / N;
        const int nn = off - g * N;
        void* dst_pack = is_b ? B_PACK_void : C_PACK_void;
        for (int dt_i = 0; dt_i < BT; ++dt_i) {
            const int t = t0 + dt_i;
            if (t >= T_pad) break;
            const int cc = t / Q;
            const int qq = t - cc * Q;
            const int64_t dst_idx = (((int64_t)cc * G + g) * Q + qq) * N + nn;
            if constexpr (BC_BF16) {
                reinterpret_cast<__nv_bfloat16*>(dst_pack)[dst_idx] = __float2bfloat16_rn(0.0f);
            } else {
                reinterpret_cast<float*>(dst_pack)[dst_idx] = 0.0f;
            }
        }
        return;
    }

    const __nv_bfloat16* wc_c = WC + (int64_t)c * stride_wc_c;
    const __nv_bfloat16* st_c = CONV_ST + (int64_t)c * stride_st_c;
    float w_f[S_TAPS + 1];
    float h[S_TAPS > 0 ? S_TAPS : 1];
#pragma unroll
    for (int j = 0; j < S_TAPS; ++j) {
        w_f[j] = b2f(wc_c[j]);
        const int p = t0 - S_TAPS + j;
        h[j] = (p >= 0) ? b2f(XBC_RAW[(int64_t)p * ld_xbc + c]) : b2f(st_c[S_TAPS + p]);
    }
    w_f[S_TAPS] = b2f(wc_c[S_TAPS]);
    const float cb_f = b2f(CB[c]);

    const bool is_x = (c < I);
    const bool is_b = (!is_x && c < I + GN);
    const int bc_off = is_b ? (c - I) : (c - I - GN);
    const int bc_g = is_x ? 0 : (bc_off / N);
    const int bc_n = is_x ? 0 : (bc_off - bc_g * N);
    void* bc_dst = is_b ? B_PACK_void : C_PACK_void;

    for (int dt_i = 0; dt_i < BT; ++dt_i) {
        const int t = t0 + dt_i;
        if (t < T) {
            const float cur = b2f(XBC_RAW[(int64_t)t * ld_xbc + c]);
            float acc = cb_f;
#pragma unroll
            for (int j = 0; j < S_TAPS; ++j) acc = fmaf(h[j], w_f[j], acc);
            acc = fmaf(cur, w_f[S_TAPS], acc);
            const __nv_bfloat16 y_bf = __float2bfloat16_rn(m2_silu(acc));
            if (is_x) {
                X_OUT[(int64_t)t * I + c] = y_bf;
            } else {
                const int cc = t / Q;
                const int qq = t - cc * Q;
                const int64_t dst_idx = (((int64_t)cc * G + bc_g) * Q + qq) * N + bc_n;
                if constexpr (BC_BF16) {
                    reinterpret_cast<__nv_bfloat16*>(bc_dst)[dst_idx] = y_bf;
                } else {
                    reinterpret_cast<float*>(bc_dst)[dst_idx] = b2f(y_bf);
                }
            }
#pragma unroll
            for (int j = 0; j < S_TAPS - 1; ++j) h[j] = h[j + 1];
            h[S_TAPS - 1] = cur;
        } else if (t < T_pad && !is_x) {
            const int cc = t / Q;
            const int qq = t - cc * Q;
            const int64_t dst_idx = (((int64_t)cc * G + bc_g) * Q + qq) * N + bc_n;
            if constexpr (BC_BF16) {
                reinterpret_cast<__nv_bfloat16*>(bc_dst)[dst_idx] = __float2bfloat16_rn(0.0f);
            } else {
                reinterpret_cast<float*>(bc_dst)[dst_idx] = 0.0f;
            }
        }
    }
}

template <int S_TAPS>
__global__ void __launch_bounds__(256) mamba2_chunk_conv_shift_kernel(
    const __nv_bfloat16* __restrict__ XBC_RAW,
    __nv_bfloat16* __restrict__ CONV_ST,
    int64_t ld_xbc,
    int64_t stride_st_c,
    int T,
    int CD
) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= CD) return;
    __nv_bfloat16* st_c = CONV_ST + (int64_t)c * stride_st_c;
    __nv_bfloat16 old_v[S_TAPS > 0 ? S_TAPS : 1];
#pragma unroll
    for (int s = 0; s < S_TAPS; ++s) old_v[s] = st_c[s];
#pragma unroll
    for (int s = 0; s < S_TAPS; ++s) {
        const int pos = s + T;
        st_c[s] = (pos < S_TAPS) ? old_v[pos] : XBC_RAW[(int64_t)(pos - S_TAPS) * ld_xbc + c];
    }
}

template <int S_TAPS, bool BC_BF16>
void launch_m2_chunk_conv_dyn(
    const __nv_bfloat16* xbc_raw, const __nv_bfloat16* dt_raw, __nv_bfloat16* conv_st,
    const __nv_bfloat16* wc, const __nv_bfloat16* cb, const float* dt_bias,
    __nv_bfloat16* x_out, void* B_pack, void* C_pack, float* dt_out,
    int64_t ld_xbc, int64_t ld_dt_raw, int64_t stride_st_c, int64_t stride_wc_c,
    int T, int T_pad, int H, int I, int GN, int N, int G, int CD, int Q,
    float dt_min, float dt_max, int clamp_flags, cudaStream_t st
) {
    constexpr int BT = 16;
    const int c_blocks = (CD + 255) / 256;
    const int t_blocks = (T_pad + BT - 1) / BT;
    mamba2_chunk_conv_dyn_kernel<S_TAPS, BT, BC_BF16><<<dim3(t_blocks, c_blocks + 1), dim3(256), 0, st>>>(
        xbc_raw, dt_raw, conv_st, wc, cb, dt_bias, x_out, B_pack, C_pack, dt_out,
        ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c,
        T, T_pad, H, I, GN, N, G, CD, Q, c_blocks, dt_min, dt_max, clamp_flags
    );
    mamba2_chunk_conv_shift_kernel<S_TAPS><<<dim3(c_blocks), dim3(256), 0, st>>>(
        xbc_raw, conv_st, ld_xbc, stride_st_c, T, CD
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_chunk_conv_dyn launch failed: ", cudaGetErrorString(err));
}

template <bool X_IS_BF16>
__global__ void __launch_bounds__(256) mamba2_ssd_prep_heads_kernel(
    const void* __restrict__ X_void,
    const float* __restrict__ DT,
    const float* __restrict__ A,
    float* __restrict__ ACUM,
    float* __restrict__ EXP_ACUM,
    float* __restrict__ TOT_DECAY,
    float* __restrict__ XDT,
    float* __restrict__ XDT_DEC_T,
    int T,
    int H,
    int D,
    int G,
    int Q
) {
    // Grid: (nc, H), Block: (256). Requires 1 <= Q <= 256.
    const int c = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = H / G;
    const int g = h / rep;
    const int r = h - g * rep;

    __shared__ float sh_dt[256];
    __shared__ float sh_acum[256];
    __shared__ float sh_dec[256];
    __shared__ float sh_warp_sums[8];

    const float A_h = A[h];
    // Explicit dt = 0.0f masking AFTER softplus on partial chunk tail (t >= T).
    float dt_q = 0.0f;
    if (tid < Q) {
        const int t = c * Q + tid;
        dt_q = (t < T) ? DT[(int64_t)t * H + h] : 0.0f;
        sh_dt[tid] = dt_q;
    }

    float val = (tid < Q) ? (dt_q * A_h) : 0.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += up;
    }
    if (lane == 31) sh_warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float ws = (lane < 8) ? sh_warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) sh_warp_sums[lane] = ws;
    }
    __syncthreads();
    if (warp > 0) val += sh_warp_sums[warp - 1];
    if (tid < Q) sh_acum[tid] = val;
    __syncthreads();

    const float acum_end = sh_acum[Q - 1];
    if (tid < Q) {
        const float ac = sh_acum[tid];
        const int64_t a_idx = (((int64_t)c * G + g) * rep + r) * Q + tid;
        ACUM[a_idx] = ac;
        EXP_ACUM[a_idx] = ::expf(ac);
        sh_dec[tid] = ::expf(acum_end - ac);
    }
    if (tid == 0) {
        TOT_DECAY[(int64_t)c * H + h] = ::expf(acum_end);
    }
    __syncthreads();

    const int64_t base_head = (((int64_t)c * G + g) * rep + r) * ((int64_t)Q * D);
    const int qd_tot = Q * D;
    for (int idx = tid; idx < qd_tot; idx += 256) {
        const int q = idx / D;
        const int d = idx - q * D;
        const int t = c * Q + q;
        float x_val = 0.0f;
        if (t < T) {
            const int64_t x_off = ((int64_t)t * H + h) * D + d;
            if constexpr (X_IS_BF16) {
                x_val = b2f(reinterpret_cast<const __nv_bfloat16*>(X_void)[x_off]);
            } else {
                x_val = reinterpret_cast<const float*>(X_void)[x_off];
            }
        }
        const float xdt_v = x_val * sh_dt[q];
        XDT[base_head + idx] = xdt_v;
        XDT_DEC_T[base_head + (int64_t)d * Q + q] = xdt_v * sh_dec[q];
    }
}

template <bool IN_IS_BF16>
__global__ void __launch_bounds__(256) mamba2_ssd_pack_bc_kernel(
    const void* __restrict__ B_void,
    const void* __restrict__ C_void,
    float* __restrict__ B_PACK,
    float* __restrict__ C_PACK,
    int T,
    int G,
    int N,
    int Q
) {
    // Grid: (nc, G), Block: (256).
    const int c = (int)blockIdx.x;
    const int g = (int)blockIdx.y;
    const int qn_tot = Q * N;
    const int64_t dst_base = ((int64_t)c * G + g) * qn_tot;
    for (int idx = (int)threadIdx.x; idx < qn_tot; idx += 256) {
        const int q = idx / N;
        const int n = idx - q * N;
        const int t = c * Q + q;
        if (t < T) {
            const int64_t src_off = ((int64_t)t * G + g) * N + n;
            if constexpr (IN_IS_BF16) {
                B_PACK[dst_base + idx] = b2f(reinterpret_cast<const __nv_bfloat16*>(B_void)[src_off]);
                C_PACK[dst_base + idx] = b2f(reinterpret_cast<const __nv_bfloat16*>(C_void)[src_off]);
            } else {
                B_PACK[dst_base + idx] = reinterpret_cast<const float*>(B_void)[src_off];
                C_PACK[dst_base + idx] = reinterpret_cast<const float*>(C_void)[src_off];
            }
        } else {
            B_PACK[dst_base + idx] = 0.0f;
            C_PACK[dst_base + idx] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(128) mamba2_ssd_mask_cb_kernel(
    const float* __restrict__ CB,
    const float* __restrict__ ACUM,
    float* __restrict__ MX,
    int rep,
    int Q
) {
    // Grid: (nc * G * rep, Q), Block: (128).
    const int cgr = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    const int cg = cgr / rep;
    const float* ac_row = ACUM + (int64_t)cgr * Q;
    const float ac_i = ac_row[i];
    const float* cb_row = CB + ((int64_t)cg * Q + i) * Q;
    float* mx_row = MX + ((int64_t)cgr * Q + i) * Q;

    for (int j = (int)threadIdx.x; j < Q; j += 128) {
        if (j <= i) {
            mx_row[j] = cb_row[j] * ::expf(ac_i - ac_row[j]);
        } else {
            mx_row[j] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256) mamba2_ssd_state_scan_f4_kernel(
    const float* __restrict__ S0,
    const float* __restrict__ CHUNK_STATES,
    const float* __restrict__ TOT_DECAY,
    float* __restrict__ S_IN,
    float* __restrict__ S_FINAL,
    int nc,
    int H,
    int dn4
) {
    const int h = (int)blockIdx.x;
    const int idx4 = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (idx4 >= dn4) return;
    const int64_t stride_chunk = (int64_t)H * dn4;
    const int64_t h_off = (int64_t)h * dn4 + idx4;
    float4 cur = reinterpret_cast<const float4*>(S0)[h_off];
    const float4* cs4 = reinterpret_cast<const float4*>(CHUNK_STATES);
    float4* sin4 = reinterpret_cast<float4*>(S_IN);
    for (int c = 0; c < nc; ++c) {
        const int64_t ch_off = (int64_t)c * stride_chunk + h_off;
        sin4[ch_off] = cur;
        const float dec = TOT_DECAY[(int64_t)c * H + h];
        const float4 cs = cs4[ch_off];
        cur.x = fmaf(cur.x, dec, cs.x);
        cur.y = fmaf(cur.y, dec, cs.y);
        cur.z = fmaf(cur.z, dec, cs.z);
        cur.w = fmaf(cur.w, dec, cs.w);
    }
    reinterpret_cast<float4*>(S_FINAL)[h_off] = cur;
}

template <bool ADD_SKIP, bool X_IS_BF16>
__global__ void __launch_bounds__(128) mamba2_ssd_epilogue_kernel(
    const float* __restrict__ Y_INTRA,
    const float* __restrict__ Y_INTER,
    const float* __restrict__ EXP_ACUM,
    const void* __restrict__ X_void,
    const float* __restrict__ D_SKIP,
    void* __restrict__ Y_OUT_void,
    int H,
    int D,
    int G,
    int Q
) {
    // Grid: (T, H), Block: (128).
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int rep = H / G;
    const int g = h / rep;
    const int r = h - g * rep;
    const int c = t / Q;
    const int q = t - c * Q;

    const float ea = EXP_ACUM[(((int64_t)c * G + g) * rep + r) * Q + q];
    const int64_t intra_base = ((((int64_t)c * G + g) * rep + r) * Q + q) * D;
    const int64_t inter_base = ((((int64_t)c * G + g) * Q + q) * rep + r) * D;
    const int64_t out_base = ((int64_t)t * H + h) * D;
    float d_sk = 0.0f;
    if constexpr (ADD_SKIP) {
        d_sk = D_SKIP[h];
    }

    for (int d = (int)threadIdx.x; d < D; d += 128) {
        float val = fmaf(Y_INTER[inter_base + d], ea, Y_INTRA[intra_base + d]);
        if constexpr (ADD_SKIP) {
            float xv = 0.0f;
            if constexpr (X_IS_BF16) {
                xv = b2f(reinterpret_cast<const __nv_bfloat16*>(X_void)[out_base + d]);
            } else {
                xv = reinterpret_cast<const float*>(X_void)[out_base + d];
            }
            val = fmaf(d_sk, xv, val);
            reinterpret_cast<__nv_bfloat16*>(Y_OUT_void)[out_base + d] = __float2bfloat16_rn(val);
        } else {
            reinterpret_cast<float*>(Y_OUT_void)[out_base + d] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4B: BF16 Tensor-Core Chunked SSD kernels (exact FP32 decay & state scan,
// vectorized coalesced BF16 GEMM operands -> halves DRAM footprint & runs 95 TFLOPS TC)
// ---------------------------------------------------------------------------

template <bool X_IS_BF16>
__global__ void __launch_bounds__(256) mamba2_ssd_prep_bf16_kernel(
    const void* __restrict__ X_void,
    const float* __restrict__ DT,
    const float* __restrict__ A,
    float* __restrict__ ACUM,
    float* __restrict__ EXP_ACUM,
    float* __restrict__ TOT_DECAY,
    __nv_bfloat16* __restrict__ XDT_BF16,
    __nv_bfloat16* __restrict__ XDT_DEC_T_BF16,
    int T,
    int H,
    int D,
    int G,
    int Q
) {
    // Grid: (nc, H), Block: (256). Requires 1 <= Q <= 256.
    // Uses SMEM-tiled transpose so BOTH XDT_BF16 [nc,G,rep,Q,D] and XDT_DEC_T_BF16 [nc,G,rep,D,Q]
    // are written with 100% coalesced 64-bit uint2 transactions!
    const int c = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = H / G;
    const int g = h / rep;
    const int r = h - g * rep;

    constexpr int BD_T = 16;
    __shared__ float sh_dt[256];
    __shared__ float sh_acum[256];
    __shared__ float sh_dec[256];
    __shared__ float sh_warp_sums[8];
    alignas(16) __shared__ __nv_bfloat16 sh_tile[BD_T][260];

    const float A_h = A[h];
    // Explicit dt = 0.0f masking AFTER softplus on partial chunk tail (t >= T).
    float dt_q = 0.0f;
    if (tid < Q) {
        const int t = c * Q + tid;
        dt_q = (t < T) ? DT[(int64_t)t * H + h] : 0.0f;
        sh_dt[tid] = dt_q;
    }

    float val = (tid < Q) ? (dt_q * A_h) : 0.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += up;
    }
    if (lane == 31) sh_warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float ws = (lane < 8) ? sh_warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) sh_warp_sums[lane] = ws;
    }
    __syncthreads();
    if (warp > 0) val += sh_warp_sums[warp - 1];
    if (tid < Q) sh_acum[tid] = val;
    __syncthreads();

    const float acum_end = sh_acum[Q - 1];
    if (tid < Q) {
        const float ac = sh_acum[tid];
        const int64_t a_idx = (((int64_t)c * G + g) * rep + r) * Q + tid;
        ACUM[a_idx] = ac;
        EXP_ACUM[a_idx] = ::expf(ac);
        sh_dec[tid] = ::expf(acum_end - ac);
    }
    if (tid == 0) {
        TOT_DECAY[(int64_t)c * H + h] = ::expf(acum_end);
    }
    __syncthreads();

    const int64_t base_head = (((int64_t)c * G + g) * rep + r) * ((int64_t)Q * D);
    const bool vec_d = ((D & 15) == 0);
    const bool vec_q = ((Q & 3) == 0);
    const int Q4 = Q >> 2;

    for (int d0 = 0; d0 < D; d0 += BD_T) {
        const int d_len = (d0 + BD_T <= D) ? BD_T : (D - d0);

        if (vec_d) {
            const int tot4 = Q * 4;  // BD_T / 4 = 4 groups per q
            for (int g4 = tid; g4 < tot4; g4 += 256) {
                const int q = g4 >> 2;
                const int dl = (g4 & 3) << 2;
                const int d = d0 + dl;
                const int t = c * Q + q;
                float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (t < T) {
                    const int64_t x_off = ((int64_t)t * H + h) * D + d;
                    if constexpr (X_IS_BF16) {
                        load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(X_void) + x_off, xv);
                    } else {
                        const float4 xf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(X_void) + x_off);
                        xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
                    }
                }
                const float dtv = sh_dt[q];
                const float decv = sh_dec[q];
                const float y0 = xv[0] * dtv;
                const float y1 = xv[1] * dtv;
                const float y2 = xv[2] * dtv;
                const float y3 = xv[3] * dtv;
                *reinterpret_cast<uint2*>(XDT_BF16 + base_head + (int64_t)q * D + d) =
                    pack_f4_to_bf16x4(y0, y1, y2, y3);
                sh_tile[dl + 0][q] = __float2bfloat16_rn(y0 * decv);
                sh_tile[dl + 1][q] = __float2bfloat16_rn(y1 * decv);
                sh_tile[dl + 2][q] = __float2bfloat16_rn(y2 * decv);
                sh_tile[dl + 3][q] = __float2bfloat16_rn(y3 * decv);
            }
        } else {
            const int tot = Q * d_len;
            for (int idx = tid; idx < tot; idx += 256) {
                const int q = idx / d_len;
                const int dl = idx - q * d_len;
                const int d = d0 + dl;
                const int t = c * Q + q;
                float x_val = 0.0f;
                if (t < T) {
                    const int64_t x_off = ((int64_t)t * H + h) * D + d;
                    if constexpr (X_IS_BF16) {
                        x_val = b2f(reinterpret_cast<const __nv_bfloat16*>(X_void)[x_off]);
                    } else {
                        x_val = reinterpret_cast<const float*>(X_void)[x_off];
                    }
                }
                const float xdt_v = x_val * sh_dt[q];
                XDT_BF16[base_head + (int64_t)q * D + d] = __float2bfloat16_rn(xdt_v);
                sh_tile[dl][q] = __float2bfloat16_rn(xdt_v * sh_dec[q]);
            }
        }
        __syncthreads();

        if (vec_q) {
            const int tot4 = d_len * Q4;
            for (int idx4 = tid; idx4 < tot4; idx4 += 256) {
                const int dl = idx4 / Q4;
                const int q4 = (idx4 - dl * Q4) << 2;
                const uint2 v = *reinterpret_cast<const uint2*>(&sh_tile[dl][q4]);
                *reinterpret_cast<uint2*>(XDT_DEC_T_BF16 + base_head + (int64_t)(d0 + dl) * Q + q4) = v;
            }
        } else {
            const int tot = d_len * Q;
            for (int idx = tid; idx < tot; idx += 256) {
                const int dl = idx / Q;
                const int q = idx - dl * Q;
                XDT_DEC_T_BF16[base_head + (int64_t)(d0 + dl) * Q + q] = sh_tile[dl][q];
            }
        }
        __syncthreads();
    }
}

template <bool IN_IS_BF16>
__global__ void __launch_bounds__(256) mamba2_ssd_pack_bc_bf16_kernel(
    const void* __restrict__ B_void,
    const void* __restrict__ C_void,
    __nv_bfloat16* __restrict__ B_PACK_BF16,
    __nv_bfloat16* __restrict__ C_PACK_BF16,
    int T,
    int G,
    int N,
    int Q
) {
    // Grid: (nc, G), Block: (256).
    const int c = (int)blockIdx.x;
    const int g = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int qn_tot = Q * N;
    const int64_t dst_base = ((int64_t)c * G + g) * qn_tot;

    if ((N & 3) == 0) {
        const int N4 = N >> 2;
        const int qn4 = Q * N4;
        for (int idx4 = tid; idx4 < qn4; idx4 += 256) {
            const int q = idx4 / N4;
            const int n0 = (idx4 - q * N4) << 2;
            const int t = c * Q + q;
            const int64_t dst_off = dst_base + (int64_t)q * N + n0;
            if (t < T) {
                const int64_t src_off = ((int64_t)t * G + g) * N + n0;
                if constexpr (IN_IS_BF16) {
                    *reinterpret_cast<uint2*>(B_PACK_BF16 + dst_off) =
                        *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(B_void) + src_off);
                    *reinterpret_cast<uint2*>(C_PACK_BF16 + dst_off) =
                        *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(C_void) + src_off);
                } else {
                    const float4 bf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(B_void) + src_off);
                    const float4 cf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(C_void) + src_off);
                    *reinterpret_cast<uint2*>(B_PACK_BF16 + dst_off) = pack_f4_to_bf16x4(bf.x, bf.y, bf.z, bf.w);
                    *reinterpret_cast<uint2*>(C_PACK_BF16 + dst_off) = pack_f4_to_bf16x4(cf.x, cf.y, cf.z, cf.w);
                }
            } else {
                *reinterpret_cast<uint2*>(B_PACK_BF16 + dst_off) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(C_PACK_BF16 + dst_off) = make_uint2(0u, 0u);
            }
        }
    } else {
        for (int idx = tid; idx < qn_tot; idx += 256) {
            const int q = idx / N;
            const int n = idx - q * N;
            const int t = c * Q + q;
            if (t < T) {
                const int64_t src_off = ((int64_t)t * G + g) * N + n;
                if constexpr (IN_IS_BF16) {
                    B_PACK_BF16[dst_base + idx] = reinterpret_cast<const __nv_bfloat16*>(B_void)[src_off];
                    C_PACK_BF16[dst_base + idx] = reinterpret_cast<const __nv_bfloat16*>(C_void)[src_off];
                } else {
                    B_PACK_BF16[dst_base + idx] = __float2bfloat16_rn(reinterpret_cast<const float*>(B_void)[src_off]);
                    C_PACK_BF16[dst_base + idx] = __float2bfloat16_rn(reinterpret_cast<const float*>(C_void)[src_off]);
                }
            } else {
                B_PACK_BF16[dst_base + idx] = __float2bfloat16_rn(0.0f);
                C_PACK_BF16[dst_base + idx] = __float2bfloat16_rn(0.0f);
            }
        }
    }
}

__global__ void __launch_bounds__(128) mamba2_ssd_mask_cb_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ CB_BF16,
    const float* __restrict__ ACUM,
    __nv_bfloat16* __restrict__ MX_BF16,
    int rep,
    int Q
) {
    // Grid: (nc * G * rep, (Q + 3) / 4), Block: (128) = 4 warps = 4 rows i per block.
    // Each lane handles 4 contiguous j columns via 64-bit uint2 BF16 loads/stores and 128-bit float4 ACUM loads!
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int i = (int)blockIdx.y * 4 + warp;
    if (i >= Q) return;

    const int cgr = (int)blockIdx.x;
    const int cg = cgr / rep;
    const float* ac_row = ACUM + (int64_t)cgr * Q;
    const float ac_i = ac_row[i];
    const __nv_bfloat16* cb_row = CB_BF16 + ((int64_t)cg * Q + i) * Q;
    __nv_bfloat16* mx_row = MX_BF16 + ((int64_t)cgr * Q + i) * Q;

    for (int j0 = lane * 4; j0 < Q; j0 += 128) {
        if (j0 > i) {
            *reinterpret_cast<uint2*>(mx_row + j0) = make_uint2(0u, 0u);
        } else {
            float cb[4];
            load_bf16x4(cb_row + j0, cb);
            const float4 ac4 = *reinterpret_cast<const float4*>(ac_row + j0);
            float m0, m1, m2, m3;
            if (j0 + 3 <= i) {
                m0 = cb[0] * ::expf(ac_i - ac4.x);
                m1 = cb[1] * ::expf(ac_i - ac4.y);
                m2 = cb[2] * ::expf(ac_i - ac4.z);
                m3 = cb[3] * ::expf(ac_i - ac4.w);
            } else {
                m0 = cb[0] * ::expf(ac_i - ac4.x);
                m1 = (j0 + 1 <= i) ? (cb[1] * ::expf(ac_i - ac4.y)) : 0.0f;
                m2 = (j0 + 2 <= i) ? (cb[2] * ::expf(ac_i - ac4.z)) : 0.0f;
                m3 = 0.0f;
            }
            *reinterpret_cast<uint2*>(mx_row + j0) = pack_f4_to_bf16x4(m0, m1, m2, m3);
        }
    }
}

__global__ void __launch_bounds__(128) mamba2_ssd_mask_cb_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ CB_BF16,
    const float* __restrict__ ACUM,
    __nv_bfloat16* __restrict__ MX_BF16,
    int rep,
    int Q
) {
    const int cgr = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    const int cg = cgr / rep;
    const float* ac_row = ACUM + (int64_t)cgr * Q;
    const float ac_i = ac_row[i];
    const __nv_bfloat16* cb_row = CB_BF16 + ((int64_t)cg * Q + i) * Q;
    __nv_bfloat16* mx_row = MX_BF16 + ((int64_t)cgr * Q + i) * Q;

    for (int j = (int)threadIdx.x; j < Q; j += 128) {
        if (j <= i) {
            mx_row[j] = __float2bfloat16_rn(b2f(cb_row[j]) * ::expf(ac_i - ac_row[j]));
        } else {
            mx_row[j] = __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ void __launch_bounds__(256) mamba2_ssd_state_scan_bf16_f8_kernel(
    const float* __restrict__ S0,
    const __nv_bfloat16* __restrict__ CHUNK_STATES_BF16,
    const float* __restrict__ TOT_DECAY,
    __nv_bfloat16* __restrict__ S_IN_BF16,
    float* __restrict__ S_FINAL,
    int nc,
    int H,
    int dn8
) {
    // 128-bit uint4 BF16 loads/stores (8 elements/thread) with EXACT FP32 recurrence in registers!
    const int h = (int)blockIdx.x;
    const int idx8 = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (idx8 >= dn8) return;
    const int64_t stride_chunk = (int64_t)H * dn8;
    const int64_t h_off = (int64_t)h * dn8 + idx8;
    const float4* s0_4 = reinterpret_cast<const float4*>(S0);
    float4 cur0 = s0_4[h_off * 2 + 0];
    float4 cur1 = s0_4[h_off * 2 + 1];
    const uint4* cs8 = reinterpret_cast<const uint4*>(CHUNK_STATES_BF16);
    uint4* sin8 = reinterpret_cast<uint4*>(S_IN_BF16);

    for (int c = 0; c < nc; ++c) {
        const int64_t ch_off = (int64_t)c * stride_chunk + h_off;
        sin8[ch_off] = pack_f8_to_bf16x8(cur0, cur1);
        const float dec = TOT_DECAY[(int64_t)c * H + h];
        float4 cs0, cs1;
        unpack_bf16x8(cs8[ch_off], cs0, cs1);
        cur0.x = fmaf(cur0.x, dec, cs0.x);
        cur0.y = fmaf(cur0.y, dec, cs0.y);
        cur0.z = fmaf(cur0.z, dec, cs0.z);
        cur0.w = fmaf(cur0.w, dec, cs0.w);
        cur1.x = fmaf(cur1.x, dec, cs1.x);
        cur1.y = fmaf(cur1.y, dec, cs1.y);
        cur1.z = fmaf(cur1.z, dec, cs1.z);
        cur1.w = fmaf(cur1.w, dec, cs1.w);
    }
    float4* sf_4 = reinterpret_cast<float4*>(S_FINAL);
    sf_4[h_off * 2 + 0] = cur0;
    sf_4[h_off * 2 + 1] = cur1;
}

__global__ void __launch_bounds__(256) mamba2_ssd_state_scan_bf16_f4_kernel(
    const float* __restrict__ S0,
    const __nv_bfloat16* __restrict__ CHUNK_STATES_BF16,
    const float* __restrict__ TOT_DECAY,
    __nv_bfloat16* __restrict__ S_IN_BF16,
    float* __restrict__ S_FINAL,
    int nc,
    int H,
    int dn4
) {
    const int h = (int)blockIdx.x;
    const int idx4 = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (idx4 >= dn4) return;
    const int64_t stride_chunk = (int64_t)H * dn4;
    const int64_t h_off = (int64_t)h * dn4 + idx4;
    float4 cur = reinterpret_cast<const float4*>(S0)[h_off];
    const uint2* cs4 = reinterpret_cast<const uint2*>(CHUNK_STATES_BF16);
    uint2* sin4 = reinterpret_cast<uint2*>(S_IN_BF16);

    for (int c = 0; c < nc; ++c) {
        const int64_t ch_off = (int64_t)c * stride_chunk + h_off;
        sin4[ch_off] = pack_f4_to_bf16x4(cur.x, cur.y, cur.z, cur.w);
        const float dec = TOT_DECAY[(int64_t)c * H + h];
        const uint2 raw = cs4[ch_off];
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        cur.x = fmaf(cur.x, dec, fa.x);
        cur.y = fmaf(cur.y, dec, fa.y);
        cur.z = fmaf(cur.z, dec, fb.x);
        cur.w = fmaf(cur.w, dec, fb.y);
    }
    reinterpret_cast<float4*>(S_FINAL)[h_off] = cur;
}

template <bool ADD_SKIP, bool X_IS_BF16>
__global__ void __launch_bounds__(128) mamba2_ssd_epilogue_bf16_in_vec4_kernel(
    const __nv_bfloat16* __restrict__ Y_INTRA_BF16,
    const __nv_bfloat16* __restrict__ Y_INTER_BF16,
    const float* __restrict__ EXP_ACUM,
    const void* __restrict__ X_void,
    const float* __restrict__ D_SKIP,
    void* __restrict__ Y_OUT_void,
    int H,
    int D,
    int G,
    int Q
) {
    // Grid: (T, (H * (D / 4) + 127) / 128), Block: (128). 100% active lanes, coalesced 64b/128b IO.
    const int D4 = D >> 2;
    const int idx4 = (int)blockIdx.y * 128 + (int)threadIdx.x;
    if (idx4 >= H * D4) return;
    const int t = (int)blockIdx.x;
    const int h = idx4 / D4;
    const int d0 = (idx4 - h * D4) << 2;
    const int rep = H / G;
    const int g = h / rep;
    const int r = h - g * rep;
    const int c = t / Q;
    const int q = t - c * Q;

    const float ea = EXP_ACUM[(((int64_t)c * G + g) * rep + r) * Q + q];
    const int64_t intra_off = ((((int64_t)c * G + g) * rep + r) * Q + q) * D + d0;
    const int64_t inter_off = ((((int64_t)c * G + g) * Q + q) * rep + r) * D + d0;
    const int64_t out_off = ((int64_t)t * H + h) * D + d0;

    float yin[4], yit[4];
    load_bf16x4(Y_INTRA_BF16 + intra_off, yin);
    load_bf16x4(Y_INTER_BF16 + inter_off, yit);

    float v0 = fmaf(yit[0], ea, yin[0]);
    float v1 = fmaf(yit[1], ea, yin[1]);
    float v2 = fmaf(yit[2], ea, yin[2]);
    float v3 = fmaf(yit[3], ea, yin[3]);

    if constexpr (ADD_SKIP) {
        const float d_sk = D_SKIP[h];
        float xv[4];
        if constexpr (X_IS_BF16) {
            load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(X_void) + out_off, xv);
        } else {
            const float4 xf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(X_void) + out_off);
            xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
        }
        v0 = fmaf(d_sk, xv[0], v0);
        v1 = fmaf(d_sk, xv[1], v1);
        v2 = fmaf(d_sk, xv[2], v2);
        v3 = fmaf(d_sk, xv[3], v3);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Y_OUT_void) + out_off) =
            pack_f4_to_bf16x4(v0, v1, v2, v3);
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y_OUT_void) + out_off) =
            make_float4(v0, v1, v2, v3);
    }
}

template <bool ADD_SKIP, bool X_IS_BF16>
__global__ void __launch_bounds__(128) mamba2_ssd_epilogue_bf16_in_scalar_kernel(
    const __nv_bfloat16* __restrict__ Y_INTRA_BF16,
    const __nv_bfloat16* __restrict__ Y_INTER_BF16,
    const float* __restrict__ EXP_ACUM,
    const void* __restrict__ X_void,
    const float* __restrict__ D_SKIP,
    void* __restrict__ Y_OUT_void,
    int H,
    int D,
    int G,
    int Q
) {
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int rep = H / G;
    const int g = h / rep;
    const int r = h - g * rep;
    const int c = t / Q;
    const int q = t - c * Q;

    const float ea = EXP_ACUM[(((int64_t)c * G + g) * rep + r) * Q + q];
    const int64_t intra_base = ((((int64_t)c * G + g) * rep + r) * Q + q) * D;
    const int64_t inter_base = ((((int64_t)c * G + g) * Q + q) * rep + r) * D;
    const int64_t out_base = ((int64_t)t * H + h) * D;
    float d_sk = 0.0f;
    if constexpr (ADD_SKIP) {
        d_sk = D_SKIP[h];
    }
    for (int d = (int)threadIdx.x; d < D; d += 128) {
        float val = fmaf(b2f(Y_INTER_BF16[inter_base + d]), ea, b2f(Y_INTRA_BF16[intra_base + d]));
        if constexpr (ADD_SKIP) {
            float xv = 0.0f;
            if constexpr (X_IS_BF16) {
                xv = b2f(reinterpret_cast<const __nv_bfloat16*>(X_void)[out_base + d]);
            } else {
                xv = reinterpret_cast<const float*>(X_void)[out_base + d];
            }
            val = fmaf(d_sk, xv, val);
            reinterpret_cast<__nv_bfloat16*>(Y_OUT_void)[out_base + d] = __float2bfloat16_rn(val);
        } else {
            reinterpret_cast<float*>(Y_OUT_void)[out_base + d] = val;
        }
    }
}

// ===========================================================================
// Kernel 5: Grouped Gated RMSNorm (dedicated 512-ch 2-elem/thread + generic)
// ===========================================================================

template <bool SIGMOID, bool W_F32>
__global__ void __launch_bounds__(256) mamba2_gated_rmsnorm_512_kernel(
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ Z,
    const void* __restrict__ W_void,
    __nv_bfloat16* __restrict__ OUT,
    int64_t stride_om,
    int64_t stride_zm,
    int64_t stride_outm,
    float eps
) {
    // Grid: (M, G), Block: (256), 2 channels/thread in FP32 registers over 512 channels.
    const int m = (int)blockIdx.x;
    const int grp = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int off = grp * 512 + tid * 2;

    const __nv_bfloat16* op = O + (int64_t)m * stride_om + off;
    const __nv_bfloat16* zp = Z + (int64_t)m * stride_zm + off;

    float o0, o1, z0, z1;
    if (((reinterpret_cast<uintptr_t>(op) & 3u) == 0u)) {
        const float2 fo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(op));
        o0 = fo.x; o1 = fo.y;
    } else {
        o0 = b2f(op[0]); o1 = b2f(op[1]);
    }
    if (((reinterpret_cast<uintptr_t>(zp) & 3u) == 0u)) {
        const float2 fz = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(zp));
        z0 = fz.x; z1 = fz.y;
    } else {
        z0 = b2f(zp[0]); z1 = b2f(zp[1]);
    }

    const float g0 = SIGMOID ? (1.0f / (1.0f + ::expf(-z0))) : m2_silu(z0);
    const float g1 = SIGMOID ? (1.0f / (1.0f + ::expf(-z1))) : m2_silu(z1);
    const float xg0 = o0 * g0;
    const float xg1 = o1 * g1;

    float sq = warp_sum(fmaf(xg0, xg0, xg1 * xg1));
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sh_w[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sh_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    }
    __syncthreads();
    const float inv = sh_w[0];

    float w0, w1;
    if constexpr (W_F32) {
        const float* wp = reinterpret_cast<const float*>(W_void) + off;
        w0 = wp[0]; w1 = wp[1];
    } else {
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(W_void) + off;
        if (((reinterpret_cast<uintptr_t>(wp) & 3u) == 0u)) {
            const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wp));
            w0 = fw.x; w1 = fw.y;
        } else {
            w0 = b2f(wp[0]); w1 = b2f(wp[1]);
        }
    }

    const float y0 = xg0 * inv * w0;
    const float y1 = xg1 * inv * w1;
    __nv_bfloat16* outp = OUT + (int64_t)m * stride_outm + off;
    if (((reinterpret_cast<uintptr_t>(outp) & 3u) == 0u)) {
        *reinterpret_cast<__nv_bfloat162*>(outp) = __floats2bfloat162_rn(y0, y1);
    } else {
        outp[0] = __float2bfloat16_rn(y0);
        outp[1] = __float2bfloat16_rn(y1);
    }
}

template <bool SIGMOID, bool W_F32>
__global__ void __launch_bounds__(256) mamba2_gated_rmsnorm_generic_kernel(
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ Z,
    const void* __restrict__ W_void,
    __nv_bfloat16* __restrict__ OUT,
    int64_t stride_om,
    int64_t stride_zm,
    int64_t stride_outm,
    float eps,
    int group_size
) {
    const int m = (int)blockIdx.x;
    const int grp = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = grp * group_size;

    const __nv_bfloat16* o_row = O + (int64_t)m * stride_om + base;
    const __nv_bfloat16* z_row = Z + (int64_t)m * stride_zm + base;
    __nv_bfloat16* out_row = OUT + (int64_t)m * stride_outm + base;

    float sq = 0.0f;
    for (int i = tid; i < group_size; i += 256) {
        const float ov = b2f(o_row[i]);
        const float zv = b2f(z_row[i]);
        const float gv = SIGMOID ? (1.0f / (1.0f + ::expf(-zv))) : m2_silu(zv);
        const float xg = ov * gv;
        sq = fmaf(xg, xg, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sh_w[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sh_w[0] = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();
    const float inv = sh_w[0];

    for (int i = tid; i < group_size; i += 256) {
        const float ov = b2f(o_row[i]);
        const float zv = b2f(z_row[i]);
        const float gv = SIGMOID ? (1.0f / (1.0f + ::expf(-zv))) : m2_silu(zv);
        float wv;
        if constexpr (W_F32) {
            wv = reinterpret_cast<const float*>(W_void)[base + i];
        } else {
            wv = b2f(reinterpret_cast<const __nv_bfloat16*>(W_void)[base + i]);
        }
        out_row[i] = __float2bfloat16_rn((ov * gv) * inv * wv);
    }
}

template <int BD>
void dispatch_commit_indexed_staps(
    int S_taps, const __nv_bfloat16* rx, const __nv_bfloat16* ry, const float* rdt, const int64_t* idx,
    float* S, __nv_bfloat16* conv, const float* A,
    int64_t ldx, int64_t ldy, int64_t ld_dt, int64_t stride_cc,
    int H, int D, int G, int C, int n, int n_tok, cudaStream_t st
) {
    switch (S_taps) {
        case 1: launch_m2_commit_indexed<BD, 1>(rx, ry, rdt, idx, S, conv, A, ldx, ldy, ld_dt, stride_cc, H, D, G, C, n, n_tok, st); break;
        case 2: launch_m2_commit_indexed<BD, 2>(rx, ry, rdt, idx, S, conv, A, ldx, ldy, ld_dt, stride_cc, H, D, G, C, n, n_tok, st); break;
        case 3: launch_m2_commit_indexed<BD, 3>(rx, ry, rdt, idx, S, conv, A, ldx, ldy, ld_dt, stride_cc, H, D, G, C, n, n_tok, st); break;
        case 4: launch_m2_commit_indexed<BD, 4>(rx, ry, rdt, idx, S, conv, A, ldx, ldy, ld_dt, stride_cc, H, D, G, C, n, n_tok, st); break;
        default: TORCH_CHECK(false, "mamba2_commit_indexed_cuda supports S_taps in 1..4, got ", S_taps);
    }
}

template <int BD>
void dispatch_commit_layers_staps(
    int S_taps, const M2Layers32& layers, Int8 n_arr, Path8x32 paths,
    int64_t ldy, int64_t ld_dt, int64_t ldx, int64_t stride_cc,
    int H, int D, int G, int C, int L_chunk, int E, Int8 n_tok_arr, cudaStream_t st
) {
    switch (S_taps) {
        case 1: launch_m2_commit_layers_multi<BD, 1>(layers, n_arr, paths, ldy, ld_dt, ldx, stride_cc, H, D, G, C, L_chunk, E, n_tok_arr, st); break;
        case 2: launch_m2_commit_layers_multi<BD, 2>(layers, n_arr, paths, ldy, ld_dt, ldx, stride_cc, H, D, G, C, L_chunk, E, n_tok_arr, st); break;
        case 3: launch_m2_commit_layers_multi<BD, 3>(layers, n_arr, paths, ldy, ld_dt, ldx, stride_cc, H, D, G, C, L_chunk, E, n_tok_arr, st); break;
        case 4: launch_m2_commit_layers_multi<BD, 4>(layers, n_arr, paths, ldy, ld_dt, ldx, stride_cc, H, D, G, C, L_chunk, E, n_tok_arr, st); break;
        default: TORCH_CHECK(false, "mamba2_commit_layers_multi_cuda supports S_taps in 1..4, got ", S_taps);
    }
}

}  // namespace

// ===========================================================================
// Public C++ entry points
// ===========================================================================

void mamba2_conv_dyn_multi_cuda(
    torch::Tensor xbc_all,
    torch::Tensor dt_raw_all,
    torch::Tensor wc,
    torch::Tensor cb,
    torch::Tensor dt_bias,
    std::vector<torch::Tensor> conv_states,
    std::vector<torch::Tensor> srcs,
    std::vector<torch::Tensor> out_ys,
    std::vector<torch::Tensor> out_dts,
    std::vector<torch::Tensor> out_xs,
    int64_t M,
    double dt_min,
    double dt_max,
    bool save_x,
    bool write_shift
) {
    const int E = (int)conv_states.size();
    TORCH_CHECK(E >= 1 && E <= 8, "mamba2_conv_dyn_multi_cuda requires 1 <= E <= 8, got ", E);
    TORCH_CHECK((int)srcs.size() == E && (int)out_ys.size() == E && (int)out_dts.size() == E &&
                (!save_x || (int)out_xs.size() == E),
                "mamba2_conv_dyn_multi_cuda lane vector length mismatch");
    if (M <= 0) return;

    const at::cuda::OptionalCUDAGuard guard(xbc_all.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(xbc_all.is_cuda() && xbc_all.dtype() == torch::kBFloat16 && xbc_all.stride(1) == 1,
                "xbc_all must be CUDA bf16 [E*M, C] with unit inner stride");
    TORCH_CHECK(dt_raw_all.is_cuda() && dt_raw_all.dtype() == torch::kBFloat16 && dt_raw_all.stride(1) == 1,
                "dt_raw_all must be CUDA bf16 [E*M, H] with unit inner stride");
    TORCH_CHECK(wc.is_cuda() && wc.dtype() == torch::kBFloat16 && wc.is_contiguous() && wc.dim() == 2,
                "wc must be contiguous CUDA bf16 [C, S_taps + 1]");
    TORCH_CHECK(cb.is_cuda() && cb.dtype() == torch::kBFloat16 && cb.is_contiguous(),
                "cb must be contiguous CUDA bf16 [C]");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.dtype() == torch::kFloat32 && dt_bias.is_contiguous(),
                "dt_bias must be contiguous CUDA fp32 [H]");

    const int C = (int)wc.size(0);
    const int S_taps = (int)wc.size(1) - 1;
    const int H = (int)dt_bias.numel();
    TORCH_CHECK(S_taps >= 1 && S_taps <= 4, "S_taps must be in 1..4, got ", S_taps);
    TORCH_CHECK((int)cb.numel() == C && xbc_all.size(1) >= C && dt_raw_all.size(1) >= H,
                "mamba2_conv_dyn_multi_cuda dimension mismatch");

    const int64_t ld_xbc = xbc_all.stride(0);
    const int64_t ld_dt_raw = dt_raw_all.stride(0);
    const int64_t stride_wc_c = wc.stride(0);
    const int64_t stride_st_c = conv_states[0].stride(1);
    const int64_t stride_src_m = srcs[0].stride(0);
    const int64_t ldy = out_ys[0].stride(0);
    const int64_t ld_odt = out_dts[0].stride(0);
    const int64_t ldox = save_x ? out_xs[0].stride(0) : ldy;

    Ptr8<__nv_bfloat16> st_ptrs{};
    Ptr8<const int32_t> src_ptrs{};
    Ptr8<__nv_bfloat16> oy_ptrs{};
    Ptr8<float> odt_ptrs{};
    Ptr8<__nv_bfloat16> ox_ptrs{};

    for (int e = 0; e < E; ++e) {
        TORCH_CHECK(conv_states[e].is_cuda() && conv_states[e].dtype() == torch::kBFloat16 &&
                    conv_states[e].stride(2) == 1 && conv_states[e].stride(1) == stride_st_c,
                    "conv_state layout mismatch");
        TORCH_CHECK(srcs[e].is_cuda() && srcs[e].dtype() == torch::kInt32 &&
                    srcs[e].stride(1) == 1 && srcs[e].stride(0) == stride_src_m,
                    "src layout mismatch");
        TORCH_CHECK(out_ys[e].is_cuda() && out_ys[e].dtype() == torch::kBFloat16 &&
                    out_ys[e].stride(1) == 1 && out_ys[e].stride(0) == ldy,
                    "out_y layout mismatch");
        TORCH_CHECK(out_dts[e].is_cuda() && out_dts[e].dtype() == torch::kFloat32 &&
                    out_dts[e].stride(1) == 1 && out_dts[e].stride(0) == ld_odt,
                    "out_dt layout mismatch");
        st_ptrs.set(e, reinterpret_cast<__nv_bfloat16*>(conv_states[e].data_ptr<at::BFloat16>()));
        src_ptrs.set(e, srcs[e].data_ptr<int32_t>());
        oy_ptrs.set(e, reinterpret_cast<__nv_bfloat16*>(out_ys[e].data_ptr<at::BFloat16>()));
        odt_ptrs.set(e, out_dts[e].data_ptr<float>());
        if (save_x) {
            TORCH_CHECK(out_xs[e].is_cuda() && out_xs[e].dtype() == torch::kBFloat16 &&
                        out_xs[e].stride(1) == 1 && out_xs[e].stride(0) == ldox,
                        "out_x layout mismatch");
            ox_ptrs.set(e, reinterpret_cast<__nv_bfloat16*>(out_xs[e].data_ptr<at::BFloat16>()));
        }
    }

    int clamp_flags = 0;
    if (dt_min > 0.0) clamp_flags |= 1;
    if (std::isfinite(dt_max)) clamp_flags |= 2;
    const float dt_min_f = (float)dt_min;
    const float dt_max_f = std::isfinite(dt_max) ? (float)dt_max : 0.0f;

    const auto* xbc_p = reinterpret_cast<const __nv_bfloat16*>(xbc_all.data_ptr<at::BFloat16>());
    const auto* dtr_p = reinterpret_cast<const __nv_bfloat16*>(dt_raw_all.data_ptr<at::BFloat16>());
    const auto* wc_p = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>());
    const auto* cb_p = reinterpret_cast<const __nv_bfloat16*>(cb.data_ptr<at::BFloat16>());
    const float* dtb_p = dt_bias.data_ptr<float>();

    switch (S_taps) {
        case 1: launch_m2_conv_dyn_multi<1>(xbc_p, dtr_p, wc_p, cb_p, dtb_p, st_ptrs, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs, ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox, (int)M, C, H, E, dt_min_f, dt_max_f, clamp_flags, save_x, write_shift, st); break;
        case 2: launch_m2_conv_dyn_multi<2>(xbc_p, dtr_p, wc_p, cb_p, dtb_p, st_ptrs, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs, ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox, (int)M, C, H, E, dt_min_f, dt_max_f, clamp_flags, save_x, write_shift, st); break;
        case 3: launch_m2_conv_dyn_multi<3>(xbc_p, dtr_p, wc_p, cb_p, dtb_p, st_ptrs, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs, ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox, (int)M, C, H, E, dt_min_f, dt_max_f, clamp_flags, save_x, write_shift, st); break;
        case 4: launch_m2_conv_dyn_multi<4>(xbc_p, dtr_p, wc_p, cb_p, dtb_p, st_ptrs, src_ptrs, oy_ptrs, odt_ptrs, ox_ptrs, ld_xbc, ld_dt_raw, stride_st_c, stride_wc_c, stride_src_m, ldy, ld_odt, ldox, (int)M, C, H, E, dt_min_f, dt_max_f, clamp_flags, save_x, write_shift, st); break;
    }
}

void mamba2_ssm_walk_multi_cuda(
    std::vector<torch::Tensor> ys,
    std::vector<torch::Tensor> dts,
    torch::Tensor A,
    torch::Tensor d_skip,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> tiles,
    std::vector<torch::Tensor> ctls,
    torch::Tensor out_all,
    int64_t M,
    int64_t G,
    bool write_final
) {
    const int E = (int)ys.size();
    TORCH_CHECK(E >= 1 && E <= 8, "mamba2_ssm_walk_multi_cuda requires 1 <= E <= 8, got ", E);
    TORCH_CHECK((int)dts.size() == E && (int)Ss.size() == E && (int)tiles.size() == E && (int)ctls.size() == E,
                "mamba2_ssm_walk_multi_cuda lane vector length mismatch");
    if (M <= 0) return;

    const at::cuda::OptionalCUDAGuard guard(A.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(Ss[0].dim() == 4 && Ss[0].size(0) == 1,
                "mamba2_ssm_walk_multi_cuda expects S [1,H,D,N]");
    const int H = (int)Ss[0].size(1);
    const int D = (int)Ss[0].size(2);
    const int N = (int)Ss[0].size(3);
    TORCH_CHECK(N == M2_N, "mamba2_ssm_walk_multi_cuda requires N == 128, got ", N);
    TORCH_CHECK((D % 8) == 0 && G >= 1 && (H % (int)G) == 0, "mamba2_ssm_walk_multi_cuda invalid H/D/G");
    TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kFloat32 && A.is_contiguous() && A.numel() == H, "A fp32 [H]");
    TORCH_CHECK(d_skip.is_cuda() && d_skip.dtype() == torch::kFloat32 && d_skip.is_contiguous() && d_skip.numel() == H, "d_skip fp32 [H]");
    TORCH_CHECK(out_all.is_cuda() && out_all.dtype() == torch::kBFloat16 && out_all.stride(1) == 1, "out_all bf16");

    const int64_t ldy = ys[0].stride(0);
    const int64_t ld_dt = dts[0].stride(0);
    const int64_t ld_out = out_all.stride(0);
    TORCH_CHECK((ldy % 4) == 0, "y stride(0) must be divisible by 4");

    Ptr8<const __nv_bfloat16> y_ptrs{};
    Ptr8<const float> dt_ptrs{};
    Ptr8<float> s_ptrs{};
    Ptr8<float> t_ptrs{};
    Ptr8<const int32_t> ctl_ptrs{};

    for (int e = 0; e < E; ++e) {
        TORCH_CHECK(ys[e].is_cuda() && ys[e].dtype() == torch::kBFloat16 && ys[e].stride(1) == 1 && ys[e].stride(0) == ldy, "y layout mismatch");
        TORCH_CHECK(dts[e].is_cuda() && dts[e].dtype() == torch::kFloat32 && dts[e].stride(1) == 1 && dts[e].stride(0) == ld_dt, "dt layout mismatch");
        TORCH_CHECK(Ss[e].is_cuda() && Ss[e].dtype() == torch::kFloat32 && Ss[e].is_contiguous(), "S must be contiguous fp32");
        TORCH_CHECK(tiles[e].is_cuda() && tiles[e].dtype() == torch::kFloat32 && tiles[e].is_contiguous(), "tiles must be contiguous fp32");
        TORCH_CHECK(ctls[e].is_cuda() && ctls[e].dtype() == torch::kInt32 && ctls[e].is_contiguous(), "ctl must be contiguous int32");
        y_ptrs.set(e, reinterpret_cast<const __nv_bfloat16*>(ys[e].data_ptr<at::BFloat16>()));
        dt_ptrs.set(e, dts[e].data_ptr<float>());
        s_ptrs.set(e, Ss[e].data_ptr<float>());
        t_ptrs.set(e, tiles[e].data_ptr<float>());
        ctl_ptrs.set(e, ctls[e].data_ptr<int32_t>());
    }

    const float* a_p = A.data_ptr<float>();
    const float* ds_p = d_skip.data_ptr<float>();
    auto* o_p = reinterpret_cast<__nv_bfloat16*>(out_all.data_ptr<at::BFloat16>());

    if ((D % 16) == 0) {
        launch_m2_ssm_walk_multi<16>(y_ptrs, dt_ptrs, a_p, ds_p, s_ptrs, t_ptrs, ctl_ptrs, o_p, ldy, ld_dt, ld_out, (int)M, H, D, (int)G, E, write_final, st);
    } else {
        launch_m2_ssm_walk_multi<8>(y_ptrs, dt_ptrs, a_p, ds_p, s_ptrs, t_ptrs, ctl_ptrs, o_p, ldy, ld_dt, ld_out, (int)M, H, D, (int)G, E, write_final, st);
    }
}

void mamba2_commit_indexed_cuda(
    torch::Tensor rec_x,
    torch::Tensor rec_y,
    torch::Tensor rec_dt,
    torch::Tensor idx,
    torch::Tensor S,
    torch::Tensor conv_st,
    torch::Tensor A,
    int64_t G,
    int64_t n
) {
    if (n <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(S.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)S.size(1);
    const int D = (int)S.size(2);
    const int N = (int)S.size(3);
    const int C = (int)conv_st.size(1);
    const int S_taps = (int)conv_st.size(2);
    TORCH_CHECK(N == M2_N && (D % 8) == 0 && G >= 1 && (H % (int)G) == 0 && S_taps >= 1 && S_taps <= 4,
                "mamba2_commit_indexed_cuda unsupported geometry");
    TORCH_CHECK(rec_x.is_cuda() && rec_x.dtype() == torch::kBFloat16 && rec_x.stride(1) == 1, "rec_x layout");
    TORCH_CHECK(rec_y.is_cuda() && rec_y.dtype() == torch::kBFloat16 && rec_y.stride(1) == 1 && (rec_y.stride(0) % 4) == 0, "rec_y layout");
    TORCH_CHECK(rec_dt.is_cuda() && rec_dt.dtype() == torch::kFloat32 && rec_dt.stride(1) == 1, "rec_dt layout");
    TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt64 && idx.is_contiguous(), "idx int64 contiguous");
    TORCH_CHECK(S.is_cuda() && S.dtype() == torch::kFloat32 && S.is_contiguous(), "S fp32 contiguous");
    TORCH_CHECK(conv_st.is_cuda() && conv_st.dtype() == torch::kBFloat16 && conv_st.stride(2) == 1, "conv_st layout");
    TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kFloat32 && A.is_contiguous() && A.numel() == H, "A fp32 [H]");

    const auto* rx_p = reinterpret_cast<const __nv_bfloat16*>(rec_x.data_ptr<at::BFloat16>());
    const auto* ry_p = reinterpret_cast<const __nv_bfloat16*>(rec_y.data_ptr<at::BFloat16>());
    const float* rdt_p = rec_dt.data_ptr<float>();
    const int64_t* idx_p = idx.data_ptr<int64_t>();
    float* s_p = S.data_ptr<float>();
    auto* c_p = reinterpret_cast<__nv_bfloat16*>(conv_st.data_ptr<at::BFloat16>());
    const float* a_p = A.data_ptr<float>();

    const int64_t ldx = rec_x.stride(0);
    const int64_t ldy = rec_y.stride(0);
    const int64_t ld_dt = rec_dt.stride(0);
    const int64_t stride_cc = conv_st.stride(1);
    const int n_tok = (int)std::min(rec_x.size(0), std::min(rec_y.size(0), rec_dt.size(0)));
    TORCH_CHECK(idx.numel() >= n, "idx length < n");

    if ((D % 16) == 0) {
        dispatch_commit_indexed_staps<16>(S_taps, rx_p, ry_p, rdt_p, idx_p, s_p, c_p, a_p, ldx, ldy, ld_dt, stride_cc, H, D, (int)G, C, (int)n, n_tok, st);
    } else {
        dispatch_commit_indexed_staps<8>(S_taps, rx_p, ry_p, rdt_p, idx_p, s_p, c_p, a_p, ldx, ldy, ld_dt, stride_cc, H, D, (int)G, C, (int)n, n_tok, st);
    }
}

void mamba2_commit_layers_multi_cuda(
    std::vector<torch::Tensor> rec_ys,
    std::vector<torch::Tensor> rec_dts,
    std::vector<torch::Tensor> rec_xs,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> convs,
    std::vector<torch::Tensor> As,
    std::vector<std::vector<int64_t>> paths,
    int64_t L,
    int64_t E,
    int64_t G
) {
    TORCH_CHECK(L >= 1 && E >= 1 && E <= 8, "mamba2_commit_layers_multi_cuda requires L >= 1 and 1 <= E <= 8");
    TORCH_CHECK((int64_t)rec_ys.size() == L * E && (int64_t)rec_dts.size() == L * E &&
                (int64_t)rec_xs.size() == L * E && (int64_t)Ss.size() == L * E &&
                (int64_t)convs.size() == L * E && (int64_t)As.size() == L,
                "mamba2_commit_layers_multi_cuda vector length mismatch");
    TORCH_CHECK((int64_t)paths.size() == E, "paths length must equal E");

    Int8 n_arr{};
    Path8x32 p_arr{};
    bool any_active = false;
    int64_t max_row_idx[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (int e = 0; e < (int)E; ++e) {
        const int ne = (int)paths[e].size();
        TORCH_CHECK(ne >= 0 && ne <= 32, "path length must be <= 32");
        n_arr.set(e, ne);
        if (ne > 0) any_active = true;
        for (int i = 0; i < ne; ++i) {
            const int64_t r = paths[e][i];
            TORCH_CHECK(r >= 0 && r < 256, "path row index out of uint8 range");
            if (r > max_row_idx[e]) max_row_idx[e] = r;
            p_arr.set(e, i, (uint8_t)r);
        }
    }
    if (!any_active) return;

    const at::cuda::OptionalCUDAGuard guard(Ss[0].device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(Ss[0].dim() == 4 && Ss[0].size(0) == 1 && convs[0].dim() == 3 && convs[0].size(0) == 1,
                "mamba2_commit_layers_multi_cuda expects S [1,H,D,N] and conv [1,C,S_taps]");
    const int H = (int)Ss[0].size(1);
    const int D = (int)Ss[0].size(2);
    const int N = (int)Ss[0].size(3);
    const int C = (int)convs[0].size(1);
    const int S_taps = (int)convs[0].size(2);
    TORCH_CHECK(N == M2_N && (D % 8) == 0 && G >= 1 && (H % (int)G) == 0 && S_taps >= 1 && S_taps <= 4,
                "mamba2_commit_layers_multi_cuda unsupported geometry");

    const int64_t ldy = rec_ys[0].stride(0);
    const int64_t ld_dt = rec_dts[0].stride(0);
    const int64_t ldx = rec_xs[0].stride(0);
    const int64_t stride_cc = convs[0].stride(1);
    TORCH_CHECK((ldy % 4) == 0, "rec_y stride(0) must be divisible by 4");

    // Single launch for all L <= 32 layers (Cascade-3 has 23 Mamba layers -> 1 launch total!).
    for (int l0 = 0; l0 < (int)L; l0 += M2_MAX_COMMIT_LAYERS) {
        const int lc = ((int)L - l0 < M2_MAX_COMMIT_LAYERS) ? ((int)L - l0) : M2_MAX_COMMIT_LAYERS;
        M2Layers32 layers{};
        int64_t lane_min_tok[8];
        for (int e = 0; e < 8; ++e) lane_min_tok[e] = std::numeric_limits<int64_t>::max();
        for (int li = 0; li < lc; ++li) {
            const int l = l0 + li;
            M2LayerPtr8& dst = layers.item[li];
            TORCH_CHECK(As[l].is_cuda() && As[l].dtype() == torch::kFloat32 && As[l].is_contiguous(), "A fp32 contiguous");
            dst.A = As[l].data_ptr<float>();
            const int base = l * (int)E;
            for (int e = 0; e < (int)E; ++e) {
                const int idx = base + e;
                TORCH_CHECK(rec_ys[idx].stride(0) == ldy && rec_ys[idx].stride(1) == 1, "rec_y stride mismatch");
                TORCH_CHECK(rec_dts[idx].stride(0) == ld_dt && rec_dts[idx].stride(1) == 1, "rec_dt stride mismatch");
                TORCH_CHECK(rec_xs[idx].stride(0) == ldx && rec_xs[idx].stride(1) == 1, "rec_x stride mismatch");
                TORCH_CHECK(convs[idx].stride(1) == stride_cc && convs[idx].stride(2) == 1, "conv stride mismatch");
                TORCH_CHECK(Ss[idx].is_contiguous(), "S contiguous");
                const int64_t cap_e = std::min(rec_xs[idx].size(0), std::min(rec_ys[idx].size(0), rec_dts[idx].size(0)));
                TORCH_CHECK(max_row_idx[e] < cap_e, "commit path row index exceeds record buffer rows");
                if (cap_e < lane_min_tok[e]) lane_min_tok[e] = cap_e;
                dst.ry.set(e, reinterpret_cast<const __nv_bfloat16*>(rec_ys[idx].data_ptr<at::BFloat16>()));
                dst.rdt.set(e, rec_dts[idx].data_ptr<float>());
                dst.rx.set(e, reinterpret_cast<const __nv_bfloat16*>(rec_xs[idx].data_ptr<at::BFloat16>()));
                dst.s.set(e, Ss[idx].data_ptr<float>());
                dst.conv.set(e, reinterpret_cast<__nv_bfloat16*>(convs[idx].data_ptr<at::BFloat16>()));
            }
        }
        Int8 n_tok_arr{};
        for (int e = 0; e < (int)E; ++e) {
            n_tok_arr.set(e, (lane_min_tok[e] == std::numeric_limits<int64_t>::max()) ? 0 : (int32_t)lane_min_tok[e]);
        }
        if ((D % 16) == 0) {
            dispatch_commit_layers_staps<16>(S_taps, layers, n_arr, p_arr, ldy, ld_dt, ldx, stride_cc, H, D, (int)G, C, lc, (int)E, n_tok_arr, st);
        } else {
            dispatch_commit_layers_staps<8>(S_taps, layers, n_arr, p_arr, ldy, ld_dt, ldx, stride_cc, H, D, (int)G, C, lc, (int)E, n_tok_arr, st);
        }
    }
}

void mamba2_chunk_conv_dyn_cuda(
    torch::Tensor xbc_raw,
    torch::Tensor dt_raw,
    torch::Tensor conv_st,
    torch::Tensor wc,
    torch::Tensor cb,
    torch::Tensor dt_bias,
    torch::Tensor x_out,
    torch::Tensor B_pack,
    torch::Tensor C_pack,
    torch::Tensor dt_out,
    int64_t H,
    int64_t D,
    int64_t N,
    int64_t G,
    int64_t chunk_size,
    double dt_min,
    double dt_max
) {
    const int T = (int)xbc_raw.size(0);
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(xbc_raw.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int CD = (int)wc.size(0);
    const int S_taps = (int)wc.size(1) - 1;
    const int I = (int)(H * D);
    const int GN = (int)(G * N);
    const int Q = (int)chunk_size;
    const int nc = (T + Q - 1) / Q;
    const int T_pad = nc * Q;

    TORCH_CHECK(S_taps >= 1 && S_taps <= 4 && CD == I + 2 * GN, "mamba2_chunk_conv_dyn_cuda geometry");
    TORCH_CHECK(xbc_raw.is_cuda() && xbc_raw.dtype() == torch::kBFloat16 && xbc_raw.stride(1) == 1, "xbc_raw bf16");
    TORCH_CHECK(dt_raw.is_cuda() && dt_raw.dtype() == torch::kBFloat16 && dt_raw.stride(1) == 1, "dt_raw bf16");
    TORCH_CHECK(conv_st.is_cuda() && conv_st.dtype() == torch::kBFloat16 && conv_st.stride(2) == 1, "conv_st bf16");
    TORCH_CHECK(wc.is_cuda() && wc.dtype() == torch::kBFloat16 && wc.is_contiguous(), "wc bf16");
    TORCH_CHECK(cb.is_cuda() && cb.dtype() == torch::kBFloat16 && cb.is_contiguous(), "cb bf16");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.dtype() == torch::kFloat32 && dt_bias.is_contiguous(), "dt_bias fp32");
    TORCH_CHECK(x_out.is_cuda() && x_out.dtype() == torch::kBFloat16 && x_out.is_contiguous(), "x_out bf16");
    TORCH_CHECK(B_pack.is_cuda() && B_pack.dtype() == torch::kFloat32 && B_pack.is_contiguous(), "B_pack fp32");
    TORCH_CHECK(C_pack.is_cuda() && C_pack.dtype() == torch::kFloat32 && C_pack.is_contiguous(), "C_pack fp32");
    TORCH_CHECK(dt_out.is_cuda() && dt_out.dtype() == torch::kFloat32 && dt_out.is_contiguous(), "dt_out fp32");

    int clamp_flags = 0;
    if (dt_min > 0.0) clamp_flags |= 1;
    if (std::isfinite(dt_max)) clamp_flags |= 2;
    const float dt_min_f = (float)dt_min;
    const float dt_max_f = std::isfinite(dt_max) ? (float)dt_max : 0.0f;

    const auto* xbc_p = reinterpret_cast<const __nv_bfloat16*>(xbc_raw.data_ptr<at::BFloat16>());
    const auto* dtr_p = reinterpret_cast<const __nv_bfloat16*>(dt_raw.data_ptr<at::BFloat16>());
    auto* st_p = reinterpret_cast<__nv_bfloat16*>(conv_st.data_ptr<at::BFloat16>());
    const auto* wc_p = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>());
    const auto* cb_p = reinterpret_cast<const __nv_bfloat16*>(cb.data_ptr<at::BFloat16>());
    const float* dtb_p = dt_bias.data_ptr<float>();
    auto* xo_p = reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr<at::BFloat16>());
    float* bp_p = B_pack.data_ptr<float>();
    float* cp_p = C_pack.data_ptr<float>();
    float* dto_p = dt_out.data_ptr<float>();

    switch (S_taps) {
        case 1: launch_m2_chunk_conv_dyn<1, false>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, (void*)bp_p, (void*)cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
        case 2: launch_m2_chunk_conv_dyn<2, false>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, (void*)bp_p, (void*)cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
        case 3: launch_m2_chunk_conv_dyn<3, false>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, (void*)bp_p, (void*)cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
        case 4: launch_m2_chunk_conv_dyn<4, false>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, (void*)bp_p, (void*)cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
    }
}

void mamba2_chunk_conv_dyn_bf16_cuda(
    torch::Tensor xbc_raw,
    torch::Tensor dt_raw,
    torch::Tensor conv_st,
    torch::Tensor wc,
    torch::Tensor cb,
    torch::Tensor dt_bias,
    torch::Tensor x_out,
    torch::Tensor B_pack_bf16,
    torch::Tensor C_pack_bf16,
    torch::Tensor dt_out,
    int64_t H,
    int64_t D,
    int64_t N,
    int64_t G,
    int64_t chunk_size,
    double dt_min,
    double dt_max
) {
    const int T = (int)xbc_raw.size(0);
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(xbc_raw.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int CD = (int)wc.size(0);
    const int S_taps = (int)wc.size(1) - 1;
    const int I = (int)(H * D);
    const int GN = (int)(G * N);
    const int Q = (int)chunk_size;
    const int nc = (T + Q - 1) / Q;
    const int T_pad = nc * Q;

    TORCH_CHECK(S_taps >= 1 && S_taps <= 4 && CD == I + 2 * GN, "mamba2_chunk_conv_dyn_bf16_cuda geometry");
    TORCH_CHECK(xbc_raw.is_cuda() && xbc_raw.dtype() == torch::kBFloat16 && xbc_raw.stride(1) == 1, "xbc_raw bf16");
    TORCH_CHECK(dt_raw.is_cuda() && dt_raw.dtype() == torch::kBFloat16 && dt_raw.stride(1) == 1, "dt_raw bf16");
    TORCH_CHECK(conv_st.is_cuda() && conv_st.dtype() == torch::kBFloat16 && conv_st.stride(2) == 1, "conv_st bf16");
    TORCH_CHECK(wc.is_cuda() && wc.dtype() == torch::kBFloat16 && wc.is_contiguous(), "wc bf16");
    TORCH_CHECK(cb.is_cuda() && cb.dtype() == torch::kBFloat16 && cb.is_contiguous(), "cb bf16");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.dtype() == torch::kFloat32 && dt_bias.is_contiguous(), "dt_bias fp32");
    TORCH_CHECK(x_out.is_cuda() && x_out.dtype() == torch::kBFloat16 && x_out.is_contiguous(), "x_out bf16");
    TORCH_CHECK(B_pack_bf16.is_cuda() && B_pack_bf16.dtype() == torch::kBFloat16 && B_pack_bf16.is_contiguous(), "B_pack_bf16 bf16");
    TORCH_CHECK(C_pack_bf16.is_cuda() && C_pack_bf16.dtype() == torch::kBFloat16 && C_pack_bf16.is_contiguous(), "C_pack_bf16 bf16");
    TORCH_CHECK(dt_out.is_cuda() && dt_out.dtype() == torch::kFloat32 && dt_out.is_contiguous(), "dt_out fp32");

    int clamp_flags = 0;
    if (dt_min > 0.0) clamp_flags |= 1;
    if (std::isfinite(dt_max)) clamp_flags |= 2;
    const float dt_min_f = (float)dt_min;
    const float dt_max_f = std::isfinite(dt_max) ? (float)dt_max : 0.0f;

    const auto* xbc_p = reinterpret_cast<const __nv_bfloat16*>(xbc_raw.data_ptr<at::BFloat16>());
    const auto* dtr_p = reinterpret_cast<const __nv_bfloat16*>(dt_raw.data_ptr<at::BFloat16>());
    auto* st_p = reinterpret_cast<__nv_bfloat16*>(conv_st.data_ptr<at::BFloat16>());
    const auto* wc_p = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>());
    const auto* cb_p = reinterpret_cast<const __nv_bfloat16*>(cb.data_ptr<at::BFloat16>());
    const float* dtb_p = dt_bias.data_ptr<float>();
    auto* xo_p = reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr<at::BFloat16>());
    void* bp_p = (void*)B_pack_bf16.data_ptr<at::BFloat16>();
    void* cp_p = (void*)C_pack_bf16.data_ptr<at::BFloat16>();
    float* dto_p = dt_out.data_ptr<float>();

    switch (S_taps) {
        case 1: launch_m2_chunk_conv_dyn<1, true>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, bp_p, cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
        case 2: launch_m2_chunk_conv_dyn<2, true>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, bp_p, cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
        case 3: launch_m2_chunk_conv_dyn<3, true>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, bp_p, cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
        case 4: launch_m2_chunk_conv_dyn<4, true>(xbc_p, dtr_p, st_p, wc_p, cb_p, dtb_p, xo_p, bp_p, cp_p, dto_p, xbc_raw.stride(0), dt_raw.stride(0), conv_st.stride(1), wc.stride(0), T, T_pad, (int)H, I, GN, (int)N, (int)G, CD, Q, dt_min_f, dt_max_f, clamp_flags, st); break;
    }
}

void mamba2_ssd_prep_cuda(
    torch::Tensor x,
    torch::Tensor dt,
    torch::Tensor A,
    torch::Tensor acum,
    torch::Tensor exp_acum,
    torch::Tensor tot_decay,
    torch::Tensor xdt,
    torch::Tensor xdt_dec_T,
    int64_t G,
    int64_t chunk_size
) {
    const int T = (int)x.size(0);
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)x.size(1);
    const int D = (int)x.size(2);
    const int Q = (int)chunk_size;
    const int nc = (T + Q - 1) / Q;
    TORCH_CHECK(Q >= 1 && Q <= 256 && G >= 1 && (H % (int)G) == 0, "mamba2_ssd_prep_cuda invalid Q/H/G");
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be contiguous CUDA");
    TORCH_CHECK(dt.is_cuda() && dt.dtype() == torch::kFloat32 && dt.is_contiguous(), "dt fp32 contiguous");
    TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kFloat32 && A.is_contiguous(), "A fp32 contiguous");

    dim3 grid(nc, H);
    if (x.dtype() == torch::kBFloat16) {
        mamba2_ssd_prep_heads_kernel<true><<<grid, dim3(256), 0, st>>>(
            (const void*)x.data_ptr<at::BFloat16>(), dt.data_ptr<float>(), A.data_ptr<float>(),
            acum.data_ptr<float>(), exp_acum.data_ptr<float>(), tot_decay.data_ptr<float>(),
            xdt.data_ptr<float>(), xdt_dec_T.data_ptr<float>(),
            T, H, D, (int)G, Q
        );
    } else {
        TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be bf16 or fp32");
        mamba2_ssd_prep_heads_kernel<false><<<grid, dim3(256), 0, st>>>(
            (const void*)x.data_ptr<float>(), dt.data_ptr<float>(), A.data_ptr<float>(),
            acum.data_ptr<float>(), exp_acum.data_ptr<float>(), tot_decay.data_ptr<float>(),
            xdt.data_ptr<float>(), xdt_dec_T.data_ptr<float>(),
            T, H, D, (int)G, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_prep_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_pack_bc_cuda(
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor B_pack,
    torch::Tensor C_pack,
    int64_t chunk_size
) {
    const int T = (int)B.size(0);
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(B.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int G = (int)B.size(1);
    const int N = (int)B.size(2);
    const int Q = (int)chunk_size;
    const int nc = (T + Q - 1) / Q;
    TORCH_CHECK(B.is_cuda() && B.is_contiguous() && C.is_cuda() && C.is_contiguous() && B.dtype() == C.dtype(),
                "B/C contiguous CUDA matching dtype");

    dim3 grid(nc, G);
    if (B.dtype() == torch::kBFloat16) {
        mamba2_ssd_pack_bc_kernel<true><<<grid, dim3(256), 0, st>>>(
            (const void*)B.data_ptr<at::BFloat16>(), (const void*)C.data_ptr<at::BFloat16>(),
            B_pack.data_ptr<float>(), C_pack.data_ptr<float>(), T, G, N, Q
        );
    } else {
        TORCH_CHECK(B.dtype() == torch::kFloat32, "B/C must be bf16 or fp32");
        mamba2_ssd_pack_bc_kernel<false><<<grid, dim3(256), 0, st>>>(
            (const void*)B.data_ptr<float>(), (const void*)C.data_ptr<float>(),
            B_pack.data_ptr<float>(), C_pack.data_ptr<float>(), T, G, N, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_pack_bc_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_mask_cb_cuda(
    torch::Tensor CB,
    torch::Tensor acum,
    torch::Tensor Mx
) {
    const at::cuda::OptionalCUDAGuard guard(CB.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(CB.is_cuda() && CB.dtype() == torch::kFloat32 && CB.is_contiguous(), "CB fp32 contiguous");
    TORCH_CHECK(acum.is_cuda() && acum.dtype() == torch::kFloat32 && acum.is_contiguous(), "acum fp32 contiguous");
    TORCH_CHECK(Mx.is_cuda() && Mx.dtype() == torch::kFloat32 && Mx.is_contiguous(), "Mx fp32 contiguous");
    const int nc = (int)acum.size(0);
    const int G = (int)acum.size(1);
    const int rep = (int)acum.size(2);
    const int Q = (int)acum.size(3);
    if (nc == 0 || Q == 0) return;
    dim3 grid(nc * G * rep, Q);
    mamba2_ssd_mask_cb_kernel<<<grid, dim3(128), 0, st>>>(
        CB.data_ptr<float>(), acum.data_ptr<float>(), Mx.data_ptr<float>(), rep, Q
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_mask_cb_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_state_scan_cuda(
    torch::Tensor S0,
    torch::Tensor chunk_states,
    torch::Tensor tot_decay,
    torch::Tensor S_in,
    torch::Tensor S_final
) {
    const at::cuda::OptionalCUDAGuard guard(S0.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int nc = (int)chunk_states.size(0);
    const int H = (int)S0.size(0);
    const int D = (int)S0.size(1);
    const int N = (int)S0.size(2);
    const int dn = D * N;
    TORCH_CHECK((dn % 4) == 0, "D * N must be divisible by 4");
    TORCH_CHECK(S0.is_cuda() && S0.dtype() == torch::kFloat32 && S0.is_contiguous(), "S0 fp32");
    TORCH_CHECK(chunk_states.is_cuda() && chunk_states.dtype() == torch::kFloat32 && chunk_states.is_contiguous(), "chunk_states fp32");
    TORCH_CHECK(tot_decay.is_cuda() && tot_decay.dtype() == torch::kFloat32 && tot_decay.is_contiguous(), "tot_decay fp32");
    TORCH_CHECK(S_in.is_cuda() && S_in.dtype() == torch::kFloat32 && S_in.is_contiguous(), "S_in fp32");
    TORCH_CHECK(S_final.is_cuda() && S_final.dtype() == torch::kFloat32 && S_final.is_contiguous(), "S_final fp32");
    if (nc == 0) {
        S_final.copy_(S0);
        return;
    }
    const int dn4 = dn >> 2;
    dim3 grid(H, (dn4 + 255) / 256);
    mamba2_ssd_state_scan_f4_kernel<<<grid, dim3(256), 0, st>>>(
        S0.data_ptr<float>(), chunk_states.data_ptr<float>(), tot_decay.data_ptr<float>(),
        S_in.data_ptr<float>(), S_final.data_ptr<float>(), nc, H, dn4
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_state_scan_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_epilogue_f32_cuda(
    torch::Tensor y_intra,
    torch::Tensor y_inter,
    torch::Tensor exp_acum,
    torch::Tensor y_out,
    int64_t T
) {
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(y_intra.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int G = (int)exp_acum.size(1);
    const int rep = (int)exp_acum.size(2);
    const int Q = (int)exp_acum.size(3);
    const int H = G * rep;
    const int D = (int)y_intra.size(4);
    mamba2_ssd_epilogue_kernel<false, false><<<dim3((int)T, H), dim3(128), 0, st>>>(
        y_intra.data_ptr<float>(), y_inter.data_ptr<float>(), exp_acum.data_ptr<float>(),
        nullptr, nullptr, (void*)y_out.data_ptr<float>(), H, D, G, Q
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_epilogue_f32_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_epilogue_skip_bf16_cuda(
    torch::Tensor y_intra,
    torch::Tensor y_inter,
    torch::Tensor exp_acum,
    torch::Tensor x,
    torch::Tensor d_skip,
    torch::Tensor y_out,
    int64_t T
) {
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(y_intra.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int G = (int)exp_acum.size(1);
    const int rep = (int)exp_acum.size(2);
    const int Q = (int)exp_acum.size(3);
    const int H = G * rep;
    const int D = (int)y_intra.size(4);
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x contiguous CUDA");
    TORCH_CHECK(d_skip.is_cuda() && d_skip.dtype() == torch::kFloat32 && d_skip.is_contiguous(), "d_skip fp32");
    TORCH_CHECK(y_out.is_cuda() && y_out.dtype() == torch::kBFloat16 && y_out.is_contiguous(), "y_out bf16");
    if (x.dtype() == torch::kBFloat16) {
        mamba2_ssd_epilogue_kernel<true, true><<<dim3((int)T, H), dim3(128), 0, st>>>(
            y_intra.data_ptr<float>(), y_inter.data_ptr<float>(), exp_acum.data_ptr<float>(),
            (const void*)x.data_ptr<at::BFloat16>(), d_skip.data_ptr<float>(),
            (void*)y_out.data_ptr<at::BFloat16>(), H, D, G, Q
        );
    } else {
        TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be bf16 or fp32");
        mamba2_ssd_epilogue_kernel<true, false><<<dim3((int)T, H), dim3(128), 0, st>>>(
            y_intra.data_ptr<float>(), y_inter.data_ptr<float>(), exp_acum.data_ptr<float>(),
            (const void*)x.data_ptr<float>(), d_skip.data_ptr<float>(),
            (void*)y_out.data_ptr<at::BFloat16>(), H, D, G, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_epilogue_skip_bf16_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_prep_bf16_cuda(
    torch::Tensor x,
    torch::Tensor dt,
    torch::Tensor A,
    torch::Tensor acum,
    torch::Tensor exp_acum,
    torch::Tensor tot_decay,
    torch::Tensor xdt_bf16,
    torch::Tensor xdt_dec_T_bf16,
    int64_t G,
    int64_t chunk_size
) {
    const int T = (int)x.size(0);
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)x.size(1);
    const int D = (int)x.size(2);
    const int Q = (int)chunk_size;
    const int nc = (T + Q - 1) / Q;
    TORCH_CHECK(Q >= 1 && Q <= 256 && G >= 1 && (H % (int)G) == 0, "mamba2_ssd_prep_bf16_cuda invalid Q/H/G");
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be contiguous CUDA");
    TORCH_CHECK(dt.is_cuda() && dt.dtype() == torch::kFloat32 && dt.is_contiguous(), "dt fp32 contiguous");
    TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kFloat32 && A.is_contiguous(), "A fp32 contiguous");
    TORCH_CHECK(xdt_bf16.is_cuda() && xdt_bf16.dtype() == torch::kBFloat16 && xdt_bf16.is_contiguous(), "xdt_bf16 bf16");
    TORCH_CHECK(xdt_dec_T_bf16.is_cuda() && xdt_dec_T_bf16.dtype() == torch::kBFloat16 && xdt_dec_T_bf16.is_contiguous(), "xdt_dec_T_bf16 bf16");

    auto* xdt_p = reinterpret_cast<__nv_bfloat16*>(xdt_bf16.data_ptr<at::BFloat16>());
    auto* xdt_dt_p = reinterpret_cast<__nv_bfloat16*>(xdt_dec_T_bf16.data_ptr<at::BFloat16>());
    dim3 grid(nc, H);
    if (x.dtype() == torch::kBFloat16) {
        mamba2_ssd_prep_bf16_kernel<true><<<grid, dim3(256), 0, st>>>(
            (const void*)x.data_ptr<at::BFloat16>(), dt.data_ptr<float>(), A.data_ptr<float>(),
            acum.data_ptr<float>(), exp_acum.data_ptr<float>(), tot_decay.data_ptr<float>(),
            xdt_p, xdt_dt_p, T, H, D, (int)G, Q
        );
    } else {
        TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be bf16 or fp32");
        mamba2_ssd_prep_bf16_kernel<false><<<grid, dim3(256), 0, st>>>(
            (const void*)x.data_ptr<float>(), dt.data_ptr<float>(), A.data_ptr<float>(),
            acum.data_ptr<float>(), exp_acum.data_ptr<float>(), tot_decay.data_ptr<float>(),
            xdt_p, xdt_dt_p, T, H, D, (int)G, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_prep_bf16_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_pack_bc_bf16_cuda(
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor B_pack_bf16,
    torch::Tensor C_pack_bf16,
    int64_t chunk_size
) {
    const int T = (int)B.size(0);
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(B.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int G = (int)B.size(1);
    const int N = (int)B.size(2);
    const int Q = (int)chunk_size;
    const int nc = (T + Q - 1) / Q;
    TORCH_CHECK(B.is_cuda() && B.is_contiguous() && C.is_cuda() && C.is_contiguous() && B.dtype() == C.dtype(),
                "B/C contiguous CUDA matching dtype");
    TORCH_CHECK(B_pack_bf16.is_cuda() && B_pack_bf16.dtype() == torch::kBFloat16 && B_pack_bf16.is_contiguous(), "B_pack_bf16 bf16");
    TORCH_CHECK(C_pack_bf16.is_cuda() && C_pack_bf16.dtype() == torch::kBFloat16 && C_pack_bf16.is_contiguous(), "C_pack_bf16 bf16");

    auto* bp = reinterpret_cast<__nv_bfloat16*>(B_pack_bf16.data_ptr<at::BFloat16>());
    auto* cp = reinterpret_cast<__nv_bfloat16*>(C_pack_bf16.data_ptr<at::BFloat16>());
    dim3 grid(nc, G);
    if (B.dtype() == torch::kBFloat16) {
        mamba2_ssd_pack_bc_bf16_kernel<true><<<grid, dim3(256), 0, st>>>(
            (const void*)B.data_ptr<at::BFloat16>(), (const void*)C.data_ptr<at::BFloat16>(),
            bp, cp, T, G, N, Q
        );
    } else {
        TORCH_CHECK(B.dtype() == torch::kFloat32, "B/C must be bf16 or fp32");
        mamba2_ssd_pack_bc_bf16_kernel<false><<<grid, dim3(256), 0, st>>>(
            (const void*)B.data_ptr<float>(), (const void*)C.data_ptr<float>(),
            bp, cp, T, G, N, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_pack_bc_bf16_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_mask_cb_bf16_cuda(
    torch::Tensor CB_bf16,
    torch::Tensor acum,
    torch::Tensor Mx_bf16
) {
    const at::cuda::OptionalCUDAGuard guard(CB_bf16.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(CB_bf16.is_cuda() && CB_bf16.dtype() == torch::kBFloat16 && CB_bf16.is_contiguous(), "CB_bf16 bf16");
    TORCH_CHECK(acum.is_cuda() && acum.dtype() == torch::kFloat32 && acum.is_contiguous(), "acum fp32");
    TORCH_CHECK(Mx_bf16.is_cuda() && Mx_bf16.dtype() == torch::kBFloat16 && Mx_bf16.is_contiguous(), "Mx_bf16 bf16");
    const int nc = (int)acum.size(0);
    const int G = (int)acum.size(1);
    const int rep = (int)acum.size(2);
    const int Q = (int)acum.size(3);
    if (nc == 0 || Q == 0) return;

    const auto* cb_p = reinterpret_cast<const __nv_bfloat16*>(CB_bf16.data_ptr<at::BFloat16>());
    auto* mx_p = reinterpret_cast<__nv_bfloat16*>(Mx_bf16.data_ptr<at::BFloat16>());
    if ((Q & 3) == 0) {
        dim3 grid(nc * G * rep, (Q + 3) / 4);
        mamba2_ssd_mask_cb_bf16_vec4_kernel<<<grid, dim3(128), 0, st>>>(
            cb_p, acum.data_ptr<float>(), mx_p, rep, Q
        );
    } else {
        dim3 grid(nc * G * rep, Q);
        mamba2_ssd_mask_cb_bf16_scalar_kernel<<<grid, dim3(128), 0, st>>>(
            cb_p, acum.data_ptr<float>(), mx_p, rep, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_mask_cb_bf16_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_state_scan_bf16_cuda(
    torch::Tensor S0,
    torch::Tensor chunk_states_bf16,
    torch::Tensor tot_decay,
    torch::Tensor S_in_bf16,
    torch::Tensor S_final
) {
    const at::cuda::OptionalCUDAGuard guard(S0.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int nc = (int)chunk_states_bf16.size(0);
    const int H = (int)S0.size(0);
    const int D = (int)S0.size(1);
    const int N = (int)S0.size(2);
    const int dn = D * N;
    TORCH_CHECK((dn % 4) == 0, "D * N must be divisible by 4");
    TORCH_CHECK(S0.is_cuda() && S0.dtype() == torch::kFloat32 && S0.is_contiguous(), "S0 fp32");
    TORCH_CHECK(chunk_states_bf16.is_cuda() && chunk_states_bf16.dtype() == torch::kBFloat16 && chunk_states_bf16.is_contiguous(), "chunk_states_bf16 bf16");
    TORCH_CHECK(tot_decay.is_cuda() && tot_decay.dtype() == torch::kFloat32 && tot_decay.is_contiguous(), "tot_decay fp32");
    TORCH_CHECK(S_in_bf16.is_cuda() && S_in_bf16.dtype() == torch::kBFloat16 && S_in_bf16.is_contiguous(), "S_in_bf16 bf16");
    TORCH_CHECK(S_final.is_cuda() && S_final.dtype() == torch::kFloat32 && S_final.is_contiguous(), "S_final fp32");
    if (nc == 0) {
        S_final.copy_(S0);
        return;
    }
    const auto* cs_p = reinterpret_cast<const __nv_bfloat16*>(chunk_states_bf16.data_ptr<at::BFloat16>());
    auto* sin_p = reinterpret_cast<__nv_bfloat16*>(S_in_bf16.data_ptr<at::BFloat16>());
    if ((dn % 8) == 0) {
        const int dn8 = dn >> 3;
        dim3 grid(H, (dn8 + 255) / 256);
        mamba2_ssd_state_scan_bf16_f8_kernel<<<grid, dim3(256), 0, st>>>(
            S0.data_ptr<float>(), cs_p, tot_decay.data_ptr<float>(), sin_p, S_final.data_ptr<float>(),
            nc, H, dn8
        );
    } else {
        const int dn4 = dn >> 2;
        dim3 grid(H, (dn4 + 255) / 256);
        mamba2_ssd_state_scan_bf16_f4_kernel<<<grid, dim3(256), 0, st>>>(
            S0.data_ptr<float>(), cs_p, tot_decay.data_ptr<float>(), sin_p, S_final.data_ptr<float>(),
            nc, H, dn4
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_state_scan_bf16_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_epilogue_bf16_to_f32_cuda(
    torch::Tensor y_intra_bf16,
    torch::Tensor y_inter_bf16,
    torch::Tensor exp_acum,
    torch::Tensor y_out_f32,
    int64_t T
) {
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(y_intra_bf16.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(y_intra_bf16.is_cuda() && y_intra_bf16.dtype() == torch::kBFloat16 && y_intra_bf16.is_contiguous(), "y_intra_bf16 bf16");
    TORCH_CHECK(y_inter_bf16.is_cuda() && y_inter_bf16.dtype() == torch::kBFloat16 && y_inter_bf16.is_contiguous(), "y_inter_bf16 bf16");
    TORCH_CHECK(exp_acum.is_cuda() && exp_acum.dtype() == torch::kFloat32 && exp_acum.is_contiguous(), "exp_acum fp32");
    TORCH_CHECK(y_out_f32.is_cuda() && y_out_f32.dtype() == torch::kFloat32 && y_out_f32.is_contiguous(), "y_out_f32 fp32");
    const int G = (int)exp_acum.size(1);
    const int rep = (int)exp_acum.size(2);
    const int Q = (int)exp_acum.size(3);
    const int H = G * rep;
    const int D = (int)y_intra_bf16.size(4);
    const auto* yin_p = reinterpret_cast<const __nv_bfloat16*>(y_intra_bf16.data_ptr<at::BFloat16>());
    const auto* yit_p = reinterpret_cast<const __nv_bfloat16*>(y_inter_bf16.data_ptr<at::BFloat16>());
    if ((D & 3) == 0) {
        const int hd4 = H * (D >> 2);
        dim3 grid((int)T, (hd4 + 127) / 128);
        mamba2_ssd_epilogue_bf16_in_vec4_kernel<false, false><<<grid, dim3(128), 0, st>>>(
            yin_p, yit_p, exp_acum.data_ptr<float>(), nullptr, nullptr, (void*)y_out_f32.data_ptr<float>(),
            H, D, G, Q
        );
    } else {
        mamba2_ssd_epilogue_bf16_in_scalar_kernel<false, false><<<dim3((int)T, H), dim3(128), 0, st>>>(
            yin_p, yit_p, exp_acum.data_ptr<float>(), nullptr, nullptr, (void*)y_out_f32.data_ptr<float>(),
            H, D, G, Q
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_epilogue_bf16_to_f32_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_ssd_epilogue_bf16_skip_bf16_cuda(
    torch::Tensor y_intra_bf16,
    torch::Tensor y_inter_bf16,
    torch::Tensor exp_acum,
    torch::Tensor x,
    torch::Tensor d_skip,
    torch::Tensor y_out_bf16,
    int64_t T
) {
    if (T <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(y_intra_bf16.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(y_intra_bf16.is_cuda() && y_intra_bf16.dtype() == torch::kBFloat16 && y_intra_bf16.is_contiguous(), "y_intra_bf16 bf16");
    TORCH_CHECK(y_inter_bf16.is_cuda() && y_inter_bf16.dtype() == torch::kBFloat16 && y_inter_bf16.is_contiguous(), "y_inter_bf16 bf16");
    TORCH_CHECK(exp_acum.is_cuda() && exp_acum.dtype() == torch::kFloat32 && exp_acum.is_contiguous(), "exp_acum fp32");
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x contiguous CUDA");
    TORCH_CHECK(d_skip.is_cuda() && d_skip.dtype() == torch::kFloat32 && d_skip.is_contiguous(), "d_skip fp32");
    TORCH_CHECK(y_out_bf16.is_cuda() && y_out_bf16.dtype() == torch::kBFloat16 && y_out_bf16.is_contiguous(), "y_out_bf16 bf16");
    const int G = (int)exp_acum.size(1);
    const int rep = (int)exp_acum.size(2);
    const int Q = (int)exp_acum.size(3);
    const int H = G * rep;
    const int D = (int)y_intra_bf16.size(4);
    const auto* yin_p = reinterpret_cast<const __nv_bfloat16*>(y_intra_bf16.data_ptr<at::BFloat16>());
    const auto* yit_p = reinterpret_cast<const __nv_bfloat16*>(y_inter_bf16.data_ptr<at::BFloat16>());
    void* out_p = (void*)y_out_bf16.data_ptr<at::BFloat16>();
    const bool x_bf16 = (x.dtype() == torch::kBFloat16);
    TORCH_CHECK(x_bf16 || x.dtype() == torch::kFloat32, "x must be bf16 or fp32");
    const void* x_p = x_bf16 ? (const void*)x.data_ptr<at::BFloat16>() : (const void*)x.data_ptr<float>();

    if ((D & 3) == 0) {
        const int hd4 = H * (D >> 2);
        dim3 grid((int)T, (hd4 + 127) / 128);
        if (x_bf16) {
            mamba2_ssd_epilogue_bf16_in_vec4_kernel<true, true><<<grid, dim3(128), 0, st>>>(
                yin_p, yit_p, exp_acum.data_ptr<float>(), x_p, d_skip.data_ptr<float>(), out_p, H, D, G, Q
            );
        } else {
            mamba2_ssd_epilogue_bf16_in_vec4_kernel<true, false><<<grid, dim3(128), 0, st>>>(
                yin_p, yit_p, exp_acum.data_ptr<float>(), x_p, d_skip.data_ptr<float>(), out_p, H, D, G, Q
            );
        }
    } else {
        dim3 grid((int)T, H);
        if (x_bf16) {
            mamba2_ssd_epilogue_bf16_in_scalar_kernel<true, true><<<grid, dim3(128), 0, st>>>(
                yin_p, yit_p, exp_acum.data_ptr<float>(), x_p, d_skip.data_ptr<float>(), out_p, H, D, G, Q
            );
        } else {
            mamba2_ssd_epilogue_bf16_in_scalar_kernel<true, false><<<grid, dim3(128), 0, st>>>(
                yin_p, yit_p, exp_acum.data_ptr<float>(), x_p, d_skip.data_ptr<float>(), out_p, H, D, G, Q
            );
        }
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_ssd_epilogue_bf16_skip_bf16_cuda launch failed: ", cudaGetErrorString(err));
}

void mamba2_gated_rmsnorm_cuda(
    torch::Tensor o,
    torch::Tensor z,
    torch::Tensor w,
    torch::Tensor out,
    double eps,
    int64_t group_size,
    bool sigmoid
) {
    const int M = (int)o.size(0);
    if (M <= 0) return;
    const at::cuda::OptionalCUDAGuard guard(o.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(o.is_cuda() && o.dtype() == torch::kBFloat16 && o.dim() == 2 && o.stride(1) == 1, "o bf16 [M, D]");
    TORCH_CHECK(z.is_cuda() && z.dtype() == torch::kBFloat16 && z.dim() == 2 && z.stride(1) == 1, "z bf16 [M, D]");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1, "out bf16 [M, D]");
    const int D = (int)o.size(1);
    const int gs = (int)group_size;
    TORCH_CHECK(z.size(0) == M && z.size(1) == D && out.size(0) == M && out.size(1) == D, "o/z/out shape mismatch");
    TORCH_CHECK(gs >= 1 && (D % gs) == 0 && (int)w.numel() == D && w.is_cuda() && w.is_contiguous(), "group_size/w mismatch");

    const int G = D / gs;
    const auto* o_p = reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>());
    const auto* z_p = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>());
    auto* out_p = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const bool w_f32 = (w.dtype() == torch::kFloat32);
    TORCH_CHECK(w_f32 || w.dtype() == torch::kBFloat16, "w must be bf16 or fp32");
    const void* w_p = w_f32 ? (const void*)w.data_ptr<float>() : (const void*)w.data_ptr<at::BFloat16>();

    dim3 grid(M, G);
    dim3 block(256);
    const float eps_f = (float)eps;

    if (gs == 512) {
        if (!sigmoid && !w_f32) {
            mamba2_gated_rmsnorm_512_kernel<false, false><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f);
        } else if (!sigmoid && w_f32) {
            mamba2_gated_rmsnorm_512_kernel<false, true><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f);
        } else if (sigmoid && !w_f32) {
            mamba2_gated_rmsnorm_512_kernel<true, false><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f);
        } else {
            mamba2_gated_rmsnorm_512_kernel<true, true><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f);
        }
    } else {
        if (!sigmoid && !w_f32) {
            mamba2_gated_rmsnorm_generic_kernel<false, false><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f, gs);
        } else if (!sigmoid && w_f32) {
            mamba2_gated_rmsnorm_generic_kernel<false, true><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f, gs);
        } else if (sigmoid && !w_f32) {
            mamba2_gated_rmsnorm_generic_kernel<true, false><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f, gs);
        } else {
            mamba2_gated_rmsnorm_generic_kernel<true, true><<<grid, block, 0, st>>>(o_p, z_p, w_p, out_p, o.stride(0), z.stride(0), out.stride(0), eps_f, gs);
        }
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mamba2_gated_rmsnorm_cuda launch failed: ", cudaGetErrorString(err));
}
