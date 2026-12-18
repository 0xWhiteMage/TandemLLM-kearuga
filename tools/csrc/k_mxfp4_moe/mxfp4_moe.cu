#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <cstdlib>

// Shared SM121a bit-exact row-invariant W4A16 MXFP4 (`[1, 32]` E2M1 + UE8M0) MoE CUDA kernels (`tools/k_mxfp4_moe.py`).
//
// Unified arithmetic microkernel (`BK=64`, `ks=0..3`, hardware `cvt.rn.f16x2.e2m1x2` + `mma.sync.aligned.m16n8k16`)
// shared across BOTH:
//   - Decode/Verify (`M=1..64`): zero-sync device-side expert grouping (CUDA-Graph capturable!), loading each active
//     expert's packed weights ONCE across all its assigned tokens/pairs while preserving 0-bit row invariance
//     (`M=1 == M=2..64`, independent of expert occupancy or routing overlap!).
//   - Prefill (`M > 64`): zero-sync sort-free counting + prefix-sum tile builder + tiled `BM=64, BN=64, BK=64`
//     grouped Tensor-Core GEMM with expert-adjacent L2 tile scheduling.
//
// Supports non-gated activations: 0=none, 1=relu2, 2=clamped_relu2 (exact BF16 rounding point matching reference).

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

__device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 255) return 0.0f;
    if (u == 0) return 5.877471754111438e-39f;  // 2^-127
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint32_t decode_2fp4_scaled_bf16x2(uint8_t b, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    asm("{.reg .b8 q; cvt.u8.u32 q, %1; cvt.rn.f16x2.e2m1x2 %0, q;}"
        : "=r"(h2) : "r"(static_cast<uint32_t>(b)));
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    static constexpr float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    float2 f = make_float2(lut[b & 15], lut[(b >> 4) & 15]);
#endif
    __nv_bfloat162 out = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ void decode_16fp4_scaled(
    uint2 packed, float sc, uint32_t (&w_lo)[4], uint32_t (&w_hi)[4]
) {
    w_lo[0] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>(packed.x & 0xFFu), sc);
    w_lo[1] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>((packed.x >> 8) & 0xFFu), sc);
    w_lo[2] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>((packed.x >> 16) & 0xFFu), sc);
    w_lo[3] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>((packed.x >> 24) & 0xFFu), sc);
    w_hi[0] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>(packed.y & 0xFFu), sc);
    w_hi[1] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>((packed.y >> 8) & 0xFFu), sc);
    w_hi[2] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>((packed.y >> 16) & 0xFFu), sc);
    w_hi[3] = decode_2fp4_scaled_bf16x2(static_cast<uint8_t>((packed.y >> 24) & 0xFFu), sc);
}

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

template <int ACT_KIND>
__device__ __forceinline__ float apply_act_f32(float acc, float inv_clamp, float clamp_scale) {
    if constexpr (ACT_KIND == 1) {
        float r = fmaxf(acc, 0.0f);
        return r * r;
    } else if constexpr (ACT_KIND == 2) {
        if (acc <= 0.0f) return 0.0f;
        float z = acc * inv_clamp;
        float th;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(z));
#else
        float e = expf(-2.0f * z);
        th = (1.0f - e) / (1.0f + e);
#endif
        // Exact Mistral reference BF16 rounding point before squaring
        __nv_bfloat16 r = __float2bfloat16_rn(clamp_scale * th);
        float rf = __bfloat162float(r);
        return rf * rf;
    } else {
        return acc;
    }
}

// ---------------------------------------------------------------------------
// Stage A (Decode/Verify M <= 64): Zero-sync generalized expert map + active list
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) build_decode_expert_map_kernel(
    const int32_t* __restrict__ ids_flat,  // [P]
    int32_t* __restrict__ ex_cnt,          // [E]
    int32_t* __restrict__ ex_pairs,        // [E, CAP]
    int32_t* __restrict__ active_ex,       // [E]
    int32_t* __restrict__ active_n,        // [1]
    float* __restrict__ out_f32,           // [P, H_out] (zeroed only for invalid ex!)
    int P, int E, int CAP, int H_out
) {
    __shared__ int sh_has_inv;
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) ex_cnt[e] = 0;
    if (tid == 0) {
        active_n[0] = 0;
        sh_has_inv = 0;
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int ex = ids_flat[p];
        if (ex >= 0 && ex < E) {
            int slot = atomicAdd(&ex_cnt[ex], 1);
            if (slot == 0) {
                int pos = atomicAdd(&active_n[0], 1);
                active_ex[pos] = ex;
            }
            if (slot < CAP) {
                ex_pairs[(size_t)ex * CAP + slot] = p;
            }
        } else {
            sh_has_inv = 1;
        }
    }
    __syncthreads();

    if (sh_has_inv) {
        for (int p = 0; p < P; ++p) {
            int ex = ids_flat[p];
            if (ex < 0 || ex >= E) {
                float* dst = out_f32 + (size_t)p * H_out;
                for (int c = tid; c < H_out; c += 256) dst[c] = 0.0f;
            }
        }
    }
}

template <bool USE_CS>
__device__ __forceinline__ uint4 load_w4(const uint4* ptr) {
    if constexpr (USE_CS) {
        uint4 r;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
        return r;
    } else {
        return __ldg(ptr);
    }
}

// ---------------------------------------------------------------------------
// Stage B/D (Decode/Verify M <= 64): 128B-coalesced uint4 grouped MXFP4 GEMV
// ---------------------------------------------------------------------------
// 8 lanes/row read 8 consecutive 16B uint4 blocks (= 128B full DRAM cache line, 1 UE8M0 scale/lane).
// Reuses each decoded 32-weight block across up to 4 tokens routed to the same expert while executing
// the exact same K-stride-256 + fixed xor-tree reduction per row (strict 0-bit M=1 == M=2..64 invariance!).
__device__ __forceinline__ float2 decode_2fp4_f32(uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    asm("{.reg .b8 q; cvt.u8.u32 q, %1; cvt.rn.f16x2.e2m1x2 %0, q;}"
        : "=r"(h2) : "r"(b));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    static constexpr float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return make_float2(lut[b & 15], lut[(b >> 4) & 15]);
#endif
}

// Streamed 8-weight-at-a-time decode+dot (cuts register pressure by 24 FP32 regs/thread vs full float2[16] buffer,
// while executing the EXACT bit-for-bit identical FMA sequence for M=1 == M=2..64 row invariance!).
__device__ __forceinline__ float dot8_u32_bf16(uint32_t w32, uint4 xv, float s) {
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = decode_2fp4_f32(w32 & 0xFFu);
    float2 x0 = __bfloat1622float2(bx[0]);
    s = fmaf(f0.x, x0.x, s); s = fmaf(f0.y, x0.y, s);
    float2 f1 = decode_2fp4_f32((w32 >> 8) & 0xFFu);
    float2 x1 = __bfloat1622float2(bx[1]);
    s = fmaf(f1.x, x1.x, s); s = fmaf(f1.y, x1.y, s);
    float2 f2 = decode_2fp4_f32((w32 >> 16) & 0xFFu);
    float2 x2 = __bfloat1622float2(bx[2]);
    s = fmaf(f2.x, x2.x, s); s = fmaf(f2.y, x2.y, s);
    float2 f3 = decode_2fp4_f32((w32 >> 24) & 0xFFu);
    float2 x3 = __bfloat1622float2(bx[3]);
    s = fmaf(f3.x, x3.x, s); s = fmaf(f3.y, x3.y, s);
    return s;
}

__device__ __forceinline__ float dot32_u4_bf16_1(uint4 w4, float sc, const __nv_bfloat16* x32) {
    const uint4* xq = reinterpret_cast<const uint4*>(x32);
    float s = 0.0f;
    s = dot8_u32_bf16(w4.x, xq[0], s);
    s = dot8_u32_bf16(w4.y, xq[1], s);
    s = dot8_u32_bf16(w4.z, xq[2], s);
    s = dot8_u32_bf16(w4.w, xq[3], s);
    return s * sc;
}

__device__ __forceinline__ void dot8_u32_bf16_2(uint32_t w32, uint4 xv0, uint4 xv1, float& s0, float& s1) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float2 f0 = decode_2fp4_f32(w32 & 0xFFu);
    float2 x00 = __bfloat1622float2(b0[0]); float2 x10 = __bfloat1622float2(b1[0]);
    s0 = fmaf(f0.x, x00.x, s0); s0 = fmaf(f0.y, x00.y, s0);
    s1 = fmaf(f0.x, x10.x, s1); s1 = fmaf(f0.y, x10.y, s1);
    float2 f1 = decode_2fp4_f32((w32 >> 8) & 0xFFu);
    float2 x01 = __bfloat1622float2(b0[1]); float2 x11 = __bfloat1622float2(b1[1]);
    s0 = fmaf(f1.x, x01.x, s0); s0 = fmaf(f1.y, x01.y, s0);
    s1 = fmaf(f1.x, x11.x, s1); s1 = fmaf(f1.y, x11.y, s1);
    float2 f2 = decode_2fp4_f32((w32 >> 16) & 0xFFu);
    float2 x02 = __bfloat1622float2(b0[2]); float2 x12 = __bfloat1622float2(b1[2]);
    s0 = fmaf(f2.x, x02.x, s0); s0 = fmaf(f2.y, x02.y, s0);
    s1 = fmaf(f2.x, x12.x, s1); s1 = fmaf(f2.y, x12.y, s1);
    float2 f3 = decode_2fp4_f32((w32 >> 24) & 0xFFu);
    float2 x03 = __bfloat1622float2(b0[3]); float2 x13 = __bfloat1622float2(b1[3]);
    s0 = fmaf(f3.x, x03.x, s0); s0 = fmaf(f3.y, x03.y, s0);
    s1 = fmaf(f3.x, x13.x, s1); s1 = fmaf(f3.y, x13.y, s1);
}

__device__ __forceinline__ void dot32_u4_bf16_2(
    uint4 w4, float sc, const __nv_bfloat16* x0, const __nv_bfloat16* x1, float& a0, float& a1
) {
    const uint4* xq0 = reinterpret_cast<const uint4*>(x0);
    const uint4* xq1 = reinterpret_cast<const uint4*>(x1);
    float s0 = 0.0f, s1 = 0.0f;
    dot8_u32_bf16_2(w4.x, xq0[0], xq1[0], s0, s1);
    dot8_u32_bf16_2(w4.y, xq0[1], xq1[1], s0, s1);
    dot8_u32_bf16_2(w4.z, xq0[2], xq1[2], s0, s1);
    dot8_u32_bf16_2(w4.w, xq0[3], xq1[3], s0, s1);
    a0 += s0 * sc;
    a1 += s1 * sc;
}

__device__ __forceinline__ void dot8_u32_bf16_3(
    uint32_t w32, uint4 xv0, uint4 xv1, uint4 xv2, float& s0, float& s1, float& s2
) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = decode_2fp4_f32((w32 >> (j * 8)) & 0xFFu);
        float2 x0 = __bfloat1622float2(b0[j]);
        float2 x1 = __bfloat1622float2(b1[j]);
        float2 x2 = __bfloat1622float2(b2[j]);
        s0 = fmaf(f.x, x0.x, s0); s0 = fmaf(f.y, x0.y, s0);
        s1 = fmaf(f.x, x1.x, s1); s1 = fmaf(f.y, x1.y, s1);
        s2 = fmaf(f.x, x2.x, s2); s2 = fmaf(f.y, x2.y, s2);
    }
}

__device__ __forceinline__ void dot32_u4_bf16_3(
    uint4 w4, float sc,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1, const __nv_bfloat16* x2,
    float& a0, float& a1, float& a2
) {
    const uint4* xq0 = reinterpret_cast<const uint4*>(x0);
    const uint4* xq1 = reinterpret_cast<const uint4*>(x1);
    const uint4* xq2 = reinterpret_cast<const uint4*>(x2);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    dot8_u32_bf16_3(w4.x, xq0[0], xq1[0], xq2[0], s0, s1, s2);
    dot8_u32_bf16_3(w4.y, xq0[1], xq1[1], xq2[1], s0, s1, s2);
    dot8_u32_bf16_3(w4.z, xq0[2], xq1[2], xq2[2], s0, s1, s2);
    dot8_u32_bf16_3(w4.w, xq0[3], xq1[3], xq2[3], s0, s1, s2);
    a0 += s0 * sc;
    a1 += s1 * sc;
    a2 += s2 * sc;
}

__device__ __forceinline__ void dot8_u32_bf16_4(
    uint32_t w32, uint4 xv0, uint4 xv1, uint4 xv2, uint4 xv3,
    float& s0, float& s1, float& s2, float& s3
) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = decode_2fp4_f32((w32 >> (j * 8)) & 0xFFu);
        float2 x0 = __bfloat1622float2(b0[j]);
        float2 x1 = __bfloat1622float2(b1[j]);
        float2 x2 = __bfloat1622float2(b2[j]);
        float2 x3 = __bfloat1622float2(b3[j]);
        s0 = fmaf(f.x, x0.x, s0); s0 = fmaf(f.y, x0.y, s0);
        s1 = fmaf(f.x, x1.x, s1); s1 = fmaf(f.y, x1.y, s1);
        s2 = fmaf(f.x, x2.x, s2); s2 = fmaf(f.y, x2.y, s2);
        s3 = fmaf(f.x, x3.x, s3); s3 = fmaf(f.y, x3.y, s3);
    }
}

__device__ __forceinline__ void dot32_u4_bf16_4(
    uint4 w4, float sc,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1,
    const __nv_bfloat16* x2, const __nv_bfloat16* x3,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4* xq0 = reinterpret_cast<const uint4*>(x0);
    const uint4* xq1 = reinterpret_cast<const uint4*>(x1);
    const uint4* xq2 = reinterpret_cast<const uint4*>(x2);
    const uint4* xq3 = reinterpret_cast<const uint4*>(x3);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    dot8_u32_bf16_4(w4.x, xq0[0], xq1[0], xq2[0], xq3[0], s0, s1, s2, s3);
    dot8_u32_bf16_4(w4.y, xq0[1], xq1[1], xq2[1], xq3[1], s0, s1, s2, s3);
    dot8_u32_bf16_4(w4.z, xq0[2], xq1[2], xq2[2], xq3[2], s0, s1, s2, s3);
    dot8_u32_bf16_4(w4.w, xq0[3], xq1[3], xq2[3], xq3[3], s0, s1, s2, s3);
    a0 += s0 * sc;
    a1 += s1 * sc;
    a2 += s2 * sc;
    a3 += s3 * sc;
}

// Direct small-M specialization (M=1..direct_max_m): skips build_decode_expert_map_kernel,
// executing the exact same K-stride-256 + 8-lane xor-tree reduction (strict 0-bit identical to grouped M=2..64!).
template <int N_WARPS, int ACT_KIND, bool INPUT_IS_PAIR, bool OUT_F32, bool USE_CS>
__global__ void __launch_bounds__(N_WARPS * 32) mxfp4_moe_m1_u4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const int32_t* __restrict__ ids_flat,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int E, int S_topk, int N, int K, float clamp_scale
) {
    const int pair = (int)blockIdx.y;
    const int ex = ids_flat[pair];

    constexpr int ROWS_PER_CTA = N_WARPS * 4;
    const int tid = threadIdx.x;
    const int row_local = tid >> 3;
    const int t8 = tid & 7;
    const int n_idx = (int)blockIdx.x * ROWS_PER_CTA + row_local;
    const bool valid = (n_idx < N);
    if (ex < 0 || ex >= E) {
        if (valid && t8 == 0) {
            if constexpr (OUT_F32) out_f32[(size_t)pair * N + n_idx] = 0.0f;
            else out_bf16[(size_t)pair * N + n_idx] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const int n_safe = valid ? n_idx : 0;
    const int n_blocks32 = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + ((size_t)ex * N + n_safe) * (K >> 1));
    const uint8_t* s_row = S + ((size_t)ex * N + n_safe) * n_blocks32;
    const __nv_bfloat16* x0 = X + (size_t)(INPUT_IS_PAIR ? pair : (pair / S_topk)) * K;

    float a0 = 0.0f;
    if (valid && t8 < n_blocks32) {
        uint4 w4 = load_w4<USE_CS>(w_row + t8);
        float sc = ue8m0_to_f32(__ldg(s_row + t8));
        for (int blk = t8; blk < n_blocks32; blk += 8) {
            const int nblk = blk + 8;
            uint4 w4_nxt;
            float sc_nxt = 0.0f;
            if (nblk < n_blocks32) {
                w4_nxt = load_w4<USE_CS>(w_row + nblk);
                sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
            }
            a0 += dot32_u4_bf16_1(w4, sc, x0 + (blk << 5));
            w4 = w4_nxt;
            sc = sc_nxt;
        }
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
    }
    if (valid && t8 == 0) {
        const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
        float v = apply_act_f32<ACT_KIND>(a0, inv_clamp, clamp_scale);
        if constexpr (OUT_F32) {
            out_f32[(size_t)pair * N + n_idx] = v;
        } else {
            out_bf16[(size_t)pair * N + n_idx] = __float2bfloat16_rn(v);
        }
    }
}

template <int N_WARPS, int ACT_KIND, bool INPUT_IS_PAIR, bool OUT_F32, bool USE_CS>
__global__ void __launch_bounds__(N_WARPS * 32) mxfp4_moe_rows_u4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,         // [E, N, K/2]
    const uint8_t* __restrict__ S,         // [E, N, K/32]
    const int32_t* __restrict__ ex_cnt,    // [E]
    const int32_t* __restrict__ ex_pairs,  // [E, CAP]
    const int32_t* __restrict__ active_ex, // [E]
    const int32_t* __restrict__ active_n,  // [1]
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int S_topk, int N, int K, int CAP, float clamp_scale
) {
    const int act_idx = (int)blockIdx.y;
    if (act_idx >= active_n[0]) return;
    const int ex = active_ex[act_idx];
    const int cnt = ex_cnt[ex];
    if (cnt <= 0) return;

    constexpr int ROWS_PER_CTA = N_WARPS * 4;
    const int tid = threadIdx.x;
    const int row_local = tid >> 3;
    const int t8 = tid & 7;
    const int n_idx = (int)blockIdx.x * ROWS_PER_CTA + row_local;
    const bool valid = (n_idx < N);
    const int n_safe = valid ? n_idx : 0;

    const int n_blocks32 = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + ((size_t)ex * N + n_safe) * (K >> 1));
    const uint8_t* s_row = S + ((size_t)ex * N + n_safe) * n_blocks32;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;

    auto emit = [&](int p, float a) {
        float v = apply_act_f32<ACT_KIND>(a, inv_clamp, clamp_scale);
        if constexpr (OUT_F32) out_f32[(size_t)p * N + n_idx] = v;
        else out_bf16[(size_t)p * N + n_idx] = __float2bfloat16_rn(v);
    };

    // Fast branch-free streamed specializations for cnt == 1, 2, 3, 4 (zero float2[16] register pressure!)
    if (cnt == 1) {
        const int p0 = ex_pairs[(size_t)ex * CAP];
        const __nv_bfloat16* x0 = X + (size_t)(INPUT_IS_PAIR ? p0 : (p0 / S_topk)) * K;
        float a0 = 0.0f;
        if (valid && t8 < n_blocks32) {
            uint4 w4 = load_w4<USE_CS>(w_row + t8);
            float sc = ue8m0_to_f32(__ldg(s_row + t8));
            for (int blk = t8; blk < n_blocks32; blk += 8) {
                const int nblk = blk + 8;
                uint4 w4_nxt;
                float sc_nxt = 0.0f;
                if (nblk < n_blocks32) {
                    w4_nxt = load_w4<USE_CS>(w_row + nblk);
                    sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                }
                a0 += dot32_u4_bf16_1(w4, sc, x0 + (blk << 5));
                w4 = w4_nxt; sc = sc_nxt;
            }
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
        if (valid && t8 == 0) emit(p0, a0);
        return;
    }

    if (cnt == 2) {
        const int p0 = ex_pairs[(size_t)ex * CAP + 0];
        const int p1 = ex_pairs[(size_t)ex * CAP + 1];
        const __nv_bfloat16* x0 = X + (size_t)(INPUT_IS_PAIR ? p0 : (p0 / S_topk)) * K;
        const __nv_bfloat16* x1 = X + (size_t)(INPUT_IS_PAIR ? p1 : (p1 / S_topk)) * K;
        float a0 = 0.0f, a1 = 0.0f;
        if (valid && t8 < n_blocks32) {
            uint4 w4 = load_w4<USE_CS>(w_row + t8);
            float sc = ue8m0_to_f32(__ldg(s_row + t8));
            for (int blk = t8; blk < n_blocks32; blk += 8) {
                const int nblk = blk + 8;
                uint4 w4_nxt;
                float sc_nxt = 0.0f;
                if (nblk < n_blocks32) {
                    w4_nxt = load_w4<USE_CS>(w_row + nblk);
                    sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                }
                const int k_off = blk << 5;
                dot32_u4_bf16_2(w4, sc, x0 + k_off, x1 + k_off, a0, a1);
                w4 = w4_nxt; sc = sc_nxt;
            }
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
        }
        if (valid && t8 == 0) { emit(p0, a0); emit(p1, a1); }
        return;
    }

    if (cnt == 3) {
        const int p0 = ex_pairs[(size_t)ex * CAP + 0];
        const int p1 = ex_pairs[(size_t)ex * CAP + 1];
        const int p2 = ex_pairs[(size_t)ex * CAP + 2];
        const __nv_bfloat16* x0 = X + (size_t)(INPUT_IS_PAIR ? p0 : (p0 / S_topk)) * K;
        const __nv_bfloat16* x1 = X + (size_t)(INPUT_IS_PAIR ? p1 : (p1 / S_topk)) * K;
        const __nv_bfloat16* x2 = X + (size_t)(INPUT_IS_PAIR ? p2 : (p2 / S_topk)) * K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        if (valid && t8 < n_blocks32) {
            uint4 w4 = load_w4<USE_CS>(w_row + t8);
            float sc = ue8m0_to_f32(__ldg(s_row + t8));
            for (int blk = t8; blk < n_blocks32; blk += 8) {
                const int nblk = blk + 8;
                uint4 w4_nxt;
                float sc_nxt = 0.0f;
                if (nblk < n_blocks32) {
                    w4_nxt = load_w4<USE_CS>(w_row + nblk);
                    sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                }
                const int k_off = blk << 5;
                dot32_u4_bf16_3(w4, sc, x0 + k_off, x1 + k_off, x2 + k_off, a0, a1, a2);
                w4 = w4_nxt; sc = sc_nxt;
            }
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
        }
        if (valid && t8 == 0) { emit(p0, a0); emit(p1, a1); emit(p2, a2); }
        return;
    }

    for (int base_r = 0; base_r < cnt; base_r += 4) {
        const int rem = cnt - base_r;
        const int b = (rem < 4) ? rem : 4;
        const int p0 = ex_pairs[(size_t)ex * CAP + base_r + 0];
        const int p1 = (b > 1) ? ex_pairs[(size_t)ex * CAP + base_r + 1] : p0;
        const int p2 = (b > 2) ? ex_pairs[(size_t)ex * CAP + base_r + 2] : p0;
        const int p3 = (b > 3) ? ex_pairs[(size_t)ex * CAP + base_r + 3] : p0;
        const __nv_bfloat16* x0 = X + (size_t)(INPUT_IS_PAIR ? p0 : (p0 / S_topk)) * K;
        const __nv_bfloat16* x1 = X + (size_t)(INPUT_IS_PAIR ? p1 : (p1 / S_topk)) * K;
        const __nv_bfloat16* x2 = X + (size_t)(INPUT_IS_PAIR ? p2 : (p2 / S_topk)) * K;
        const __nv_bfloat16* x3 = X + (size_t)(INPUT_IS_PAIR ? p3 : (p3 / S_topk)) * K;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (valid && t8 < n_blocks32) {
            uint4 w4 = load_w4<USE_CS>(w_row + t8);
            float sc = ue8m0_to_f32(__ldg(s_row + t8));
            if (b == 4) {
                for (int blk = t8; blk < n_blocks32; blk += 8) {
                    const int nblk = blk + 8;
                    uint4 w4_nxt;
                    float sc_nxt = 0.0f;
                    if (nblk < n_blocks32) {
                        w4_nxt = load_w4<USE_CS>(w_row + nblk);
                        sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                    }
                    const int k_off = blk << 5;
                    dot32_u4_bf16_4(w4, sc, x0 + k_off, x1 + k_off, x2 + k_off, x3 + k_off, a0, a1, a2, a3);
                    w4 = w4_nxt; sc = sc_nxt;
                }
            } else if (b == 3) {
                for (int blk = t8; blk < n_blocks32; blk += 8) {
                    const int nblk = blk + 8;
                    uint4 w4_nxt;
                    float sc_nxt = 0.0f;
                    if (nblk < n_blocks32) {
                        w4_nxt = load_w4<USE_CS>(w_row + nblk);
                        sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                    }
                    const int k_off = blk << 5;
                    dot32_u4_bf16_3(w4, sc, x0 + k_off, x1 + k_off, x2 + k_off, a0, a1, a2);
                    w4 = w4_nxt; sc = sc_nxt;
                }
            } else if (b == 2) {
                for (int blk = t8; blk < n_blocks32; blk += 8) {
                    const int nblk = blk + 8;
                    uint4 w4_nxt;
                    float sc_nxt = 0.0f;
                    if (nblk < n_blocks32) {
                        w4_nxt = load_w4<USE_CS>(w_row + nblk);
                        sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                    }
                    const int k_off = blk << 5;
                    dot32_u4_bf16_2(w4, sc, x0 + k_off, x1 + k_off, a0, a1);
                    w4 = w4_nxt; sc = sc_nxt;
                }
            } else {
                for (int blk = t8; blk < n_blocks32; blk += 8) {
                    const int nblk = blk + 8;
                    uint4 w4_nxt;
                    float sc_nxt = 0.0f;
                    if (nblk < n_blocks32) {
                        w4_nxt = load_w4<USE_CS>(w_row + nblk);
                        sc_nxt = ue8m0_to_f32(__ldg(s_row + nblk));
                    }
                    a0 += dot32_u4_bf16_1(w4, sc, x0 + (blk << 5));
                    w4 = w4_nxt; sc = sc_nxt;
                }
            }
        }

#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            if (b > 1) a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
            if (b > 2) a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
            if (b > 3) a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
        }

        if (valid && t8 == 0) {
            emit(p0, a0);
            if (b > 1) emit(p1, a1);
            if (b > 2) emit(p2, a2);
            if (b > 3) emit(p3, a3);
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill (M > 64): Sort-free zero-sync counting + tile builder + BM=64 W4A16 MMA
// ---------------------------------------------------------------------------
__global__ void prefill_count_assign_kernel(
    const int32_t* __restrict__ ids_flat,
    int32_t* __restrict__ ex_cnt,
    int32_t* __restrict__ pair_slot,
    float* __restrict__ out_f32,
    int P, int E, int H_out
) {
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= P) return;
    int ex = ids_flat[p];
    if (ex >= 0 && ex < E) {
        pair_slot[p] = atomicAdd(&ex_cnt[ex], 1);
    } else {
        pair_slot[p] = -1;
        float* row = out_f32 + (size_t)p * H_out;
        for (int c = 0; c < H_out; ++c) row[c] = 0.0f;
    }
}

__global__ void prefill_build_tiles_kernel(
    const int32_t* __restrict__ ex_cnt,
    int32_t* __restrict__ ex_off,
    int32_t* __restrict__ tile_ex,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ total_tiles,
    int E, int BM
) {
    // Single-thread prefix sum over E (e.g. E=512 takes < 3 us!)
    if (threadIdx.x != 0) return;
    int off = 0;
    int t = 0;
    for (int e = 0; e < E; ++e) {
        int c = ex_cnt[e];
        ex_off[e] = off;
        for (int local = 0; local < c; local += BM) {
            tile_ex[t] = e;
            tile_start[t] = off + local;
            tile_cnt[t] = (local + BM <= c) ? BM : (c - local);
            ++t;
        }
        off += c;
    }
    total_tiles[0] = t;
}

__global__ void prefill_scatter_pairs_kernel(
    const int32_t* __restrict__ ids_flat,
    const int32_t* __restrict__ pair_slot,
    const int32_t* __restrict__ ex_off,
    int32_t* __restrict__ sorted_pairs,
    int P, int E
) {
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= P) return;
    int ex = ids_flat[p];
    int slot = pair_slot[p];
    if (ex >= 0 && ex < E && slot >= 0) {
        sorted_pairs[ex_off[ex] + slot] = p;
    }
}

// Grid: (MAX_TILES, cdiv(N, BN)) so consecutive tiles of the SAME expert launch adjacent for L2 weight reuse!
// Exact same BK=64, ks=0..3 `mma_bf16_m16n8k16` reduction order as decode -> 0-bit identical to M=1!
template <int M_TILES, int WARP_NT, int N_WARPS, int ACT_KIND, bool INPUT_IS_PAIR, bool OUT_F32>
__global__ void __launch_bounds__(N_WARPS * 32) mxfp4_moe_prefill_grouped_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_ex,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int S_topk, int N, int K, float clamp_scale
) {
    const int tile_id = (int)blockIdx.x;
    if (tile_id >= total_tiles[0]) return;
    const int ex = tile_ex[tile_id];
    const int t_start = tile_start[tile_id];
    const int cnt = tile_cnt[tile_id];
    if (cnt <= 0) return;

    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_WARPS * WARP_NT * 8;
    constexpr int N_TH = N_WARPS * 32;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int base = lane & ~3;

    const int n0 = (int)blockIdx.y * BN;
    const int row0 = n0 + warp * (WARP_NT * 8);
    const int n_mt = (cnt + 15) >> 4;
    const int k_half = K >> 1;
    const int s_stride = K >> 5;

    __shared__ int32_t sh_pairs[BM];
    __shared__ int32_t sh_xrows[BM];
    __shared__ __align__(128) __nv_bfloat16 smX[2][BM][64];

    for (int r = tid; r < BM; r += N_TH) {
        if (r < cnt) {
            int p = sorted_pairs[t_start + r];
            sh_pairs[r] = p;
            sh_xrows[r] = INPUT_IS_PAIR ? p : (p / S_topk);
        } else {
            sh_pairs[r] = -1;
            sh_xrows[r] = 0;
        }
    }
    __syncthreads();

    const int n_steps = K >> 6;

    auto load_x = [&](int st, int k0) {
        const int x_tot = (n_mt * 16) * 8;
        for (int idx = tid; idx < x_tot; idx += N_TH) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            int xr = sh_xrows[r];
            cp_async_16_z(&smX[st][r][cs], X + (size_t)xr * K + k0 + c, r < cnt);
        }
        cp_async_commit();
    };

    if (n_steps > 0) load_x(0, 0);

    float acc[M_TILES][WARP_NT][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

    const uint8_t* w_e = W + (size_t)ex * N * k_half;
    const uint8_t* s_e = S + (size_t)ex * N * s_stride;

    bool ok[WARP_NT];
    const uint8_t* w_ptr[WARP_NT];
    const uint8_t* s_ptr[WARP_NT];
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int nr = row0 + ni * 8 + group;
        ok[ni] = (nr < N);
        int nr_safe = ok[ni] ? nr : 0;
        w_ptr[ni] = w_e + (size_t)nr_safe * k_half;
        s_ptr[ni] = s_e + (size_t)nr_safe * s_stride;
    }

    uint2 wp_cur[WARP_NT];
    uint8_t sc_cur[WARP_NT];
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        if (n_steps > 0 && ok[ni]) {
            wp_cur[ni] = ld_cs_u2(w_ptr[ni] + t4 * 8);
            sc_cur[ni] = s_ptr[ni][t4 >> 1];
        } else {
            wp_cur[ni] = make_uint2(0, 0);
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
        uint2 wp_nxt[WARP_NT];
        uint8_t sc_nxt[WARP_NT];
        if (step + 1 < n_steps) {
            load_x(cur ^ 1, next_k0);
            const int next_kb = (next_k0 >> 1) + t4 * 8;
            const int next_sb = (next_k0 >> 5) + (t4 >> 1);
#pragma unroll
            for (int ni = 0; ni < WARP_NT; ++ni) {
                if (ok[ni]) {
                    wp_nxt[ni] = ld_cs_u2(w_ptr[ni] + next_kb);
                    sc_nxt[ni] = s_ptr[ni][next_sb];
                } else {
                    wp_nxt[ni] = make_uint2(0, 0);
                    sc_nxt[ni] = 255;
                }
            }
        }

        uint32_t w_lo[WARP_NT][4], w_hi[WARP_NT][4];
#pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            float sc = ue8m0_to_f32(sc_cur[ni]);
            decode_16fp4_scaled(wp_cur[ni], sc, w_lo[ni], w_hi[ni]);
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
                if (mt < n_mt) {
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

    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt >= n_mt) break;
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        const int p0 = (r0 < cnt) ? sh_pairs[r0] : -1;
        const int p1 = (r1 < cnt) ? sh_pairs[r1] : -1;
#pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            const int c = row0 + ni * 8 + t4 * 2;
            if (c >= N) continue;
            if (p0 >= 0) {
                float v0 = apply_act_f32<ACT_KIND>(acc[mt][ni][0], inv_clamp, clamp_scale);
                float v1 = apply_act_f32<ACT_KIND>(acc[mt][ni][1], inv_clamp, clamp_scale);
                if constexpr (OUT_F32) {
                    if (c + 1 < N) *reinterpret_cast<float2*>(out_f32 + (size_t)p0 * N + c) = make_float2(v0, v1);
                    else out_f32[(size_t)p0 * N + c] = v0;
                } else {
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)p0 * N + c) =
                        __floats2bfloat162_rn(v0, v1);
                    else out_bf16[(size_t)p0 * N + c] = __float2bfloat16_rn(v0);
                }
            }
            if (p1 >= 0) {
                float v2 = apply_act_f32<ACT_KIND>(acc[mt][ni][2], inv_clamp, clamp_scale);
                float v3 = apply_act_f32<ACT_KIND>(acc[mt][ni][3], inv_clamp, clamp_scale);
                if constexpr (OUT_F32) {
                    if (c + 1 < N) *reinterpret_cast<float2*>(out_f32 + (size_t)p1 * N + c) = make_float2(v2, v3);
                    else out_f32[(size_t)p1 * N + c] = v2;
                } else {
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)p1 * N + c) =
                        __floats2bfloat162_rn(v2, v3);
                    else out_bf16[(size_t)p1 * N + c] = __float2bfloat16_rn(v2);
                }
            }
        }
    }
}

// 256-entry packed E2M1x2 -> BF16x2 constant lookup table (1 KiB in constant cache).
// Eliminates E2M1 -> FP16 -> FP32 -> mul -> BF16 round-trip: every byte decodes in 1 LUT load + 1 __hmul2!
__device__ __forceinline__ __nv_bfloat162 ue8m0_to_bf16x2(uint8_t u) {
    uint16_t bits = (u == 255) ? 0u : ((u == 0) ? 0x0040u : static_cast<uint16_t>(static_cast<uint32_t>(u) << 7));
    uint32_t pair = (static_cast<uint32_t>(bits) << 16) | static_cast<uint32_t>(bits);
    return *reinterpret_cast<const __nv_bfloat162*>(&pair);
}

// Pure-register zero-LUT E2M1x2 -> scaled BF16x2 dequantization on SM12x.
// Hardware cvt.rn.f16x2.e2m1x2 emits exact FP16 values in {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6},
// all of which have zero lower 9 bits and map bijectively to BF16 via (sign | ((abs >> 3) + nz * 0x3800)),
// followed by a single hardware BF16x2 multiply by the UE8M0 scale.
__device__ __forceinline__ uint32_t decode_2fp4_bf16x2_fast(uint32_t b, __nv_bfloat162 sc2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    asm("{.reg .b8 q; cvt.u8.u32 q, %1; cvt.rn.f16x2.e2m1x2 %0, q;}"
        : "=r"(h2) : "r"(b & 0xFFu));
    uint32_t nz = ((h2 >> 13) | (h2 >> 14)) & 0x00010001u;
    uint32_t raw = (h2 & 0x80008000u) | (((h2 & 0x7FFF7FFFu) >> 3) + nz * 0x3800u);
    __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    static constexpr float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    __nv_bfloat162 raw = __floats2bfloat162_rn(lut[b & 15u], lut[(b >> 4) & 15u]);
    __nv_bfloat162 v = __hmul2(raw, sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ void decode_16fp4_bf16_fast(
    uint2 packed, uint8_t sc_u8, uint32_t (&w_lo)[4], uint32_t (&w_hi)[4]
) {
    __nv_bfloat162 sc2 = ue8m0_to_bf16x2(sc_u8);
    w_lo[0] = decode_2fp4_bf16x2_fast(packed.x, sc2);
    w_lo[1] = decode_2fp4_bf16x2_fast(packed.x >> 8, sc2);
    w_lo[2] = decode_2fp4_bf16x2_fast(packed.x >> 16, sc2);
    w_lo[3] = decode_2fp4_bf16x2_fast(packed.x >> 24, sc2);
    w_hi[0] = decode_2fp4_bf16x2_fast(packed.y, sc2);
    w_hi[1] = decode_2fp4_bf16x2_fast(packed.y >> 8, sc2);
    w_hi[2] = decode_2fp4_bf16x2_fast(packed.y >> 16, sc2);
    w_hi[3] = decode_2fp4_bf16x2_fast(packed.y >> 24, sc2);
}

// 8-warp 2D SMEM-shared grouped prefill kernel: BM = BM_WARPS * WARP_MT * 16 (64), BN = BN_WARPS * WARP_NT * 8 (128), BK = 64.
// Uses constant BF16x2 LUT + __hmul2 dequant, expert-sorted contiguous `mid` (SORTED_OUT on W1, SORTED_IN on W2),
// and tile-major vs N-major grid selection (`N_MAJOR_GRID=true` on W2 keeps each expert's 512 KiB intermediate hot in L2!).
template <int BM_WARPS, int BN_WARPS, int WARP_MT, int WARP_NT, int ACT_KIND,
          bool SORTED_IN, bool SORTED_OUT, bool OUT_F32, bool N_MAJOR_GRID>
__global__ void __launch_bounds__(BM_WARPS * BN_WARPS * 32) mxfp4_moe_prefill_smem_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_ex,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int S_topk, int N, int K, float clamp_scale
) {
    const int tile_id = N_MAJOR_GRID ? (int)blockIdx.y : (int)blockIdx.x;
    if (tile_id >= total_tiles[0]) return;
    const int ex = tile_ex[tile_id];
    const int t_start = tile_start[tile_id];
    const int cnt = tile_cnt[tile_id];
    if (cnt <= 0) return;

    constexpr int BM = BM_WARPS * WARP_MT * 16;
    constexpr int BN = BN_WARPS * WARP_NT * 8;
    constexpr int N_WARPS = BM_WARPS * BN_WARPS;
    constexpr int N_TH = N_WARPS * 32;
    constexpr int W_CHUNKS = BN * 4;
    constexpr int W_PER_TH = (W_CHUNKS + N_TH - 1) / N_TH;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int m_warp = warp / BN_WARPS;
    const int n_warp = warp - m_warp * BN_WARPS;

    const int n_block = (N_MAJOR_GRID ? (int)blockIdx.x : (int)blockIdx.y) * BN;
    const int k_half = K >> 1;
    const int s_stride = K >> 5;
    const int n_steps = K >> 6;

    __shared__ int32_t sh_pairs[BM];
    __shared__ int32_t sh_xrows[BM];
    __shared__ __align__(128) __nv_bfloat16 smX[2][BM][64];
    __shared__ __align__(128) __nv_bfloat16 smW[2][BN][64];

    for (int r = tid; r < BM; r += N_TH) {
        if (r < cnt) {
            int p = sorted_pairs[t_start + r];
            sh_pairs[r] = SORTED_OUT ? (t_start + r) : p;
            sh_xrows[r] = SORTED_IN ? (t_start + r) : (p / S_topk);
        } else {
            sh_pairs[r] = -1;
            sh_xrows[r] = 0;
        }
    }
    __syncthreads();

    const uint8_t* w_e = W + (size_t)ex * N * k_half;
    const uint8_t* s_e = S + (size_t)ex * N * s_stride;

    auto load_x = [&](int st, int k0) {
        constexpr int X_TOT = BM * 8;
        for (int idx = tid; idx < X_TOT; idx += N_TH) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            int xr = sh_xrows[r];
            cp_async_16_z(&smX[st][r][cs], X + (size_t)xr * K + k0 + c, r < cnt);
        }
        cp_async_commit();
    };

    uint2 wp_cur[W_PER_TH];
    uint8_t sc_cur[W_PER_TH];
    auto prefetch_w = [&](int k0, uint2 (&wp)[W_PER_TH], uint8_t (&sc)[W_PER_TH]) {
        const int kb_base = k0 >> 1;
        const int sb_base = k0 >> 5;
        #pragma unroll
        for (int i = 0; i < W_PER_TH; ++i) {
            int idx = tid + i * N_TH;
            if (idx < W_CHUNKS) {
                int nr_local = idx >> 2;
                int kc = idx & 3;
                int nr = n_block + nr_local;
                if (nr < N) {
                    wp[i] = __ldg(reinterpret_cast<const uint2*>(w_e + (size_t)nr * k_half + kb_base + kc * 8));
                    sc[i] = __ldg(s_e + (size_t)nr * s_stride + sb_base + (kc >> 1));
                } else {
                    wp[i] = make_uint2(0, 0);
                    sc[i] = 255;
                }
            }
        }
    };

    auto decode_w_to_smem = [&](int st, const uint2 (&wp)[W_PER_TH], const uint8_t (&sc)[W_PER_TH]) {
        #pragma unroll
        for (int i = 0; i < W_PER_TH; ++i) {
            int idx = tid + i * N_TH;
            if (idx < W_CHUNKS) {
                int nr_local = idx >> 2;
                int kc = idx & 3;
                uint32_t w_lo[4], w_hi[4];
                decode_16fp4_bf16_fast(wp[i], sc[i], w_lo, w_hi);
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
    const bool warp_has_m = (w_m0 < cnt);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        uint2 wp_nxt[W_PER_TH];
        uint8_t sc_nxt[W_PER_TH];
        if (step + 1 < n_steps) {
            const int next_k0 = (step + 1) << 6;
            load_x(nxt, next_k0);
            prefetch_w(next_k0, wp_nxt, sc_nxt);
        }

        if (warp_has_m) {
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
                    if (w_m0 + mt * 16 >= cnt) continue;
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
        }

        if (step + 1 < n_steps) {
            decode_w_to_smem(nxt, wp_nxt, sc_nxt);
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (!warp_has_m) return;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
#pragma unroll
    for (int mt = 0; mt < WARP_MT; ++mt) {
        const int r0 = w_m0 + mt * 16 + group;
        const int r1 = r0 + 8;
        const int p0 = (r0 < cnt) ? sh_pairs[r0] : -1;
        const int p1 = (r1 < cnt) ? sh_pairs[r1] : -1;
#pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            const int c = n_block + w_n0 + ni * 8 + t4 * 2;
            if (c >= N) continue;
            if (p0 >= 0) {
                float v0 = apply_act_f32<ACT_KIND>(acc[mt][ni][0], inv_clamp, clamp_scale);
                float v1 = apply_act_f32<ACT_KIND>(acc[mt][ni][1], inv_clamp, clamp_scale);
                if constexpr (OUT_F32) {
                    if (c + 1 < N) *reinterpret_cast<float2*>(out_f32 + (size_t)p0 * N + c) = make_float2(v0, v1);
                    else out_f32[(size_t)p0 * N + c] = v0;
                } else {
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)p0 * N + c) = __floats2bfloat162_rn(v0, v1);
                    else out_bf16[(size_t)p0 * N + c] = __float2bfloat16_rn(v0);
                }
            }
            if (p1 >= 0) {
                float v2 = apply_act_f32<ACT_KIND>(acc[mt][ni][2], inv_clamp, clamp_scale);
                float v3 = apply_act_f32<ACT_KIND>(acc[mt][ni][3], inv_clamp, clamp_scale);
                if constexpr (OUT_F32) {
                    if (c + 1 < N) *reinterpret_cast<float2*>(out_f32 + (size_t)p1 * N + c) = make_float2(v2, v3);
                    else out_f32[(size_t)p1 * N + c] = v2;
                } else {
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)p1 * N + c) = __floats2bfloat162_rn(v2, v3);
                    else out_bf16[(size_t)p1 * N + c] = __float2bfloat16_rn(v2);
                }
            }
        }
    }
}

template <int ACT_KIND, int W1_WARPS, int W2_WARPS, bool USE_CS>
void launch_m1_pair_u4(
    const __nv_bfloat16* x, const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w2, const uint8_t* s2,
    const int32_t* ids_flat,
    __nv_bfloat16* mid, float* out,
    int P, int E, int S_topk, int H, int I, int H_out, float clamp_scale, cudaStream_t st
) {
    constexpr int RC1 = W1_WARPS * 4;
    constexpr int RC2 = W2_WARPS * 4;
    dim3 g1((I + RC1 - 1) / RC1, P);
    dim3 g2((H_out + RC2 - 1) / RC2, P);
    mxfp4_moe_m1_u4_kernel<W1_WARPS, ACT_KIND, false, false, USE_CS><<<g1, dim3(W1_WARPS * 32), 0, st>>>(
        x, w1, s1, ids_flat, mid, nullptr, E, S_topk, I, H, clamp_scale
    );
    mxfp4_moe_m1_u4_kernel<W2_WARPS, 0, true, true, USE_CS><<<g2, dim3(W2_WARPS * 32), 0, st>>>(
        mid, w2, s2, ids_flat, nullptr, out, E, S_topk, H_out, I, 0.0f
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mxfp4_moe_m1_u4 launch failed: ", cudaGetErrorString(err));
}

template <int ACT_KIND, int W1_WARPS, int W2_WARPS, bool USE_CS>
void launch_rows_pair_u4(
    const __nv_bfloat16* x, const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w2, const uint8_t* s2,
    const int32_t* ex_cnt, const int32_t* ex_pairs, const int32_t* active_ex, const int32_t* active_n,
    __nv_bfloat16* mid, float* out,
    int max_act, int S_topk, int H, int I, int H_out, int CAP, float clamp_scale, cudaStream_t st
) {
    constexpr int RC1 = W1_WARPS * 4;
    constexpr int RC2 = W2_WARPS * 4;
    dim3 g1((I + RC1 - 1) / RC1, max_act);
    dim3 g2((H_out + RC2 - 1) / RC2, max_act);
    mxfp4_moe_rows_u4_kernel<W1_WARPS, ACT_KIND, false, false, USE_CS><<<g1, dim3(W1_WARPS * 32), 0, st>>>(
        x, w1, s1, ex_cnt, ex_pairs, active_ex, active_n, mid, nullptr, S_topk, I, H, CAP, clamp_scale
    );
    mxfp4_moe_rows_u4_kernel<W2_WARPS, 0, true, true, USE_CS><<<g2, dim3(W2_WARPS * 32), 0, st>>>(
        mid, w2, s2, ex_cnt, ex_pairs, active_ex, active_n, nullptr, out, S_topk, H_out, I, CAP, 0.0f
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mxfp4_moe_rows_u4 launch failed: ", cudaGetErrorString(err));
}

template <int ACT_KIND, bool USE_CS>
void dispatch_m1_warps(
    int w1w, int w2w,
    const __nv_bfloat16* x, const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w2, const uint8_t* s2, const int32_t* ids_flat,
    __nv_bfloat16* mid, float* out,
    int P, int E, int S_topk, int H, int I, int H_out, float cs, cudaStream_t st
) {
    if (w1w == 2 && w2w == 2)      launch_m1_pair_u4<ACT_KIND, 2, 2, USE_CS>(x, w1, s1, w2, s2, ids_flat, mid, out, P, E, S_topk, H, I, H_out, cs, st);
    else if (w1w == 4 && w2w == 2) launch_m1_pair_u4<ACT_KIND, 4, 2, USE_CS>(x, w1, s1, w2, s2, ids_flat, mid, out, P, E, S_topk, H, I, H_out, cs, st);
    else if (w1w == 8 && w2w == 2) launch_m1_pair_u4<ACT_KIND, 8, 2, USE_CS>(x, w1, s1, w2, s2, ids_flat, mid, out, P, E, S_topk, H, I, H_out, cs, st);
    else if (w1w == 8 && w2w == 4) launch_m1_pair_u4<ACT_KIND, 8, 4, USE_CS>(x, w1, s1, w2, s2, ids_flat, mid, out, P, E, S_topk, H, I, H_out, cs, st);
    else if (w1w == 8 && w2w == 8) launch_m1_pair_u4<ACT_KIND, 8, 8, USE_CS>(x, w1, s1, w2, s2, ids_flat, mid, out, P, E, S_topk, H, I, H_out, cs, st);
    else                           launch_m1_pair_u4<ACT_KIND, 4, 4, USE_CS>(x, w1, s1, w2, s2, ids_flat, mid, out, P, E, S_topk, H, I, H_out, cs, st);
}

template <int ACT_KIND, bool USE_CS>
void dispatch_rows_warps(
    int w1w, int w2w,
    const __nv_bfloat16* x, const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w2, const uint8_t* s2,
    const int32_t* cnt, const int32_t* pairs, const int32_t* act, const int32_t* actn,
    __nv_bfloat16* mid, float* out,
    int max_act, int S_topk, int H, int I, int H_out, int CAP, float cs, cudaStream_t st
) {
    if (w1w == 2 && w2w == 2)      launch_rows_pair_u4<ACT_KIND, 2, 2, USE_CS>(x, w1, s1, w2, s2, cnt, pairs, act, actn, mid, out, max_act, S_topk, H, I, H_out, CAP, cs, st);
    else if (w1w == 4 && w2w == 2) launch_rows_pair_u4<ACT_KIND, 4, 2, USE_CS>(x, w1, s1, w2, s2, cnt, pairs, act, actn, mid, out, max_act, S_topk, H, I, H_out, CAP, cs, st);
    else if (w1w == 8 && w2w == 2) launch_rows_pair_u4<ACT_KIND, 8, 2, USE_CS>(x, w1, s1, w2, s2, cnt, pairs, act, actn, mid, out, max_act, S_topk, H, I, H_out, CAP, cs, st);
    else if (w1w == 8 && w2w == 4) launch_rows_pair_u4<ACT_KIND, 8, 4, USE_CS>(x, w1, s1, w2, s2, cnt, pairs, act, actn, mid, out, max_act, S_topk, H, I, H_out, CAP, cs, st);
    else if (w1w == 8 && w2w == 8) launch_rows_pair_u4<ACT_KIND, 8, 8, USE_CS>(x, w1, s1, w2, s2, cnt, pairs, act, actn, mid, out, max_act, S_topk, H, I, H_out, CAP, cs, st);
    else                           launch_rows_pair_u4<ACT_KIND, 4, 4, USE_CS>(x, w1, s1, w2, s2, cnt, pairs, act, actn, mid, out, max_act, S_topk, H, I, H_out, CAP, cs, st);
}

template <int ACT_KIND>
void launch_prefill_pair(
    const __nv_bfloat16* x, const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w2, const uint8_t* s2,
    const int32_t* sorted_pairs, const int32_t* tile_ex, const int32_t* tile_start,
    const int32_t* tile_cnt, const int32_t* total_tiles,
    __nv_bfloat16* mid, float* out,
    int max_tiles, int S_topk, int H, int I, int H_out, float clamp_scale, cudaStream_t st
) {
    // 8-warp 2D SMEM-shared tile: BM=64 (2x2x16), BN=128 (4x4x8), BK=64 -> 48 KiB SMEM!
    // W1 writes `mid` in expert-sorted contiguous order (`SORTED_OUT=true`) with tile-major grid for weight L2 reuse;
    // W2 reads contiguous sorted `mid` (`SORTED_IN=true`) with N-major grid (`N_MAJOR_GRID=true`) so all 6 output tiles
    // of each expert M-tile share that 512 KiB intermediate hot in L2!
    constexpr int BM_WARPS = 2, BN_WARPS = 4, WARP_MT = 2, WARP_NT = 4;
    constexpr int BN = BN_WARPS * WARP_NT * 8;  // 128
    dim3 g1((I + BN - 1) / BN, max_tiles);
    dim3 g2((H_out + BN - 1) / BN, max_tiles);
    dim3 b(BM_WARPS * BN_WARPS * 32);
    mxfp4_moe_prefill_smem_kernel<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, ACT_KIND, false, true, false, true><<<g1, b, 0, st>>>(
        x, w1, s1, sorted_pairs, tile_ex, tile_start, tile_cnt, total_tiles,
        mid, nullptr, S_topk, I, H, clamp_scale
    );
    mxfp4_moe_prefill_smem_kernel<BM_WARPS, BN_WARPS, WARP_MT, WARP_NT, 0, true, false, true, true><<<g2, b, 0, st>>>(
        mid, w2, s2, sorted_pairs, tile_ex, tile_start, tile_cnt, total_tiles,
        nullptr, out, S_topk, H_out, I, 0.0f
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mxfp4_moe_prefill_smem launch failed: ", cudaGetErrorString(err));
}

}  // namespace

void mxfp4_moe_rows_sm121_cuda(
    torch::Tensor x,
    torch::Tensor ids_flat,
    torch::Tensor w1, torch::Tensor s1,
    torch::Tensor w2, torch::Tensor s2,
    torch::Tensor ex_cnt,
    torch::Tensor ex_pairs,
    torch::Tensor active_ex,
    torch::Tensor active_n,
    torch::Tensor mid,
    torch::Tensor out,
    int64_t S_topk,
    int64_t act_kind,
    double clamp_scale
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int P = (int)ids_flat.size(0);
    const int E = (int)w1.size(0);
    const int I = (int)w1.size(1);
    const int H_out = (int)w2.size(1);
    const int CAP = (int)ex_pairs.size(1);
    TORCH_CHECK((H % 32) == 0 && (I % 32) == 0, "H and I must be divisible by 32");
    TORCH_CHECK(CAP >= M, "CAP >= M required");
    if (P == 0) return;

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const int32_t* ids_ptr = ids_flat.data_ptr<int32_t>();
    const uint8_t* w1_ptr = w1.data_ptr<uint8_t>();
    const uint8_t* s1_ptr = s1.data_ptr<uint8_t>();
    const uint8_t* w2_ptr = w2.data_ptr<uint8_t>();
    const uint8_t* s2_ptr = s2.data_ptr<uint8_t>();
    int32_t* cnt_ptr = ex_cnt.data_ptr<int32_t>();
    int32_t* pairs_ptr = ex_pairs.data_ptr<int32_t>();
    int32_t* act_ptr = active_ex.data_ptr<int32_t>();
    int32_t* actn_ptr = active_n.data_ptr<int32_t>();
    auto* mid_ptr = reinterpret_cast<__nv_bfloat16*>(mid.data_ptr<at::BFloat16>());
    float* out_ptr = out.data_ptr<float>();

    const float cs = static_cast<float>(clamp_scale);
    static int direct_max_m = []() {
        const char* env = std::getenv("QWEN38_MXFP4_DIRECT_MAX_M");
        if (!env || !*env) return 1;
        int v = std::atoi(env);
        return (v < 1) ? 1 : ((v > 8) ? 8 : v);
    }();
    static int w1_warps = []() {
        const char* env = std::getenv("QWEN38_MXFP4_W1_WARPS");
        return (env && *env) ? std::atoi(env) : 8;
    }();
    static int w2_warps_env = []() {
        const char* env = std::getenv("QWEN38_MXFP4_W2_WARPS");
        return (env && *env) ? std::atoi(env) : 0;
    }();
    const int w2_warps = (w2_warps_env > 0) ? w2_warps_env : ((M <= 4) ? 8 : 4);
    static int use_cs = []() {
        const char* env = std::getenv("QWEN38_MXFP4_CS");
        return (env && *env) ? std::atoi(env) : 1;
    }();

    if (M <= direct_max_m && P == M * (int)S_topk) {
        if (use_cs) {
            if (act_kind == 2) dispatch_m1_warps<2, true>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, mid_ptr, out_ptr, P, E, (int)S_topk, H, I, H_out, cs, st);
            else if (act_kind == 1) dispatch_m1_warps<1, true>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, mid_ptr, out_ptr, P, E, (int)S_topk, H, I, H_out, cs, st);
            else dispatch_m1_warps<0, true>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, mid_ptr, out_ptr, P, E, (int)S_topk, H, I, H_out, cs, st);
        } else {
            if (act_kind == 2) dispatch_m1_warps<2, false>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, mid_ptr, out_ptr, P, E, (int)S_topk, H, I, H_out, cs, st);
            else if (act_kind == 1) dispatch_m1_warps<1, false>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, mid_ptr, out_ptr, P, E, (int)S_topk, H, I, H_out, cs, st);
            else dispatch_m1_warps<0, false>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, mid_ptr, out_ptr, P, E, (int)S_topk, H, I, H_out, cs, st);
        }
        return;
    }

    build_decode_expert_map_kernel<<<1, 256, 0, st>>>(ids_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, out_ptr, P, E, CAP, H_out);

    const int max_act = (P < E) ? P : E;
    if (use_cs) {
        if (act_kind == 2) dispatch_rows_warps<2, true>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, mid_ptr, out_ptr, max_act, (int)S_topk, H, I, H_out, CAP, cs, st);
        else if (act_kind == 1) dispatch_rows_warps<1, true>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, mid_ptr, out_ptr, max_act, (int)S_topk, H, I, H_out, CAP, cs, st);
        else dispatch_rows_warps<0, true>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, mid_ptr, out_ptr, max_act, (int)S_topk, H, I, H_out, CAP, cs, st);
    } else {
        if (act_kind == 2) dispatch_rows_warps<2, false>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, mid_ptr, out_ptr, max_act, (int)S_topk, H, I, H_out, CAP, cs, st);
        else if (act_kind == 1) dispatch_rows_warps<1, false>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, mid_ptr, out_ptr, max_act, (int)S_topk, H, I, H_out, CAP, cs, st);
        else dispatch_rows_warps<0, false>(w1_warps, w2_warps, x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, cnt_ptr, pairs_ptr, act_ptr, actn_ptr, mid_ptr, out_ptr, max_act, (int)S_topk, H, I, H_out, CAP, cs, st);
    }
}

void mxfp4_moe_prefill_sm121_cuda(
    torch::Tensor x,
    torch::Tensor ids_flat,
    torch::Tensor w1, torch::Tensor s1,
    torch::Tensor w2, torch::Tensor s2,
    torch::Tensor ex_cnt,
    torch::Tensor ex_off,
    torch::Tensor pair_slot,
    torch::Tensor sorted_pairs,
    torch::Tensor tile_ex,
    torch::Tensor tile_start,
    torch::Tensor tile_cnt,
    torch::Tensor total_tiles,
    torch::Tensor mid,
    torch::Tensor out,
    int64_t S_topk,
    int64_t act_kind,
    double clamp_scale
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int H = (int)x.size(1);
    const int P = (int)ids_flat.size(0);
    const int E = (int)w1.size(0);
    const int I = (int)w1.size(1);
    const int H_out = (int)w2.size(1);
    constexpr int BM = 64;
    TORCH_CHECK((H % 64) == 0 && (I % 64) == 0, "H and I must be divisible by 64");
    if (P == 0) return;

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const int32_t* ids_ptr = ids_flat.data_ptr<int32_t>();
    const uint8_t* w1_ptr = w1.data_ptr<uint8_t>();
    const uint8_t* s1_ptr = s1.data_ptr<uint8_t>();
    const uint8_t* w2_ptr = w2.data_ptr<uint8_t>();
    const uint8_t* s2_ptr = s2.data_ptr<uint8_t>();
    int32_t* cnt_ptr = ex_cnt.data_ptr<int32_t>();
    int32_t* off_ptr = ex_off.data_ptr<int32_t>();
    int32_t* pslot_ptr = pair_slot.data_ptr<int32_t>();
    int32_t* spairs_ptr = sorted_pairs.data_ptr<int32_t>();
    int32_t* tex_ptr = tile_ex.data_ptr<int32_t>();
    int32_t* tstart_ptr = tile_start.data_ptr<int32_t>();
    int32_t* tcnt_ptr = tile_cnt.data_ptr<int32_t>();
    int32_t* ttot_ptr = total_tiles.data_ptr<int32_t>();
    auto* mid_ptr = reinterpret_cast<__nv_bfloat16*>(mid.data_ptr<at::BFloat16>());
    float* out_ptr = out.data_ptr<float>();

    ex_cnt.zero_();
    const int p_blocks = (P + 255) / 256;
    prefill_count_assign_kernel<<<p_blocks, 256, 0, st>>>(ids_ptr, cnt_ptr, pslot_ptr, out_ptr, P, E, H_out);
    prefill_build_tiles_kernel<<<1, 1, 0, st>>>(cnt_ptr, off_ptr, tex_ptr, tstart_ptr, tcnt_ptr, ttot_ptr, E, BM);
    prefill_scatter_pairs_kernel<<<p_blocks, 256, 0, st>>>(ids_ptr, pslot_ptr, off_ptr, spairs_ptr, P, E);

    const int max_tiles = (P + BM - 1) / BM + E;
    const float cs = static_cast<float>(clamp_scale);
    if (act_kind == 2) {
        launch_prefill_pair<2>(x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, spairs_ptr, tex_ptr, tstart_ptr, tcnt_ptr, ttot_ptr, mid_ptr, out_ptr, max_tiles, (int)S_topk, H, I, H_out, cs, st);
    } else if (act_kind == 1) {
        launch_prefill_pair<1>(x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, spairs_ptr, tex_ptr, tstart_ptr, tcnt_ptr, ttot_ptr, mid_ptr, out_ptr, max_tiles, (int)S_topk, H, I, H_out, cs, st);
    } else {
        launch_prefill_pair<0>(x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, spairs_ptr, tex_ptr, tstart_ptr, tcnt_ptr, ttot_ptr, mid_ptr, out_ptr, max_tiles, (int)S_topk, H, I, H_out, cs, st);
    }
}
