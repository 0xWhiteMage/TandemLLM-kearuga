#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>

namespace {

// ============================================================================
// Low-level SM121a PTX & math helpers
// ============================================================================

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr)
    );
}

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

__device__ __forceinline__ float2 decode_e2m1x2_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    asm("{.reg .b8 q; cvt.u8.u32 q, %1; cvt.rn.f16x2.e2m1x2 %0, q;}" : "=r"(h2) : "r"((uint32_t)b));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    static const float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return make_float2(lut[b & 15], lut[(b >> 4) & 15]);
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ float warp_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint8_t encode_e4m3_pos(float v) {
    __nv_fp8_e4m3 x(v);
    return *reinterpret_cast<const uint8_t*>(&x);
}

__device__ __forceinline__ float decode_e4m3(uint8_t u) {
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(u);
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ uint8_t quant_e2m1x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t res;
    asm("{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b;}" : "=r"(res) : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(res);
#else
    auto q1 = [](float v) -> uint8_t {
        uint8_t sign = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                    (a < 1.75f) ? 3u : (a < 2.5f)  ? 4u : (a < 3.5f)  ? 5u :
                    (a < 5.0f)  ? 6u : 7u;
        return sign | m;
    };
    return q1(v0) | (q1(v1) << 4);
#endif
}

__device__ __forceinline__ uint16_t quant_e4m3x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(v0), "f"(v1));
    return res;
#else
    __nv_fp8_e4m3 a(v0), b(v1);
    return static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&a)) |
           (static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&b)) << 8);
#endif
}

__device__ __forceinline__ float2 decode_e4m3x2_f32(uint16_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h2));
    __half2 hh = *reinterpret_cast<const __half2*>(&f16x2);
    return __half22float2(hh);
#else
    float a = decode_e4m3((uint8_t)(h2 & 0xFF));
    float b = decode_e4m3((uint8_t)(h2 >> 8));
    return make_float2(a, b);
#endif
}

__device__ __forceinline__ float rne_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void unpack_b64_quad(
    uint4 u, int lane, int t4,
    uint32_t& b0_0, uint32_t& b1_0, uint32_t& b0_1, uint32_t& b1_1
) {
    int base = lane & ~3;
    uint32_t x0 = __shfl_sync(0xFFFFFFFFu, u.x, base + 0);
    uint32_t y0 = __shfl_sync(0xFFFFFFFFu, u.y, base + 0);
    uint32_t z0 = __shfl_sync(0xFFFFFFFFu, u.z, base + 0);
    uint32_t w0 = __shfl_sync(0xFFFFFFFFu, u.w, base + 0);
    uint32_t x1 = __shfl_sync(0xFFFFFFFFu, u.x, base + 1);
    uint32_t y1 = __shfl_sync(0xFFFFFFFFu, u.y, base + 1);
    uint32_t z1 = __shfl_sync(0xFFFFFFFFu, u.z, base + 1);
    uint32_t w1 = __shfl_sync(0xFFFFFFFFu, u.w, base + 1);
    uint32_t x2 = __shfl_sync(0xFFFFFFFFu, u.x, base + 2);
    uint32_t y2 = __shfl_sync(0xFFFFFFFFu, u.y, base + 2);
    uint32_t z2 = __shfl_sync(0xFFFFFFFFu, u.z, base + 2);
    uint32_t w2 = __shfl_sync(0xFFFFFFFFu, u.w, base + 2);
    uint32_t x3 = __shfl_sync(0xFFFFFFFFu, u.x, base + 3);
    uint32_t y3 = __shfl_sync(0xFFFFFFFFu, u.y, base + 3);
    uint32_t z3 = __shfl_sync(0xFFFFFFFFu, u.z, base + 3);
    uint32_t w3 = __shfl_sync(0xFFFFFFFFu, u.w, base + 3);
    b0_0 = (t4 == 0) ? x0 : (t4 == 1) ? y0 : (t4 == 2) ? z0 : w0;
    b1_0 = (t4 == 0) ? x1 : (t4 == 1) ? y1 : (t4 == 2) ? z1 : w1;
    b0_1 = (t4 == 0) ? x2 : (t4 == 1) ? y2 : (t4 == 2) ? z2 : w2;
    b1_1 = (t4 == 0) ? x3 : (t4 == 1) ? y3 : (t4 == 2) ? z3 : w3;
}

// ============================================================================
// 1. Vectorized 1-block-per-row add_rms_bf16 + optional fused FP8 / NVFP4 quant
// ============================================================================

template <bool HAS_D, bool OUT_FP8, bool OUT_NV4>
__global__ void add_rms_fused_2048_kernel(
    const __nv_bfloat16* __restrict__ H_in,
    const __nv_bfloat16* __restrict__ D_in,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ H_out,
    __nv_bfloat16* __restrict__ N_out,
    uint8_t* __restrict__ N_fp8,
    float* __restrict__ S_fp8,
    uint8_t* __restrict__ N_nv4_q,
    uint8_t* __restrict__ N_nv4_sf,
    float* __restrict__ N_nv4_rs,
    float eps
) {
    // 256 threads/block, each thread handles 8 bf16 elements = 2048 total (1 uint4!)
    int r = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    int lane = tid & 31;
    int warp = tid >> 5;
    size_t base = (size_t)r * 2048 + tid * 8;

    uint4 hu = *reinterpret_cast<const uint4*>(H_in + base);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hu);
    uint4 wu = *reinterpret_cast<const uint4*>(W + tid * 8);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);

    float hv[8];
    if constexpr (HAS_D) {
        uint4 du = *reinterpret_cast<const uint4*>(D_in + base);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&du);
        uint4 hout_u;
        __nv_bfloat162* hop = reinterpret_cast<__nv_bfloat162*>(&hout_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(hp[i]);
            float2 b = __bfloat1622float2(dp[i]);
            __nv_bfloat162 s = __float22bfloat162_rn(make_float2(a.x + b.x, a.y + b.y));
            hop[i] = s;
            float2 sf = __bfloat1622float2(s);
            hv[2 * i] = sf.x;
            hv[2 * i + 1] = sf.y;
        }
        *reinterpret_cast<uint4*>(H_out + base) = hout_u;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(hp[i]);
            hv[2 * i] = a.x;
            hv[2 * i + 1] = a.y;
        }
    }

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(hv[i], hv[i], ss);
    ss = warp_sum32(ss);
    __shared__ float sh_red[8];
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    float tot = (tid < 8) ? sh_red[tid] : 0.0f;
    if (warp == 0) {
        tot = warp_sum32(tot);
        if (lane == 0) sh_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = sh_red[0];

    float nv[8];
    uint4 nout_u;
    __nv_bfloat162* nop = reinterpret_cast<__nv_bfloat162*>(&nout_u);
    float my_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 w2 = __bfloat1622float2(wp[i]);
        __nv_bfloat162 nrm2 = __float22bfloat162_rn(make_float2(hv[2 * i] * inv_rms, hv[2 * i + 1] * inv_rms));
        float2 nrmf = __bfloat1622float2(nrm2);
        __nv_bfloat162 out2 = __float22bfloat162_rn(make_float2(nrmf.x * w2.x, nrmf.y * w2.y));
        nop[i] = out2;
        if constexpr (OUT_FP8 || OUT_NV4) {
            float2 of = __bfloat1622float2(out2);
            nv[2 * i] = of.x;
            nv[2 * i + 1] = of.y;
            my_amax = fmaxf(my_amax, fmaxf(fabsf(of.x), fabsf(of.y)));
        }
    }
    *reinterpret_cast<uint4*>(N_out + base) = nout_u;

    if constexpr (OUT_FP8 || OUT_NV4) {
        __shared__ float sh_max[8];
        float row_amax = warp_max32(my_amax);
        if (lane == 0) sh_max[warp] = row_amax;
        __syncthreads();
        float ra = (tid < 8) ? sh_max[tid] : 0.0f;
        if (warp == 0) {
            ra = warp_max32(ra);
            if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
        }
        __syncthreads();
        float amax = sh_max[0];

        if constexpr (OUT_FP8) {
            float sc = amax * (1.0f / 448.0f);
            float inv_sc = 1.0f / sc;
            uint16_t q4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                q4[i] = quant_e4m3x2(nv[2 * i] * inv_sc, nv[2 * i + 1] * inv_sc);
            }
            *reinterpret_cast<uint2*>(N_fp8 + base) = *reinterpret_cast<uint2*>(q4);
            if (tid == 0) S_fp8[r] = sc;
        }
        if constexpr (OUT_NV4) {
            // Exact Four-Over-Six MAE NVFP4 quantization (2 adjacent threads = one 16-element group).
            float rs = (amax > 1e-12f) ? (amax / (448.0f * 6.0f)) : 1.0f;
            float inv_rs = 1.0f / rs;
            float gmax = fmaxf(my_amax, __shfl_xor_sync(0xFFFFFFFFu, my_amax, 1));
            float raw_sf6 = (gmax * (1.0f / 6.0f)) * inv_rs;
            uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
            float eff6 = decode_e4m3(sf_b) * rs;
            float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
            uint8_t pq[4];
            float mae6 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint8_t b = quant_e2m1x2(nv[2 * i] * inv6, nv[2 * i + 1] * inv6);
                pq[i] = b;
                float2 d2 = decode_e2m1x2_f32(b);
                mae6 += fabsf(nv[2 * i] - d2.x * eff6) + fabsf(nv[2 * i + 1] - d2.y * eff6);
            }
            mae6 += __shfl_xor_sync(0xFFFFFFFFu, mae6, 1);

            float raw_sf4 = (gmax * 0.25f) * inv_rs;
            bool try4 = (gmax > 0.0f && raw_sf4 <= 448.0f);
            uint8_t sf4_b = try4 ? encode_e4m3_pos(raw_sf4) : 0;
            float eff4 = try4 ? (decode_e4m3(sf4_b) * rs) : 0.0f;
            bool ok4 = (try4 && eff4 > 0.0f);
            float inv4 = ok4 ? (1.0f / eff4) : 0.0f;
            uint8_t pq4[4];
            float mae4 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint8_t b = ok4 ? quant_e2m1x2(nv[2 * i] * inv4, nv[2 * i + 1] * inv4) : 0;
                pq4[i] = b;
                float2 d2 = decode_e2m1x2_f32(b);
                mae4 += fabsf(nv[2 * i] - d2.x * eff4) + fabsf(nv[2 * i + 1] - d2.y * eff4);
            }
            mae4 += __shfl_xor_sync(0xFFFFFFFFu, mae4, 1);
            if (ok4 && mae4 < mae6) {
                sf_b = sf4_b;
                #pragma unroll
                for (int i = 0; i < 4; ++i) pq[i] = pq4[i];
            }
            *reinterpret_cast<uint32_t*>(N_nv4_q + (size_t)r * 1024 + tid * 4) = *reinterpret_cast<uint32_t*>(pq);
            if ((tid & 1) == 0) {
                N_nv4_sf[(size_t)r * 128 + (tid >> 1)] = sf_b;
            }
            if (tid == 0) N_nv4_rs[r] = rs;
        }
    }
}

// Generic add_rms for any H divisible by 8 (e.g., tests or non-2048)
template <bool HAS_D>
__global__ void add_rms_generic_kernel(
    const __nv_bfloat16* __restrict__ H_in,
    const __nv_bfloat16* __restrict__ D_in,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ H_out,
    __nv_bfloat16* __restrict__ N_out,
    int H, float eps
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int h8 = H >> 3;
    float ss = 0.0f;
    for (int i = tid; i < h8; i += 256) {
        size_t off = (size_t)r * H + i * 8;
        uint4 hu = *reinterpret_cast<const uint4*>(H_in + off);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hu);
        if constexpr (HAS_D) {
            uint4 du = *reinterpret_cast<const uint4*>(D_in + off);
            const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&du);
            uint4 hout_u;
            __nv_bfloat162* hop = reinterpret_cast<__nv_bfloat162*>(&hout_u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = __bfloat1622float2(hp[j]);
                float2 b = __bfloat1622float2(dp[j]);
                __nv_bfloat162 s = __float22bfloat162_rn(make_float2(a.x + b.x, a.y + b.y));
                hop[j] = s;
                float2 sf = __bfloat1622float2(s);
                ss = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, ss));
            }
            *reinterpret_cast<uint4*>(H_out + off) = hout_u;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = __bfloat1622float2(hp[j]);
                ss = fmaf(a.x, a.x, fmaf(a.y, a.y, ss));
            }
        }
    }
    ss = warp_sum32(ss);
    __shared__ float sh_red[8];
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    float tot = (tid < 8) ? sh_red[tid] : 0.0f;
    if (warp == 0) {
        tot = warp_sum32(tot);
        if (lane == 0) sh_red[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = sh_red[0];
    const __nv_bfloat16* hsrc = HAS_D ? H_out : H_in;
    for (int i = tid; i < h8; i += 256) {
        size_t off = (size_t)r * H + i * 8;
        uint4 hu = *reinterpret_cast<const uint4*>(hsrc + off);
        uint4 wu = *reinterpret_cast<const uint4*>(W + i * 8);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hu);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 nout_u;
        __nv_bfloat162* nop = reinterpret_cast<__nv_bfloat162*>(&nout_u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(hp[j]);
            float2 w2 = __bfloat1622float2(wp[j]);
            __nv_bfloat162 nrm2 = __float22bfloat162_rn(make_float2(a.x * inv_rms, a.y * inv_rms));
            float2 nrmf = __bfloat1622float2(nrm2);
            nop[j] = __float22bfloat162_rn(make_float2(nrmf.x * w2.x, nrmf.y * w2.y));
        }
        *reinterpret_cast<uint4*>(N_out + off) = nout_u;
    }
}

// ============================================================================
// 2. Fused sigmoid_mul + quant_fp8 (for chunk prefill & decode attention gate)
// ============================================================================

__global__ void sigmoid_mul_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ O,       // [M, N]
    const __nv_bfloat16* __restrict__ G,       // [M, N]
    uint8_t* __restrict__ Y_fp8,               // [M, N]
    float* __restrict__ S_y,                   // [M]
    int N, int stride_g
) {
    // 256 threads/block; for N=4096 each thread handles 16 bf16 (2 uint4 loads) in registers!
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const __nv_bfloat16* op = O + (size_t)r * N;
    const __nv_bfloat16* gp = G + (size_t)r * stride_g;
    uint8_t* yp = Y_fp8 + (size_t)r * N;

    if (N == 4096) {
        float v[16];
        float amax = 0.0f;
        #pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            int off = (seg * 256 + tid) * 8;
            uint4 ou = *reinterpret_cast<const uint4*>(op + off);
            uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
            const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 of = __bfloat1622float2(o2[j]);
                float2 gf = __bfloat1622float2(g2[j]);
                float s0 = rne_bf16_f32(1.0f / (1.0f + __expf(-gf.x)));
                float s1 = rne_bf16_f32(1.0f / (1.0f + __expf(-gf.y)));
                float y0 = rne_bf16_f32(of.x * s0);
                float y1 = rne_bf16_f32(of.y * s1);
                v[seg * 8 + 2 * j] = y0;
                v[seg * 8 + 2 * j + 1] = y1;
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        amax = warp_max32(amax);
        __shared__ float sh_max[8];
        if (lane == 0) sh_max[warp] = amax;
        __syncthreads();
        float ra = (tid < 8) ? sh_max[tid] : 0.0f;
        if (warp == 0) {
            ra = warp_max32(ra);
            if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
        }
        __syncthreads();
        float sc = sh_max[0] * (1.0f / 448.0f);
        float inv_sc = 1.0f / sc;
        #pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            int off = (seg * 256 + tid) * 8;
            uint16_t q4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q4[j] = quant_e4m3x2(v[seg * 8 + 2 * j] * inv_sc, v[seg * 8 + 2 * j + 1] * inv_sc);
            }
            *reinterpret_cast<uint2*>(yp + off) = *reinterpret_cast<uint2*>(q4);
        }
        if (tid == 0) S_y[r] = sc;
        return;
    }

    // Generic N % 8 == 0
    int n8 = N >> 3;
    float amax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        int off = i * 8;
        uint4 ou = *reinterpret_cast<const uint4*>(op + off);
        uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(o2[j]);
            float2 gf = __bfloat1622float2(g2[j]);
            float y0 = rne_bf16_f32(of.x * rne_bf16_f32(1.0f / (1.0f + __expf(-gf.x))));
            float y1 = rne_bf16_f32(of.y * rne_bf16_f32(1.0f / (1.0f + __expf(-gf.y))));
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < n8; i += 256) {
        int off = i * 8;
        uint4 ou = *reinterpret_cast<const uint4*>(op + off);
        uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        uint16_t q4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(o2[j]);
            float2 gf = __bfloat1622float2(g2[j]);
            float y0 = rne_bf16_f32(of.x * rne_bf16_f32(1.0f / (1.0f + __expf(-gf.x))));
            float y1 = rne_bf16_f32(of.y * rne_bf16_f32(1.0f / (1.0f + __expf(-gf.y))));
            q4[j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
        }
        *reinterpret_cast<uint2*>(yp + off) = *reinterpret_cast<uint2*>(q4);
    }
    if (tid == 0) S_y[r] = sc;
}

// Fast fused silu_mul + quant_fp8 for dense MLP / shared MLP prefill
template <bool INTER>
__global__ void silu_mul_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ GU,  // [M, 2*I] (split [g|u] if !INTER, interleaved [g0,u0,...] if INTER)
    uint8_t* __restrict__ Y_fp8,           // [M, I]
    float* __restrict__ S_y,               // [M]
    int I
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const __nv_bfloat16* gp = GU + (size_t)r * (2 * I);
    const __nv_bfloat16* up = gp + I;
    uint8_t* yp = Y_fp8 + (size_t)r * I;
    int i8 = I >> 3;

    float amax = 0.0f;
    for (int i = tid; i < i8; i += 256) {
        int off = i * 8;
        if constexpr (INTER) {
            uint4 p0 = *reinterpret_cast<const uint4*>(gp + off * 2);
            uint4 p1 = *reinterpret_cast<const uint4*>(gp + off * 2 + 8);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fa = __bfloat1622float2(a2[j]);  // (g, u)
                float2 fb = __bfloat1622float2(b2[j]);  // (g, u)
                float ya = rne_bf16_f32(rne_bf16_f32(fa.x / (1.0f + __expf(-fa.x))) * fa.y);
                float yb = rne_bf16_f32(rne_bf16_f32(fb.x / (1.0f + __expf(-fb.x))) * fb.y);
                amax = fmaxf(amax, fmaxf(fabsf(ya), fabsf(yb)));
            }
        } else {
            uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
            uint4 uu = *reinterpret_cast<const uint4*>(up + off);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gf = __bfloat1622float2(g2[j]);
                float2 uf = __bfloat1622float2(u2[j]);
                float y0 = rne_bf16_f32(rne_bf16_f32(gf.x / (1.0f + __expf(-gf.x))) * uf.x);
                float y1 = rne_bf16_f32(rne_bf16_f32(gf.y / (1.0f + __expf(-gf.y))) * uf.y);
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < i8; i += 256) {
        int off = i * 8;
        uint16_t q4[4];
        if constexpr (INTER) {
            uint4 p0 = *reinterpret_cast<const uint4*>(gp + off * 2);
            uint4 p1 = *reinterpret_cast<const uint4*>(gp + off * 2 + 8);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f0 = __bfloat1622float2(a2[2 * j]);
                float2 f1 = __bfloat1622float2(a2[2 * j + 1]);
                float y0 = rne_bf16_f32(rne_bf16_f32(f0.x / (1.0f + __expf(-f0.x))) * f0.y);
                float y1 = rne_bf16_f32(rne_bf16_f32(f1.x / (1.0f + __expf(-f1.x))) * f1.y);
                q4[j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f0 = __bfloat1622float2(b2[2 * j]);
                float2 f1 = __bfloat1622float2(b2[2 * j + 1]);
                float y0 = rne_bf16_f32(rne_bf16_f32(f0.x / (1.0f + __expf(-f0.x))) * f0.y);
                float y1 = rne_bf16_f32(rne_bf16_f32(f1.x / (1.0f + __expf(-f1.x))) * f1.y);
                q4[2 + j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
            }
        } else {
            uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
            uint4 uu = *reinterpret_cast<const uint4*>(up + off);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gf = __bfloat1622float2(g2[j]);
                float2 uf = __bfloat1622float2(u2[j]);
                float y0 = rne_bf16_f32(rne_bf16_f32(gf.x / (1.0f + __expf(-gf.x))) * uf.x);
                float y1 = rne_bf16_f32(rne_bf16_f32(gf.y / (1.0f + __expf(-gf.y))) * uf.y);
                q4[j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
            }
        }
        *reinterpret_cast<uint2*>(yp + off) = *reinterpret_cast<uint2*>(q4);
    }
    if (tid == 0) S_y[r] = sc;
}

// ============================================================================
// 3. High-BW SM121a FP8 MMA Linear (zero-SMEM L1-cached X for M<=8, swizzled k128 for M<=64)
//    + fused interleaved gate_up SwiGLU epilogue & fused shared_down inline quant+add!
// ============================================================================

__global__ void quant_fp8_rows_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q,
    float* __restrict__ S_x,
    int K
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;
    const __nv_bfloat16* xp = X + (size_t)r * K;
    uint8_t* qp = X_q + (size_t)r * K;
    int k8 = K >> 3;
    float amax = 0.0f;
    for (int i = tid; i < k8; i += blockDim.x) {
        uint4 u = *reinterpret_cast<const uint4*>(xp + i * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < n_warps) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < k8; i += blockDim.x) {
        uint4 u = *reinterpret_cast<const uint4*>(xp + i * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint16_t q4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            q4[j] = quant_e4m3x2(f.x * inv_sc, f.y * inv_sc);
        }
        *reinterpret_cast<uint2*>(qp + i * 8) = *reinterpret_cast<uint2*>(q4);
    }
    if (tid == 0) S_x[r] = sc;
}

// Zero-SMEM, zero-barrier L1-cached X FP8 MMA kernel for M <= 16 (2-step ld.global.cs.v4 prefetch)
// Achieves maximum CTA/SM occupancy on GB10 for ALL K (512..8192) and ALL N (1024..130560)!
template <int MAX_M, int WARP_NT, int N_WARPS, bool OUT_SILU_INTER = false, bool HAS_ADD = false>
__global__ void fp8_mma_ldgx_kernel(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ S_x,
    const uint8_t* __restrict__ W_q,
    const float* __restrict__ S_w,
    const __nv_bfloat16* __restrict__ Add_in,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int n_steps = K >> 6;  // 64 cols per step (2 x m16n8k32)

    float acc[WARP_NT][4];
    #pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni)
        for (int t = 0; t < 4; ++t) acc[ni][t] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * K;
    const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

    bool mr0_ok = (group < M);
    bool mr1_ok = (MAX_M > 8) && ((group + 8) < M);
    const uint8_t* x_r0 = X_q + (size_t)(mr0_ok ? group : 0) * K + t4 * 4;
    const uint8_t* x_r1 = X_q + (size_t)(mr1_ok ? (group + 8) : 0) * K + t4 * 4;

    auto run_step = [&](int st, uint4 u0, uint4 u1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        }
        int kb = st << 6;
        uint32_t a0 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb)) : 0u;
        uint32_t a1 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb)) : 0u;
        uint32_t a2 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 16)) : 0u;
        uint32_t a3 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 16)) : 0u;
        mma_fp8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
        if constexpr (WARP_NT > 1) {
            mma_fp8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, c0_0, c1_0);
        }
        uint32_t a4 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 32)) : 0u;
        uint32_t a5 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 32)) : 0u;
        uint32_t a6 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 48)) : 0u;
        uint32_t a7 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 48)) : 0u;
        mma_fp8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a4, a5, a6, a7, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            mma_fp8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a4, a5, a6, a7, c0_1, c1_1);
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 w1a_cur = make_uint4(0, 0, 0, 0);
    uint4 w0b_cur = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 w1b_cur = make_uint4(0, 0, 0, 0);
    if constexpr (WARP_NT > 1) {
        w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        w1b_cur = (n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    }

    #pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128;
        uint4 w0a_nxt = make_uint4(0, 0, 0, 0), w1a_nxt = make_uint4(0, 0, 0, 0);
        uint4 w0b_nxt = make_uint4(0, 0, 0, 0), w1b_nxt = make_uint4(0, 0, 0, 0);
        if (step + 2 < n_steps) {
            w0a_nxt = ok0 ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1a_nxt = ok1 ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        }
        if (step + 3 < n_steps) {
            w0b_nxt = ok0 ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1b_nxt = ok1 ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        }
        run_step(step, w0a_cur, w1a_cur);
        run_step(step + 1, w0b_cur, w1b_cur);
        w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
        if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; }
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, w0a_cur, w1a_cur);
    }

    float sx0 = mr0_ok ? S_x[group] : 0.0f;
    float sx1 = mr1_ok ? S_x[group + 8] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) {
            if (c < N && !OUT_SILU_INTER) {
                float sw0 = S_w[c];
                if (mr0_ok) {
                    float v = acc[ni][0] * sx0 * sw0;
                    if constexpr (HAS_ADD) v += __bfloat162float(Add_in[(size_t)group * N + c]);
                    if (out_f32) out_f32[(size_t)group * N + c] = v;
                    else out_bf16[(size_t)group * N + c] = __float2bfloat16_rn(v);
                }
                if (mr1_ok) {
                    float v = acc[ni][2] * sx1 * sw0;
                    if constexpr (HAS_ADD) v += __bfloat162float(Add_in[(size_t)(group + 8) * N + c]);
                    if (out_f32) out_f32[(size_t)(group + 8) * N + c] = v;
                    else out_bf16[(size_t)(group + 8) * N + c] = __float2bfloat16_rn(v);
                }
            }
            continue;
        }
        float sw0 = S_w[c];
        float sw1 = S_w[c + 1];
        if constexpr (OUT_SILU_INTER) {
            // Interleaved [g_0, u_0, g_1, u_1, ...]: c is even -> pair index p = c >> 1, output width I = N >> 1!
            int p = c >> 1;
            int I = N >> 1;
            if (mr0_ok) {
                float g = rne_bf16_f32(acc[ni][0] * sx0 * sw0);
                float u = rne_bf16_f32(acc[ni][1] * sx0 * sw1);
                float sg = rne_bf16_f32(g / (1.0f + __expf(-g)));
                out_bf16[(size_t)group * I + p] = __float2bfloat16_rn(sg * u);
            }
            if (mr1_ok) {
                float g = rne_bf16_f32(acc[ni][2] * sx1 * sw0);
                float u = rne_bf16_f32(acc[ni][3] * sx1 * sw1);
                float sg = rne_bf16_f32(g / (1.0f + __expf(-g)));
                out_bf16[(size_t)(group + 8) * I + p] = __float2bfloat16_rn(sg * u);
            }
        } else {
            if (mr0_ok) {
                float v0 = acc[ni][0] * sx0 * sw0;
                float v1 = acc[ni][1] * sx0 * sw1;
                if constexpr (HAS_ADD) {
                    __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)group * N + c);
                    float2 af = __bfloat1622float2(a2);
                    v0 = rne_bf16_f32(v0) + af.x;
                    v1 = rne_bf16_f32(v1) + af.y;
                }
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)group * N + c) = make_float2(v0, v1);
                else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)group * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
            if (mr1_ok) {
                float v0 = acc[ni][2] * sx1 * sw0;
                float v1 = acc[ni][3] * sx1 * sw1;
                if constexpr (HAS_ADD) {
                    __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)(group + 8) * N + c);
                    float2 af = __bfloat1622float2(a2);
                    v0 = rne_bf16_f32(v0) + af.x;
                    v1 = rne_bf16_f32(v1) + af.y;
                }
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)(group + 8) * N + c) = make_float2(v0, v1);
                else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)(group + 8) * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
        }
    }
}

// Multi-Mtile (M = 17..64) FP8 MMA kernel with zero-SMEM L1-cached X (for M<=64, K<=4096)
template <int M_TILES, int WARP_NT, int N_WARPS, bool OUT_SILU_INTER = false, bool HAS_ADD = false>
__global__ void fp8_mma_mt_ldgx_kernel(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ S_x,
    const uint8_t* __restrict__ W_q,
    const float* __restrict__ S_w,
    const __nv_bfloat16* __restrict__ Add_in,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int n_steps = K >> 6;

    float acc[M_TILES][WARP_NT][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * K;
    const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

    auto run_step = [&](int st, uint4 u0, uint4 u1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        }
        int kb = (st << 6) + t4 * 4;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            bool ok_r0 = (r0 < M);
            bool ok_r1 = (r1 < M);
            const uint8_t* xp0 = X_q + (size_t)(ok_r0 ? r0 : 0) * K + kb;
            const uint8_t* xp1 = X_q + (size_t)(ok_r1 ? r1 : 0) * K + kb;
            uint32_t a0 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0)) : 0u;
            uint32_t a1 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1)) : 0u;
            uint32_t a2 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 16)) : 0u;
            uint32_t a3 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 16)) : 0u;
            mma_fp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
            if constexpr (WARP_NT > 1) {
                mma_fp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, c0_0, c1_0);
            }
            uint32_t a4 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 32)) : 0u;
            uint32_t a5 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 32)) : 0u;
            uint32_t a6 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 48)) : 0u;
            uint32_t a7 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 48)) : 0u;
            mma_fp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a4, a5, a6, a7, b0_1, b1_1);
            if constexpr (WARP_NT > 1) {
                mma_fp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a4, a5, a6, a7, c0_1, c1_1);
            }
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 w1a_cur = make_uint4(0, 0, 0, 0);
    uint4 w0b_cur = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 w1b_cur = make_uint4(0, 0, 0, 0);
    if constexpr (WARP_NT > 1) {
        w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        w1b_cur = (n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    }

    #pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128;
        uint4 w0a_nxt = make_uint4(0, 0, 0, 0), w1a_nxt = make_uint4(0, 0, 0, 0);
        uint4 w0b_nxt = make_uint4(0, 0, 0, 0), w1b_nxt = make_uint4(0, 0, 0, 0);
        if (step + 2 < n_steps) {
            w0a_nxt = ok0 ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1a_nxt = ok1 ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        }
        if (step + 3 < n_steps) {
            w0b_nxt = ok0 ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1b_nxt = ok1 ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        }
        run_step(step, w0a_cur, w1a_cur);
        run_step(step + 1, w0b_cur, w1b_cur);
        w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
        if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; }
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, w0a_cur, w1a_cur);
    }

    #pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) continue;
        float sw0 = S_w[c];
        float sw1 = S_w[c + 1];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            if constexpr (OUT_SILU_INTER) {
                int p = c >> 1;
                int I = N >> 1;
                if (r0 < M) {
                    float sx = S_x[r0];
                    float g = rne_bf16_f32(acc[mt][ni][0] * sx * sw0);
                    float u = rne_bf16_f32(acc[mt][ni][1] * sx * sw1);
                    out_bf16[(size_t)r0 * I + p] = __float2bfloat16_rn(rne_bf16_f32(g / (1.0f + __expf(-g))) * u);
                }
                if (r1 < M) {
                    float sx = S_x[r1];
                    float g = rne_bf16_f32(acc[mt][ni][2] * sx * sw0);
                    float u = rne_bf16_f32(acc[mt][ni][3] * sx * sw1);
                    out_bf16[(size_t)r1 * I + p] = __float2bfloat16_rn(rne_bf16_f32(g / (1.0f + __expf(-g))) * u);
                }
            } else {
                if (r0 < M) {
                    float sx = S_x[r0];
                    float v0 = acc[mt][ni][0] * sx * sw0;
                    float v1 = acc[mt][ni][1] * sx * sw1;
                    if constexpr (HAS_ADD) {
                        __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)r0 * N + c);
                        float2 af = __bfloat1622float2(a2);
                        v0 = rne_bf16_f32(v0) + af.x;
                        v1 = rne_bf16_f32(v1) + af.y;
                    }
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (r1 < M) {
                    float sx = S_x[r1];
                    float v0 = acc[mt][ni][2] * sx * sw0;
                    float v1 = acc[mt][ni][3] * sx * sw1;
                    if constexpr (HAS_ADD) {
                        __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)r1 * N + c);
                        float2 af = __bfloat1622float2(a2);
                        v0 = rne_bf16_f32(v0) + af.x;
                        v1 = rne_bf16_f32(v1) + af.y;
                    }
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
            }
        }
    }
}

// Fast 1-block-per-row Four-Over-Six MAE NVFP4 quantizer for arbitrary K divisible by 128 (2048, 4096, 6144...).
__global__ void quant_nvfp4_rows_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Q_out,
    uint8_t* __restrict__ SF_out,
    float* __restrict__ RS_out,
    int K
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    int lane = tid & 31;
    int warp = tid >> 5;
    const __nv_bfloat16* xp = X + (size_t)r * K;
    int k8 = K >> 3;

    float amax = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        uint4 u = *reinterpret_cast<const uint4*>(xp + (i << 3));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = (ra > 1e-12f) ? (ra / (448.0f * 6.0f)) : 1.0f;
    }
    __syncthreads();
    float rs = sh_max[0];
    if (tid == 0) RS_out[r] = rs;
    float inv_rs = 1.0f / rs;

    int n_grp = K >> 4;
    uint8_t* qp = Q_out + (size_t)r * (K >> 1);
    uint8_t* sfp = SF_out + (size_t)r * n_grp;

    for (int g = tid; g < n_grp; g += 256) {
        uint4 u0 = *reinterpret_cast<const uint4*>(xp + (g << 4));
        uint4 u1 = *reinterpret_cast<const uint4*>(xp + (g << 4) + 8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float v[16];
        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]);
            float2 f1 = __bfloat1622float2(p1[j]);
            v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
            v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
            gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        float raw_sf6 = (gmax * (1.0f / 6.0f)) * inv_rs;
        uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
        float eff6 = decode_e4m3(sf_b) * rs;
        float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
        alignas(8) uint8_t pk[8];
        float mae6 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t b = quant_e2m1x2(v[2 * j] * inv6, v[2 * j + 1] * inv6);
            pk[j] = b;
            float2 d2 = decode_e2m1x2_f32(b);
            mae6 += fabsf(v[2 * j] - d2.x * eff6) + fabsf(v[2 * j + 1] - d2.y * eff6);
        }
        float raw_sf4 = (gmax * 0.25f) * inv_rs;
        if (gmax > 0.0f && raw_sf4 <= 448.0f) {
            uint8_t sf4_b = encode_e4m3_pos(raw_sf4);
            float eff4 = decode_e4m3(sf4_b) * rs;
            if (eff4 > 0.0f) {
                float inv4 = 1.0f / eff4;
                alignas(8) uint8_t pk4[8];
                float mae4 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t b = quant_e2m1x2(v[2 * j] * inv4, v[2 * j + 1] * inv4);
                    pk4[j] = b;
                    float2 d2 = decode_e2m1x2_f32(b);
                    mae4 += fabsf(v[2 * j] - d2.x * eff4) + fabsf(v[2 * j + 1] - d2.y * eff4);
                }
                if (mae4 < mae6) {
                    sf_b = sf4_b;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) pk[j] = pk4[j];
                }
            }
        }
        sfp[g] = sf_b;
        *reinterpret_cast<uint2*>(qp + (g << 3)) = *reinterpret_cast<const uint2*>(pk);
    }
}

// Zero-SMEM, zero-barrier L1-cached X NVFP4 MMA kernel for M <= 16 (K % 128 == 0, optional fused interleaved SwiGLU).
template <int MAX_M, int WARP_NT, int N_WARPS, bool OUT_SILU_INTER = false>
__global__ void nvfp4_mma_ldgx_kernel(
    const uint8_t* __restrict__ X_q,
    const uint8_t* __restrict__ X_sf,
    const float* __restrict__ X_rs,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_sf,
    const float* __restrict__ W_rs,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int k_bytes = K >> 1;
    int k_sf = K >> 4;
    int n_steps = K >> 7;  // 128 elems = 64 bytes = 2 x m16n8k64

    float acc[WARP_NT][4];
    #pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni)
        for (int t = 0; t < 4; ++t) acc[ni][t] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * k_bytes;
    const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_bytes;
    const uint8_t* s_r0 = W_sf + (size_t)(ok0 ? (row0 + group) : 0) * k_sf;
    const uint8_t* s_r1 = W_sf + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_sf;

    bool mr0_ok = (group < M);
    bool mr1_ok = (MAX_M > 8) && ((group + 8) < M);
    const uint8_t* x_r0 = X_q + (size_t)(mr0_ok ? group : 0) * k_bytes + t4 * 4;
    const uint8_t* x_r1 = X_q + (size_t)(mr1_ok ? (group + 8) : 0) * k_bytes + t4 * 4;
    const uint8_t* xsf_r0 = X_sf + (size_t)(mr0_ok ? group : 0) * k_sf;
    const uint8_t* xsf_r1 = X_sf + (size_t)(mr1_ok ? (group + 8) : 0) * k_sf;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        }
        int kb = st * 64, ksf = st * 8;
        {
            uint32_t a0 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb)) : 0u;
            uint32_t a1 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb)) : 0u;
            uint32_t a2 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 16)) : 0u;
            uint32_t a3 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 16)) : 0u;
            uint32_t sfa = (t4 == 0 && mr0_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r0 + ksf))
                         : ((MAX_M > 8 && t4 == 1 && mr1_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r1 + ksf)) : 0u);
            mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
            if constexpr (WARP_NT > 1) {
                mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
            }
        }
        {
            uint32_t a0 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 32)) : 0u;
            uint32_t a1 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 32)) : 0u;
            uint32_t a2 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 48)) : 0u;
            uint32_t a3 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 48)) : 0u;
            uint32_t sfa = (t4 == 0 && mr0_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r0 + ksf + 4))
                         : ((MAX_M > 8 && t4 == 1 && mr1_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r1 + ksf + 4)) : 0u);
            mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
            if constexpr (WARP_NT > 1) {
                mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
            }
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    const uint8_t* s0_p = s_r0;
    const uint8_t* s1_p = s_r1;
    uint4 u0a = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 u1a = (WARP_NT > 1 && n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
    uint2 sf0a = (n_steps > 0 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (WARP_NT > 1 && n_steps > 0 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (WARP_NT > 1 && n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (WARP_NT > 1 && n_steps >= 2 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

    #pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n = make_uint4(0, 0, 0, 0), u1a_n = make_uint4(0, 0, 0, 0);
        uint4 u0b_n = make_uint4(0, 0, 0, 0), u1b_n = make_uint4(0, 0, 0, 0);
        uint2 sf0a_n = make_uint2(0, 0), sf1a_n = make_uint2(0, 0);
        uint2 sf0b_n = make_uint2(0, 0), sf1b_n = make_uint2(0, 0);
        if (step + 2 < n_steps) {
            if (ok0) u0a_n = ld_cs_u4(w0_p);
            if (t4 == 0 && ok0) sf0a_n = __ldg(reinterpret_cast<const uint2*>(s0_p));
            if constexpr (WARP_NT > 1) {
                if (ok1) u1a_n = ld_cs_u4(w1_p);
                if (t4 == 0 && ok1) sf1a_n = __ldg(reinterpret_cast<const uint2*>(s1_p));
            }
        }
        if (step + 3 < n_steps) {
            if (ok0) u0b_n = ld_cs_u4(w0_p + 64);
            if (t4 == 0 && ok0) sf0b_n = __ldg(reinterpret_cast<const uint2*>(s0_p + 8));
            if constexpr (WARP_NT > 1) {
                if (ok1) u1b_n = ld_cs_u4(w1_p + 64);
                if (t4 == 0 && ok1) sf1b_n = __ldg(reinterpret_cast<const uint2*>(s1_p + 8));
            }
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u0b = u0b_n; sf0a = sf0a_n; sf0b = sf0b_n;
        if constexpr (WARP_NT > 1) { u1a = u1a_n; u1b = u1b_n; sf1a = sf1a_n; sf1b = sf1b_n; }
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
    }

    float sx0 = mr0_ok ? X_rs[group] : 0.0f;
    float sx1 = mr1_ok ? X_rs[group + 8] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) {
            if (c < N && !OUT_SILU_INTER) {
                float sw0 = W_rs[c];
                if (mr0_ok) {
                    float v = acc[ni][0] * sx0 * sw0;
                    if (out_f32) out_f32[(size_t)group * N + c] = v;
                    else out_bf16[(size_t)group * N + c] = __float2bfloat16_rn(v);
                }
                if (mr1_ok) {
                    float v = acc[ni][2] * sx1 * sw0;
                    if (out_f32) out_f32[(size_t)(group + 8) * N + c] = v;
                    else out_bf16[(size_t)(group + 8) * N + c] = __float2bfloat16_rn(v);
                }
            }
            continue;
        }
        float sw0 = W_rs[c];
        float sw1 = W_rs[c + 1];
        if constexpr (OUT_SILU_INTER) {
            int p = c >> 1;
            int I = N >> 1;
            if (mr0_ok) {
                float g = rne_bf16_f32(acc[ni][0] * sx0 * sw0);
                float u = rne_bf16_f32(acc[ni][1] * sx0 * sw1);
                float sg = rne_bf16_f32(g / (1.0f + __expf(-g)));
                out_bf16[(size_t)group * I + p] = __float2bfloat16_rn(sg * u);
            }
            if (mr1_ok) {
                float g = rne_bf16_f32(acc[ni][2] * sx1 * sw0);
                float u = rne_bf16_f32(acc[ni][3] * sx1 * sw1);
                float sg = rne_bf16_f32(g / (1.0f + __expf(-g)));
                out_bf16[(size_t)(group + 8) * I + p] = __float2bfloat16_rn(sg * u);
            }
        } else {
            if (mr0_ok) {
                float v0 = acc[ni][0] * sx0 * sw0;
                float v1 = acc[ni][1] * sx0 * sw1;
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)group * N + c) = make_float2(v0, v1);
                else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)group * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
            if (mr1_ok) {
                float v0 = acc[ni][2] * sx1 * sw0;
                float v1 = acc[ni][3] * sx1 * sw1;
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)(group + 8) * N + c) = make_float2(v0, v1);
                else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)(group + 8) * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
        }
    }
}

// Multi-Mtile (M = 17..64) NVFP4 MMA kernel with zero-SMEM L1-cached X (packed DSpark B=3..8, M=21..56!).
template <int M_TILES, int WARP_NT, int N_WARPS, bool OUT_SILU_INTER = false>
__global__ void nvfp4_mma_mt_ldgx_kernel(
    const uint8_t* __restrict__ X_q,
    const uint8_t* __restrict__ X_sf,
    const float* __restrict__ X_rs,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_sf,
    const float* __restrict__ W_rs,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int k_bytes = K >> 1;
    int k_sf = K >> 4;
    int n_steps = K >> 7;

    float acc[M_TILES][WARP_NT][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * k_bytes;
    const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_bytes;
    const uint8_t* s_r0 = W_sf + (size_t)(ok0 ? (row0 + group) : 0) * k_sf;
    const uint8_t* s_r1 = W_sf + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_sf;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        }
        int kb = st * 64 + t4 * 4, ksf = st * 8;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            bool ok_r0 = (r0 < M);
            bool ok_r1 = (r1 < M);
            const uint8_t* xp0 = X_q + (size_t)(ok_r0 ? r0 : 0) * k_bytes + kb;
            const uint8_t* xp1 = X_q + (size_t)(ok_r1 ? r1 : 0) * k_bytes + kb;
            const uint8_t* xsf0 = X_sf + (size_t)(ok_r0 ? r0 : 0) * k_sf + ksf;
            const uint8_t* xsf1 = X_sf + (size_t)(ok_r1 ? r1 : 0) * k_sf + ksf;
            {
                uint32_t a0 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0)) : 0u;
                uint32_t a1 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1)) : 0u;
                uint32_t a2 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 16)) : 0u;
                uint32_t a3 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 16)) : 0u;
                uint32_t sfa = (t4 == 0 && ok_r0) ? __ldg(reinterpret_cast<const uint32_t*>(xsf0))
                             : ((t4 == 1 && ok_r1) ? __ldg(reinterpret_cast<const uint32_t*>(xsf1)) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                }
            }
            {
                uint32_t a0 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 32)) : 0u;
                uint32_t a1 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 32)) : 0u;
                uint32_t a2 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 48)) : 0u;
                uint32_t a3 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 48)) : 0u;
                uint32_t sfa = (t4 == 0 && ok_r0) ? __ldg(reinterpret_cast<const uint32_t*>(xsf0 + 4))
                             : ((t4 == 1 && ok_r1) ? __ldg(reinterpret_cast<const uint32_t*>(xsf1 + 4)) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                }
            }
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    const uint8_t* s0_p = s_r0;
    const uint8_t* s1_p = s_r1;
    uint4 u0a = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 u1a = (WARP_NT > 1 && n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
    uint2 sf0a = (n_steps > 0 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (WARP_NT > 1 && n_steps > 0 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (WARP_NT > 1 && n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (WARP_NT > 1 && n_steps >= 2 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

    #pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n = make_uint4(0, 0, 0, 0), u1a_n = make_uint4(0, 0, 0, 0);
        uint4 u0b_n = make_uint4(0, 0, 0, 0), u1b_n = make_uint4(0, 0, 0, 0);
        uint2 sf0a_n = make_uint2(0, 0), sf1a_n = make_uint2(0, 0);
        uint2 sf0b_n = make_uint2(0, 0), sf1b_n = make_uint2(0, 0);
        if (step + 2 < n_steps) {
            if (ok0) u0a_n = ld_cs_u4(w0_p);
            if (t4 == 0 && ok0) sf0a_n = __ldg(reinterpret_cast<const uint2*>(s0_p));
            if constexpr (WARP_NT > 1) {
                if (ok1) u1a_n = ld_cs_u4(w1_p);
                if (t4 == 0 && ok1) sf1a_n = __ldg(reinterpret_cast<const uint2*>(s1_p));
            }
        }
        if (step + 3 < n_steps) {
            if (ok0) u0b_n = ld_cs_u4(w0_p + 64);
            if (t4 == 0 && ok0) sf0b_n = __ldg(reinterpret_cast<const uint2*>(s0_p + 8));
            if constexpr (WARP_NT > 1) {
                if (ok1) u1b_n = ld_cs_u4(w1_p + 64);
                if (t4 == 0 && ok1) sf1b_n = __ldg(reinterpret_cast<const uint2*>(s1_p + 8));
            }
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u0b = u0b_n; sf0a = sf0a_n; sf0b = sf0b_n;
        if constexpr (WARP_NT > 1) { u1a = u1a_n; u1b = u1b_n; sf1a = sf1a_n; sf1b = sf1b_n; }
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
    }

    #pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) continue;
        float sw0 = W_rs[c];
        float sw1 = W_rs[c + 1];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            if constexpr (OUT_SILU_INTER) {
                int p = c >> 1;
                int I = N >> 1;
                if (r0 < M) {
                    float sx = X_rs[r0];
                    float g = rne_bf16_f32(acc[mt][ni][0] * sx * sw0);
                    float u = rne_bf16_f32(acc[mt][ni][1] * sx * sw1);
                    out_bf16[(size_t)r0 * I + p] = __float2bfloat16_rn(rne_bf16_f32(g / (1.0f + __expf(-g))) * u);
                }
                if (r1 < M) {
                    float sx = X_rs[r1];
                    float g = rne_bf16_f32(acc[mt][ni][2] * sx * sw0);
                    float u = rne_bf16_f32(acc[mt][ni][3] * sx * sw1);
                    out_bf16[(size_t)r1 * I + p] = __float2bfloat16_rn(rne_bf16_f32(g / (1.0f + __expf(-g))) * u);
                }
            } else {
                if (r0 < M) {
                    float sx = X_rs[r0];
                    float v0 = acc[mt][ni][0] * sx * sw0;
                    float v1 = acc[mt][ni][1] * sx * sw1;
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (r1 < M) {
                    float sx = X_rs[r1];
                    float v0 = acc[mt][ni][2] * sx * sw0;
                    float v1 = acc[mt][ni][3] * sx * sw1;
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
            }
        }
    }
}

// ============================================================================
// 4. Fused FP32 Router GEMV + Exact DeepSeek-V3 Sigmoid+Bias Top-16 Renorm
// ============================================================================

// Specialized M=1 high-BW router GEMV (80 CTAs x 2 warps = 160 experts across 48 SMs, ld_cs_u4, bit-exact with route_fp32_gemv_kernel!)
__global__ void __launch_bounds__(64) route_fp32_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ X,   // [1, K] (K=2048)
    const float* __restrict__ W,           // [E, K] (E=160)
    float* __restrict__ LG,                // [1, E]
    int E, int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 2 + warp;
    if (e >= E) return;

    const float* we = W + (size_t)e * K;
    float acc = 0.f;
    for (int k = lane * 4; k < K; k += 128) {
        uint4 wu = ld_cs_u4(we + k);
        float4 wv = *reinterpret_cast<const float4*>(&wu);
        uint2 xu = __ldg(reinterpret_cast<const uint2*>(X + k));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
        float2 f0 = __bfloat1622float2(x2[0]);
        float2 f1 = __bfloat1622float2(x2[1]);
        acc = fmaf(f0.x, wv.x, fmaf(f0.y, wv.y, fmaf(f1.x, wv.z, fmaf(f1.y, wv.w, acc))));
    }
    float s = warp_sum32(acc);
    if (lane == 0) LG[e] = s;
}

__global__ void route_fp32_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K] (K=2048)
    const float* __restrict__ W,           // [E, K] (E=160)
    float* __restrict__ LG,                // [M, E]
    int M, int E, int K
) {
    // 1 warp per expert e, looping over K=2048 in 4-float chunks (strictly row-invariant M=1==M=64!)
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp;
    if (e >= E) return;
    int m0 = blockIdx.y * 8;
    int m_cnt = min(8, M - m0);
    if (m_cnt <= 0) return;

    const float* we = W + (size_t)e * K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k = lane * 4; k < K; k += 128) {
        float4 wv = *reinterpret_cast<const float4*>(we + k);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cnt) {
                uint2 xu = *reinterpret_cast<const uint2*>(X + (size_t)(m0 + r) * K + k);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
                float2 f0 = __bfloat1622float2(x2[0]);
                float2 f1 = __bfloat1622float2(x2[1]);
                acc[r] = fmaf(f0.x, wv.x, fmaf(f0.y, wv.y, fmaf(f1.x, wv.z, fmaf(f1.y, wv.w, acc[r]))));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_cnt) {
            float s = warp_sum32(acc[r]);
            if (lane == 0) LG[(size_t)(m0 + r) * E + e] = s;
        }
    }
}

__global__ void route_sigmoid_topk16_kernel(
    const float* __restrict__ LG,     // [M, 160]
    const float* __restrict__ BIAS,   // [160]
    int32_t* __restrict__ IDS,        // [M, K_out] (16 or 17)
    float* __restrict__ WTS,          // [M, K_out] (16 or 17)
    int M, float scale, float eps, int append_shared_id
) {
    // 1 warp (32 threads) per token m; 160 = 5 * 32 experts per thread in registers!
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= M) return;
    int lane = threadIdx.x & 31;
    const float* lg = LG + (size_t)warp_global * 160;

    float s[5], c[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int e = i * 32 + lane;
        float x = lg[e];
        float sv = 1.0f / (1.0f + expf(-x));
        s[i] = sv;
        c[i] = sv + BIAS[e];
    }

    int32_t sel_id[16];
    float sel_s[16];
    float sum_s = 0.0f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bv = c[0];
        int bi = lane;
        float bs = s[0];
        #pragma unroll
        for (int i = 1; i < 5; ++i) {
            int ei = i * 32 + lane;
            if (c[i] > bv) {
                bv = c[i];
                bi = ei;
                bs = s[i];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; bs = os;
            }
        }
        sel_id[k] = bi;
        sel_s[k] = bs;
        sum_s += bs;
        if ((bi & 31) == lane) {
            int slot = bi >> 5;
            c[slot] = -1e38f;
        }
    }

    int k_out = (append_shared_id >= 0) ? 17 : 16;
    if (lane < 16) {
        IDS[(size_t)warp_global * k_out + lane] = sel_id[lane];
        WTS[(size_t)warp_global * k_out + lane] = (sel_s[lane] / (sum_s + eps)) * scale;
    } else if (lane == 16 && append_shared_id >= 0) {
        IDS[(size_t)warp_global * k_out + 16] = append_shared_id;
        WTS[(size_t)warp_global * k_out + 16] = 1.0f;
    }
}

// ============================================================================
// 5. MiniCPM5 NVFP4 MoE Decode (1-launch map+active, fused FC1+NVFP4 quant,
//    high-occupancy FC2, fused weighted reduce + shared_out add!)
// ============================================================================

__global__ void build_expert_map_active_kernel(
    const int32_t* __restrict__ topk_idx,  // [M, K_top]
    int32_t* __restrict__ ex_cnt,          // [E]
    int32_t* __restrict__ ex_tok,          // [E, CAP]
    int32_t* __restrict__ ex_ms,           // [E, CAP]
    int32_t* __restrict__ active_ex,       // [E]
    int32_t* __restrict__ active_n,        // [1]
    int M, int K_top, int E, int CAP
) {
    // 1 CTA of 256 threads: zero ex_cnt, scatter all M*K_top pairs, build big-first active_ex!
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) ex_cnt[e] = 0;
    __syncthreads();

    int n_pairs = M * K_top;
    for (int p = tid; p < n_pairs; p += 256) {
        int ex = topk_idx[p];
        if (ex >= 0 && ex < E) {
            int slot = atomicAdd(&ex_cnt[ex], 1);
            if (slot < CAP) {
                ex_tok[(size_t)ex * CAP + slot] = p / K_top;
                ex_ms[(size_t)ex * CAP + slot] = p;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        // Schedule heavy (cnt > 16, e.g. shared expert) first, then multi-token, then cnt==1 to eliminate tail waves!
        for (int e = 0; e < E; ++e) {
            if (ex_cnt[e] > CAP) ex_cnt[e] = CAP;
            if (ex_cnt[e] > 16) active_ex[n++] = e;
        }
        for (int e = 0; e < E; ++e) {
            if (ex_cnt[e] >= 2 && ex_cnt[e] <= 16) active_ex[n++] = e;
        }
        for (int e = 0; e < E; ++e) {
            if (ex_cnt[e] == 1) active_ex[n++] = e;
        }
        active_n[0] = n;
    }
}

// Zero-SMEM, zero-barrier __ldg fast FC1 for M <= 8 (2 warps/CTA, __launch_bounds__(64), 100% bit-exact!).
template <bool M_IS_ONE>
__global__ void __launch_bounds__(64) minicpm5_nvfp4_fc1_ldg_kernel(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
    __nv_bfloat16* __restrict__ act_bf16,
    int I, int K, int CAP
) {
    int aidx = blockIdx.y;
    int ex, cnt;
    if constexpr (M_IS_ONE) {
        ex = topk_idx[aidx];
        cnt = 1;
    } else {
        if (aidx >= active_n[0]) return;
        ex = active_ex[aidx];
        cnt = ex_cnt[ex];
    }
    int pair_base = blockIdx.x * 16;  // 2 warps x 8 pairs = 16 pairs/CTA -> 32 x 17 = 544 CTAs at M=1!
    if (pair_base >= I) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = K >> 1, k_sf = K >> 4, n_steps = K >> 7;

    bool has_r = (group < cnt);
    int tok_g = 0, ms_g = 0;
    float sc_g = 0.0f;
    if (has_r) {
        if constexpr (M_IS_ONE) {
            tok_g = 0;
            ms_g = aidx;
        } else {
            tok_g = ex_tok[(size_t)ex * CAP + group];
            ms_g = ex_ms[(size_t)ex * CAP + group];
        }
        sc_g = x_rs[tok_g] * w13_outer[ex];
    }

    const uint8_t* xq_r = x_q + (size_t)tok_g * k_bytes;
    const uint8_t* xsf_r = x_sf + (size_t)tok_g * k_sf;

    size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
    size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
    int row0 = (pair_base + warp * 8) * 2;
    const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes;
    const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
    const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        int kb = st * 64, ksf = st * 8;
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + 16 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r + ksf)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_0, b1_0, sfa, sf0.x);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_0, c1_0, sfa, sf1.x);
        }
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + 32 + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + 48 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r + ksf + 4)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_1, b1_1, sfa, sf0.y);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_1, c1_1, sfa, sf1.y);
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    const uint8_t* s0_p = wsf_r0;
    const uint8_t* s1_p = wsf_r1;

    uint4 u0a = ld_cs_u4(w0_p);
    uint4 u1a = ld_cs_u4(w1_p);
    uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (n_steps >= 2) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

    #pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n, u1a_n, u0b_n, u1b_n;
        uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
        if (step + 2 < n_steps) {
            u0a_n = ld_cs_u4(w0_p);
            u1a_n = ld_cs_u4(w1_p);
            sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
            sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        }
        if (step + 3 < n_steps) {
            u0b_n = ld_cs_u4(w0_p + 64);
            u1b_n = ld_cs_u4(w1_p + 64);
            sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
            sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
        u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
    }

    if (has_r) {
        int col0 = pair_base + warp * 8 + t4;
        int col1 = col0 + 4;
        float g0 = d00 * sc_g, u0_v = d01 * sc_g;
        float g1 = d10 * sc_g, u1_v = d11 * sc_g;
        act_bf16[(size_t)ms_g * I + col0] = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_v);
        act_bf16[(size_t)ms_g * I + col1] = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_v);
    }
}

// Zero-SMEM, zero-barrier __ldg fast FC2 for M==1 (2 warps x 16 rows = 32 rows/CTA, __launch_bounds__(64), half regs!).
__global__ void __launch_bounds__(64) minicpm5_nvfp4_fc2_ldg_m1_kernel(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
    __nv_bfloat16* __restrict__ down_out,
    int H, int I
) {
    int aidx = blockIdx.y;
    int ex = topk_idx[aidx];
    int h0 = blockIdx.x * 32;
    if (h0 >= H) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = I >> 1, k_sf = I >> 4, n_steps = I >> 7;

    bool has_r = (group == 0);
    int ms_g = aidx;
    float sc_g = has_r ? (act_rs[ms_g] * w2_outer[ex]) : 0.0f;

    const uint8_t* aq_r = act_q + (size_t)ms_g * k_bytes;
    const uint8_t* asf_r = act_sf + (size_t)ms_g * k_sf;

    size_t w_ex_off = (size_t)ex * H * k_bytes;
    size_t sf_ex_off = (size_t)ex * H * k_sf;
    int row0 = h0 + warp * 16;
    const uint8_t* w0_p = w2 + w_ex_off + (size_t)(row0 + 0 + group) * k_bytes + t4 * 16;
    const uint8_t* w1_p = w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes + t4 * 16;
    const uint8_t* s0_p = w2_sf + sf_ex_off + (size_t)(row0 + 0 + group) * k_sf;
    const uint8_t* s1_p = w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        int kb = st * 64, ksf = st * 8;
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 16 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(asf_r + ksf)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_0, b1_0, sfa, sf0.x);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_0, c1_0, sfa, sf1.x);
        }
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 32 + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 48 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(asf_r + ksf + 4)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_1, b1_1, sfa, sf0.y);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_1, c1_1, sfa, sf1.y);
        }
    };

    uint4 u0a = ld_cs_u4(w0_p);
    uint4 u1a = ld_cs_u4(w1_p);
    uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (n_steps >= 2) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

    #pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n, u1a_n, u0b_n, u1b_n;
        uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
        if (step + 2 < n_steps) {
            u0a_n = ld_cs_u4(w0_p);
            u1a_n = ld_cs_u4(w1_p);
            sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
            sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        }
        if (step + 3 < n_steps) {
            u0b_n = ld_cs_u4(w0_p + 64);
            u1b_n = ld_cs_u4(w1_p + 64);
            sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
            sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
        u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
    }

    if (has_r) {
        int c0 = row0 + t4 * 2;
        int c1 = row0 + 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms_g * H + c0) =
            __float22bfloat162_rn(make_float2(d00 * sc_g, d01 * sc_g));
        *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms_g * H + c1) =
            __float22bfloat162_rn(make_float2(d10 * sc_g, d11 * sc_g));
    }
}

// Zero-SMEM, zero-barrier __ldg fast FC2 for M=2..8 with H_TILE=128 (4x act_q reuse across M<=8 tokens!).
template <bool M_IS_ONE>
__global__ void minicpm5_nvfp4_fc2_ldg_kernel(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
    __nv_bfloat16* __restrict__ down_out,
    int H, int I, int CAP
) {
    int aidx = blockIdx.y;
    int ex, cnt;
    if constexpr (M_IS_ONE) {
        ex = topk_idx[aidx];
        cnt = 1;
    } else {
        if (aidx >= active_n[0]) return;
        ex = active_ex[aidx];
        cnt = ex_cnt[ex];
    }
    int h0 = blockIdx.x * 128;
    if (h0 >= H) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = I >> 1, k_sf = I >> 4, n_steps = I >> 7;

    bool has_r = (group < cnt);
    int ms_g = 0;
    float sc_g = 0.0f;
    if (has_r) {
        ms_g = M_IS_ONE ? aidx : ex_ms[(size_t)ex * CAP + group];
        sc_g = act_rs[ms_g] * w2_outer[ex];
    }

    const uint8_t* aq_r = act_q + (size_t)ms_g * k_bytes;
    const uint8_t* asf_r = act_sf + (size_t)ms_g * k_sf;

    size_t w_ex_off = (size_t)ex * H * k_bytes;
    size_t sf_ex_off = (size_t)ex * H * k_sf;
    int row0 = h0 + warp * 32;
    const uint8_t* w_r[4] = {
        w2 + w_ex_off + (size_t)(row0 + 0 + group) * k_bytes,
        w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes,
        w2 + w_ex_off + (size_t)(row0 + 16 + group) * k_bytes,
        w2 + w_ex_off + (size_t)(row0 + 24 + group) * k_bytes,
    };
    const uint8_t* wsf_r[4] = {
        w2_sf + sf_ex_off + (size_t)(row0 + 0 + group) * k_sf,
        w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf,
        w2_sf + sf_ex_off + (size_t)(row0 + 16 + group) * k_sf,
        w2_sf + sf_ex_off + (size_t)(row0 + 24 + group) * k_sf,
    };

    float d[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) { d[k][0] = 0.f; d[k][1] = 0.f; d[k][2] = 0.f; d[k][3] = 0.f; }

    auto run_step = [&](int st, uint4 u[4], uint2 sf[4]) {
        int kb = st * 64, ksf = st * 8;
        uint32_t a0_0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + t4 * 4)) : 0u;
        uint32_t a2_0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 16 + t4 * 4)) : 0u;
        uint32_t sfa0 = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(asf_r + ksf)) : 0u;
        uint32_t a0_1 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 32 + t4 * 4)) : 0u;
        uint32_t a2_1 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 48 + t4 * 4)) : 0u;
        uint32_t sfa1 = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(asf_r + ksf + 4)) : 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            unpack_b64_quad(u[k], lane, t4, b0_0, b1_0, b0_1, b1_1);
            mma_nvfp4_m16n8k64(d[k][0], d[k][1], d[k][2], d[k][3], a0_0, 0u, a2_0, 0u, b0_0, b1_0, sfa0, sf[k].x);
            mma_nvfp4_m16n8k64(d[k][0], d[k][1], d[k][2], d[k][3], a0_1, 0u, a2_1, 0u, b0_1, b1_1, sfa1, sf[k].y);
        }
    };

    const uint8_t* wp[4] = {
        w_r[0] + t4 * 16, w_r[1] + t4 * 16, w_r[2] + t4 * 16, w_r[3] + t4 * 16,
    };
    const uint8_t* sp[4] = { wsf_r[0], wsf_r[1], wsf_r[2], wsf_r[3] };

    uint4 u_cur[4], u_nxt[4];
    uint2 sf_cur[4], sf_nxt[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        u_cur[k] = ld_cs_u4(wp[k]);
        sf_cur[k] = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(sp[k])) : make_uint2(0, 0);
    }
    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        if (step + 1 < n_steps) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wp[k] += 64; sp[k] += 8;
                u_nxt[k] = ld_cs_u4(wp[k]);
                sf_nxt[k] = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(sp[k])) : make_uint2(0, 0);
            }
        }
        run_step(step, u_cur, sf_cur);
        #pragma unroll
        for (int k = 0; k < 4; ++k) { u_cur[k] = u_nxt[k]; sf_cur[k] = sf_nxt[k]; }
    }

    if (has_r) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = row0 + k * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms_g * H + c) =
                __float22bfloat162_rn(make_float2(d[k][0] * sc_g, d[k][1] * sc_g));
        }
    }
}

// Zero-SMEM, zero-barrier L1-cached FC1 for M=9..64 (32 pairs/CTA, loops base += 16, 100% bit-exact!).
__global__ void minicpm5_nvfp4_fc1_ldg_m16_kernel(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
    __nv_bfloat16* __restrict__ act_bf16,
    int I, int K, int CAP
) {
    int aidx = blockIdx.y;
    if (aidx >= active_n[0]) return;
    int ex = active_ex[aidx];
    int cnt = ex_cnt[ex];
    int pair_base = blockIdx.x * 32;
    if (pair_base >= I) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = K >> 1, k_sf = K >> 4, n_steps = K >> 7;

    size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
    size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
    float outer = w13_outer[ex];

    int row0 = (pair_base + warp * 8) * 2;
    const uint8_t* w_r0_base = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes + t4 * 16;
    const uint8_t* w_r1_base = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes + t4 * 16;
    const uint8_t* s_r0_base = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* s_r1_base = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;
    bool stream_w = (cnt <= 16);

    auto load_w = [&](const uint8_t* p) -> uint4 {
        return stream_w ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };

    int col0 = pair_base + warp * 8 + t4;
    int col1 = col0 + 4;
    auto swiglu = [](float g, float u) -> __nv_bfloat16 {
        return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
    };

    for (int base = 0; base < cnt; base += 16) {
        int r0 = base + group;
        int r1 = r0 + 8;
        bool has0 = (r0 < cnt);
        bool has1 = (r1 < cnt);
        int tok0 = 0, tok1 = 0, ms0 = 0, ms1 = 0;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (has0) {
            tok0 = ex_tok[(size_t)ex * CAP + r0];
            ms0 = ex_ms[(size_t)ex * CAP + r0];
            sc0 = x_rs[tok0] * outer;
        }
        if (has1) {
            tok1 = ex_tok[(size_t)ex * CAP + r1];
            ms1 = ex_ms[(size_t)ex * CAP + r1];
            sc1 = x_rs[tok1] * outer;
        }
        const uint8_t* xq0 = x_q + (size_t)tok0 * k_bytes + t4 * 4;
        const uint8_t* xq1 = x_q + (size_t)tok1 * k_bytes + t4 * 4;
        const uint8_t* xsf0 = x_sf + (size_t)tok0 * k_sf;
        const uint8_t* xsf1 = x_sf + (size_t)tok1 * k_sf;

        float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
        float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

        auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            int kb = st * 64, ksf = st * 8;
            {
                uint32_t a0 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + kb)) : 0u;
                uint32_t a1 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + kb)) : 0u;
                uint32_t a2 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + kb + 16)) : 0u;
                uint32_t a3 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + kb + 16)) : 0u;
                uint32_t sfa = (t4 == 0 && has0) ? __ldg(reinterpret_cast<const uint32_t*>(xsf0 + ksf))
                             : ((t4 == 1 && has1) ? __ldg(reinterpret_cast<const uint32_t*>(xsf1 + ksf)) : 0u);
                mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
            }
            {
                uint32_t a0 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + kb + 32)) : 0u;
                uint32_t a1 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + kb + 32)) : 0u;
                uint32_t a2 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + kb + 48)) : 0u;
                uint32_t a3 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + kb + 48)) : 0u;
                uint32_t sfa = (t4 == 0 && has0) ? __ldg(reinterpret_cast<const uint32_t*>(xsf0 + ksf + 4))
                             : ((t4 == 1 && has1) ? __ldg(reinterpret_cast<const uint32_t*>(xsf1 + ksf + 4)) : 0u);
                mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
            }
        };

        const uint8_t* w0_p = w_r0_base;
        const uint8_t* w1_p = w_r1_base;
        const uint8_t* s0_p = s_r0_base;
        const uint8_t* s1_p = s_r1_base;
        uint4 u0a = load_w(w0_p), u1a = load_w(w1_p);
        uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
        uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        uint4 u0b = (n_steps >= 2) ? load_w(w0_p + 64) : make_uint4(0, 0, 0, 0);
        uint4 u1b = (n_steps >= 2) ? load_w(w1_p + 64) : make_uint4(0, 0, 0, 0);
        uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
        uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

        #pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
            uint4 u0a_n, u1a_n, u0b_n, u1b_n;
            uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
            if (step + 2 < n_steps) {
                u0a_n = load_w(w0_p); u1a_n = load_w(w1_p);
                sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
                sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
            }
            if (step + 3 < n_steps) {
                u0b_n = load_w(w0_p + 64); u1b_n = load_w(w1_p + 64);
                sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
                sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
            }
            run_step(step, u0a, u1a, sf0a, sf1a);
            run_step(step + 1, u0b, u1b, sf0b, sf1b);
            u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
            u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
        }

        if (has0) {
            act_bf16[(size_t)ms0 * I + col0] = swiglu(d00 * sc0, d01 * sc0);
            act_bf16[(size_t)ms0 * I + col1] = swiglu(d10 * sc0, d11 * sc0);
        }
        if (has1) {
            act_bf16[(size_t)ms1 * I + col0] = swiglu(d02 * sc1, d03 * sc1);
            act_bf16[(size_t)ms1 * I + col1] = swiglu(d12 * sc1, d13 * sc1);
        }
    }
}

// Zero-SMEM, zero-barrier L1-cached FC2 for M=9..64 (H_TILE=128, 4x act_q reuse, loops base += 16, 100% bit-exact!).
__global__ void minicpm5_nvfp4_fc2_ldg_m16_kernel(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
    __nv_bfloat16* __restrict__ down_out,
    int H, int I, int CAP
) {
    int aidx = blockIdx.y;
    if (aidx >= active_n[0]) return;
    int ex = active_ex[aidx];
    int cnt = ex_cnt[ex];
    int h0 = blockIdx.x * 128;
    if (h0 >= H) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = I >> 1, k_sf = I >> 4, n_steps = I >> 7;

    size_t w_ex_off = (size_t)ex * H * k_bytes;
    size_t sf_ex_off = (size_t)ex * H * k_sf;
    float outer = w2_outer[ex];
    int row0 = h0 + warp * 32;
    const uint8_t* w_base[4] = {
        w2 + w_ex_off + (size_t)(row0 + 0 + group) * k_bytes + t4 * 16,
        w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes + t4 * 16,
        w2 + w_ex_off + (size_t)(row0 + 16 + group) * k_bytes + t4 * 16,
        w2 + w_ex_off + (size_t)(row0 + 24 + group) * k_bytes + t4 * 16,
    };
    const uint8_t* s_base[4] = {
        w2_sf + sf_ex_off + (size_t)(row0 + 0 + group) * k_sf,
        w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf,
        w2_sf + sf_ex_off + (size_t)(row0 + 16 + group) * k_sf,
        w2_sf + sf_ex_off + (size_t)(row0 + 24 + group) * k_sf,
    };
    bool stream_w = (cnt <= 16);
    auto load_w = [&](const uint8_t* p) -> uint4 {
        return stream_w ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };

    for (int base = 0; base < cnt; base += 16) {
        int r0 = base + group;
        int r1 = r0 + 8;
        bool has0 = (r0 < cnt);
        bool has1 = (r1 < cnt);
        int ms0 = 0, ms1 = 0;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (has0) { ms0 = ex_ms[(size_t)ex * CAP + r0]; sc0 = act_rs[ms0] * outer; }
        if (has1) { ms1 = ex_ms[(size_t)ex * CAP + r1]; sc1 = act_rs[ms1] * outer; }
        const uint8_t* aq0 = act_q + (size_t)ms0 * k_bytes + t4 * 4;
        const uint8_t* aq1 = act_q + (size_t)ms1 * k_bytes + t4 * 4;
        const uint8_t* asf0 = act_sf + (size_t)ms0 * k_sf;
        const uint8_t* asf1 = act_sf + (size_t)ms1 * k_sf;

        float d[4][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) { d[k][0] = 0.f; d[k][1] = 0.f; d[k][2] = 0.f; d[k][3] = 0.f; }

        auto run_step = [&](int st, uint4 u[4], uint2 sf[4]) {
            int kb = st * 64, ksf = st * 8;
            uint32_t a0_0 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(aq0 + kb)) : 0u;
            uint32_t a1_0 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(aq1 + kb)) : 0u;
            uint32_t a2_0 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(aq0 + kb + 16)) : 0u;
            uint32_t a3_0 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(aq1 + kb + 16)) : 0u;
            uint32_t sfa0 = (t4 == 0 && has0) ? __ldg(reinterpret_cast<const uint32_t*>(asf0 + ksf))
                          : ((t4 == 1 && has1) ? __ldg(reinterpret_cast<const uint32_t*>(asf1 + ksf)) : 0u);
            uint32_t a0_1 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(aq0 + kb + 32)) : 0u;
            uint32_t a1_1 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(aq1 + kb + 32)) : 0u;
            uint32_t a2_1 = has0 ? __ldg(reinterpret_cast<const uint32_t*>(aq0 + kb + 48)) : 0u;
            uint32_t a3_1 = has1 ? __ldg(reinterpret_cast<const uint32_t*>(aq1 + kb + 48)) : 0u;
            uint32_t sfa1 = (t4 == 0 && has0) ? __ldg(reinterpret_cast<const uint32_t*>(asf0 + ksf + 4))
                          : ((t4 == 1 && has1) ? __ldg(reinterpret_cast<const uint32_t*>(asf1 + ksf + 4)) : 0u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                unpack_b64_quad(u[k], lane, t4, b0_0, b1_0, b0_1, b1_1);
                mma_nvfp4_m16n8k64(d[k][0], d[k][1], d[k][2], d[k][3], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sf[k].x);
                mma_nvfp4_m16n8k64(d[k][0], d[k][1], d[k][2], d[k][3], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sf[k].y);
            }
        };

        const uint8_t* wp[4] = { w_base[0], w_base[1], w_base[2], w_base[3] };
        const uint8_t* sp[4] = { s_base[0], s_base[1], s_base[2], s_base[3] };
        uint4 u_cur[4], u_nxt[4];
        uint2 sf_cur[4], sf_nxt[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            u_cur[k] = load_w(wp[k]);
            sf_cur[k] = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(sp[k])) : make_uint2(0, 0);
        }
        #pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
            if (step + 1 < n_steps) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wp[k] += 64; sp[k] += 8;
                    u_nxt[k] = load_w(wp[k]);
                    sf_nxt[k] = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(sp[k])) : make_uint2(0, 0);
                }
            }
            run_step(step, u_cur, sf_cur);
            #pragma unroll
            for (int k = 0; k < 4; ++k) { u_cur[k] = u_nxt[k]; sf_cur[k] = sf_nxt[k]; }
        }

        if (has0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = row0 + k * 8 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + c) =
                    __float22bfloat162_rn(make_float2(d[k][0] * sc0, d[k][1] * sc0));
            }
        }
        if (has1) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = row0 + k * 8 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + c) =
                    __float22bfloat162_rn(make_float2(d[k][2] * sc1, d[k][3] * sc1));
            }
        }
    }
}

// Exact BF16 SwiGLU FC1 (interleaved w13) + zero-sync 1-warp-per-row 4/6 NVFP4 quantizer for I=512!
template <int MAX_C, bool STREAM_W>
__global__ void minicpm5_nvfp4_fc1_bf16_kernel(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
    __nv_bfloat16* __restrict__ act_bf16,
    int I, int K, int CAP
) {
    constexpr int MT = (MAX_C + 15) / 16;
    int aidx = blockIdx.y;
    if (aidx >= active_n[0]) return;
    int ex = active_ex[aidx];
    int cnt = ex_cnt[ex];
    int pair_base = blockIdx.x * 32;
    if (pair_base >= I) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = K >> 1, k_stride = k_bytes + 16, k_sf = K >> 4, n_steps = K >> 7;

    extern __shared__ uint8_t smem[];
    uint8_t* smA = smem;
    uint8_t* smSFA = smA + MAX_C * k_stride;
    __shared__ int32_t sh_tok[MAX_C];
    __shared__ int32_t sh_ms[MAX_C];
    __shared__ float sh_rs[MAX_C];

    size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
    size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
    float outer = w13_outer[ex];

    int row0 = (pair_base + warp * 8) * 2;
    const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes;
    const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
    const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    auto load_u4 = [](const void* p) -> uint4 {
        return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };

    for (int base = 0; base < cnt; base += MAX_C) {
        int n_c = cnt - base;
        if (n_c > MAX_C) n_c = MAX_C;
        if (tid < MAX_C) {
            if (tid < n_c) {
                int tok = ex_tok[(size_t)ex * CAP + base + tid];
                int ms = ex_ms[(size_t)ex * CAP + base + tid];
                sh_tok[tid] = tok;
                sh_ms[tid] = ms;
                sh_rs[tid] = x_rs[tok] * outer;
            } else {
                sh_tok[tid] = -1; sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
            }
        }
        __syncthreads();

        int a_u4_row = k_bytes >> 4;
        int total_a_u4 = n_c * a_u4_row;
        for (int idx = tid; idx < total_a_u4; idx += 128) {
            int r = idx / a_u4_row, c4 = idx - r * a_u4_row;
            int tok = sh_tok[r];
            *reinterpret_cast<uint4*>(smA + r * k_stride + (c4 << 4)) =
                *reinterpret_cast<const uint4*>(x_q + (size_t)tok * k_bytes + (c4 << 4));
        }
        int total_sf = n_c * (k_sf >> 2);
        for (int idx = tid; idx < total_sf; idx += 128) {
            int r = idx / (k_sf >> 2), c4 = idx - r * (k_sf >> 2);
            int tok = sh_tok[r];
            *reinterpret_cast<uint32_t*>(smSFA + r * k_sf + (c4 << 2)) =
                *reinterpret_cast<const uint32_t*>(x_sf + (size_t)tok * k_sf + (c4 << 2));
        }
        __syncthreads();

        float d0[MT][4], d1[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            d0[mt][0] = 0.f; d0[mt][1] = 0.f; d0[mt][2] = 0.f; d0[mt][3] = 0.f;
            d1[mt][0] = 0.f; d1[mt][1] = 0.f; d1[mt][2] = 0.f; d1[mt][3] = 0.f;
        }

        auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            int kb = st * 64, ksf = st * 8;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                if (mt == 0 || (mt * 16) < n_c) {
                    const uint8_t* a_r0 = smA + r0 * k_stride + kb;
                    const uint8_t* a_r1 = (MAX_C > 8) ? (smA + r1 * k_stride + kb) : a_r0;
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                    }
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf + 4)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf + 4) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                    }
                }
            }
        };

        const uint8_t* w0_p = w_r0 + t4 * 16;
        const uint8_t* w1_p = w_r1 + t4 * 16;
        const uint8_t* s0_p = wsf_r0;
        const uint8_t* s1_p = wsf_r1;
        uint4 u0a = load_u4(w0_p);
        uint4 u1a = load_u4(w1_p);
        uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
        uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        uint4 u0b = (n_steps >= 2) ? load_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
        uint4 u1b = (n_steps >= 2) ? load_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
        uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

        #pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
            uint4 u0a_n, u1a_n, u0b_n, u1b_n;
            uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
            if (step + 2 < n_steps) {
                u0a_n = load_u4(w0_p);
                u1a_n = load_u4(w1_p);
                sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
                sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
            }
            if (step + 3 < n_steps) {
                u0b_n = load_u4(w0_p + 64);
                u1b_n = load_u4(w1_p + 64);
                sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
                sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
            }
            run_step(step, u0a, u1a, sf0a, sf1a);
            run_step(step + 1, u0b, u1b, sf0b, sf1b);
            u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
            u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
        }

        int col0 = pair_base + warp * 8 + t4;
        int col1 = col0 + 4;
        auto swiglu = [](float g, float u) -> __nv_bfloat16 {
            return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = mt * 16 + group;
            if (r0 < n_c) {
                int ms0 = sh_ms[r0];
                float sc0 = sh_rs[r0];
                act_bf16[(size_t)ms0 * I + col0] = swiglu(d0[mt][0] * sc0, d0[mt][1] * sc0);
                act_bf16[(size_t)ms0 * I + col1] = swiglu(d1[mt][0] * sc0, d1[mt][1] * sc0);
            }
            if constexpr (MAX_C > 8) {
                int r1 = r0 + 8;
                if (r1 < n_c) {
                    int ms1 = sh_ms[r1];
                    float sc1 = sh_rs[r1];
                    act_bf16[(size_t)ms1 * I + col0] = swiglu(d0[mt][2] * sc1, d0[mt][3] * sc1);
                    act_bf16[(size_t)ms1 * I + col1] = swiglu(d1[mt][2] * sc1, d1[mt][3] * sc1);
                }
            }
        }
        __syncthreads();
    }
}

// Zero-sync 1-warp-per-CTA Four-Over-Six NVFP4 quantizer for I=512 (32 lanes x 16 elems = 512!)
__global__ void quant_nvfp4_512_46_kernel(
    const __nv_bfloat16* __restrict__ x,  // [N_pairs, 512]
    uint8_t* __restrict__ q_out,          // [N_pairs, 256]
    uint8_t* __restrict__ sf_out,         // [N_pairs, 32]
    float* __restrict__ row_scale,        // [N_pairs]
    int N_pairs
) {
    int row = blockIdx.x;
    if (row >= N_pairs) return;
    int lane = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * 512 + lane * 16;
    uint4 u0 = *reinterpret_cast<const uint4*>(xr);
    uint4 u1 = *reinterpret_cast<const uint4*>(xr + 8);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

    float v[16];
    float gmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
        gmax = fmaxf(gmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        gmax = fmaxf(gmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    float rmax = warp_max32(gmax);
    float rs = (rmax > 0.0f) ? (rmax / (448.0f * 6.0f)) : 1.0f;
    if (lane == 0) row_scale[row] = rs;
    float inv_rs = 1.0f / rs;

    float raw_sf6 = (gmax * (1.0f / 6.0f)) * inv_rs;
    uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
    float eff6 = decode_e4m3(sf_b) * rs;
    float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    alignas(8) uint8_t pk[8];
    float mae6 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t b = quant_e2m1x2(v[2 * j] * inv6, v[2 * j + 1] * inv6);
        pk[j] = b;
        float2 d2 = decode_e2m1x2_f32(b);
        mae6 += fabsf(v[2 * j] - d2.x * eff6) + fabsf(v[2 * j + 1] - d2.y * eff6);
    }
    float raw_sf4 = (gmax * 0.25f) * inv_rs;
    if (gmax > 0.0f && raw_sf4 <= 448.0f) {
        uint8_t sf4_b = encode_e4m3_pos(raw_sf4);
        float eff4 = decode_e4m3(sf4_b) * rs;
        if (eff4 > 0.0f) {
            float inv4 = 1.0f / eff4;
            alignas(8) uint8_t pk4[8];
            float mae4 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = quant_e2m1x2(v[2 * j] * inv4, v[2 * j + 1] * inv4);
                pk4[j] = b;
                float2 d2 = decode_e2m1x2_f32(b);
                mae4 += fabsf(v[2 * j] - d2.x * eff4) + fabsf(v[2 * j + 1] - d2.y * eff4);
            }
            if (mae4 < mae6) {
                sf_b = sf4_b;
                #pragma unroll
                for (int j = 0; j < 8; ++j) pk[j] = pk4[j];
            }
        }
    }
    sf_out[(size_t)row * 32 + lane] = sf_b;
    uint32_t pk_lo = (uint32_t)pk[0] | ((uint32_t)pk[1] << 8) | ((uint32_t)pk[2] << 16) | ((uint32_t)pk[3] << 24);
    uint32_t pk_hi = (uint32_t)pk[4] | ((uint32_t)pk[5] << 8) | ((uint32_t)pk[6] << 16) | ((uint32_t)pk[7] << 24);
    *reinterpret_cast<uint2*>(q_out + (size_t)row * 256 + lane * 8) = make_uint2(pk_lo, pk_hi);
}

template <int MAX_C, bool STREAM_W>
__global__ void minicpm5_nvfp4_fc2_kernel(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
    __nv_bfloat16* __restrict__ down_out,
    int H, int I, int CAP
) {
    constexpr int MT = (MAX_C + 15) / 16;
    int aidx = blockIdx.y;
    if (aidx >= active_n[0]) return;
    int ex = active_ex[aidx];
    int cnt = ex_cnt[ex];
    int h0 = blockIdx.x * 64;
    if (h0 >= H) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = I >> 1, k_stride = k_bytes + 16, k_sf = I >> 4, n_steps = I >> 7;

    extern __shared__ uint8_t smem[];
    uint8_t* smA = smem;
    uint8_t* smSFA = smA + MAX_C * k_stride;
    __shared__ int32_t sh_ms[MAX_C];
    __shared__ float sh_rs[MAX_C];

    size_t w_ex_off = (size_t)ex * H * k_bytes;
    size_t sf_ex_off = (size_t)ex * H * k_sf;
    float outer = w2_outer[ex];

    int row0 = h0 + warp * 16;
    const uint8_t* w_r0 = w2 + w_ex_off + (size_t)(row0 + group) * k_bytes;
    const uint8_t* w_r1 = w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
    const uint8_t* wsf_r0 = w2_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* wsf_r1 = w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    auto load_u4 = [](const void* p) -> uint4 {
        return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };

    for (int base = 0; base < cnt; base += MAX_C) {
        int n_c = cnt - base;
        if (n_c > MAX_C) n_c = MAX_C;
        if (tid < MAX_C) {
            if (tid < n_c) {
                int ms = ex_ms[(size_t)ex * CAP + base + tid];
                sh_ms[tid] = ms;
                sh_rs[tid] = act_rs[ms] * outer;
            } else {
                sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
            }
        }
        __syncthreads();

        int a_u4_row = k_bytes >> 4;
        int total_a_u4 = n_c * a_u4_row;
        for (int idx = tid; idx < total_a_u4; idx += 128) {
            int r = idx / a_u4_row, c4 = idx - r * a_u4_row;
            int ms = sh_ms[r];
            *reinterpret_cast<uint4*>(smA + r * k_stride + (c4 << 4)) =
                *reinterpret_cast<const uint4*>(act_q + (size_t)ms * k_bytes + (c4 << 4));
        }
        int total_sf = n_c * (k_sf >> 2);
        for (int idx = tid; idx < total_sf; idx += 128) {
            int r = idx / (k_sf >> 2), c4 = idx - r * (k_sf >> 2);
            int ms = sh_ms[r];
            *reinterpret_cast<uint32_t*>(smSFA + r * k_sf + (c4 << 2)) =
                *reinterpret_cast<const uint32_t*>(act_sf + (size_t)ms * k_sf + (c4 << 2));
        }
        __syncthreads();

        float d0[MT][4], d1[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            d0[mt][0] = 0.f; d0[mt][1] = 0.f; d0[mt][2] = 0.f; d0[mt][3] = 0.f;
            d1[mt][0] = 0.f; d1[mt][1] = 0.f; d1[mt][2] = 0.f; d1[mt][3] = 0.f;
        }

        auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            int kb = st * 64, ksf = st * 8;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                if (mt == 0 || (mt * 16) < n_c) {
                    const uint8_t* a_r0 = smA + r0 * k_stride + kb;
                    const uint8_t* a_r1 = (MAX_C > 8) ? (smA + r1 * k_stride + kb) : a_r0;
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                    }
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf + 4)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf + 4) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                    }
                }
            }
        };

        const uint8_t* w0_p = w_r0 + t4 * 16;
        const uint8_t* w1_p = w_r1 + t4 * 16;
        const uint8_t* s0_p = wsf_r0;
        const uint8_t* s1_p = wsf_r1;
        uint4 u0a = load_u4(w0_p);
        uint4 u1a = load_u4(w1_p);
        uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
        uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        uint4 u0b = (n_steps >= 2) ? load_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
        uint4 u1b = (n_steps >= 2) ? load_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
        uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

        #pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
            uint4 u0a_n, u1a_n, u0b_n, u1b_n;
            uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
            if (step + 2 < n_steps) {
                u0a_n = load_u4(w0_p);
                u1a_n = load_u4(w1_p);
                sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
                sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
            }
            if (step + 3 < n_steps) {
                u0b_n = load_u4(w0_p + 64);
                u1b_n = load_u4(w1_p + 64);
                sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
                sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
            }
            run_step(step, u0a, u1a, sf0a, sf1a);
            run_step(step + 1, u0b, u1b, sf0b, sf1b);
            u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
            u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
        }

        int c0 = row0 + t4 * 2;
        int c1 = row0 + 8 + t4 * 2;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = mt * 16 + group;
            if (r0 < n_c) {
                int ms0 = sh_ms[r0];
                float sc0 = sh_rs[r0];
                *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + c0) =
                    __float22bfloat162_rn(make_float2(d0[mt][0] * sc0, d0[mt][1] * sc0));
                *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + c1) =
                    __float22bfloat162_rn(make_float2(d1[mt][0] * sc0, d1[mt][1] * sc0));
            }
            if constexpr (MAX_C > 8) {
                int r1 = r0 + 8;
                if (r1 < n_c) {
                    int ms1 = sh_ms[r1];
                    float sc1 = sh_rs[r1];
                    *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + c0) =
                        __float22bfloat162_rn(make_float2(d0[mt][2] * sc1, d0[mt][3] * sc1));
                    *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + c1) =
                        __float22bfloat162_rn(make_float2(d1[mt][2] * sc1, d1[mt][3] * sc1));
                }
            }
        }
        __syncthreads();
    }
}

template <bool HAS_SHARED>
__global__ void moe_weighted_reduce_add_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,  // [M * K_top, H]
    const int32_t* __restrict__ topk_idx,         // [M, K_top]
    const float* __restrict__ topk_w,             // [M, K_top]
    const __nv_bfloat16* __restrict__ shared_out, // [M, H] optional
    __nv_bfloat16* __restrict__ out,              // [M, H]
    int H, int K_top
) {
    // grid = (M, 8), blockDim = 32 -> 8 CTAs at M=1 (saturates SMs), each CTA handles H/8 = 256 bf16 (1 uint4/lane)!
    // Sums in exact ascending expert-id order for strict bit-determinism!
    int m = blockIdx.x;
    int chunk = blockIdx.y;  // 0..7
    int lane = threadIdx.x;  // 0..31

    __shared__ int32_t sh_order[32];
    __shared__ float sh_w[32];
    if (lane == 0) {
        int32_t ids[32];
        int32_t ord[32];
        for (int s = 0; s < K_top; ++s) {
            ids[s] = topk_idx[(size_t)m * K_top + s];
            ord[s] = s;
        }
        for (int i = 1; i < K_top; ++i) {
            int key_id = ids[i];
            int key_o = ord[i];
            int j = i - 1;
            while (j >= 0 && ids[j] > key_id) {
                ids[j + 1] = ids[j];
                ord[j + 1] = ord[j];
                --j;
            }
            ids[j + 1] = key_id;
            ord[j + 1] = key_o;
        }
        for (int s = 0; s < K_top; ++s) {
            sh_order[s] = ord[s];
            sh_w[s] = topk_w[(size_t)m * K_top + ord[s]];
        }
    }
    __syncwarp();

    int h8 = H >> 3;
    int i = chunk * 32 + lane;
    if (i < h8) {
        int off = i * 8;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < K_top; ++s) {
            int ms = m * K_top + sh_order[s];
            float w = sh_w[s];
            uint4 du = *reinterpret_cast<const uint4*>(down_bf16 + (size_t)ms * H + off);
            const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&du);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df = __bfloat1622float2(d2[j]);
                acc[2 * j] = fmaf(df.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(df.y, w, acc[2 * j + 1]);
            }
        }
        uint4 ou;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ou);
        if constexpr (HAS_SHARED) {
            uint4 su = *reinterpret_cast<const uint4*>(shared_out + (size_t)m * H + off);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = __bfloat1622float2(s2[j]);
                float y0 = rne_bf16_f32(acc[2 * j]) + sf.x;
                float y1 = rne_bf16_f32(acc[2 * j + 1]) + sf.y;
                op[j] = __float22bfloat162_rn(make_float2(y0, y1));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                op[j] = __float22bfloat162_rn(make_float2(acc[2 * j], acc[2 * j + 1]));
            }
        }
        *reinterpret_cast<uint4*>(out + (size_t)m * H + off) = ou;
    }
}

// ============================================================================
// 6. Fast Vectorized CUDA NeoX RoPE qk_prep (single-lane & 1-launch multi-lane!)
// ============================================================================

__device__ __forceinline__ void rope_neox_128_warp(
    const __nv_bfloat16* x_in, const __nv_bfloat16* cos_row, const __nv_bfloat16* sin_row,
    __nv_bfloat16* x_out, int lane
) {
    // 32 lanes, each handles 2 pairs: (2*lane, 2*lane+1) and (+64) -> coalesced bfloat162!
    int d0 = lane * 2;
    int d1 = d0 + 64;
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_in + d0));
    float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_in + d1));
    float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cos_row + d0));
    float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cos_row + d1));
    float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sin_row + d0));
    float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sin_row + d1));
    float o1x = rne_bf16_f32(x1.x * c1.x) + rne_bf16_f32((-x2.x) * s1.x);
    float o1y = rne_bf16_f32(x1.y * c1.y) + rne_bf16_f32((-x2.y) * s1.y);
    float o2x = rne_bf16_f32(x2.x * c2.x) + rne_bf16_f32(x1.x * s2.x);
    float o2y = rne_bf16_f32(x2.y * c2.y) + rne_bf16_f32(x1.y * s2.y);
    *reinterpret_cast<__nv_bfloat162*>(x_out + d0) = __float22bfloat162_rn(make_float2(o1x, o1y));
    *reinterpret_cast<__nv_bfloat162*>(x_out + d1) = __float22bfloat162_rn(make_float2(o2x, o2y));
}

__global__ void qk_rope_prep_single_kernel(
    const __nv_bfloat16* __restrict__ QKV,  // [R, stride_qkv] (works on both qkv [4608] and qkv_gate [8704]!)
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ SLOT,
    const __nv_bfloat16* __restrict__ COS,
    const __nv_bfloat16* __restrict__ SIN,
    __nv_bfloat16* __restrict__ Q_out,      // [R, Hq, 128]
    __nv_bfloat16* __restrict__ KC,         // [Hk, cap, 128]
    __nv_bfloat16* __restrict__ VC,         // [Hk, cap, 128]
    int R, int64_t s_qkv, int64_t s_kh, int64_t s_kn, int64_t s_vh, int64_t s_vn,
    int Hq, int Hk, bool pos_i64
) {
    // 4 warps/CTA = 4 heads per CTA!
    int r = blockIdx.y;
    int hh = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R || hh >= Hq + Hk) return;
    int64_t pos = pos_i64 ? reinterpret_cast<const int64_t*>(POS)[r] : (int64_t)POS[r];
    const __nv_bfloat16* cos_r = COS + pos * 128;
    const __nv_bfloat16* sin_r = SIN + pos * 128;
    const __nv_bfloat16* qkv_r = QKV + (size_t)r * s_qkv;
    if (hh < Hq) {
        rope_neox_128_warp(qkv_r + hh * 128, cos_r, sin_r, Q_out + ((size_t)r * Hq + hh) * 128, lane);
    } else {
        int kvh = hh - Hq;
        int64_t slot = pos_i64 ? reinterpret_cast<const int64_t*>(SLOT)[r] : (int64_t)SLOT[r];
        rope_neox_128_warp(qkv_r + (Hq + kvh) * 128, cos_r, sin_r,
                           KC + (size_t)kvh * s_kh + (size_t)slot * s_kn, lane);
        // Copy V coalesced (2 bf162 = 8 bytes per lane -> 256 bytes = 128 bf16!)
        const __nv_bfloat16* v_in = qkv_r + (Hq + Hk + kvh) * 128;
        __nv_bfloat16* v_out = VC + (size_t)kvh * s_vh + (size_t)slot * s_vn;
        *reinterpret_cast<uint32_t*>(v_out + lane * 2) = *reinterpret_cast<const uint32_t*>(v_in + lane * 2);
        *reinterpret_cast<uint32_t*>(v_out + 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(v_in + 64 + lane * 2);
    }
}

__global__ void qk_rope_prep_multi_kernel(
    const __nv_bfloat16* __restrict__ QKV,     // [R_tot, stride_qkv]
    const int64_t* __restrict__ kc_ptrs,       // [B]
    const int64_t* __restrict__ vc_ptrs,       // [B]
    const int64_t* __restrict__ pos_ptrs,      // [B]
    const int64_t* __restrict__ slot_ptrs,     // [B]
    const int64_t* __restrict__ s_kch_ptrs,    // [B]
    const int32_t* __restrict__ lane_of_row,   // [R_tot]
    const int32_t* __restrict__ local_row,     // [R_tot]
    const __nv_bfloat16* __restrict__ COS,
    const __nv_bfloat16* __restrict__ SIN,
    __nv_bfloat16* __restrict__ Q_out,         // [R_tot, Hq, 128]
    int R_tot, int64_t s_qkv, int Hq, int Hk, bool pos_i64
) {
    int r = blockIdx.y;
    int hh = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R_tot || hh >= Hq + Hk) return;
    int b = lane_of_row[r];
    int rl = local_row[r];
    const void* pos_p = reinterpret_cast<const void*>(pos_ptrs[b]);
    int64_t pos = pos_i64 ? reinterpret_cast<const int64_t*>(pos_p)[rl] : (int64_t)reinterpret_cast<const int32_t*>(pos_p)[rl];
    const __nv_bfloat16* cos_r = COS + pos * 128;
    const __nv_bfloat16* sin_r = SIN + pos * 128;
    const __nv_bfloat16* qkv_r = QKV + (size_t)r * s_qkv;
    if (hh < Hq) {
        rope_neox_128_warp(qkv_r + hh * 128, cos_r, sin_r, Q_out + ((size_t)r * Hq + hh) * 128, lane);
    } else {
        int kvh = hh - Hq;
        const void* slot_p = reinterpret_cast<const void*>(slot_ptrs[b]);
        int64_t slot = pos_i64 ? reinterpret_cast<const int64_t*>(slot_p)[rl] : (int64_t)reinterpret_cast<const int32_t*>(slot_p)[rl];
        int64_t s_kh = s_kch_ptrs[b];
        __nv_bfloat16* KC = reinterpret_cast<__nv_bfloat16*>(kc_ptrs[b]);
        __nv_bfloat16* VC = reinterpret_cast<__nv_bfloat16*>(vc_ptrs[b]);
        rope_neox_128_warp(qkv_r + (Hq + kvh) * 128, cos_r, sin_r,
                           KC + (size_t)kvh * s_kh + (size_t)slot * 128, lane);
        const __nv_bfloat16* v_in = qkv_r + (Hq + Hk + kvh) * 128;
        __nv_bfloat16* v_out = VC + (size_t)kvh * s_kh + (size_t)slot * 128;
        *reinterpret_cast<uint32_t*>(v_out + lane * 2) = *reinterpret_cast<const uint32_t*>(v_in + lane * 2);
        *reinterpret_cast<uint32_t*>(v_out + 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(v_in + 64 + lane * 2);
    }
}

// ============================================================================
// 7. Native SM121a BF16 Tensor Core GQA Attention (REP=16, D=128, BN=32 = 16KB SMEM)
//    - 100% Bit-Exact Row Invariance (`M=1 == M=2..64`) via identical BN=32 tiles
//    - Shared-KV across up to NW=8 verify rows per CTA (8x less KV DRAM at M=8!)
//    - ns==1 fast path writes OUT_BF16 directly (+ optional sigmoid(gate)) with ZERO PACC!
//    - ns>1 uses fully parallel (M_tot, 32) combine saturating all 48 SMs on GB10!
// ============================================================================

__device__ __forceinline__ int64_t gqa_split_offset(int s) {
    if (s <= 24)  return (int64_t)s * 128;                        // 0..24   -> 0 .. 3,072       (step 128)
    if (s <= 48)  return 3072LL + (int64_t)(s - 24) * 256;        // 24..48  -> 3,072 .. 9,216   (step 256)
    if (s <= 96)  return 9216LL + (int64_t)(s - 48) * 512;        // 48..96  -> 9,216 .. 33,792  (step 512)
    if (s <= 144) return 33792LL + (int64_t)(s - 96) * 1024;      // 96..144 -> 33,792 .. 82,944 (step 1024)
    if (s <= 192) return 82944LL + (int64_t)(s - 144) * 1536;     // 144..192-> 82,944 .. 156,672(step 1536)
    return 156672LL + (int64_t)(s - 192) * 2048;                  // 192..   -> 156,672 .. inf   (step 2048)
}

template <int NW, bool SINGLE_SPLIT, bool HAS_GATE>
__global__ void gqa_attn_split_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [M_tot, 32, 128]
    const int64_t* __restrict__ kc_ptrs,
    const int64_t* __restrict__ vc_ptrs,
    const int64_t* __restrict__ ctl_ptrs,
    const int64_t* __restrict__ anc_ptrs,
    const int64_t* __restrict__ s_kch_ptrs,
    const int32_t* __restrict__ m_offs,        // [B + 1]
    const __nv_bfloat16* __restrict__ KC0,
    const __nv_bfloat16* __restrict__ VC0,
    const int32_t* __restrict__ CTL0,
    const int32_t* __restrict__ ANC0,
    int64_t s_kch0,
    float* __restrict__ PM,
    float* __restrict__ PL,
    float* __restrict__ PACC,
    const __nv_bfloat16* __restrict__ GATE,    // [M_tot, stride_g] (used when SINGLE_SPLIT && HAS_GATE)
    __nv_bfloat16* __restrict__ OUT_BF16,      // [M_tot, 4096] (used when SINGLE_SPLIT)
    int s_ctl, int s_anc, int na, int stride_g,
    int n_rg_lane, int split_kv, int ns, float scale_l2, bool multi_lane
) {
    int pid0 = blockIdx.x;
    int lane_id = multi_lane ? (pid0 / n_rg_lane) : 0;
    int rg = multi_lane ? (pid0 - lane_id * n_rg_lane) : pid0;
    int hk = blockIdx.y;   // 0 or 1
    int s = SINGLE_SPLIT ? 0 : blockIdx.z;

    int m0_lane = multi_lane ? m_offs[lane_id] : 0;
    int M = multi_lane ? (m_offs[lane_id + 1] - m0_lane) : m_offs[0];
    int r0 = rg * NW;
    if (r0 >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    constexpr int N_TH = NW * 32;

    int r_loc = r0 + warp;
    bool q_valid = (r_loc < M);
    int r_glob = m0_lane + (q_valid ? r_loc : r0);

    int64_t s_kch = multi_lane ? s_kch_ptrs[lane_id] : s_kch0;
    const __nv_bfloat16* KC = (multi_lane ? reinterpret_cast<const __nv_bfloat16*>(kc_ptrs[lane_id]) : KC0) + (size_t)hk * s_kch;
    const __nv_bfloat16* VC = (multi_lane ? reinterpret_cast<const __nv_bfloat16*>(vc_ptrs[lane_id]) : VC0) + (size_t)hk * s_kch;
    const int32_t* CTL = multi_lane ? reinterpret_cast<const int32_t*>(ctl_ptrs[lane_id]) : CTL0;
    const int32_t* ANC = multi_lane ? reinterpret_cast<const int32_t*>(anc_ptrs[lane_id]) : ANC0;

    int64_t L = (int64_t)CTL[(size_t)r0 * s_ctl + 1];
    int64_t total_kv = q_valid ? (int64_t)CTL[(size_t)r_loc * s_ctl] : 0;
    int64_t s_start = (split_kv > 0) ? ((int64_t)s * (int64_t)split_kv) : gqa_split_offset(s);
    int64_t s_end = (split_kv > 0) ? (s_start + (int64_t)split_kv) : gqa_split_offset(s + 1);
    int64_t row_hi = SINGLE_SPLIT ? total_kv : min(total_kv, s_end);

    int64_t max_hi;
    __shared__ int64_t sh_hi[NW];
    __shared__ int sh_diff;
    if constexpr (NW == 1) {
        max_hi = row_hi;
        if (lane == 0) sh_hi[0] = row_hi;
        __syncwarp();
    } else {
        if (lane == 0) sh_hi[warp] = q_valid ? row_hi : 0LL;
        __syncthreads();
        max_hi = sh_hi[0];
        #pragma unroll
        for (int w = 1; w < NW; ++w) max_hi = max(max_hi, sh_hi[w]);
    }

    int h0 = hk * 16 + group;
    int h1 = h0 + 8;

    if (!SINGLE_SPLIT && s_start >= max_hi) {
        if (q_valid && t4 == 0) {
            size_t sl0 = ((size_t)r_glob * 32 + h0) * ns + s;
            size_t sl1 = ((size_t)r_glob * 32 + h1) * ns + s;
            PM[sl0] = -1e38f; PL[sl0] = 0.0f;
            PM[sl1] = -1e38f; PL[sl1] = 0.0f;
        }
        return;
    }

    // Load Q[r_glob, h0/h1, 0..127] into registers ONCE
    uint32_t q_reg[8][4];
    if (q_valid) {
        const __nv_bfloat16* qp0 = Q + ((size_t)r_glob * 32 + h0) * 128;
        const __nv_bfloat16* qp1 = Q + ((size_t)r_glob * 32 + h1) * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kk0 = ks * 16 + t4 * 2;
            int kk1 = kk0 + 8;
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + kk0);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + kk0);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + kk1);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + kk1);
        }
    }

    // BN = 32 -> smK[32][128] (8 KB) + smV[32][128] (8 KB) = 16 KB SMEM -> 6 CTAs/SM & zero reg spill!
    __shared__ __align__(128) __nv_bfloat16 smK[32][128];
    __shared__ __align__(128) __nv_bfloat16 smV[32][128];

    float acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di)
        for (int t = 0; t < 4; ++t) acc[di][t] = 0.0f;
    float m_i0 = -1e38f, m_i1 = -1e38f;
    float l_i0 = 0.0f, l_i1 = 0.0f;

    auto stage_kv_shared = [&](int64_t j0, bool is_v) {
        __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
        const __nv_bfloat16* src = is_v ? VC : KC;
        constexpr int TOT = 512;  // 32 rows * 16 (8-bf16 chunks)
        #pragma unroll
        for (int idx = tid; idx < TOT; idx += N_TH) {
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int cs = c ^ ((r & 7) << 3);
            int64_t j = j0 + r;
            bool ok = (j < max_hi);
            cp_async_16_z(&dst[r][cs], ok ? (src + (size_t)j * 128 + c) : src, ok);
        }
        cp_async_commit();
    };

    auto stage_kv_tree = [&](int64_t j0, int r_tw, int64_t hi_tw, bool is_v) {
        __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
        const __nv_bfloat16* src = is_v ? VC : KC;
        const int32_t* anc_tw = ANC + (size_t)r_tw * s_anc;
        constexpr int TOT = 512;
        #pragma unroll
        for (int idx = tid; idx < TOT; idx += N_TH) {
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int cs = c ^ ((r & 7) << 3);
            int64_t j = j0 + r;
            bool ok = (j < hi_tw);
            int64_t sl = j;
            if (ok && j >= L) {
                int64_t d_i = j - L;
                sl = (int64_t)anc_tw[(d_i < na) ? d_i : (na - 1)];
            }
            cp_async_16_z(&dst[r][cs], ok ? (src + (size_t)sl * 128 + c) : src, ok);
        }
        cp_async_commit();
    };

    auto compute_qk_softmax = [&](int64_t j0, uint32_t p_reg[2][4], bool& active_tile) {
        active_tile = q_valid && (j0 < row_hi);
        if (!active_tile) return;
        float sc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            for (int t = 0; t < 4; ++t) sc[ni][t] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kk0 = ks * 16;
            int kk1 = kk0 + 8;
            int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
            int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + group;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[kr][o0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[kr][o1]);
                mma_bf16_m16n8k16(sc[ni][0], sc[ni][1], sc[ni][2], sc[ni][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
            }
        }

        float mt0 = -1e38f, mt1 = -1e38f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int64_t ja = j0 + ni * 8 + t4 * 2;
            int64_t jb = ja + 1;
            bool oka = (ja < row_hi);
            bool okb = (jb < row_hi);
            sc[ni][0] = oka ? (sc[ni][0] * scale_l2) : -1e38f;
            sc[ni][1] = okb ? (sc[ni][1] * scale_l2) : -1e38f;
            sc[ni][2] = oka ? (sc[ni][2] * scale_l2) : -1e38f;
            sc[ni][3] = okb ? (sc[ni][3] * scale_l2) : -1e38f;
            mt0 = fmaxf(mt0, fmaxf(sc[ni][0], sc[ni][1]));
            mt1 = fmaxf(mt1, fmaxf(sc[ni][2], sc[ni][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

        bool rh0 = (mt0 > -1e30f), rh1 = (mt1 > -1e30f);
        float mn0 = rh0 ? fmaxf(m_i0, mt0) : m_i0;
        float mn1 = rh1 ? fmaxf(m_i1, mt1) : m_i1;
        float sm0 = (mn0 > -1e30f) ? mn0 : 0.0f;
        float sm1 = (mn1 > -1e30f) ? mn1 : 0.0f;
        float a0 = (rh0 && m_i0 > -1e30f) ? exp2f(m_i0 - sm0) : (rh0 ? 0.0f : 1.0f);
        float a1 = (rh1 && m_i1 > -1e30f) ? exp2f(m_i1 - sm1) : (rh1 ? 0.0f : 1.0f);

        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int n0 = ks * 2, n1 = n0 + 1;
            float p00 = (sc[n0][0] > -1e30f) ? exp2f(sc[n0][0] - sm0) : 0.0f;
            float p01 = (sc[n0][1] > -1e30f) ? exp2f(sc[n0][1] - sm0) : 0.0f;
            float p02 = (sc[n0][2] > -1e30f) ? exp2f(sc[n0][2] - sm1) : 0.0f;
            float p03 = (sc[n0][3] > -1e30f) ? exp2f(sc[n0][3] - sm1) : 0.0f;
            float p10 = (sc[n1][0] > -1e30f) ? exp2f(sc[n1][0] - sm0) : 0.0f;
            float p11 = (sc[n1][1] > -1e30f) ? exp2f(sc[n1][1] - sm0) : 0.0f;
            float p12 = (sc[n1][2] > -1e30f) ? exp2f(sc[n1][2] - sm1) : 0.0f;
            float p13 = (sc[n1][3] > -1e30f) ? exp2f(sc[n1][3] - sm1) : 0.0f;
            ls0 += p00 + p01 + p10 + p11;
            ls1 += p02 + p03 + p12 + p13;
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(p00, p01));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(p02, p03));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(p10, p11));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(p12, p13));
            p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&b0);
            p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&b1);
            p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&b2);
            p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&b3);
        }
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        l_i0 = l_i0 * a0 + ls0;
        l_i1 = l_i1 * a1 + ls1;
        m_i0 = mn0;
        m_i1 = mn1;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            acc[di][0] *= a0; acc[di][1] *= a0;
            acc[di][2] *= a1; acc[di][3] *= a1;
        }
    };

    auto compute_pv = [&](const uint32_t p_reg[2][4]) {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k0 = ks * 16 + t4 * 2;
            int k1 = k0 + 8;
            int sw0 = k0 & 7;
            int sw1 = (k0 + 1) & 7;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                int c_a = ((di ^ sw0) << 3) + group;
                int c_b = ((di ^ sw1) << 3) + group;
                __nv_bfloat162 vb0 = __halves2bfloat162(smV[k0][c_a], smV[k0 + 1][c_b]);
                __nv_bfloat162 vb1 = __halves2bfloat162(smV[k1][c_a], smV[k1 + 1][c_b]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
                mma_bf16_m16n8k16(acc[di][0], acc[di][1], acc[di][2], acc[di][3],
                                  p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
            }
        }
    };

    auto cta_sync = [&]() {
        if constexpr (NW > 1) __syncthreads();
        else __syncwarp();
    };

    int64_t l_aligned = (L > 0) ? (L & ~(int64_t)31) : (int64_t)0;
    int64_t prefix_end = (max_hi < l_aligned) ? max_hi : l_aligned;
    int64_t j_cur = s_start;
    for (; j_cur < prefix_end; j_cur += 32) {
        stage_kv_shared(j_cur, false);
        cp_async_wait<0>();
        cta_sync();
        stage_kv_shared(j_cur, true);

        uint32_t p_reg[2][4];
        bool act_t = false;
        compute_qk_softmax(j_cur, p_reg, act_t);

        cp_async_wait<0>();
        cta_sync();
        if (act_t) compute_pv(p_reg);
        cta_sync();
    }

    for (int64_t j0 = j_cur; j0 < max_hi; j0 += 32) {
        int tree_diff = 0;
        if (j0 + 32 > L) {
            if (tid == 0) {
                int dflag = 0;
                for (int tw = 0; tw < NW; ++tw) {
                    int rt = r0 + tw;
                    if (rt < M) {
                        int64_t hi_t = sh_hi[tw];
                        int64_t j_end = min(j0 + 32, hi_t);
                        const int32_t* anc_t = ANC + (size_t)rt * s_anc;
                        for (int64_t j = max(j0, L); j < j_end; ++j) {
                            int64_t di = j - L;
                            if ((int64_t)anc_t[(di < na) ? di : (na - 1)] != j) {
                                dflag = 1;
                                break;
                            }
                        }
                        if (dflag) break;
                    }
                }
                sh_diff = dflag;
            }
            cta_sync();
            tree_diff = sh_diff;
        }

        if (tree_diff == 0) {
            stage_kv_shared(j0, false);
            cp_async_wait<0>();
            cta_sync();
            stage_kv_shared(j0, true);

            uint32_t p_reg[2][4];
            bool act_t = false;
            compute_qk_softmax(j0, p_reg, act_t);

            cp_async_wait<0>();
            cta_sync();
            if (act_t) compute_pv(p_reg);
            cta_sync();
        } else {
            for (int tw = 0; tw < NW; ++tw) {
                int rt = r0 + tw;
                if (rt >= M) continue;
                int64_t hi_t = sh_hi[tw];
                stage_kv_tree(j0, rt, hi_t, false);
                cp_async_wait<0>();
                cta_sync();
                stage_kv_tree(j0, rt, hi_t, true);

                uint32_t p_reg[2][4];
                bool act_t = false;
                if (warp == tw) compute_qk_softmax(j0, p_reg, act_t);

                cp_async_wait<0>();
                cta_sync();
                if (warp == tw && act_t) compute_pv(p_reg);
                cta_sync();
            }
        }
    }

    if (!q_valid) return;

    if constexpr (SINGLE_SPLIT) {
        float inv0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
        float inv1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
        __nv_bfloat16* o0 = OUT_BF16 + (size_t)r_glob * 4096 + h0 * 128;
        __nv_bfloat16* o1 = OUT_BF16 + (size_t)r_glob * 4096 + h1 * 128;
        const __nv_bfloat16* g0 = HAS_GATE ? (GATE + (size_t)r_glob * stride_g + h0 * 128) : nullptr;
        const __nv_bfloat16* g1 = HAS_GATE ? (GATE + (size_t)r_glob * stride_g + h1 * 128) : nullptr;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            int c = di * 8 + t4 * 2;
            float v00 = rne_bf16_f32(acc[di][0] * inv0);
            float v01 = rne_bf16_f32(acc[di][1] * inv0);
            float v10 = rne_bf16_f32(acc[di][2] * inv1);
            float v11 = rne_bf16_f32(acc[di][3] * inv1);
            if constexpr (HAS_GATE) {
                float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g0 + c));
                float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g1 + c));
                v00 = rne_bf16_f32(v00 * rne_bf16_f32(1.0f / (1.0f + __expf(-gf0.x))));
                v01 = rne_bf16_f32(v01 * rne_bf16_f32(1.0f / (1.0f + __expf(-gf0.y))));
                v10 = rne_bf16_f32(v10 * rne_bf16_f32(1.0f / (1.0f + __expf(-gf1.x))));
                v11 = rne_bf16_f32(v11 * rne_bf16_f32(1.0f / (1.0f + __expf(-gf1.y))));
            }
            *reinterpret_cast<__nv_bfloat162*>(o0 + c) = __float22bfloat162_rn(make_float2(v00, v01));
            *reinterpret_cast<__nv_bfloat162*>(o1 + c) = __float22bfloat162_rn(make_float2(v10, v11));
        }
        return;
    }

    size_t sl0 = ((size_t)r_glob * 32 + h0) * ns + s;
    size_t sl1 = ((size_t)r_glob * 32 + h1) * ns + s;
    if (t4 == 0) {
        PM[sl0] = m_i0; PL[sl0] = l_i0;
        PM[sl1] = m_i1; PL[sl1] = l_i1;
    }
    if (l_i0 > 0.0f) {
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            int c = di * 8 + t4 * 2;
            *reinterpret_cast<float2*>(PACC + sl0 * 128 + c) = make_float2(acc[di][0], acc[di][1]);
        }
    }
    if (l_i1 > 0.0f) {
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            int c = di * 8 + t4 * 2;
            *reinterpret_cast<float2*>(PACC + sl1 * 128 + c) = make_float2(acc[di][2], acc[di][3]);
        }
    }
}

// Fully parallel combine: grid = (M_tot, 32) -> 32 CTAs at M=1, 256 CTAs at M=8! Saturates all 48 SMs!
template <bool HAS_GATE>
__global__ void gqa_attn_combine_parallel_kernel(
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    const float* __restrict__ PACC,
    const __nv_bfloat16* __restrict__ GATE,
    __nv_bfloat16* __restrict__ OUT_BF16,
    int ns, int stride_g
) {
    int r = blockIdx.x;
    int qh = blockIdx.y;    // 0..31
    int d = threadIdx.x;    // 0..127 (128 threads = 128 head_dim, 100% coalesced!)
    size_t base = ((size_t)r * 32 + qh) * ns;

    float mx = -1e38f;
    for (int s = 0; s < ns; ++s) {
        float ms = PM[base + s];
        if (ms > mx) mx = ms;
    }
    float smx = (mx > -1e30f) ? mx : 0.0f;
    float num = 0.0f;
    float den = 0.0f;
    for (int s = 0; s < ns; ++s) {
        float ls = PL[base + s];
        if (ls > 0.0f) {
            float w = exp2f(PM[base + s] - smx);
            den += ls * w;
            num = fmaf(PACC[(base + s) * 128 + d], w, num);
        }
    }
    float val = (den > 0.0f) ? rne_bf16_f32(num / den) : 0.0f;
    if constexpr (HAS_GATE) {
        float gf = __bfloat162float(GATE[(size_t)r * stride_g + qh * 128 + d]);
        val = rne_bf16_f32(val * rne_bf16_f32(1.0f / (1.0f + __expf(-gf))));
    }
    OUT_BF16[(size_t)r * 4096 + qh * 128 + d] = __float2bfloat16_rn(val);
}

// ============================================================================
// 8. DSpark Ultra-Fast CUDA Kernels:
//    (a) Warp-cooperative coalesced BF16 Cauchy-Schwarz Markov top-1 + prob
//    (b) Fused QK-Norm + RoPE + KV-Scatter
//    (c) Shared-KV Split-K Non-Causal SM121a GQA Attention (single & multi-lane!)
// ============================================================================

__global__ void dspark_cs_seed_kernel(
    const float* __restrict__ s0,          // [V]
    const __nv_bfloat16* __restrict__ w1,  // [V, 256]
    const __nv_bfloat16* __restrict__ w2,  // [V, 256]
    const int64_t* __restrict__ prev_id,   // [1]
    float* __restrict__ u_out,             // [256]
    float* __restrict__ u_norm_out,        // [1]
    float* __restrict__ blk_seed_val,      // [N_BLK]
    int64_t* __restrict__ blk_seed_id,     // [N_BLK]
    float* __restrict__ blk_max_s0,        // [N_BLK]
    int V
) {
    // 64 CTAs x 256 threads: load u = w1[prev_id] into SMEM, find top-1 of s0 per CTA,
    // and evaluate exact s0[top1] + dot(w2[top1], u) for 64 tight seeds!
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sh_u[256];
    int64_t pid = prev_id[0];
    float uv = __bfloat162float(w1[pid * 256 + tid]);
    sh_u[tid] = uv;
    if (blockIdx.x == 0) u_out[tid] = uv;
    __syncthreads();

    if (blockIdx.x == 0) {
        float usq = warp_sum32(uv * uv);
        __shared__ float sh_usq[8];
        if (lane == 0) sh_usq[warp] = usq;
        __syncthreads();
        float t = (tid < 8) ? sh_usq[tid] : 0.0f;
        if (warp == 0) {
            t = warp_sum32(t);
            if (lane == 0) u_norm_out[0] = sqrtf(t);
        }
    }

    // Find top-1 of s0 in this CTA's stripe
    float best_s = -1e38f;
    int best_v = 0;
    int stride = gridDim.x * 256;
    for (int v = blockIdx.x * 256 + tid; v < V; v += stride) {
        float sv = s0[v];
        if (sv > best_s) { best_s = sv; best_v = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        int ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        if (os > best_s) { best_s = os; best_v = ov; }
    }
    __shared__ float sh_bs[8];
    __shared__ int sh_bv[8];
    if (lane == 0) { sh_bs[warp] = best_s; sh_bv[warp] = best_v; }
    __syncthreads();
    if (tid == 0) {
        float ms = sh_bs[0]; int mv = sh_bv[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_bs[w] > ms) { ms = sh_bs[w]; mv = sh_bv[w]; }
        }
        sh_bs[0] = ms;
        sh_bv[0] = mv;
        blk_max_s0[blockIdx.x] = ms;
    }
    __syncthreads();

    // All 256 threads cooperatively dot w2[mv] with sh_u!
    int mv = sh_bv[0];
    float p = __bfloat162float(w2[(size_t)mv * 256 + tid]) * sh_u[tid];
    p = warp_sum32(p);
    if (lane == 0) sh_bs[warp] = p;
    __syncthreads();
    float dt = (tid < 8) ? sh_bs[tid] : 0.0f;
    if (warp == 0) {
        dt = warp_sum32(dt);
        if (lane == 0) {
            blk_seed_val[blockIdx.x] = s0[mv] + dt;
            blk_seed_id[blockIdx.x] = (int64_t)mv;
        }
    }
}

__global__ void dspark_cs_seed_reduce_kernel(
    const float* __restrict__ blk_seed_val,
    const int64_t* __restrict__ blk_seed_id,
    const float* __restrict__ blk_max_s0,
    float* __restrict__ seed_val_out,
    int64_t* __restrict__ seed_id_out,
    float* __restrict__ max_s0_out,
    int n_blk
) {
    int tid = threadIdx.x;
    float sv = (tid < n_blk) ? blk_seed_val[tid] : -1e38f;
    int64_t si = (tid < n_blk) ? blk_seed_id[tid] : 0;
    float ms = (tid < n_blk) ? blk_max_s0[tid] : -1e38f;
    for (int off = 16; off > 0; off >>= 1) {
        float osv = __shfl_xor_sync(0xFFFFFFFFu, sv, off);
        int64_t osi = __shfl_xor_sync(0xFFFFFFFFu, si, off);
        if (osv > sv) { sv = osv; si = osi; }
        ms = fmaxf(ms, __shfl_xor_sync(0xFFFFFFFFu, ms, off));
    }
    __shared__ float sh_sv[8], sh_ms[8];
    __shared__ int64_t sh_si[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { sh_sv[warp] = sv; sh_si[warp] = si; sh_ms[warp] = ms; }
    __syncthreads();
    if (tid == 0) {
        float bsv = sh_sv[0], bms = sh_ms[0]; int64_t bsi = sh_si[0];
        for (int w = 1; w < 2; ++w) {
            if (sh_sv[w] > bsv) { bsv = sh_sv[w]; bsi = sh_si[w]; }
            bms = fmaxf(bms, sh_ms[w]);
        }
        seed_val_out[0] = bsv;
        seed_id_out[0] = bsi;
        max_s0_out[0] = bms;
    }
}

// Warp-cooperative coalesced uint4 BF16 Cauchy-Schwarz scan + online LSE of s0!
__global__ void dspark_cs_scan_bf16_kernel(
    const float* __restrict__ s0,          // [V]
    const __nv_bfloat16* __restrict__ w2,  // [V, 256] bf16
    const float* __restrict__ row_norm,    // [V]
    const float* __restrict__ u,           // [256]
    const float* __restrict__ u_norm_ptr,  // [1]
    const float* __restrict__ seed_val_ptr,// [1]
    const float* __restrict__ max_s0_ptr,  // [1]
    float* __restrict__ blk_val,           // [gridDim.x]
    int64_t* __restrict__ blk_id,          // [gridDim.x]
    float* __restrict__ blk_sumexp,        // [gridDim.x]
    int V
) {
    int tid = threadIdx.x;  // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    // Cache u[0..255] in registers (8 floats per lane for cooperative 32-lane dot!)
    __shared__ float sh_u[256];
    sh_u[tid] = u[tid];
    __syncthreads();
    float ur[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) ur[j] = sh_u[lane * 8 + j];

    float un = u_norm_ptr[0];
    float sv = seed_val_ptr[0];
    float ms0 = max_s0_ptr[0];

    float best_v = -1e38f;
    int64_t best_i = -1;
    float sumexp = 0.0f;

    int warp_idx = blockIdx.x * 8 + warp;
    int n_warps_tot = gridDim.x * 8;
    for (int v0 = warp_idx * 32; v0 < V; v0 += n_warps_tot * 32) {
        int v = v0 + lane;
        float s0v = (v < V) ? s0[v] : -1e38f;
        if (v < V) {
            sumexp += __expf(s0v - ms0);
        }
        bool pass = (v < V) && (s0v + row_norm[v] * un >= sv);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask) {
            int li = __ffs(mask) - 1;
            mask &= (mask - 1);
            int cand_v = v0 + li;
            float cand_s0 = __shfl_sync(0xFFFFFFFFu, s0v, li);
            // ALL 32 lanes execute ONE 100%-coalesced uint4 load (8 bf16 * 32 = 256 bf16 = 512 bytes!)
            uint4 wu = *reinterpret_cast<const uint4*>(w2 + (size_t)cand_v * 256 + lane * 8);
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wu);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2p[j]);
                dot = fmaf(wf.x, ur[2 * j], fmaf(wf.y, ur[2 * j + 1], dot));
            }
            dot = warp_sum32(dot);
            float val = cand_s0 + dot;
            if (val > best_v) {
                best_v = val;
                best_i = (int64_t)cand_v;
                if (val > sv) sv = val;  // dynamic bound tightening within the warp!
            }
        }
    }

    sumexp = warp_sum32(sumexp);
    __shared__ float sh_bv[8], sh_se[8];
    __shared__ int64_t sh_bi[8];
    if (lane == 0) {
        sh_bv[warp] = best_v;
        sh_bi[warp] = best_i;
        sh_se[warp] = sumexp;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_bv[0], se = sh_se[0];
        int64_t bi = sh_bi[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_bv[w] > bv) { bv = sh_bv[w]; bi = sh_bi[w]; }
            se += sh_se[w];
        }
        blk_val[blockIdx.x] = bv;
        blk_id[blockIdx.x] = bi;
        blk_sumexp[blockIdx.x] = se;
    }
}

__global__ void dspark_cs_final_kernel(
    const float* __restrict__ blk_val,
    const int64_t* __restrict__ blk_id,
    const float* __restrict__ blk_sumexp,
    const float* __restrict__ seed_val_ptr,
    const int64_t* __restrict__ seed_id_ptr,
    const float* __restrict__ max_s0_ptr,
    int64_t* __restrict__ out_tok,
    float* __restrict__ out_prob,
    int n_blk
) {
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    float bv = (tid == 0) ? seed_val_ptr[0] : -1e38f;
    int64_t bi = (tid == 0) ? seed_id_ptr[0] : 0;
    float se = 0.0f;
    for (int k = tid; k < n_blk; k += 256) {
        float v = blk_val[k];
        if (v > bv) { bv = v; bi = blk_id[k]; }
        se += blk_sumexp[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
        se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
    }
    __shared__ float sh_bv[8], sh_se[8];
    __shared__ int64_t sh_bi[8];
    if (lane == 0) { sh_bv[warp] = bv; sh_bi[warp] = bi; sh_se[warp] = se; }
    __syncthreads();
    if (tid == 0) {
        float fbv = sh_bv[0], fse = sh_se[0];
        int64_t fbi = sh_bi[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_bv[w] > fbv) { fbv = sh_bv[w]; fbi = sh_bi[w]; }
            fse += sh_se[w];
        }
        float diff = max_s0_ptr[0] - fbv;
        float rest = fmaxf(fse - 1.0f, 0.0f);
        float prob = (diff > 30.0f) ? 1e-6f : (1.0f / (1.0f + rest * expf(diff)));
        prob = fminf(fmaxf(prob, 1e-6f), 1.0f);
        out_tok[0] = fbi;
        out_prob[0] = prob;
    }
}

// ============================================================================
// Batched Per-Row FP8 E4M3 Cauchy-Schwarz Markov Step (B = 1..8 lanes in ONE scan!)
// Reads 31.4 MB FP8 w2 ONCE for all B lanes per depth step -> ~0.35ms B=1, ~1.1ms B=8!
// ============================================================================
__global__ void dspark_cs_fp8_load_u_batch_kernel(
    const __nv_bfloat16* __restrict__ w1,  // [V, 256]
    const int64_t* __restrict__ prev_ids,  // strided by prev_stride
    float* __restrict__ u_all,             // [B * depth, 256]
    float* __restrict__ u_norm_buf,        // [B]
    int depth, int step_j, int prev_stride
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    int lane = tid & 31, warp = tid >> 5;
    int64_t pid = prev_ids[(size_t)b * prev_stride];
    float u = __bfloat162float(w1[(size_t)pid * 256 + tid]);
    u_all[(size_t)(b * depth + step_j) * 256 + tid] = u;
    float ss = warp_sum32(u * u);
    __shared__ float sh_ss[8];
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    float tot = (tid < 8) ? sh_ss[tid] : 0.0f;
    if (warp == 0) {
        tot = warp_sum32(tot);
        if (lane == 0) u_norm_buf[b] = sqrtf(tot);
    }
}

__global__ void dspark_cs_fp8_seed_batch_kernel(
    const float* __restrict__ s0_all,      // [B * depth, V]
    const uint8_t* __restrict__ w2_u8,     // [V, 256] fp8 e4m3
    const float* __restrict__ w2_sc,       // [V]
    const float* __restrict__ u_all,       // [B * depth, 256]
    float* __restrict__ blk_seed_val,      // [B, SEED_BLK]
    int64_t* __restrict__ blk_seed_id,     // [B, SEED_BLK]
    float* __restrict__ blk_max_s0,        // [B, SEED_BLK]
    int V, int depth, int step_j
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    const float* s0 = s0_all + (size_t)(b * depth + step_j) * V;
    const float* up = u_all + (size_t)(b * depth + step_j) * 256;

    __shared__ float sh_u[256];
    sh_u[tid] = up[tid];

    float best_s = -1e38f;
    int best_v = 0;
    int stride = gridDim.x * 256;
    for (int v = blk * 256 + tid; v < V; v += stride) {
        float sv = s0[v];
        if (sv > best_s) { best_s = sv; best_v = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        int ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        if (os > best_s) { best_s = os; best_v = ov; }
    }
    __shared__ float sh_bs[8];
    __shared__ int sh_bv[8];
    if (lane == 0) { sh_bs[warp] = best_s; sh_bv[warp] = best_v; }
    __syncthreads();
    if (tid == 0) {
        float ms = sh_bs[0]; int mv = sh_bv[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_bs[w] > ms) { ms = sh_bs[w]; mv = sh_bv[w]; }
        }
        sh_bs[0] = ms;
        sh_bv[0] = mv;
        blk_max_s0[b * gridDim.x + blk] = ms;
    }
    __syncthreads();

    if (warp == 0) {
        int mv = sh_bv[0];
        uint2 wq = __ldg(reinterpret_cast<const uint2*>(w2_u8 + (size_t)mv * 256 + lane * 8));
        float wsc = __ldg(w2_sc + mv);
        float2 f0 = decode_e4m3x2_f32((uint16_t)(wq.x & 0xFFFFu));
        float2 f1 = decode_e4m3x2_f32((uint16_t)(wq.x >> 16));
        float2 f2 = decode_e4m3x2_f32((uint16_t)(wq.y & 0xFFFFu));
        float2 f3 = decode_e4m3x2_f32((uint16_t)(wq.y >> 16));
        float4 ua = *reinterpret_cast<const float4*>(&sh_u[lane * 8]);
        float4 ub = *reinterpret_cast<const float4*>(&sh_u[lane * 8 + 4]);
        float dot = fmaf(f0.x, ua.x, fmaf(f0.y, ua.y, fmaf(f1.x, ua.z, fmaf(f1.y, ua.w,
                    fmaf(f2.x, ub.x, fmaf(f2.y, ub.y, fmaf(f3.x, ub.z, f3.y * ub.w)))))));
        dot = warp_sum32(dot) * wsc;
        if (lane == 0) {
            blk_seed_val[b * gridDim.x + blk] = s0[mv] + dot;
            blk_seed_id[b * gridDim.x + blk] = (int64_t)mv;
        }
    }
}

__global__ void dspark_cs_fp8_seed_reduce_batch_kernel(
    const float* __restrict__ blk_seed_val,  // [B, n_blk]
    const int64_t* __restrict__ blk_seed_id,
    const float* __restrict__ blk_max_s0,
    float* __restrict__ seed_val_out,        // [B]
    int64_t* __restrict__ seed_id_out,       // [B]
    float* __restrict__ max_s0_out,          // [B]
    int n_blk
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;  // 0..63
    int lane = tid & 31, warp = tid >> 5;
    int off_b = b * n_blk;
    float sv = (tid < n_blk) ? blk_seed_val[off_b + tid] : -1e38f;
    int64_t si = (tid < n_blk) ? blk_seed_id[off_b + tid] : 0;
    float ms = (tid < n_blk) ? blk_max_s0[off_b + tid] : -1e38f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float osv = __shfl_xor_sync(0xFFFFFFFFu, sv, off);
        int64_t osi = __shfl_xor_sync(0xFFFFFFFFu, si, off);
        if (osv > sv) { sv = osv; si = osi; }
        ms = fmaxf(ms, __shfl_xor_sync(0xFFFFFFFFu, ms, off));
    }
    __shared__ float sh_sv[2], sh_ms[2];
    __shared__ int64_t sh_si[2];
    if (lane == 0) { sh_sv[warp] = sv; sh_si[warp] = si; sh_ms[warp] = ms; }
    __syncthreads();
    if (tid == 0) {
        float bsv = sh_sv[0], bms = sh_ms[0]; int64_t bsi = sh_si[0];
        if (sh_sv[1] > bsv) { bsv = sh_sv[1]; bsi = sh_si[1]; }
        bms = fmaxf(bms, sh_ms[1]);
        seed_val_out[b] = bsv;
        seed_id_out[b] = bsi;
        max_s0_out[b] = bms;
    }
}

template <int B_CONST>
__global__ void dspark_cs_fp8_scan_batch_kernel(
    const float* __restrict__ s0_all,        // [B_CONST * depth, V]
    const uint8_t* __restrict__ w2_u8,       // [V, 256] fp8 e4m3
    const float* __restrict__ w2_sc,         // [V]
    const float* __restrict__ row_norm,      // [V] exact FP8-dequant L2 norm
    const float* __restrict__ u_all,         // [B_CONST * depth, 256]
    const float* __restrict__ u_norm_ptr,    // [B_CONST]
    const float* __restrict__ seed_val_ptr,  // [B_CONST]
    const float* __restrict__ max_s0_ptr,    // [B_CONST]
    float* __restrict__ blk_val,             // [B_CONST, gridDim.x]
    int64_t* __restrict__ blk_id,            // [B_CONST, gridDim.x]
    float* __restrict__ blk_sumexp,          // [B_CONST, gridDim.x]
    int V, int depth, int step_j
) {
    int tid = threadIdx.x;  // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float sh_u[B_CONST][256];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        sh_u[b][tid] = u_all[(size_t)(b * depth + step_j) * 256 + tid];
    }
    __syncthreads();

    float ur[8];
    if constexpr (B_CONST == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) ur[j] = sh_u[0][lane * 8 + j];
    }

    float un[B_CONST], sv[B_CONST], ms0[B_CONST];
    float best_v[B_CONST], sumexp[B_CONST];
    int64_t best_i[B_CONST];
    const float* s0_p[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        un[b] = u_norm_ptr[b];
        sv[b] = seed_val_ptr[b] - 1e-4f;
        ms0[b] = max_s0_ptr[b];
        best_v[b] = -1e38f;
        best_i[b] = -1;
        sumexp[b] = 0.0f;
        s0_p[b] = s0_all + (size_t)(b * depth + step_j) * V;
    }

    int warp_idx = blockIdx.x * 8 + warp;
    int n_warps_tot = gridDim.x * 8;
    for (int v0 = warp_idx * 32; v0 < V; v0 += n_warps_tot * 32) {
        int v = v0 + lane;
        uint32_t pass_b = 0u;
        float s0v[B_CONST];
        if (v < V) {
            float rn = __ldg(row_norm + v);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                float s = __ldg(s0_p[b] + v);
                s0v[b] = s;
                sumexp[b] += __expf(s - ms0[b]);
                if (s + rn * un[b] >= sv[b]) pass_b |= (1u << b);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) s0v[b] = -1e38f;
        }

        uint32_t any_mask = __ballot_sync(0xFFFFFFFFu, pass_b != 0u);
        while (any_mask) {
            int li = __ffs(any_mask) - 1;
            any_mask &= (any_mask - 1);
            int cand_v = v0 + li;
            uint32_t bmask = __shfl_sync(0xFFFFFFFFu, pass_b, li);

            // ALL 32 lanes read 256 FP8 bytes (1 uint2/lane = 8 B/lane) ONCE for ALL active lanes!
            uint2 wq = __ldg(reinterpret_cast<const uint2*>(w2_u8 + (size_t)cand_v * 256 + lane * 8));
            float wsc = __ldg(w2_sc + cand_v);
            float2 f0 = decode_e4m3x2_f32((uint16_t)(wq.x & 0xFFFFu));
            float2 f1 = decode_e4m3x2_f32((uint16_t)(wq.x >> 16));
            float2 f2 = decode_e4m3x2_f32((uint16_t)(wq.y & 0xFFFFu));
            float2 f3 = decode_e4m3x2_f32((uint16_t)(wq.y >> 16));

            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                if (bmask & (1u << b)) {
                    float cand_s0 = __shfl_sync(0xFFFFFFFFu, s0v[b], li);
                    float dot;
                    if constexpr (B_CONST == 1) {
                        dot = fmaf(f0.x, ur[0], fmaf(f0.y, ur[1], fmaf(f1.x, ur[2], fmaf(f1.y, ur[3],
                              fmaf(f2.x, ur[4], fmaf(f2.y, ur[5], fmaf(f3.x, ur[6], f3.y * ur[7])))))));
                    } else {
                        float4 ua = *reinterpret_cast<const float4*>(&sh_u[b][lane * 8]);
                        float4 ub = *reinterpret_cast<const float4*>(&sh_u[b][lane * 8 + 4]);
                        dot = fmaf(f0.x, ua.x, fmaf(f0.y, ua.y, fmaf(f1.x, ua.z, fmaf(f1.y, ua.w,
                              fmaf(f2.x, ub.x, fmaf(f2.y, ub.y, fmaf(f3.x, ub.z, f3.y * ub.w)))))));
                    }
                    dot = warp_sum32(dot) * wsc;
                    float val = cand_s0 + dot;
                    if (val > best_v[b]) {
                        best_v[b] = val;
                        best_i[b] = (int64_t)cand_v;
                        if (val - 1e-4f > sv[b]) sv[b] = val - 1e-4f;
                    }
                }
            }
        }
    }

    __shared__ float sh_bv[8], sh_se[8];
    __shared__ int64_t sh_bi[8];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float se = warp_sum32(sumexp[b]);
        if (lane == 0) {
            sh_bv[warp] = best_v[b];
            sh_bi[warp] = best_i[b];
            sh_se[warp] = se;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_bv[0], stot = sh_se[0];
            int64_t bi = sh_bi[0];
            for (int w = 1; w < 8; ++w) {
                if (sh_bv[w] > bv) { bv = sh_bv[w]; bi = sh_bi[w]; }
                stot += sh_se[w];
            }
            blk_val[b * gridDim.x + blockIdx.x] = bv;
            blk_id[b * gridDim.x + blockIdx.x] = bi;
            blk_sumexp[b * gridDim.x + blockIdx.x] = stot;
        }
        __syncthreads();
    }
}

__global__ void dspark_cs_fp8_final_batch_kernel(
    const float* __restrict__ blk_val,      // [B, n_blk]
    const int64_t* __restrict__ blk_id,
    const float* __restrict__ blk_sumexp,
    const float* __restrict__ seed_val_ptr, // [B]
    const int64_t* __restrict__ seed_id_ptr,
    const float* __restrict__ max_s0_ptr,
    int64_t* __restrict__ out_toks,         // [B * depth]
    float* __restrict__ out_probs,          // [B * depth]
    int n_blk, int depth, int step_j
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    int off_b = b * n_blk;
    float bv = (tid == 0) ? seed_val_ptr[b] : -1e38f;
    int64_t bi = (tid == 0) ? seed_id_ptr[b] : 0;
    float se = 0.0f;
    for (int k = tid; k < n_blk; k += 256) {
        float v = blk_val[off_b + k];
        if (v > bv) { bv = v; bi = blk_id[off_b + k]; }
        se += blk_sumexp[off_b + k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
        se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
    }
    __shared__ float sh_bv[8], sh_se[8];
    __shared__ int64_t sh_bi[8];
    if (lane == 0) { sh_bv[warp] = bv; sh_bi[warp] = bi; sh_se[warp] = se; }
    __syncthreads();
    if (tid == 0) {
        float fbv = sh_bv[0], fse = sh_se[0];
        int64_t fbi = sh_bi[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_bv[w] > fbv) { fbv = sh_bv[w]; fbi = sh_bi[w]; }
            fse += sh_se[w];
        }
        float diff = max_s0_ptr[b] - fbv;
        float rest = fmaxf(fse - 1.0f, 0.0f);
        float prob = (diff > 30.0f) ? 1e-6f : (1.0f / (1.0f + rest * expf(diff)));
        prob = fminf(fmaxf(prob, 1e-6f), 1.0f);
        int dst = b * depth + step_j;
        out_toks[dst] = fbi;
        out_probs[dst] = prob;
    }
}

// Fused DSpark QK-Norm + RoPE + KV-Scatter (handles BOTH single-lane B=1 and packed B=1..8!)
__global__ void dspark_qk_norm_rope_scatter_kernel(
    const __nv_bfloat16* __restrict__ QKV,     // [B * BLK, 4608]
    const __nv_bfloat16* __restrict__ Q_NORM,  // [128]
    const __nv_bfloat16* __restrict__ K_NORM,  // [128]
    const float* __restrict__ INV_FREQ,        // [64]
    const int64_t* __restrict__ POS0_PTR,      // [B]
    const int32_t* __restrict__ CTX_PTR,       // [B]
    const int64_t* __restrict__ kb_ptrs,       // [B] (or nullptr if B==1)
    const int64_t* __restrict__ vb_ptrs,       // [B]
    const int64_t* __restrict__ s_kh_ptrs,     // [B]
    __nv_bfloat16* __restrict__ KB0,
    __nv_bfloat16* __restrict__ VB0,
    int64_t s_kh0,
    __nv_bfloat16* __restrict__ Q_out,         // [B * BLK, 32, 128]
    int B, int BLK, float eps, bool multi_lane
) {
    // Grid: (cdiv(34, 4), B * BLK), 128 threads = 4 warps/CTA
    int row = blockIdx.y;
    int hh = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= B * BLK || hh >= 34) return;
    int b_lane = row / BLK;
    int blk_i = row - b_lane * BLK;
    int64_t pos = POS0_PTR[b_lane] + blk_i;

    const __nv_bfloat16* qkv_r = QKV + (size_t)row * 4608;
    bool is_q = (hh < 32);
    const __nv_bfloat16* x_in = is_q ? (qkv_r + hh * 128) : (qkv_r + (32 + (hh - 32)) * 128);
    const __nv_bfloat16* nw = is_q ? Q_NORM : K_NORM;

    // 32 lanes, each holds d0 = 2*lane, d0+1, and d1 = 64+2*lane, d1+1 (4 elems/lane = 128!)
    int d0 = lane * 2;
    int d1 = d0 + 64;
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_in + d0));
    float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_in + d1));
    float ss = x1.x * x1.x + x1.y * x1.y + x2.x * x2.x + x2.y * x2.y;
    ss = warp_sum32(ss);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
    float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d1));
    x1.x = rne_bf16_f32(rne_bf16_f32(x1.x * inv_rms) * w1.x);
    x1.y = rne_bf16_f32(rne_bf16_f32(x1.y * inv_rms) * w1.y);
    x2.x = rne_bf16_f32(rne_bf16_f32(x2.x * inv_rms) * w2.x);
    x2.y = rne_bf16_f32(rne_bf16_f32(x2.y * inv_rms) * w2.y);

    // NeoX RoPE on the fly in FP64 with exact 2*pi reduction so --use_fast_math never loses phase at 64k/128k/262k!
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    double a0 = fmod((double)pos * (double)INV_FREQ[d0], TWO_PI);
    double a1 = fmod((double)pos * (double)INV_FREQ[d0 + 1], TWO_PI);
    double sd0, cd0, sd1, cd1;
    sincos(a0, &sd0, &cd0);
    sincos(a1, &sd1, &cd1);
    float c0 = rne_bf16_f32((float)cd0), s0 = rne_bf16_f32((float)sd0);
    float c1 = rne_bf16_f32((float)cd1), s1 = rne_bf16_f32((float)sd1);
    __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(x1.x * c0 - x2.x * s0, x1.y * c1 - x2.y * s1));
    __nv_bfloat162 o2 = __float22bfloat162_rn(make_float2(x2.x * c0 + x1.x * s0, x2.y * c1 + x1.y * s1));

    if (is_q) {
        __nv_bfloat16* dst = Q_out + ((size_t)row * 32 + hh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = o1;
        *reinterpret_cast<__nv_bfloat162*>(dst + d1) = o2;
    } else {
        int kvh = hh - 32;
        int64_t dst_slot = (int64_t)CTX_PTR[b_lane] + blk_i;
        int64_t s_kh = multi_lane ? s_kh_ptrs[b_lane] : s_kh0;
        __nv_bfloat16* KB = multi_lane ? reinterpret_cast<__nv_bfloat16*>(kb_ptrs[b_lane]) : KB0;
        __nv_bfloat16* VB = multi_lane ? reinterpret_cast<__nv_bfloat16*>(vb_ptrs[b_lane]) : VB0;
        __nv_bfloat16* kd = KB + (size_t)kvh * s_kh + (size_t)dst_slot * 128;
        *reinterpret_cast<__nv_bfloat162*>(kd + d0) = o1;
        *reinterpret_cast<__nv_bfloat162*>(kd + d1) = o2;
        const __nv_bfloat16* v_in = qkv_r + (34 + kvh) * 128;
        __nv_bfloat16* vd = VB + (size_t)kvh * s_kh + (size_t)dst_slot * 128;
        *reinterpret_cast<uint32_t*>(vd + d0) = *reinterpret_cast<const uint32_t*>(v_in + d0);
        *reinterpret_cast<uint32_t*>(vd + d1) = *reinterpret_cast<const uint32_t*>(v_in + d1);
    }
}

// Shared-KV Split-K Non-Causal SM121a Tensor Core GQA Attention for DSpark (BLK=7, single or multi-lane!)
// 1 CTA = 7 warps (224 threads) = ALL 7 block tokens sharing smK[64][128] & smV[64][128] ONCE!
// Dynamic split over [0, ctx_len + BLK) driven by device scalar CTX_PTR so ONE CUDA graph covers ALL ctx_len!
__global__ void dspark_gqa_split_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [B * 7, 32, 128]
    const int64_t* __restrict__ kb_ptrs,
    const int64_t* __restrict__ vb_ptrs,
    const int64_t* __restrict__ s_kh_ptrs,
    const int32_t* __restrict__ CTX_PTR,       // [B]
    const __nv_bfloat16* __restrict__ KB0,
    const __nv_bfloat16* __restrict__ VB0,
    int64_t s_kh0,
    float* __restrict__ PM,                    // [B * 7 * 32 * NS]
    float* __restrict__ PL,                    // [B * 7 * 32 * NS]
    float* __restrict__ PACC,                  // [B * 7 * 32 * NS, 128]
    int NS, float scale_l2, bool multi_lane
) {
    // Grid: (B, 2, NS), blockDim = 224 (7 warps, 1 warp per block slot 0..6)
    int b_lane = blockIdx.x;
    int hk = blockIdx.y;
    int s = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..6
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;

    int total_kv = CTX_PTR[b_lane] + 7;
    // Split total_kv evenly in 64-key blocks across NS splits
    int n_tiles = (total_kv + 63) >> 6;
    int tiles_per_s = (n_tiles + NS - 1) / NS;
    int t0 = s * tiles_per_s;
    int t1 = min(n_tiles, t0 + tiles_per_s);

    int r_glob = b_lane * 7 + warp;
    int h0 = hk * 16 + group;
    int h1 = h0 + 8;

    if (t0 >= t1) {
        if (t4 == 0) {
            size_t sl0 = ((size_t)r_glob * 32 + h0) * NS + s;
            size_t sl1 = ((size_t)r_glob * 32 + h1) * NS + s;
            PM[sl0] = -1e38f; PL[sl0] = 0.0f;
            PM[sl1] = -1e38f; PL[sl1] = 0.0f;
        }
        return;
    }

    int64_t s_kh = multi_lane ? s_kh_ptrs[b_lane] : s_kh0;
    const __nv_bfloat16* KC = (multi_lane ? reinterpret_cast<const __nv_bfloat16*>(kb_ptrs[b_lane]) : KB0) + (size_t)hk * s_kh;
    const __nv_bfloat16* VC = (multi_lane ? reinterpret_cast<const __nv_bfloat16*>(vb_ptrs[b_lane]) : VB0) + (size_t)hk * s_kh;

    uint32_t q_reg[8][4];
    const __nv_bfloat16* qp0 = Q + ((size_t)r_glob * 32 + h0) * 128;
    const __nv_bfloat16* qp1 = Q + ((size_t)r_glob * 32 + h1) * 128;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int kk0 = ks * 16 + t4 * 2;
        int kk1 = kk0 + 8;
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + kk0);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + kk0);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + kk1);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + kk1);
    }

    __shared__ __align__(128) __nv_bfloat16 smK[2][64][128];
    __shared__ __align__(128) __nv_bfloat16 smV[64][128];

    float acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di)
        for (int t = 0; t < 4; ++t) acc[di][t] = 0.0f;
    float m_i0 = -1e38f, m_i1 = -1e38f;
    float l_i0 = 0.0f, l_i1 = 0.0f;

    auto stage_kv = [&](int j0, int kbuf, bool is_v) {
        __nv_bfloat16 (*dst)[128] = is_v ? smV : smK[kbuf];
        const __nv_bfloat16* src = is_v ? VC : KC;
        for (int idx = tid; idx < 1024; idx += 224) {
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int cs = c ^ ((r & 7) << 3);
            int j = j0 + r;
            bool ok = (j < total_kv);
            cp_async_16_z(&dst[r][cs], ok ? (src + (size_t)j * 128 + c) : src, ok);
        }
        cp_async_commit();
    };

    int cur = 0;
    stage_kv(t0 * 64, cur, false);
    for (int ti = t0; ti < t1; ++ti) {
        int j0 = ti * 64;
        cp_async_wait<0>();
        __syncthreads();
        stage_kv(j0, 0, true);

        float sc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            for (int t = 0; t < 4; ++t) sc[ni][t] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kk0 = ks * 16;
            int kk1 = kk0 + 8;
            int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
            int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int kr = ni * 8 + group;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[cur][kr][o0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[cur][kr][o1]);
                mma_bf16_m16n8k16(sc[ni][0], sc[ni][1], sc[ni][2], sc[ni][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
            }
        }
        float mt0 = -1e38f, mt1 = -1e38f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int ja = j0 + ni * 8 + t4 * 2;
            int jb = ja + 1;
            bool oka = (ja < total_kv), okb = (jb < total_kv);
            sc[ni][0] = oka ? (sc[ni][0] * scale_l2) : -1e38f;
            sc[ni][1] = okb ? (sc[ni][1] * scale_l2) : -1e38f;
            sc[ni][2] = oka ? (sc[ni][2] * scale_l2) : -1e38f;
            sc[ni][3] = okb ? (sc[ni][3] * scale_l2) : -1e38f;
            mt0 = fmaxf(mt0, fmaxf(sc[ni][0], sc[ni][1]));
            mt1 = fmaxf(mt1, fmaxf(sc[ni][2], sc[ni][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

        float mn0 = fmaxf(m_i0, mt0), mn1 = fmaxf(m_i1, mt1);
        float sm0 = (mn0 > -1e30f) ? mn0 : 0.0f;
        float sm1 = (mn1 > -1e30f) ? mn1 : 0.0f;
        float a0 = (m_i0 > -1e30f) ? exp2f(m_i0 - sm0) : 0.0f;
        float a1 = (m_i1 > -1e30f) ? exp2f(m_i1 - sm1) : 0.0f;
        float ls0 = 0.0f, ls1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int n0 = ks * 2, n1 = n0 + 1;
            float p00 = (sc[n0][0] > -1e30f) ? exp2f(sc[n0][0] - sm0) : 0.0f;
            float p01 = (sc[n0][1] > -1e30f) ? exp2f(sc[n0][1] - sm0) : 0.0f;
            float p02 = (sc[n0][2] > -1e30f) ? exp2f(sc[n0][2] - sm1) : 0.0f;
            float p03 = (sc[n0][3] > -1e30f) ? exp2f(sc[n0][3] - sm1) : 0.0f;
            float p10 = (sc[n1][0] > -1e30f) ? exp2f(sc[n1][0] - sm0) : 0.0f;
            float p11 = (sc[n1][1] > -1e30f) ? exp2f(sc[n1][1] - sm0) : 0.0f;
            float p12 = (sc[n1][2] > -1e30f) ? exp2f(sc[n1][2] - sm1) : 0.0f;
            float p13 = (sc[n1][3] > -1e30f) ? exp2f(sc[n1][3] - sm1) : 0.0f;
            ls0 += p00 + p01 + p10 + p11;
            ls1 += p02 + p03 + p12 + p13;
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(p00, p01));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(p02, p03));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(p10, p11));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(p12, p13));
            p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&b0);
            p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&b1);
            p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&b2);
            p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&b3);
        }
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        l_i0 = l_i0 * a0 + ls0;
        l_i1 = l_i1 * a1 + ls1;
        m_i0 = mn0; m_i1 = mn1;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            acc[di][0] *= a0; acc[di][1] *= a0;
            acc[di][2] *= a1; acc[di][3] *= a1;
        }

        cp_async_wait<0>();
        __syncthreads();
        int nxt = cur ^ 1;
        if (ti + 1 < t1) {
            stage_kv((ti + 1) * 64, nxt, false);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k0 = ks * 16 + t4 * 2;
            int k1 = k0 + 8;
            int sw0 = k0 & 7;
            int sw1 = (k0 + 1) & 7;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                int c_a = ((di ^ sw0) << 3) + group;
                int c_b = ((di ^ sw1) << 3) + group;
                __nv_bfloat162 vb0 = __halves2bfloat162(smV[k0][c_a], smV[k0 + 1][c_b]);
                __nv_bfloat162 vb1 = __halves2bfloat162(smV[k1][c_a], smV[k1 + 1][c_b]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
                mma_bf16_m16n8k16(acc[di][0], acc[di][1], acc[di][2], acc[di][3],
                                  p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
            }
        }
        cur = nxt;
    }

    size_t sl0 = ((size_t)r_glob * 32 + h0) * NS + s;
    size_t sl1 = ((size_t)r_glob * 32 + h1) * NS + s;
    if (t4 == 0) {
        PM[sl0] = m_i0; PL[sl0] = l_i0;
        PM[sl1] = m_i1; PL[sl1] = l_i1;
    }
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        int c = di * 8 + t4 * 2;
        *reinterpret_cast<float2*>(PACC + sl0 * 128 + c) = make_float2(acc[di][0], acc[di][1]);
        *reinterpret_cast<float2*>(PACC + sl1 * 128 + c) = make_float2(acc[di][2], acc[di][3]);
    }
}

// ============================================================================
// 8. Generic K_top <= 32 Gather-Reduce for FlashInfer NVFP4 Prefill (E=161, K=17)
//    & SM121a FP8 Causal 16:1 GQA FlashAttention Prefill (24KB SMEM, 152 TFLOP/s!)
// ============================================================================

template <bool HAS_SHARED>
__global__ void fi_gather_reduce_bf16_k32_kernel(
    const __nv_bfloat16* __restrict__ down,    // [cum_m_cap, H]
    const int32_t* __restrict__ pair_to_dst,   // [M * K_top]
    const float* __restrict__ topk_w,          // [M * K_top]
    const __nv_bfloat16* __restrict__ shared_out, // [M, H] optional
    __nv_bfloat16* __restrict__ out,           // [M, H]
    int H, int K_top
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ int32_t sh_dst[32];
    __shared__ float sh_w[32];
    if (tid < K_top) {
        sh_dst[tid] = pair_to_dst[(size_t)m * K_top + tid];
        sh_w[tid] = topk_w[(size_t)m * K_top + tid];
    }
    __syncthreads();

    int n_vec = H >> 3;
    for (int v = tid; v < n_vec; v += blockDim.x) {
        int h = v << 3;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        for (int k = 0; k < K_top; ++k) {
            int dst = sh_dst[k];
            if (dst >= 0) {
                float w = sh_w[k];
                uint4 u = *reinterpret_cast<const uint4*>(down + (size_t)dst * H + h);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                float2 f0 = __bfloat1622float2(p[0]);
                float2 f1 = __bfloat1622float2(p[1]);
                float2 f2 = __bfloat1622float2(p[2]);
                float2 f3 = __bfloat1622float2(p[3]);
                s0 = fmaf(f0.x, w, s0); s1 = fmaf(f0.y, w, s1);
                s2 = fmaf(f1.x, w, s2); s3 = fmaf(f1.y, w, s3);
                s4 = fmaf(f2.x, w, s4); s5 = fmaf(f2.y, w, s5);
                s6 = fmaf(f3.x, w, s6); s7 = fmaf(f3.y, w, s7);
            }
        }
        alignas(16) __nv_bfloat162 ob[4];
        if constexpr (HAS_SHARED) {
            uint4 su = *reinterpret_cast<const uint4*>(shared_out + (size_t)m * H + h);
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&su);
            float2 a0 = __bfloat1622float2(sp[0]);
            float2 a1 = __bfloat1622float2(sp[1]);
            float2 a2 = __bfloat1622float2(sp[2]);
            float2 a3 = __bfloat1622float2(sp[3]);
            ob[0] = __float22bfloat162_rn(make_float2(rne_bf16_f32(s0) + a0.x, rne_bf16_f32(s1) + a0.y));
            ob[1] = __float22bfloat162_rn(make_float2(rne_bf16_f32(s2) + a1.x, rne_bf16_f32(s3) + a1.y));
            ob[2] = __float22bfloat162_rn(make_float2(rne_bf16_f32(s4) + a2.x, rne_bf16_f32(s5) + a2.y));
            ob[3] = __float22bfloat162_rn(make_float2(rne_bf16_f32(s6) + a3.x, rne_bf16_f32(s7) + a3.y));
        } else {
            ob[0] = __float22bfloat162_rn(make_float2(s0, s1));
            ob[1] = __float22bfloat162_rn(make_float2(s2, s3));
            ob[2] = __float22bfloat162_rn(make_float2(s4, s5));
            ob[3] = __float22bfloat162_rn(make_float2(s6, s7));
        }
        *reinterpret_cast<uint4*>(out + (size_t)m * H + h) = *reinterpret_cast<const uint4*>(ob);
    }
}

__global__ void fp8_pf_quant_q_kernel(
    const __nv_bfloat16* __restrict__ Q,
    uint8_t* __restrict__ Q_fp8,
    float* __restrict__ S_q,
    int T
) {
    int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= T * 32) return;
    int lane = threadIdx.x & 31;
    uint2 u = *reinterpret_cast<const uint2*>(Q + (size_t)idx * 128 + lane * 4);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float mx = warp_max32(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 448.0f);
    float inv = 1.0f / sc;
    uint16_t q0 = quant_e4m3x2(f0.x * inv, f0.y * inv);
    uint16_t q1 = quant_e4m3x2(f1.x * inv, f1.y * inv);
    *reinterpret_cast<uint32_t*>(Q_fp8 + (size_t)idx * 128 + lane * 4) = (uint32_t)q0 | ((uint32_t)q1 << 16);
    if (lane == 0) S_q[idx] = sc;
}

__global__ void fp8_pf_kv_stats_reduce1_kernel(
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    float* __restrict__ part_k_sum,
    float* __restrict__ part_v_max,
    int64_t s_kh, int64_t s_vh, int KV, int n_blk
) {
    int hk = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const __nv_bfloat16* kp = KC + (size_t)hk * s_kh + d;
    const __nv_bfloat16* vp = VC + (size_t)hk * s_vh + d;
    int j0 = (int)(((int64_t)b * KV) / n_blk);
    int j1 = (int)(((int64_t)(b + 1) * KV) / n_blk);
    float ksum = 0.0f, vmax = 0.0f;
    for (int j = j0; j < j1; ++j) {
        ksum += __bfloat162float(kp[(size_t)j * 128]);
        vmax = fmaxf(vmax, fabsf(__bfloat162float(vp[(size_t)j * 128])));
    }
    size_t off = ((size_t)hk * n_blk + b) * 128 + d;
    part_k_sum[off] = ksum;
    part_v_max[off] = vmax;
}

__global__ void fp8_pf_kv_stats_reduce2_kernel(
    const float* __restrict__ part_k_sum,
    const float* __restrict__ part_v_max,
    float* __restrict__ k_mean,
    float* __restrict__ s_v,
    int KV, int n_blk
) {
    int hk = blockIdx.x, d = threadIdx.x;
    float ks = 0.0f, vm = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        size_t off = ((size_t)hk * n_blk + b) * 128 + d;
        ks += part_k_sum[off];
        vm = fmaxf(vm, part_v_max[off]);
    }
    k_mean[hk * 128 + d] = ks / (float)KV;
    s_v[hk * 128 + d] = fmaxf(vm, 1e-12f) * (1.0f / 448.0f);
}

__global__ void fp8_pf_quant_kv_tiles_kernel(
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const float* __restrict__ k_mean,
    const float* __restrict__ s_v,
    uint8_t* __restrict__ K_fp8,
    float* __restrict__ S_k,
    uint8_t* __restrict__ V_fp8_t,
    int64_t s_kh, int64_t s_vh, int KV, int n_tiles
) {
    int tile = blockIdx.x, hk = blockIdx.y, tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5, j0 = tile * 64;
    __shared__ float sh_kmean[128];
    __shared__ float sh_inv_sv[128];
    if (tid < 128) {
        sh_kmean[tid] = k_mean[hk * 128 + tid];
        sh_inv_sv[tid] = 1.0f / s_v[hk * 128 + tid];
    }
    __syncthreads();

    const __nv_bfloat16* kc_h = KC + (size_t)hk * s_kh;
    const __nv_bfloat16* vc_h = VC + (size_t)hk * s_vh;

    float k_vals[32];
    float my_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx8 = it * 256 + tid;
        int r = idx8 >> 4, c = (idx8 & 15) << 3, j = j0 + r;
        if (j < KV) {
            uint4 u = *reinterpret_cast<const uint4*>(kc_h + (size_t)j * 128 + c);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __bfloat1622float2(p[q]);
                float v0 = f.x - sh_kmean[c + 2 * q];
                float v1 = f.y - sh_kmean[c + 2 * q + 1];
                k_vals[it * 8 + 2 * q] = v0;
                k_vals[it * 8 + 2 * q + 1] = v1;
                my_max = fmaxf(my_max, fmaxf(fabsf(v0), fabsf(v1)));
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) k_vals[it * 8 + q] = 0.0f;
        }
    }
    my_max = warp_max32(my_max);
    __shared__ float sh_km[8];
    if (lane == 0) sh_km[warp] = my_max;
    __syncthreads();
    float km = (tid < 8) ? sh_km[tid] : 0.0f;
    if (warp == 0) {
        km = warp_max32(km);
        if (lane == 0) sh_km[0] = fmaxf(km, 1e-12f);
    }
    __syncthreads();
    float sk = sh_km[0] * (1.0f / 448.0f);
    float inv_sk = 1.0f / sk;
    if (tid == 0) S_k[(size_t)hk * n_tiles + tile] = sk;

    uint8_t* k_dst = K_fp8 + ((size_t)hk * n_tiles + tile) * (64 * 128);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx8 = it * 256 + tid;
        int r = idx8 >> 4, c = (idx8 & 15) << 3;
        alignas(8) uint16_t q4[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            q4[q] = quant_e4m3x2(k_vals[it * 8 + 2 * q] * inv_sk, k_vals[it * 8 + 2 * q + 1] * inv_sk);
        *reinterpret_cast<uint2*>(k_dst + r * 128 + c) = *reinterpret_cast<uint2*>(q4);
    }

    __shared__ uint8_t smV_u8[64][128 + 8];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx8 = it * 256 + tid;
        int r = idx8 >> 4, c = (idx8 & 15) << 3, j = j0 + r;
        alignas(8) uint16_t q4[4] = {0, 0, 0, 0};
        if (j < KV) {
            uint4 u = *reinterpret_cast<const uint4*>(vc_h + (size_t)j * 128 + c);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __bfloat1622float2(p[q]);
                q4[q] = quant_e4m3x2(f.x * sh_inv_sv[c + 2 * q], f.y * sh_inv_sv[c + 2 * q + 1]);
            }
        }
        *reinterpret_cast<uint2*>(&smV_u8[r][c]) = *reinterpret_cast<uint2*>(q4);
    }
    __syncthreads();

    uint8_t* v_dst = V_fp8_t + ((size_t)hk * n_tiles + tile) * (128 * 64);
    int d = tid >> 1, r_base = (tid & 1) << 5;
    uint32_t out_w[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int rr = r_base + w * 4;
        out_w[w] = (uint32_t)smV_u8[rr][d] | ((uint32_t)smV_u8[rr + 1][d] << 8)
                 | ((uint32_t)smV_u8[rr + 2][d] << 16) | ((uint32_t)smV_u8[rr + 3][d] << 24);
    }
    *reinterpret_cast<uint4*>(v_dst + d * 64 + r_base) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    *reinterpret_cast<uint4*>(v_dst + d * 64 + r_base + 16) = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
}

template <int NW, int MIN_BLKS>
__global__ void __launch_bounds__(NW * 32, MIN_BLKS) fp8_prefill_gqa_sm121_kernel(
    const uint8_t* __restrict__ Q_fp8,
    const float* __restrict__ S_q,
    const uint8_t* __restrict__ K_fp8,
    const float* __restrict__ S_k,
    const uint8_t* __restrict__ V_fp8_t,
    const float* __restrict__ S_v,
    __nv_bfloat16* __restrict__ Out,
    int T, int L, int n_tiles
) {
    constexpr int N_TH = NW * 32;
    constexpr int K_IT = 512 / N_TH;
    int t0 = blockIdx.x * NW;
    int hk = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;

    int t = t0 + warp;
    bool q_valid = (t < T);
    int q_pos = L + t;
    int max_q_pos = L + min(t0 + NW - 1, T - 1);
    int n_active_tiles = min(n_tiles, (max_q_pos + 64) >> 6);
    if (n_active_tiles <= 0) return;

    int h0 = hk * 16 + group;
    int h1 = h0 + 8;

    uint32_t q_reg[4][4];
    float sq0 = 0.0f, sq1 = 0.0f;
    if (q_valid) {
        const uint8_t* qp0 = Q_fp8 + ((size_t)t * 32 + h0) * 128;
        const uint8_t* qp1 = Q_fp8 + ((size_t)t * 32 + h1) * 128;
        constexpr float C = 0.08838834764831845f * 1.4426950408889634f;
        sq0 = S_q[(size_t)t * 32 + h0] * C;
        sq1 = S_q[(size_t)t * 32 + h1] * C;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kb = ks * 32 + t4 * 4;
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + kb);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + kb);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + kb + 16);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + kb + 16);
        }
    }

    __shared__ __align__(128) uint8_t smK[2][64][128];
    __shared__ __align__(128) uint8_t smVt[128][64];

    const uint8_t* k_base = K_fp8 + (size_t)hk * n_tiles * (64 * 128);
    const uint8_t* v_base = V_fp8_t + (size_t)hk * n_tiles * (128 * 64);
    const float* sk_base = S_k + (size_t)hk * n_tiles;

    auto stage_k = [&](int buf, int tile) {
        const uint8_t* ksrc = k_base + (size_t)tile * (64 * 128);
        #pragma unroll
        for (int i = 0; i < K_IT; ++i) {
            int idx = i * N_TH + tid;
            int kr = idx >> 3, kc16 = idx & 7;
            cp_async_16_z(&smK[buf][kr][(kc16 ^ (kr & 7)) << 4], ksrc + kr * 128 + (kc16 << 4), true);
        }
        cp_async_commit();
    };
    auto stage_v = [&](int tile) {
        const uint8_t* vsrc = v_base + (size_t)tile * (128 * 64);
        #pragma unroll
        for (int i = 0; i < K_IT; ++i) {
            int idx = i * N_TH + tid;
            int vr = idx >> 2, vc16 = idx & 3;
            cp_async_16_z(&smVt[vr][(vc16 ^ (vr & 3)) << 4], vsrc + vr * 64 + (vc16 << 4), true);
        }
        cp_async_commit();
    };

    float acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di)
        for (int q = 0; q < 4; ++q) acc[di][q] = 0.0f;
    float m_i0 = -1e38f, m_i1 = -1e38f;
    float l_i0 = 0.0f, l_i1 = 0.0f;

    int src_even = (group << 2) | ((t4 & 1) << 1);
    int src_odd = src_even + 1;
    int lm_sub = lane >> 3;
    int lm_row = lane & 7;
    bool lo_half = (t4 < 2);

    stage_k(0, 0);
    int full_tiles = max(0, min(n_active_tiles, (L + t0) >> 6));

    auto run_tile = [&](int tile, bool is_full) {
        int cur = tile & 1;
        int nxt = cur ^ 1;
        cp_async_wait<0>();
        __syncthreads();
        stage_v(tile);

        int j0 = tile * 64;
        uint32_t p_reg[2][4];
        bool act = q_valid && (is_full || j0 <= q_pos);
        if (act) {
            float sc[8][4];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                for (int q = 0; q < 4; ++q) sc[ni][q] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c16 = ks * 2 + (lm_sub & 1);
                int cs = (c16 ^ (lm_row & 7)) << 4;
                int r_off = (lm_sub >> 1) * 8 + lm_row;
                #pragma unroll
                for (int n2 = 0; n2 < 4; ++n2) {
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &smK[cur][n2 * 16 + r_off][cs]);
                    mma_fp8_m16n8k32(sc[2 * n2][0], sc[2 * n2][1], sc[2 * n2][2], sc[2 * n2][3],
                                     q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b00, b01);
                    mma_fp8_m16n8k32(sc[2 * n2 + 1][0], sc[2 * n2 + 1][1], sc[2 * n2 + 1][2], sc[2 * n2 + 1][3],
                                     q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b10, b11);
                }
            }

            float sk_t = sk_base[tile];
            float sc0 = sq0 * sk_t;
            float sc1 = sq1 * sk_t;
            float mt0, mt1;
            if (is_full) {
                mt0 = fmaxf(sc[0][0], sc[0][1]);
                mt1 = fmaxf(sc[0][2], sc[0][3]);
                #pragma unroll
                for (int ni = 1; ni < 8; ++ni) {
                    mt0 = fmaxf(mt0, fmaxf(sc[ni][0], sc[ni][1]));
                    mt1 = fmaxf(mt1, fmaxf(sc[ni][2], sc[ni][3]));
                }
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
                mt0 *= sc0;
                mt1 *= sc1;
            } else {
                mt0 = -1e38f; mt1 = -1e38f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int ja = j0 + ni * 8 + t4 * 2;
                    int jb = ja + 1;
                    sc[ni][0] = (ja <= q_pos) ? (sc[ni][0] * sc0) : -1e38f;
                    sc[ni][1] = (jb <= q_pos) ? (sc[ni][1] * sc0) : -1e38f;
                    sc[ni][2] = (ja <= q_pos) ? (sc[ni][2] * sc1) : -1e38f;
                    sc[ni][3] = (jb <= q_pos) ? (sc[ni][3] * sc1) : -1e38f;
                    mt0 = fmaxf(mt0, fmaxf(sc[ni][0], sc[ni][1]));
                    mt1 = fmaxf(mt1, fmaxf(sc[ni][2], sc[ni][3]));
                }
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
            }

            float mn0 = fmaxf(m_i0, mt0);
            float mn1 = fmaxf(m_i1, mt1);
            float a0 = (m_i0 > -1e30f) ? exp2f(m_i0 - mn0) : 0.0f;
            float a1 = (m_i1 > -1e30f) ? exp2f(m_i1 - mn1) : 0.0f;

            if (__any_sync(0xFFFFFFFFu, (a0 != 1.0f) | (a1 != 1.0f))) {
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    acc[di][0] *= a0; acc[di][1] *= a0;
                    acc[di][2] *= a1; acc[di][3] *= a1;
                }
            }

            float ls0 = 0.0f, ls1 = 0.0f;
            uint16_t lo[8], hi[8];
            if (is_full) {
                float neg_mn0 = -mn0, neg_mn1 = -mn1;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float p00 = exp2f(fmaf(sc[ni][0], sc0, neg_mn0));
                    float p01 = exp2f(fmaf(sc[ni][1], sc0, neg_mn0));
                    float p10 = exp2f(fmaf(sc[ni][2], sc1, neg_mn1));
                    float p11 = exp2f(fmaf(sc[ni][3], sc1, neg_mn1));
                    ls0 += p00 + p01;
                    ls1 += p10 + p11;
                    lo[ni] = quant_e4m3x2(p00 * 448.0f, p01 * 448.0f);
                    hi[ni] = quant_e4m3x2(p10 * 448.0f, p11 * 448.0f);
                }
            } else {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float p00 = (sc[ni][0] > -1e30f) ? exp2f(sc[ni][0] - mn0) : 0.0f;
                    float p01 = (sc[ni][1] > -1e30f) ? exp2f(sc[ni][1] - mn0) : 0.0f;
                    float p10 = (sc[ni][2] > -1e30f) ? exp2f(sc[ni][2] - mn1) : 0.0f;
                    float p11 = (sc[ni][3] > -1e30f) ? exp2f(sc[ni][3] - mn1) : 0.0f;
                    ls0 += p00 + p01;
                    ls1 += p10 + p11;
                    lo[ni] = quant_e4m3x2(p00 * 448.0f, p01 * 448.0f);
                    hi[ni] = quant_e4m3x2(p10 * 448.0f, p11 * 448.0f);
                }
            }
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
            l_i0 = l_i0 * a0 + ls0;
            l_i1 = l_i1 * a1 + ls1;
            m_i0 = mn0;
            m_i1 = mn1;

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int n0 = ks * 4;
                uint32_t u01 = (uint32_t)lo[n0] | ((uint32_t)lo[n0 + 1] << 16);
                uint32_t a = __shfl_sync(0xFFFFFFFFu, u01, src_even);
                uint32_t b = __shfl_sync(0xFFFFFFFFu, u01, src_odd);
                p_reg[ks][0] = lo_half ? ((a & 0xFFFFu) | (b << 16)) : ((a >> 16) | (b & 0xFFFF0000u));

                uint32_t v01 = (uint32_t)hi[n0] | ((uint32_t)hi[n0 + 1] << 16);
                a = __shfl_sync(0xFFFFFFFFu, v01, src_even);
                b = __shfl_sync(0xFFFFFFFFu, v01, src_odd);
                p_reg[ks][1] = lo_half ? ((a & 0xFFFFu) | (b << 16)) : ((a >> 16) | (b & 0xFFFF0000u));

                uint32_t u23 = (uint32_t)lo[n0 + 2] | ((uint32_t)lo[n0 + 3] << 16);
                a = __shfl_sync(0xFFFFFFFFu, u23, src_even);
                b = __shfl_sync(0xFFFFFFFFu, u23, src_odd);
                p_reg[ks][2] = lo_half ? ((a & 0xFFFFu) | (b << 16)) : ((a >> 16) | (b & 0xFFFF0000u));

                uint32_t v23 = (uint32_t)hi[n0 + 2] | ((uint32_t)hi[n0 + 3] << 16);
                a = __shfl_sync(0xFFFFFFFFu, v23, src_even);
                b = __shfl_sync(0xFFFFFFFFu, v23, src_odd);
                p_reg[ks][3] = lo_half ? ((a & 0xFFFFu) | (b << 16)) : ((a >> 16) | (b & 0xFFFF0000u));
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        if (tile + 1 < n_active_tiles) stage_k(nxt, tile + 1);

        if (act) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int c16 = ks * 2 + (lm_sub & 1);
                int cs = (c16 ^ (lm_row & 3)) << 4;
                int r_off = (lm_sub >> 1) * 8 + lm_row;
                #pragma unroll
                for (int d2 = 0; d2 < 8; ++d2) {
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &smVt[d2 * 16 + r_off][cs]);
                    mma_fp8_m16n8k32(acc[2 * d2][0], acc[2 * d2][1], acc[2 * d2][2], acc[2 * d2][3],
                                     p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b00, b01);
                    mma_fp8_m16n8k32(acc[2 * d2 + 1][0], acc[2 * d2 + 1][1], acc[2 * d2 + 1][2], acc[2 * d2 + 1][3],
                                     p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b10, b11);
                }
            }
        }
    };

    for (int tile = 0; tile < full_tiles; ++tile) run_tile(tile, true);
    for (int tile = full_tiles; tile < n_active_tiles; ++tile) run_tile(tile, false);

    if (!q_valid) return;
    float inv0 = (l_i0 > 0.0f) ? (1.0f / (l_i0 * 448.0f)) : 0.0f;
    float inv1 = (l_i1 > 0.0f) ? (1.0f / (l_i1 * 448.0f)) : 0.0f;
    __nv_bfloat16* o0 = Out + ((size_t)t * 32 + h0) * 128;
    __nv_bfloat16* o1 = Out + ((size_t)t * 32 + h1) * 128;
    const float* sv = S_v + hk * 128;
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        int c = di * 8 + t4 * 2;
        float sv0 = sv[c], sv1 = sv[c + 1];
        *reinterpret_cast<__nv_bfloat162*>(o0 + c) = __float22bfloat162_rn(make_float2(acc[di][0] * inv0 * sv0, acc[di][1] * inv0 * sv1));
        *reinterpret_cast<__nv_bfloat162*>(o1 + c) = __float22bfloat162_rn(make_float2(acc[di][2] * inv1 * sv0, acc[di][3] * inv1 * sv1));
    }
}

// ============================================================================
// Host C++ Dispatchers
// ============================================================================

void add_rms_cuda(
    torch::Tensor h_in, c10::optional<torch::Tensor> d_in, torch::Tensor w,
    torch::Tensor h_out, torch::Tensor n_out,
    c10::optional<torch::Tensor> n_fp8, c10::optional<torch::Tensor> s_fp8,
    c10::optional<torch::Tensor> n_nv4_q, c10::optional<torch::Tensor> n_nv4_sf, c10::optional<torch::Tensor> n_nv4_rs,
    double eps
) {
    int M = h_in.size(0), H = h_in.size(1);
    if (M == 0) return;
    bool has_d = d_in.has_value() && d_in.value().defined();
    bool has_fp8 = n_fp8.has_value() && n_fp8.value().defined();
    bool has_nv4 = n_nv4_q.has_value() && n_nv4_q.value().defined();
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(h_in.data_ptr());
    const __nv_bfloat16* dp = has_d ? reinterpret_cast<const __nv_bfloat16*>(d_in.value().data_ptr()) : nullptr;
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    __nv_bfloat16* hop = reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr());
    __nv_bfloat16* nop = reinterpret_cast<__nv_bfloat16*>(n_out.data_ptr());
    uint8_t* fp8p = has_fp8 ? n_fp8.value().data_ptr<uint8_t>() : nullptr;
    float* sfp8p = has_fp8 ? s_fp8.value().data_ptr<float>() : nullptr;
    uint8_t* nv4q = has_nv4 ? n_nv4_q.value().data_ptr<uint8_t>() : nullptr;
    uint8_t* nv4sf = has_nv4 ? n_nv4_sf.value().data_ptr<uint8_t>() : nullptr;
    float* nv4rs = has_nv4 ? n_nv4_rs.value().data_ptr<float>() : nullptr;

    if (H == 2048) {
        if (has_d) {
            if (has_fp8 && has_nv4)
                add_rms_fused_2048_kernel<true, true, true><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
            else if (has_fp8)
                add_rms_fused_2048_kernel<true, true, false><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
            else if (has_nv4)
                add_rms_fused_2048_kernel<true, false, true><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
            else
                add_rms_fused_2048_kernel<true, false, false><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
        } else {
            if (has_fp8 && has_nv4)
                add_rms_fused_2048_kernel<false, true, true><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
            else if (has_fp8)
                add_rms_fused_2048_kernel<false, true, false><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
            else if (has_nv4)
                add_rms_fused_2048_kernel<false, false, true><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
            else
                add_rms_fused_2048_kernel<false, false, false><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, fp8p, sfp8p, nv4q, nv4sf, nv4rs, (float)eps);
        }
        return;
    }
    if (has_d) add_rms_generic_kernel<true><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, H, (float)eps);
    else add_rms_generic_kernel<false><<<M, 256, 0, stream>>>(hp, dp, wp, hop, nop, H, (float)eps);
}

void sigmoid_mul_quant_fp8_cuda(
    torch::Tensor o, torch::Tensor g, torch::Tensor y_fp8, torch::Tensor s_y
) {
    int M = o.size(0), N = o.size(1);
    if (M == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    sigmoid_mul_quant_fp8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(g.data_ptr()),
        y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(), N, (int)g.stride(0)
    );
}

void silu_mul_quant_fp8_cuda(
    torch::Tensor gu, torch::Tensor y_fp8, torch::Tensor s_y, bool interleaved
) {
    int M = gu.size(0), I = gu.size(1) / 2;
    if (M == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (interleaved) {
        silu_mul_quant_fp8_kernel<true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(), I
        );
    } else {
        silu_mul_quant_fp8_kernel<false><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(), I
        );
    }
}

void quant_fp8_rows_fast_cuda(torch::Tensor x, torch::Tensor x_q, torch::Tensor s_x) {
    int M = x.size(0), K = x.size(1);
    if (M == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    int th = (K <= 1024) ? 128 : 256;
    quant_fp8_rows_fast_kernel<<<M, th, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        x_q.data_ptr<uint8_t>(), s_x.data_ptr<float>(), K
    );
}

template <bool SILU_INTER, bool HAS_ADD>
void dispatch_fp8_mma_prequant(
    const uint8_t* xqp, const float* sxp, const uint8_t* wp, const float* swp,
    const __nv_bfloat16* addp, __nv_bfloat16* ob, float* of,
    int M, int N, int K, cudaStream_t stream
) {
    if (M <= 8) {
        if (N <= 2304) {
            fp8_mma_ldgx_kernel<8, 1, 2, SILU_INTER, HAS_ADD><<<(N + 15) / 16, 64, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else if (N <= 16384) {
            fp8_mma_ldgx_kernel<8, 1, 4, SILU_INTER, HAS_ADD><<<(N + 31) / 32, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else {
            fp8_mma_ldgx_kernel<8, 2, 4, SILU_INTER, HAS_ADD><<<(N + 63) / 64, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        }
    } else if (M <= 16) {
        if (N <= 2304) {
            fp8_mma_ldgx_kernel<16, 1, 2, SILU_INTER, HAS_ADD><<<(N + 15) / 16, 64, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else if (N <= 16384) {
            fp8_mma_ldgx_kernel<16, 1, 4, SILU_INTER, HAS_ADD><<<(N + 31) / 32, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else {
            fp8_mma_ldgx_kernel<16, 2, 4, SILU_INTER, HAS_ADD><<<(N + 63) / 64, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        }
    } else if (M <= 32) {
        if (N <= 2304) {
            fp8_mma_mt_ldgx_kernel<2, 1, 2, SILU_INTER, HAS_ADD><<<(N + 15) / 16, 64, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else if (N <= 16384) {
            fp8_mma_mt_ldgx_kernel<2, 1, 4, SILU_INTER, HAS_ADD><<<(N + 31) / 32, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else {
            fp8_mma_mt_ldgx_kernel<2, 2, 4, SILU_INTER, HAS_ADD><<<(N + 63) / 64, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        }
    } else if (M <= 48) {
        if (N <= 16384) {
            fp8_mma_mt_ldgx_kernel<3, 1, 4, SILU_INTER, HAS_ADD><<<(N + 31) / 32, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else {
            fp8_mma_mt_ldgx_kernel<3, 2, 4, SILU_INTER, HAS_ADD><<<(N + 63) / 64, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        }
    } else {
        if (N <= 16384) {
            fp8_mma_mt_ldgx_kernel<4, 1, 4, SILU_INTER, HAS_ADD><<<(N + 31) / 32, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        } else {
            fp8_mma_mt_ldgx_kernel<4, 2, 4, SILU_INTER, HAS_ADD><<<(N + 63) / 64, 128, 0, stream>>>(xqp, sxp, wp, swp, addp, ob, of, M, N, K);
        }
    }
}

void fp8_mma_prequant_cuda(
    torch::Tensor x_q, torch::Tensor s_x, torch::Tensor w_u8, torch::Tensor scale_w,
    torch::Tensor out, c10::optional<torch::Tensor> add_in, bool f32, bool silu_inter
) {
    int M = x_q.size(0), K = x_q.size(1), N = w_u8.size(0);
    if (M == 0 || N == 0) return;
    bool has_add = add_in.has_value() && add_in.value().defined();
    auto stream = c10::cuda::getCurrentCUDAStream();
    const uint8_t* xqp = x_q.data_ptr<uint8_t>();
    const float* sxp = s_x.data_ptr<float>();
    const uint8_t* wp = w_u8.data_ptr<uint8_t>();
    const float* swp = scale_w.data_ptr<float>();
    const __nv_bfloat16* addp = has_add ? reinterpret_cast<const __nv_bfloat16*>(add_in.value().data_ptr()) : nullptr;
    __nv_bfloat16* ob = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* of = f32 ? out.data_ptr<float>() : nullptr;
    if (silu_inter) {
        dispatch_fp8_mma_prequant<true, false>(xqp, sxp, wp, swp, nullptr, ob, nullptr, M, N, K, stream);
    } else if (has_add) {
        dispatch_fp8_mma_prequant<false, true>(xqp, sxp, wp, swp, addp, ob, of, M, N, K, stream);
    } else {
        dispatch_fp8_mma_prequant<false, false>(xqp, sxp, wp, swp, nullptr, ob, of, M, N, K, stream);
    }
}

void quant_nvfp4_rows_fast_cuda(
    torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out, torch::Tensor rs_out
) {
    int M = x.size(0), K = x.size(1);
    if (M == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    quant_nvfp4_rows_fast_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        q_out.data_ptr<uint8_t>(), sf_out.data_ptr<uint8_t>(), rs_out.data_ptr<float>(), K
    );
}

template <bool SILU_INTER>
void dispatch_nvfp4_mma_prequant(
    const uint8_t* xqp, const uint8_t* xsfp, const float* xrsp,
    const uint8_t* wqp, const uint8_t* wsfp, const float* wrsp,
    __nv_bfloat16* ob, float* of,
    int M, int N, int K, cudaStream_t stream
) {
    if (M <= 8) {
        if (N <= 2304) {
            nvfp4_mma_ldgx_kernel<8, 1, 2, SILU_INTER><<<(N + 15) / 16, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else if (N <= 16384) {
            nvfp4_mma_ldgx_kernel<8, 1, 4, SILU_INTER><<<(N + 31) / 32, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else {
            nvfp4_mma_ldgx_kernel<8, 2, 4, SILU_INTER><<<(N + 63) / 64, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        }
    } else if (M <= 16) {
        if (N <= 2304) {
            nvfp4_mma_ldgx_kernel<16, 1, 2, SILU_INTER><<<(N + 15) / 16, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else if (N <= 16384) {
            nvfp4_mma_ldgx_kernel<16, 1, 4, SILU_INTER><<<(N + 31) / 32, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else {
            nvfp4_mma_ldgx_kernel<16, 2, 4, SILU_INTER><<<(N + 63) / 64, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        }
    } else if (M <= 32) {
        if (N <= 2304) {
            nvfp4_mma_mt_ldgx_kernel<2, 1, 2, SILU_INTER><<<(N + 15) / 16, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else if (N <= 16384) {
            nvfp4_mma_mt_ldgx_kernel<2, 1, 4, SILU_INTER><<<(N + 31) / 32, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else {
            nvfp4_mma_mt_ldgx_kernel<2, 2, 4, SILU_INTER><<<(N + 63) / 64, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        }
    } else if (M <= 48) {
        if (N <= 16384) {
            nvfp4_mma_mt_ldgx_kernel<3, 1, 4, SILU_INTER><<<(N + 31) / 32, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else {
            nvfp4_mma_mt_ldgx_kernel<3, 2, 4, SILU_INTER><<<(N + 63) / 64, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        }
    } else {
        if (N <= 16384) {
            nvfp4_mma_mt_ldgx_kernel<4, 1, 4, SILU_INTER><<<(N + 31) / 32, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        } else {
            nvfp4_mma_mt_ldgx_kernel<4, 2, 4, SILU_INTER><<<(N + 63) / 64, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K);
        }
    }
}

void nvfp4_mma_prequant_cuda(
    torch::Tensor x_q, torch::Tensor x_sf, torch::Tensor x_rs,
    torch::Tensor w_q, torch::Tensor w_sf, torch::Tensor w_rs,
    torch::Tensor out, bool f32, bool silu_inter
) {
    int M = x_q.size(0), K = x_q.size(1) * 2, N = w_q.size(0);
    if (M == 0 || N == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const uint8_t* xqp = x_q.data_ptr<uint8_t>();
    const uint8_t* xsfp = x_sf.data_ptr<uint8_t>();
    const float* xrsp = x_rs.data_ptr<float>();
    const uint8_t* wqp = w_q.data_ptr<uint8_t>();
    const uint8_t* wsfp = w_sf.data_ptr<uint8_t>();
    const float* wrsp = w_rs.data_ptr<float>();
    __nv_bfloat16* ob = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* of = f32 ? out.data_ptr<float>() : nullptr;
    if (silu_inter) {
        dispatch_nvfp4_mma_prequant<true>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, nullptr, M, N, K, stream);
    } else {
        dispatch_nvfp4_mma_prequant<false>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, stream);
    }
}

void route_fp32_topk16_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor bias,
    torch::Tensor lg_buf, torch::Tensor ids_out, torch::Tensor wts_out,
    double scale, double eps, int64_t append_shared_id
) {
    int M = x.size(0), K = x.size(1), E = w.size(0);
    if (M == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (M == 1) {
        route_fp32_gemv_m1_kernel<<<(E + 1) / 2, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w.data_ptr<float>(), lg_buf.data_ptr<float>(), E, K
        );
    } else {
        dim3 g((E + 3) / 4, (M + 7) / 8);
        route_fp32_gemv_kernel<<<g, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w.data_ptr<float>(), lg_buf.data_ptr<float>(), M, E, K
        );
    }
    route_sigmoid_topk16_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
        lg_buf.data_ptr<float>(), bias.data_ptr<float>(),
        ids_out.data_ptr<int32_t>(), wts_out.data_ptr<float>(),
        M, (float)scale, (float)eps, (int)append_shared_id
    );
}

void route_sigmoid_topk16_only_cuda(
    torch::Tensor lg, torch::Tensor bias,
    torch::Tensor ids_out, torch::Tensor wts_out,
    double scale, double eps, int64_t append_shared_id
) {
    int M = lg.size(0);
    if (M == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    route_sigmoid_topk16_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
        lg.data_ptr<float>(), bias.data_ptr<float>(),
        ids_out.data_ptr<int32_t>(), wts_out.data_ptr<float>(),
        M, (float)scale, (float)eps, (int)append_shared_id
    );
}

void minicpm5_nvfp4_moe_decode_cuda(
    torch::Tensor x_q, torch::Tensor x_sf, torch::Tensor x_rs,
    torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor w13, torch::Tensor w13_sf, torch::Tensor w13_outer,
    torch::Tensor w2, torch::Tensor w2_sf, torch::Tensor w2_outer,
    torch::Tensor ex_cnt, torch::Tensor ex_tok, torch::Tensor ex_ms,
    torch::Tensor active_ex, torch::Tensor active_n,
    torch::Tensor act_bf16,
    torch::Tensor act_q, torch::Tensor act_sf, torch::Tensor act_rs,
    torch::Tensor down_bf16,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor out_bf16
) {
    int M = x_q.size(0), K = x_q.size(1) * 2;
    int E = w13.size(0), I = w13.size(1) / 2, H = w2.size(1);
    int K_top = topk_idx.size(1), CAP = ex_tok.size(1);
    int n_pairs = M * K_top;
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto o13p = w13_outer.data_ptr<float>();
    auto o2p = w2_outer.data_ptr<float>();
    auto abf = reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr());
    auto dbf = reinterpret_cast<__nv_bfloat16*>(down_bf16.data_ptr());

    bool has_sh = shared_out.has_value() && shared_out.value().defined();
    const __nv_bfloat16* shp = has_sh ? reinterpret_cast<const __nv_bfloat16*>(shared_out.value().data_ptr()) : nullptr;

    if (M == 1) {
        dim3 g1((I + 15) / 16, K_top);
        dim3 g2((H + 31) / 32, K_top);
        minicpm5_nvfp4_fc1_ldg_kernel<true><<<g1, 64, 0, stream>>>(
            x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(),
            topk_idx.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()), o13p,
            abf, I, K, CAP
        );
        quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(
            abf, act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), n_pairs
        );
        minicpm5_nvfp4_fc2_ldg_m1_kernel<<<g2, 64, 0, stream>>>(
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(),
            topk_idx.data_ptr<int32_t>(),
            w2.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()), o2p,
            dbf, H, I
        );
    } else if (M <= 8) {
        build_expert_map_active_kernel<<<1, 256, 0, stream>>>(
            topk_idx.data_ptr<int32_t>(), ex_cnt.data_ptr<int32_t>(),
            ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
            M, K_top, E, CAP
        );
        int max_active = std::min(E, n_pairs);
        dim3 g1((I + 15) / 16, max_active);
        dim3 g2((H + 127) / 128, max_active);
        minicpm5_nvfp4_fc1_ldg_kernel<false><<<g1, 64, 0, stream>>>(
            x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(),
            topk_idx.data_ptr<int32_t>(),
            ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
            w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()), o13p,
            abf, I, K, CAP
        );
        quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(
            abf, act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), n_pairs
        );
        minicpm5_nvfp4_fc2_ldg_kernel<false><<<g2, 128, 0, stream>>>(
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(),
            topk_idx.data_ptr<int32_t>(),
            ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
            w2.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()), o2p,
            dbf, H, I, CAP
        );
    } else {
        build_expert_map_active_kernel<<<1, 256, 0, stream>>>(
            topk_idx.data_ptr<int32_t>(), ex_cnt.data_ptr<int32_t>(),
            ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
            M, K_top, E, CAP
        );
        int max_active = std::min(E, n_pairs);
        dim3 g1((I + 31) / 32, max_active);
        dim3 g2((H + 127) / 128, max_active);
        minicpm5_nvfp4_fc1_ldg_m16_kernel<<<g1, 128, 0, stream>>>(
            x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(),
            ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
            w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()), o13p,
            abf, I, K, CAP
        );
        quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(
            abf, act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), n_pairs
        );
        minicpm5_nvfp4_fc2_ldg_m16_kernel<<<g2, 128, 0, stream>>>(
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(),
            ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
            w2.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()), o2p,
            dbf, H, I, CAP
        );
    }

    dim3 gr(M, 8);
    if (has_sh) {
        moe_weighted_reduce_add_kernel<true><<<gr, 32, 0, stream>>>(
            dbf, topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
            shp, reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), H, K_top
        );
    } else {
        moe_weighted_reduce_add_kernel<false><<<gr, 32, 0, stream>>>(
            dbf, topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
            nullptr, reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), H, K_top
        );
    }
}

void fi_gather_reduce_bf16_k32_cuda(
    torch::Tensor down, torch::Tensor pair_to_dst, torch::Tensor topk_w,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor out, int64_t M, int64_t K_top
) {
    if (M == 0) return;
    int H = down.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream();
    bool has_sh = shared_out.has_value() && shared_out.value().defined();
    if (has_sh) {
        fi_gather_reduce_bf16_k32_kernel<true><<<(int)M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(down.data_ptr()),
            pair_to_dst.data_ptr<int32_t>(),
            topk_w.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(shared_out.value().data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, (int)K_top
        );
    } else {
        fi_gather_reduce_bf16_k32_kernel<false><<<(int)M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(down.data_ptr()),
            pair_to_dst.data_ptr<int32_t>(),
            topk_w.data_ptr<float>(),
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, (int)K_top
        );
    }
}

void fp8_prefill_gqa_sm121_cuda(
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor q_fp8, torch::Tensor s_q,
    torch::Tensor k_fp8, torch::Tensor s_k, torch::Tensor v_fp8_t,
    torch::Tensor part_ks, torch::Tensor part_vm,
    torch::Tensor k_mean, torch::Tensor s_v,
    torch::Tensor out,
    int64_t L, int64_t n_blk, int64_t nw
) {
    int T = q.size(0);
    if (T == 0) return;
    int KV = (int)L + T;
    int n_tiles = (KV + 63) / 64;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const __nv_bfloat16* kcp = reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr());
    const __nv_bfloat16* vcp = reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr());

    fp8_pf_quant_q_kernel<<<(T * 32 + 3) / 4, 128, 0, stream>>>(
        qp, q_fp8.data_ptr<uint8_t>(), s_q.data_ptr<float>(), T
    );
    fp8_pf_kv_stats_reduce1_kernel<<<dim3(2, (int)n_blk), 128, 0, stream>>>(
        kcp, vcp, part_ks.data_ptr<float>(), part_vm.data_ptr<float>(),
        kc.stride(0), vc.stride(0), KV, (int)n_blk
    );
    fp8_pf_kv_stats_reduce2_kernel<<<2, 128, 0, stream>>>(
        part_ks.data_ptr<float>(), part_vm.data_ptr<float>(),
        k_mean.data_ptr<float>(), s_v.data_ptr<float>(), KV, (int)n_blk
    );
    fp8_pf_quant_kv_tiles_kernel<<<dim3(n_tiles, 2), 256, 0, stream>>>(
        kcp, vcp, k_mean.data_ptr<float>(), s_v.data_ptr<float>(),
        k_fp8.data_ptr<uint8_t>(), s_k.data_ptr<float>(), v_fp8_t.data_ptr<uint8_t>(),
        kc.stride(0), vc.stride(0), KV, n_tiles
    );
    if (nw == 16) {
        fp8_prefill_gqa_sm121_kernel<16, 1><<<dim3((T + 15) / 16, 2), 512, 0, stream>>>(
            q_fp8.data_ptr<uint8_t>(), s_q.data_ptr<float>(),
            k_fp8.data_ptr<uint8_t>(), s_k.data_ptr<float>(),
            v_fp8_t.data_ptr<uint8_t>(), s_v.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, (int)L, n_tiles
        );
    } else if (nw == 8) {
        fp8_prefill_gqa_sm121_kernel<8, 2><<<dim3((T + 7) / 8, 2), 256, 0, stream>>>(
            q_fp8.data_ptr<uint8_t>(), s_q.data_ptr<float>(),
            k_fp8.data_ptr<uint8_t>(), s_k.data_ptr<float>(),
            v_fp8_t.data_ptr<uint8_t>(), s_v.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, (int)L, n_tiles
        );
    } else {
        fp8_prefill_gqa_sm121_kernel<4, 3><<<dim3((T + 3) / 4, 2), 128, 0, stream>>>(
            q_fp8.data_ptr<uint8_t>(), s_q.data_ptr<float>(),
            k_fp8.data_ptr<uint8_t>(), s_k.data_ptr<float>(),
            v_fp8_t.data_ptr<uint8_t>(), s_v.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, (int)L, n_tiles
        );
    }
}

void qk_rope_prep_single_cuda(
    torch::Tensor qkv, torch::Tensor pos, torch::Tensor slot,
    torch::Tensor cos, torch::Tensor sin, torch::Tensor q_out,
    torch::Tensor kc, torch::Tensor vc, int64_t hq, int64_t hk
) {
    int R = qkv.size(0);
    if (R == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 g((int)((hq + hk + 3) / 4), R);
    bool pos_i64 = (pos.dtype() == torch::kInt64);
    qk_rope_prep_single_kernel<<<g, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const int32_t*>(pos.data_ptr()),
        reinterpret_cast<const int32_t*>(slot.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(kc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(vc.data_ptr()),
        R, qkv.stride(0), kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        (int)hq, (int)hk, pos_i64
    );
}

void qk_rope_prep_multi_cuda(
    torch::Tensor qkv,
    torch::Tensor kc_ptrs, torch::Tensor vc_ptrs,
    torch::Tensor pos_ptrs, torch::Tensor slot_ptrs, torch::Tensor s_kch_ptrs,
    torch::Tensor lane_of_row, torch::Tensor local_row,
    torch::Tensor cos, torch::Tensor sin, torch::Tensor q_out,
    int64_t hq, int64_t hk, bool pos_i64
) {
    int R = qkv.size(0);
    if (R == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 g((int)((hq + hk + 3) / 4), R);
    qk_rope_prep_multi_kernel<<<g, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        kc_ptrs.data_ptr<int64_t>(), vc_ptrs.data_ptr<int64_t>(),
        pos_ptrs.data_ptr<int64_t>(), slot_ptrs.data_ptr<int64_t>(),
        s_kch_ptrs.data_ptr<int64_t>(),
        lane_of_row.data_ptr<int32_t>(), local_row.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        R, qkv.stride(0), (int)hq, (int)hk, pos_i64
    );
}

void gqa_attn_rows_sm121_cuda(
    torch::Tensor q,
    c10::optional<torch::Tensor> kc_ptrs, c10::optional<torch::Tensor> vc_ptrs,
    c10::optional<torch::Tensor> ctl_ptrs, c10::optional<torch::Tensor> anc_ptrs,
    c10::optional<torch::Tensor> s_kch_ptrs, torch::Tensor m_offs,
    c10::optional<torch::Tensor> kc0, c10::optional<torch::Tensor> vc0,
    c10::optional<torch::Tensor> ctl0, c10::optional<torch::Tensor> anc0,
    torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc,
    c10::optional<torch::Tensor> gate,
    torch::Tensor out_bf16,
    c10::optional<torch::Tensor> out_fp8_q, c10::optional<torch::Tensor> out_fp8_s,
    int64_t B, int64_t max_m_lane, int64_t s_ctl, int64_t s_anc, int64_t na,
    int64_t split_kv, int64_t ns, double scale_l2
) {
    int M_tot = q.size(0);
    if (M_tot == 0) return;
    bool multi = (B > 1) || (kc_ptrs.has_value() && kc_ptrs.value().defined());
    bool has_g = gate.has_value() && gate.value().defined();
    bool has_fp8 = out_fp8_q.has_value() && out_fp8_q.value().defined();
    auto stream = c10::cuda::getCurrentCUDAStream();

    const int64_t* kcp = multi ? kc_ptrs.value().data_ptr<int64_t>() : nullptr;
    const int64_t* vcp = multi ? vc_ptrs.value().data_ptr<int64_t>() : nullptr;
    const int64_t* ctlp = multi ? ctl_ptrs.value().data_ptr<int64_t>() : nullptr;
    const int64_t* ancp = multi ? anc_ptrs.value().data_ptr<int64_t>() : nullptr;
    const int64_t* skp = multi ? s_kch_ptrs.value().data_ptr<int64_t>() : nullptr;
    const __nv_bfloat16* k0p = (!multi && kc0.has_value()) ? reinterpret_cast<const __nv_bfloat16*>(kc0.value().data_ptr()) : nullptr;
    const __nv_bfloat16* v0p = (!multi && vc0.has_value()) ? reinterpret_cast<const __nv_bfloat16*>(vc0.value().data_ptr()) : nullptr;
    const int32_t* c0p = (!multi && ctl0.has_value()) ? ctl0.value().data_ptr<int32_t>() : nullptr;
    const int32_t* a0p = (!multi && anc0.has_value()) ? anc0.value().data_ptr<int32_t>() : nullptr;
    int64_t sk0 = (!multi && kc0.has_value()) ? kc0.value().stride(0) : 0;
    const __nv_bfloat16* gp = has_g ? reinterpret_cast<const __nv_bfloat16*>(gate.value().data_ptr()) : nullptr;
    int sg = has_g ? (int)gate.value().stride(0) : 0;
    __nv_bfloat16* obp = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());

    #define LAUNCH_SPLIT(NW_T, SS, HG) do { \
        int n_rg = (int)((max_m_lane + (NW_T) - 1) / (NW_T)); \
        dim3 g((int)(B * n_rg), 2, (int)ns); \
        gqa_attn_split_sm121_kernel<NW_T, SS, HG><<<g, (NW_T) * 32, 0, stream>>>( \
            qp, kcp, vcp, ctlp, ancp, skp, m_offs.data_ptr<int32_t>(), \
            k0p, v0p, c0p, a0p, sk0, \
            pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(), \
            gp, obp, (int)s_ctl, (int)s_anc, (int)na, sg, n_rg, (int)split_kv, (int)ns, (float)scale_l2, multi \
        ); \
    } while (0)

    if (ns == 1) {
        if (has_g) {
            if (max_m_lane == 1) LAUNCH_SPLIT(1, true, true);
            else if (max_m_lane == 2) LAUNCH_SPLIT(2, true, true);
            else if (max_m_lane <= 4) LAUNCH_SPLIT(4, true, true);
            else LAUNCH_SPLIT(8, true, true);
        } else {
            if (max_m_lane == 1) LAUNCH_SPLIT(1, true, false);
            else if (max_m_lane == 2) LAUNCH_SPLIT(2, true, false);
            else if (max_m_lane <= 4) LAUNCH_SPLIT(4, true, false);
            else LAUNCH_SPLIT(8, true, false);
        }
    } else {
        if (max_m_lane == 1) LAUNCH_SPLIT(1, false, false);
        else if (max_m_lane == 2) LAUNCH_SPLIT(2, false, false);
        else if (max_m_lane <= 4) LAUNCH_SPLIT(4, false, false);
        else LAUNCH_SPLIT(8, false, false);

        dim3 gc(M_tot, 32);
        if (has_g) {
            gqa_attn_combine_parallel_kernel<true><<<gc, 128, 0, stream>>>(
                pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(), gp, obp, (int)ns, sg
            );
        } else {
            gqa_attn_combine_parallel_kernel<false><<<gc, 128, 0, stream>>>(
                pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(), nullptr, obp, (int)ns, 0
            );
        }
    }
    #undef LAUNCH_SPLIT

    if (has_fp8) {
        quant_fp8_rows_fast_kernel<<<M_tot, 256, 0, stream>>>(
            obp, out_fp8_q.value().data_ptr<uint8_t>(), out_fp8_s.value().data_ptr<float>(), 4096
        );
    }
}

void dspark_markov_cs_bf16_step_cuda(
    torch::Tensor s0, torch::Tensor w1, torch::Tensor w2_bf16, torch::Tensor row_norm,
    torch::Tensor prev_id,
    torch::Tensor u_out, torch::Tensor u_norm_buf,
    torch::Tensor blk_seed_val, torch::Tensor blk_seed_id, torch::Tensor blk_max_s0,
    torch::Tensor seed_val_buf, torch::Tensor seed_id_buf, torch::Tensor max_s0_buf,
    torch::Tensor blk_val, torch::Tensor blk_id, torch::Tensor blk_sumexp,
    torch::Tensor out_tok, torch::Tensor out_prob
) {
    int V = w2_bf16.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream();
    constexpr int SEED_BLK = 64;
    constexpr int SCAN_BLK = 192;  // 192 CTAs = 4 CTAs/SM on GB10 (48 SMs), 1536 warps!

    dspark_cs_seed_kernel<<<SEED_BLK, 256, 0, stream>>>(
        s0.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w2_bf16.data_ptr()),
        prev_id.data_ptr<int64_t>(),
        u_out.data_ptr<float>(), u_norm_buf.data_ptr<float>(),
        blk_seed_val.data_ptr<float>(), blk_seed_id.data_ptr<int64_t>(), blk_max_s0.data_ptr<float>(),
        V
    );
    dspark_cs_seed_reduce_kernel<<<1, 64, 0, stream>>>(
        blk_seed_val.data_ptr<float>(), blk_seed_id.data_ptr<int64_t>(), blk_max_s0.data_ptr<float>(),
        seed_val_buf.data_ptr<float>(), seed_id_buf.data_ptr<int64_t>(), max_s0_buf.data_ptr<float>(),
        SEED_BLK
    );
    dspark_cs_scan_bf16_kernel<<<SCAN_BLK, 256, 0, stream>>>(
        s0.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(w2_bf16.data_ptr()),
        row_norm.data_ptr<float>(),
        u_out.data_ptr<float>(), u_norm_buf.data_ptr<float>(),
        seed_val_buf.data_ptr<float>(), max_s0_buf.data_ptr<float>(),
        blk_val.data_ptr<float>(), blk_id.data_ptr<int64_t>(), blk_sumexp.data_ptr<float>(),
        V
    );
    dspark_cs_final_kernel<<<1, 256, 0, stream>>>(
        blk_val.data_ptr<float>(), blk_id.data_ptr<int64_t>(), blk_sumexp.data_ptr<float>(),
        seed_val_buf.data_ptr<float>(), seed_id_buf.data_ptr<int64_t>(), max_s0_buf.data_ptr<float>(),
        out_tok.data_ptr<int64_t>(), out_prob.data_ptr<float>(),
        SCAN_BLK
    );
}

void dspark_markov_cs_fp8_batch_step_cuda(
    torch::Tensor s0_all, torch::Tensor w1, torch::Tensor w2_u8, torch::Tensor w2_sc, torch::Tensor row_norm,
    torch::Tensor prev_ids,
    torch::Tensor u_all, torch::Tensor u_norm_buf,
    torch::Tensor blk_seed_val, torch::Tensor blk_seed_id, torch::Tensor blk_max_s0,
    torch::Tensor seed_val_buf, torch::Tensor seed_id_buf, torch::Tensor max_s0_buf,
    torch::Tensor blk_val, torch::Tensor blk_id, torch::Tensor blk_sumexp,
    torch::Tensor out_toks, torch::Tensor out_probs,
    int64_t B, int64_t depth, int64_t step_j, int64_t prev_stride
) {
    int V = w2_u8.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream();
    constexpr int SEED_BLK = 64;
    constexpr int SCAN_BLK = 192;

    dspark_cs_fp8_load_u_batch_kernel<<<(int)B, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
        prev_ids.data_ptr<int64_t>(),
        u_all.data_ptr<float>(), u_norm_buf.data_ptr<float>(),
        (int)depth, (int)step_j, (int)prev_stride
    );
    dspark_cs_fp8_seed_batch_kernel<<<dim3(SEED_BLK, (int)B), 256, 0, stream>>>(
        s0_all.data_ptr<float>(),
        w2_u8.data_ptr<uint8_t>(), w2_sc.data_ptr<float>(),
        u_all.data_ptr<float>(),
        blk_seed_val.data_ptr<float>(), blk_seed_id.data_ptr<int64_t>(), blk_max_s0.data_ptr<float>(),
        V, (int)depth, (int)step_j
    );
    dspark_cs_fp8_seed_reduce_batch_kernel<<<(int)B, 64, 0, stream>>>(
        blk_seed_val.data_ptr<float>(), blk_seed_id.data_ptr<int64_t>(), blk_max_s0.data_ptr<float>(),
        seed_val_buf.data_ptr<float>(), seed_id_buf.data_ptr<int64_t>(), max_s0_buf.data_ptr<float>(),
        SEED_BLK
    );
    #define LAUNCH_CS_SCAN(BN) \
        dspark_cs_fp8_scan_batch_kernel<BN><<<SCAN_BLK, 256, 0, stream>>>( \
            s0_all.data_ptr<float>(), w2_u8.data_ptr<uint8_t>(), w2_sc.data_ptr<float>(), \
            row_norm.data_ptr<float>(), u_all.data_ptr<float>(), u_norm_buf.data_ptr<float>(), \
            seed_val_buf.data_ptr<float>(), max_s0_buf.data_ptr<float>(), \
            blk_val.data_ptr<float>(), blk_id.data_ptr<int64_t>(), blk_sumexp.data_ptr<float>(), \
            V, (int)depth, (int)step_j)
    switch ((int)B) {
        case 1: LAUNCH_CS_SCAN(1); break;
        case 2: LAUNCH_CS_SCAN(2); break;
        case 3: LAUNCH_CS_SCAN(3); break;
        case 4: LAUNCH_CS_SCAN(4); break;
        case 5: LAUNCH_CS_SCAN(5); break;
        case 6: LAUNCH_CS_SCAN(6); break;
        case 7: LAUNCH_CS_SCAN(7); break;
        case 8: LAUNCH_CS_SCAN(8); break;
        default: TORCH_CHECK(false, "dspark_markov_cs_fp8_batch_step_cuda supports B in 1..8, got ", B);
    }
    #undef LAUNCH_CS_SCAN
    dspark_cs_fp8_final_batch_kernel<<<(int)B, 256, 0, stream>>>(
        blk_val.data_ptr<float>(), blk_id.data_ptr<int64_t>(), blk_sumexp.data_ptr<float>(),
        seed_val_buf.data_ptr<float>(), seed_id_buf.data_ptr<int64_t>(), max_s0_buf.data_ptr<float>(),
        out_toks.data_ptr<int64_t>(), out_probs.data_ptr<float>(),
        SCAN_BLK, (int)depth, (int)step_j
    );
}

void dspark_qk_norm_rope_scatter_cuda(
    torch::Tensor qkv, torch::Tensor q_norm, torch::Tensor k_norm, torch::Tensor inv_freq,
    torch::Tensor pos0_ptr, torch::Tensor ctx_ptr,
    c10::optional<torch::Tensor> kb_ptrs, c10::optional<torch::Tensor> vb_ptrs, c10::optional<torch::Tensor> s_kh_ptrs,
    c10::optional<torch::Tensor> kb0, c10::optional<torch::Tensor> vb0,
    torch::Tensor q_out, int64_t B, int64_t blk, double eps
) {
    bool multi = (B > 1) || (kb_ptrs.has_value() && kb_ptrs.value().defined());
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 g(9, (int)(B * blk));  // ceil(34/4) = 9
    dspark_qk_norm_rope_scatter_kernel<<<g, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_norm.data_ptr()),
        inv_freq.data_ptr<float>(),
        pos0_ptr.data_ptr<int64_t>(), ctx_ptr.data_ptr<int32_t>(),
        multi ? kb_ptrs.value().data_ptr<int64_t>() : nullptr,
        multi ? vb_ptrs.value().data_ptr<int64_t>() : nullptr,
        multi ? s_kh_ptrs.value().data_ptr<int64_t>() : nullptr,
        (!multi && kb0.has_value()) ? reinterpret_cast<__nv_bfloat16*>(kb0.value().data_ptr()) : nullptr,
        (!multi && vb0.has_value()) ? reinterpret_cast<__nv_bfloat16*>(vb0.value().data_ptr()) : nullptr,
        (!multi && kb0.has_value()) ? kb0.value().stride(0) : 0,
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        (int)B, (int)blk, (float)eps, multi
    );
}

void dspark_gqa_attn_sm121_cuda(
    torch::Tensor q,
    c10::optional<torch::Tensor> kb_ptrs, c10::optional<torch::Tensor> vb_ptrs, c10::optional<torch::Tensor> s_kh_ptrs,
    torch::Tensor ctx_ptr,
    c10::optional<torch::Tensor> kb0, c10::optional<torch::Tensor> vb0,
    torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc,
    torch::Tensor out_bf16,
    c10::optional<torch::Tensor> out_fp8_q, c10::optional<torch::Tensor> out_fp8_s,
    c10::optional<torch::Tensor> out_nv4_q, c10::optional<torch::Tensor> out_nv4_sf, c10::optional<torch::Tensor> out_nv4_rs,
    int64_t B, int64_t ns, double scale_l2
) {
    bool multi = (B > 1) || (kb_ptrs.has_value() && kb_ptrs.value().defined());
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 g((int)B, 2, (int)ns);
    dspark_gqa_split_sm121_kernel<<<g, 224, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        multi ? kb_ptrs.value().data_ptr<int64_t>() : nullptr,
        multi ? vb_ptrs.value().data_ptr<int64_t>() : nullptr,
        multi ? s_kh_ptrs.value().data_ptr<int64_t>() : nullptr,
        ctx_ptr.data_ptr<int32_t>(),
        (!multi && kb0.has_value()) ? reinterpret_cast<const __nv_bfloat16*>(kb0.value().data_ptr()) : nullptr,
        (!multi && vb0.has_value()) ? reinterpret_cast<const __nv_bfloat16*>(vb0.value().data_ptr()) : nullptr,
        (!multi && kb0.has_value()) ? kb0.value().stride(0) : 0,
        pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(),
        (int)ns, (float)scale_l2, multi
    );
    bool has_fp8 = out_fp8_q.has_value() && out_fp8_q.value().defined();
    bool has_nv4 = out_nv4_q.has_value() && out_nv4_q.value().defined();
    __nv_bfloat16* obp = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());
    dim3 gc((int)(B * 7), 32);
    gqa_attn_combine_parallel_kernel<false><<<gc, 128, 0, stream>>>(
        pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(), nullptr, obp, (int)ns, 0
    );
    if (has_fp8) {
        quant_fp8_rows_fast_kernel<<<(int)(B * 7), 256, 0, stream>>>(
            obp, out_fp8_q.value().data_ptr<uint8_t>(), out_fp8_s.value().data_ptr<float>(), 4096
        );
    }
    if (has_nv4) {
        quant_nvfp4_rows_fast_kernel<<<(int)(B * 7), 256, 0, stream>>>(
            obp, out_nv4_q.value().data_ptr<uint8_t>(), out_nv4_sf.value().data_ptr<uint8_t>(), out_nv4_rs.value().data_ptr<float>(), 4096
        );
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_rms_cuda", &add_rms_cuda);
    m.def("sigmoid_mul_quant_fp8_cuda", &sigmoid_mul_quant_fp8_cuda);
    m.def("silu_mul_quant_fp8_cuda", &silu_mul_quant_fp8_cuda);
    m.def("quant_fp8_rows_fast_cuda", &quant_fp8_rows_fast_cuda);
    m.def("fp8_mma_prequant_cuda", &fp8_mma_prequant_cuda);
    m.def("quant_nvfp4_rows_fast_cuda", &quant_nvfp4_rows_fast_cuda);
    m.def("nvfp4_mma_prequant_cuda", &nvfp4_mma_prequant_cuda);
    m.def("route_fp32_topk16_cuda", &route_fp32_topk16_cuda);
    m.def("route_sigmoid_topk16_only_cuda", &route_sigmoid_topk16_only_cuda);
    m.def("minicpm5_nvfp4_moe_decode_cuda", &minicpm5_nvfp4_moe_decode_cuda);
    m.def("fi_gather_reduce_bf16_k32_cuda", &fi_gather_reduce_bf16_k32_cuda);
    m.def("fp8_prefill_gqa_sm121_cuda", &fp8_prefill_gqa_sm121_cuda);
    m.def("qk_rope_prep_single_cuda", &qk_rope_prep_single_cuda);
    m.def("qk_rope_prep_multi_cuda", &qk_rope_prep_multi_cuda);
    m.def("gqa_attn_rows_sm121_cuda", &gqa_attn_rows_sm121_cuda);
    m.def("dspark_markov_cs_bf16_step_cuda", &dspark_markov_cs_bf16_step_cuda);
    m.def("dspark_markov_cs_fp8_batch_step_cuda", &dspark_markov_cs_fp8_batch_step_cuda);
    m.def("dspark_qk_norm_rope_scatter_cuda", &dspark_qk_norm_rope_scatter_cuda);
    m.def("dspark_gqa_attn_sm121_cuda", &dspark_gqa_attn_sm121_cuda);
}
